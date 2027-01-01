// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Linux sysfs sensors. Missing files and unreadable values stay empty.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use super::{CpuReading, SampleCursor};
#[cfg(feature = "opencl")]
use super::{GpuReading, PciAddr};
#[cfg(feature = "opencl")]
use crate::sensors::ClocksMhz;

const CPU_NAMES: &[&str] = &["coretemp", "k10temp", "zenpower", "cpu_thermal"];

pub(crate) fn read_cpu(root: &Path, cursor: &mut SampleCursor, now: Instant) -> CpuReading {
    CpuReading {
        temp_c: cpu_temp(root),
        fan_rpm: cpu_fan(root),
        power_w: cpu_power(root, cursor, now),
        throttled: cursor.observe_throttle(throttle_total(root)),
    }
}

#[cfg(feature = "opencl")]
pub(crate) fn read_gpu(
    root: &Path,
    pci: &str,
    cursor: &mut SampleCursor,
    now: Instant,
) -> GpuReading {
    let Some(addr) = super::parse_pci(pci) else {
        return GpuReading::default();
    };
    let Some(device) = card_device(root, addr) else {
        return GpuReading::default();
    };
    let mut reading = hwmon_gpu(&device);
    if reading.power_w.is_none() {
        reading.power_w = gpu_energy(&device, addr, cursor, now);
    }
    if reading.clocks_mhz.is_none() {
        reading.clocks_mhz = device_clocks(&device);
    } else if let Some(clocks) = reading.clocks_mhz.as_mut() {
        if clocks.core.is_none() || clocks.memory.is_none() {
            if let Some(extra) = device_clocks(&device) {
                clocks.core = clocks.core.or(extra.core);
                clocks.memory = clocks.memory.or(extra.memory);
            }
        }
    }
    reading
}

#[cfg(feature = "opencl")]
pub(crate) fn vendor_is_nvidia(root: &Path, pci: &str) -> bool {
    let Some(addr) = super::parse_pci(pci) else {
        return false;
    };
    pci_vendor(root, addr) == Some(0x10de)
}

fn cpu_temp(root: &Path) -> Option<f32> {
    let mut dirs = hwmon_dirs(root);
    dirs.sort();
    for dir in dirs {
        let name = read_trim(&dir.join("name")).unwrap_or_default();
        if CPU_NAMES.contains(&name.as_str()) {
            if let Some(temp) = temp_in_hwmon(&dir, true) {
                return Some(temp);
            }
        }
    }
    thermal_zone_temp(root)
}

/// CPU prefers Tdie, then package, then Tctl. A GPU uses the hotter of edge
/// and junction. Memory temperature is not a core limit.
fn temp_in_hwmon(dir: &Path, cpu: bool) -> Option<f32> {
    let mut package = None;
    let mut tdie = None;
    let mut tctl = None;
    let mut tccd = None;
    let mut edge = None;
    let mut junction = None;
    let mut unlabeled = None;
    for index in 1..16 {
        let Some(temp) = milli_c_file(&dir.join(format!("temp{index}_input"))) else {
            continue;
        };
        let label = read_trim(&dir.join(format!("temp{index}_label")))
            .unwrap_or_default()
            .to_ascii_lowercase();
        if label.contains("tdie") {
            tdie = Some(temp);
        } else if label.contains("package") {
            package = Some(temp);
        } else if label.contains("tctl") {
            tctl = Some(temp);
        } else if label.contains("tccd") {
            tccd = Some(tccd.map_or(temp, |prior: f32| prior.max(temp)));
        } else if label.contains("edge") || label == "gpu" {
            edge = Some(temp);
        } else if label.contains("junction") || label.contains("hotspot") {
            junction = Some(temp);
        } else if !label.contains("mem") {
            unlabeled = Some(unlabeled.map_or(temp, |prior: f32| prior.max(temp)));
        }
    }
    if cpu {
        tdie.or(package).or(tctl).or(tccd).or(unlabeled)
    } else {
        match (edge.or(unlabeled), junction) {
            (Some(edge), Some(junction)) => Some(edge.max(junction)),
            (Some(temp), None) | (None, Some(temp)) => Some(temp),
            (None, None) => None,
        }
    }
}

fn thermal_zone_temp(root: &Path) -> Option<f32> {
    let dir = root.join("sys/class/thermal");
    let entries = fs::read_dir(&dir).ok()?;
    let mut best: Option<(u8, f32)> = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("thermal_zone") {
            continue;
        }
        let kind = read_trim(&entry.path().join("type")).unwrap_or_default();
        let Some(rank) = zone_rank(&kind) else {
            continue;
        };
        let Some(temp) = milli_c_file(&entry.path().join("temp")) else {
            continue;
        };
        let replace = best.map(|(prior, _)| rank < prior).unwrap_or(true);
        if replace {
            best = Some((rank, temp));
        }
    }
    best.map(|(_, temp)| temp)
}

fn zone_rank(kind: &str) -> Option<u8> {
    let kind = kind.to_ascii_lowercase();
    if kind.contains("pkg") || kind.contains("package") {
        Some(0)
    } else if kind.contains("cpu") || kind.contains("core") {
        Some(1)
    } else if kind.contains("soc") {
        Some(2)
    } else if kind.contains("acpitz") {
        Some(3)
    } else {
        None
    }
}

fn cpu_fan(root: &Path) -> Option<u32> {
    let mut best = None;
    let mut dirs = hwmon_dirs(root);
    dirs.sort();
    for dir in dirs {
        let name = read_trim(&dir.join("name")).unwrap_or_default();
        if is_gpu_hwmon(&name) {
            continue;
        }
        for index in 1..8 {
            let Some(rpm) = read_u32(&dir.join(format!("fan{index}_input"))) else {
                continue;
            };
            if rpm == 0 || rpm > 50_000 {
                continue;
            }
            best = Some(best.map_or(rpm, |prior: u32| prior.max(rpm)));
        }
    }
    best
}

fn is_gpu_hwmon(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    matches!(
        name.as_str(),
        "amdgpu" | "nvidia" | "nouveau" | "i915" | "xe" | "radeon"
    ) || name.contains("nvidia")
}

fn cpu_power(root: &Path, cursor: &mut SampleCursor, now: Instant) -> Option<f32> {
    if let Some(watts) = cpu_hwmon_power(root) {
        return Some(watts);
    }
    rapl_package_watts(root, cursor, now)
}

fn cpu_hwmon_power(root: &Path) -> Option<f32> {
    for dir in hwmon_dirs(root) {
        let name = read_trim(&dir.join("name")).unwrap_or_default();
        if !CPU_NAMES.contains(&name.as_str()) {
            continue;
        }
        if let Some(watts) = micro_watts_file(&dir.join("power1_average"))
            .or_else(|| micro_watts_file(&dir.join("power1_input")))
        {
            return Some(watts);
        }
    }
    None
}

fn rapl_package_watts(root: &Path, cursor: &mut SampleCursor, now: Instant) -> Option<f32> {
    let mut zones = Vec::new();
    collect_rapl(&root.join("sys/class/powercap"), &mut zones);
    let mut total = 0.0f32;
    let mut any = false;
    let mut seen = Vec::new();
    for (name, path) in zones {
        if !name.starts_with("package") {
            continue;
        }
        let key = fs::canonicalize(&path)
            .unwrap_or(path.clone())
            .to_string_lossy()
            .into_owned();
        if seen.contains(&key) {
            continue;
        }
        seen.push(key.clone());
        let Some(uj) = read_u64(&path) else {
            continue;
        };
        if let Some(watts) = cursor.observe_energy(&key, uj, now) {
            total += watts;
            any = true;
        }
    }
    any.then_some(total)
}

fn collect_rapl(dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let mut seen = HashSet::new();
    walk_rapl(dir, out, &mut seen);
}

/// Package zones under `/sys/class/powercap` are symlinks into
/// `devices/virtual/powercap`. Follow those. `subsystem` and `device` point
/// back at a parent, and the canonical path stops any other cycle.
fn walk_rapl(dir: &Path, out: &mut Vec<(String, PathBuf)>, seen: &mut HashSet<PathBuf>) {
    if !mark_rapl(dir, seen) {
        return;
    }
    if let Some(name) = read_trim(&dir.join("name")) {
        let energy = dir.join("energy_uj");
        if energy.is_file() {
            out.push((name, energy));
        }
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        if file_name == "subsystem" || file_name == "device" {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            walk_rapl(&path, out, seen);
        }
    }
}

fn mark_rapl(dir: &Path, seen: &mut HashSet<PathBuf>) -> bool {
    let key = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    seen.insert(key)
}

fn throttle_total(root: &Path) -> Option<u64> {
    let cpu = root.join("sys/devices/system/cpu");
    let entries = fs::read_dir(&cpu).ok()?;
    let mut any = false;
    let mut sum = 0u64;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let Some(rest) = name.strip_prefix("cpu") else {
            continue;
        };
        if rest.is_empty() || !rest.bytes().all(|byte| byte.is_ascii_digit()) {
            continue;
        }
        for file in ["package_throttle_count", "core_throttle_count"] {
            let path = entry.path().join("thermal_throttle").join(file);
            if let Some(value) = read_u64(&path) {
                any = true;
                sum = sum.saturating_add(value);
            }
        }
    }
    any.then_some(sum)
}

#[cfg(feature = "opencl")]
fn card_device(root: &Path, addr: PciAddr) -> Option<PathBuf> {
    let drm = root.join("sys/class/drm");
    let entries = fs::read_dir(&drm).ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !is_card(&name) {
            continue;
        }
        let device = entry.path().join("device");
        if uevent_pci(&device.join("uevent")) == Some(addr) {
            return Some(device);
        }
        if let Ok(link) = fs::read_link(&device) {
            if link
                .file_name()
                .and_then(|text| text.to_str())
                .and_then(super::parse_pci)
                == Some(addr)
            {
                return Some(device);
            }
        }
    }
    None
}

#[cfg(feature = "opencl")]
fn is_card(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("card") else {
        return false;
    };
    !rest.is_empty() && rest.bytes().all(|byte| byte.is_ascii_digit())
}

#[cfg(feature = "opencl")]
fn uevent_pci(path: &Path) -> Option<PciAddr> {
    let text = read_trim(path)?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("PCI_SLOT_NAME=") {
            return super::parse_pci(rest);
        }
    }
    None
}

#[cfg(feature = "opencl")]
fn hwmon_gpu(device: &Path) -> GpuReading {
    let mut reading = GpuReading::default();
    let Some(entries) = fs::read_dir(device.join("hwmon")).ok() else {
        return reading;
    };
    for entry in entries.flatten() {
        let dir = entry.path();
        if reading.temp_c.is_none() {
            reading.temp_c = temp_in_hwmon(&dir, false);
        }
        if reading.fan_rpm.is_none() {
            reading.fan_rpm =
                read_u32(&dir.join("fan1_input")).filter(|rpm| (1..=50_000).contains(rpm));
        }
        if reading.fan_pct.is_none() {
            reading.fan_pct = fan_percent(&dir);
        }
        if reading.power_w.is_none() {
            reading.power_w = micro_watts_file(&dir.join("power1_average"))
                .or_else(|| micro_watts_file(&dir.join("power1_input")));
        }
        if reading.clocks_mhz.is_none() {
            reading.clocks_mhz = hwmon_clocks(&dir);
        }
    }
    reading
}

#[cfg(feature = "opencl")]
fn fan_percent(dir: &Path) -> Option<u32> {
    let pwm = read_u32(&dir.join("pwm1"))?;
    let max = read_u32(&dir.join("pwm1_max")).unwrap_or(255);
    if max == 0 {
        return None;
    }
    let pct = (u64::from(pwm) * 100 + u64::from(max) / 2) / u64::from(max);
    Some(u32::try_from(pct).unwrap_or(100).min(100))
}

#[cfg(feature = "opencl")]
fn hwmon_clocks(dir: &Path) -> Option<ClocksMhz> {
    let core = hz_file(&dir.join("freq1_input"));
    let memory = hz_file(&dir.join("freq2_input"));
    if core.is_none() && memory.is_none() {
        None
    } else {
        Some(ClocksMhz { core, memory })
    }
}

#[cfg(feature = "opencl")]
fn device_clocks(device: &Path) -> Option<ClocksMhz> {
    let core = read_u32(&device.join("gt_cur_freq_mhz"))
        .or_else(|| read_u32(&device.join("gt_act_freq_mhz")))
        .or_else(|| read_u32(&device.join("gt/gt0/rps_act_freq_mhz")))
        .or_else(|| read_u32(&device.join("gt/gt0/rps_cur_freq_mhz")))
        .filter(|mhz| *mhz > 0 && *mhz < 20_000);
    core.map(|core| ClocksMhz {
        core: Some(core),
        memory: None,
    })
}

#[cfg(feature = "opencl")]
fn gpu_energy(
    device: &Path,
    addr: PciAddr,
    cursor: &mut SampleCursor,
    now: Instant,
) -> Option<f32> {
    let hwmon = device.join("hwmon");
    let entries = fs::read_dir(&hwmon).ok()?;
    for entry in entries.flatten() {
        let path = entry.path().join("energy1_input");
        let Some(uj) = read_u64(&path) else {
            continue;
        };
        let key = format!("gpu-{}-{}", addr.canonical(), path.display());
        return cursor.observe_energy(&key, uj, now);
    }
    None
}

#[cfg(feature = "opencl")]
fn pci_vendor(root: &Path, addr: PciAddr) -> Option<u16> {
    let path = root.join(format!("sys/bus/pci/devices/{}/vendor", addr.canonical()));
    let text = read_trim(&path)?;
    let hex = text
        .trim()
        .trim_start_matches("0x")
        .trim_start_matches("0X");
    u16::from_str_radix(hex, 16).ok()
}

fn hwmon_dirs(root: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(root.join("sys/class/hwmon")) else {
        return Vec::new();
    };
    entries
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.join("name").is_file())
        .collect()
}

fn milli_c_file(path: &Path) -> Option<f32> {
    let text = read_trim(path)?;
    let raw: i64 = text.parse().ok()?;
    let temp = raw as f32 / 1000.0;
    (-40.0..=150.0).contains(&temp).then_some(temp)
}

fn micro_watts_file(path: &Path) -> Option<f32> {
    let raw = read_u64(path)?;
    let watts = raw as f32 / 1_000_000.0;
    (0.0..=2_000.0).contains(&watts).then_some(watts)
}

#[cfg(feature = "opencl")]
fn hz_file(path: &Path) -> Option<u32> {
    let raw = read_u64(path)?;
    let mhz = if raw > 100_000 { raw / 1_000_000 } else { raw };
    u32::try_from(mhz)
        .ok()
        .filter(|mhz| *mhz > 0 && *mhz < 20_000)
}

fn read_u32(path: &Path) -> Option<u32> {
    read_trim(path)?.parse().ok()
}

fn read_u64(path: &Path) -> Option<u64> {
    read_trim(path)?.parse().ok()
}

fn read_trim(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}
