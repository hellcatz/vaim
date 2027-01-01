// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Linux sysfs topology, affinity, and the device-tree model.

use super::{one_line, pin_err, Core, L2Slice};
use crate::error::Error;
use crate::log;

pub(super) fn linux_cpu_model() -> String {
    let text = read_text("/proc/cpuinfo");
    let mut model_name = None;
    let mut hardware = None;
    let mut model = None;
    let mut parts = Vec::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = one_line(value);
        if value.is_empty() {
            continue;
        }
        match key {
            "model name" if model_name.is_none() => model_name = Some(value),
            "Hardware" if hardware.is_none() => hardware = Some(value),
            "Model" if model.is_none() => model = Some(value),
            "CPU part" => {
                let part = value.to_ascii_lowercase();
                if !parts.contains(&part) {
                    parts.push(part);
                }
            }
            _ => {}
        }
    }
    if let Some(name) = model_name.or(hardware).or(model).or_else(device_tree_model) {
        return name;
    }
    if parts.is_empty() {
        "unknown".to_string()
    } else {
        parts.join(",")
    }
}

fn device_tree_model() -> Option<String> {
    for path in [
        "/proc/device-tree/model",
        "/sys/firmware/devicetree/base/model",
    ] {
        let line = one_line(&read_text(path).replace('\0', ""));
        if !line.is_empty() {
            return Some(line);
        }
    }
    None
}

fn core(id: usize, capacity: u64, max_khz: u64, part: u32, phys: usize) -> Core {
    Core {
        id,
        capacity,
        max_khz,
        part,
        part_rank: part_rank(part),
        group: 0,
        bit: (id % 64) as u8,
        phys,
    }
}

fn cpu_fs(suffix: &str) -> String {
    format!("/sys/devices/system/cpu/{suffix}")
}

pub(super) fn linux_cores() -> Vec<Core> {
    let ids = match linux_allowed() {
        Ok(ids) if !ids.is_empty() => ids,
        _ => parse_cpu_list(&read_text(&cpu_fs("online"))),
    };
    let ids = if ids.is_empty() {
        let count = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1);
        log::info(
            "hash",
            &format!("CPU affinity list is empty, using 0..{count}"),
        );
        (0..count).collect()
    } else {
        ids
    };
    let parts = arm_parts(&read_text("/proc/cpuinfo"));
    let mut cores: Vec<Core> = ids
        .into_iter()
        .map(|id| {
            core(
                id,
                read_u64(&cpu_fs(&format!("cpu{id}/cpu_capacity"))),
                cpu_max_khz(id),
                parts.get(&id).copied().unwrap_or(0),
                id,
            )
        })
        .collect();
    assign_linux_phys(&mut cores);
    cores
}

/// Sibling list wins. A missing list groups by package and core id. A CPU
/// with neither is its own physical core. The key is the lowest allowed id
/// in the group, which is the primary thread.
fn assign_linux_phys(cores: &mut [Core]) {
    let allowed: std::collections::BTreeSet<usize> = cores.iter().map(|core| core.id).collect();
    let mut phys_of: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    let mut missing = Vec::new();
    for &id in &allowed {
        let text = read_text(&cpu_fs(&format!("cpu{id}/topology/thread_siblings_list")));
        let mut sibs: Vec<usize> = parse_cpu_list(&text)
            .into_iter()
            .filter(|sib| allowed.contains(sib))
            .collect();
        sibs.sort_unstable();
        sibs.dedup();
        if let Some(&key) = sibs.first() {
            phys_of.insert(id, key);
        } else {
            missing.push(id);
        }
    }
    let mut buckets: std::collections::BTreeMap<(u64, u64), Vec<usize>> =
        std::collections::BTreeMap::new();
    for id in missing {
        let pkg = read_u64_opt(&cpu_fs(&format!("cpu{id}/topology/physical_package_id")));
        let core_id = read_u64_opt(&cpu_fs(&format!("cpu{id}/topology/core_id")));
        if let (Some(pkg), Some(core_id)) = (pkg, core_id) {
            buckets.entry((pkg, core_id)).or_default().push(id);
        } else {
            phys_of.insert(id, id);
        }
    }
    for ids in buckets.into_values() {
        let key = ids.iter().copied().min().unwrap_or(0);
        for id in ids {
            phys_of.insert(id, key);
        }
    }
    for core in cores.iter_mut() {
        if let Some(key) = phys_of.get(&core.id) {
            core.phys = *key;
        }
    }
}

fn cpu_max_khz(id: usize) -> u64 {
    let info = read_u64(&cpu_fs(&format!("cpu{id}/cpufreq/cpuinfo_max_freq")));
    if info > 0 {
        info
    } else {
        read_u64(&cpu_fs(&format!("cpu{id}/cpufreq/scaling_max_freq")))
    }
}

pub(super) fn read_text(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn read_u64(path: &str) -> u64 {
    read_text(path).trim().parse().unwrap_or(0)
}

fn read_u64_opt(path: &str) -> Option<u64> {
    let text = read_text(path);
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        text.parse().ok()
    }
}

/// Kernel affinity mask. The first try is 1024 CPUs, the glibc `CPU_SETSIZE`
/// used by `sched_setaffinity`. A larger kernel mask returns `EINVAL`, so the
/// buffer grows. If that still fails, `Cpus_allowed_list` keeps a cpuset that
/// sysfs `online` would hide.
pub(super) fn linux_allowed() -> Result<Vec<usize>, Error> {
    let mut words = 16usize;
    let mut last_error;
    loop {
        let mut mask = vec![0u64; words];
        let bytes = size_of_val(mask.as_slice());
        // SAFETY: mask has `bytes` bytes and stays alive for the call.
        // pid 0 is this thread. The kernel writes at most `bytes` bytes.
        let rc = unsafe { libc::syscall(libc::SYS_sched_getaffinity, 0, bytes, mask.as_mut_ptr()) };
        if rc >= 0 {
            return Ok(cpus_in_mask(&mask, rc as usize));
        }
        let err = std::io::Error::last_os_error();
        last_error = err.to_string();
        if err.raw_os_error() != Some(libc::EINVAL) || words >= 1024 {
            break;
        }
        words *= 2;
    }
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("Cpus_allowed_list:") else {
                continue;
            };
            let ids = parse_cpu_list(rest);
            if !ids.is_empty() {
                return Ok(ids);
            }
            break;
        }
    }
    Err(pin_err(last_error))
}

pub(super) struct RestoreLinux {
    pub(super) cpus: Vec<usize>,
}

impl Drop for RestoreLinux {
    fn drop(&mut self) {
        let _ = linux_set_affinity(&self.cpus);
    }
}

pub(super) fn linux_set_affinity(cpus: &[usize]) -> Result<(), Error> {
    let mut mask = [0u64; 16];
    for &cpu in cpus {
        let word = cpu / 64;
        if word >= mask.len() {
            return Err(pin_err(format!("CPU {cpu} is outside the affinity mask")));
        }
        mask[word] |= 1u64 << (cpu % 64);
    }
    // SAFETY: mask is 16 u64s and the length is that size. pid 0 is this
    // thread. The kernel reads at most that many bytes.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_sched_setaffinity,
            0,
            size_of_val(&mask),
            mask.as_ptr(),
        )
    };
    if rc < 0 {
        Err(pin_err(std::io::Error::last_os_error().to_string()))
    } else {
        Ok(())
    }
}

fn cpus_in_mask(mask: &[u64], bytes: usize) -> Vec<usize> {
    let words = bytes.div_ceil(8).min(mask.len());
    let mut ids = Vec::new();
    for (word, bits) in mask.iter().take(words).copied().enumerate() {
        let mut rest = bits;
        while rest != 0 {
            let bit = rest.trailing_zeros() as usize;
            ids.push(word * 64 + bit);
            rest &= rest - 1;
        }
    }
    ids
}

/// `512K` and `1024K` are what Linux writes. `1M` is accepted too. A trailing
/// `B` is optional. A bare number is already bytes.
fn parse_cache_size(text: &str) -> Option<u64> {
    let text = text.trim().trim_end_matches(['B', 'b']);
    let (number, scale) =
        if let Some(number) = text.strip_suffix('K').or_else(|| text.strip_suffix('k')) {
            (number, 1024u64)
        } else if let Some(number) = text.strip_suffix('M').or_else(|| text.strip_suffix('m')) {
            (number, 1024 * 1024)
        } else {
            (text, 1u64)
        };
    let n = number.trim().parse::<u64>().ok()?;
    if n == 0 {
        return None;
    }
    n.checked_mul(scale)
}

struct CacheIndex {
    level: u32,
    bytes: u64,
    cpus: Vec<usize>,
}

/// The largest level-2 cache. An empty CPU list means this file only
/// describes `cpu`. A broken index is skipped.
fn choose_l2(cpu: usize, indexes: &[CacheIndex]) -> Option<L2Slice> {
    let mut best: Option<L2Slice> = None;
    for index in indexes {
        if index.level != 2 || index.bytes == 0 {
            continue;
        }
        let cpus = if index.cpus.is_empty() {
            vec![cpu]
        } else {
            index.cpus.clone()
        };
        let take = match &best {
            Some(have) => index.bytes > have.bytes,
            None => true,
        };
        if take {
            best = Some(L2Slice {
                bytes: index.bytes,
                cpus,
            });
        }
    }
    best
}

/// Boards whose running kernel has no cache directory. The RK3399 device
/// tree gained cache nodes in 2024, so Ubuntu 22 leaves sysfs empty. The
/// A53 cluster is 512 KB and the A72 cluster is 1 MB, one L2 per part.
struct SocClusters {
    names: &'static [&'static str],
    parts: &'static [(u32, u64)],
}

const SOC_CLUSTERS: &[SocClusters] = &[SocClusters {
    names: &["rockchip,rk3399", "pine64,rockpro64"],
    parts: &[(0xd03, 512 * 1024), (0xd08, 1024 * 1024)],
}];

pub(super) fn cluster_l2(
    compatible: &str,
    cpu: usize,
    parts: &std::collections::BTreeMap<usize, u32>,
) -> Option<L2Slice> {
    let soc = SOC_CLUSTERS
        .iter()
        .find(|soc| compatible.split('\0').any(|name| soc.names.contains(&name)))?;
    let part = parts.get(&cpu).copied()?;
    let bytes = soc.parts.iter().find(|(id, _)| *id == part)?.1;
    let cpus = parts
        .iter()
        .filter(|(_, other)| **other == part)
        .map(|(id, _)| *id)
        .collect();
    Some(L2Slice { bytes, cpus })
}

pub(super) fn board_compatible() -> String {
    let from_sys = read_text("/sys/firmware/devicetree/base/compatible");
    if from_sys.is_empty() {
        read_text("/proc/device-tree/compatible")
    } else {
        from_sys
    }
}

pub(super) fn sysfs_l2(cpu: usize) -> Option<L2Slice> {
    let dir = cpu_fs(&format!("cpu{cpu}/cache"));
    let entries = std::fs::read_dir(dir).ok()?;
    let mut indexes = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("index") {
            continue;
        }
        let path = entry.path();
        let level = read_path(&path.join("level")).trim().parse().unwrap_or(0);
        let bytes = parse_cache_size(&read_path(&path.join("size"))).unwrap_or(0);
        let cpus = parse_cpu_list(&read_path(&path.join("shared_cpu_list")));
        indexes.push(CacheIndex { level, bytes, cpus });
    }
    choose_l2(cpu, &indexes)
}

fn read_path(path: &std::path::Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in text.split(|ch: char| ch == ',' || ch.is_whitespace()) {
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            let Ok(start) = start.parse::<usize>() else {
                continue;
            };
            let Ok(end) = end.parse::<usize>() else {
                continue;
            };
            if start <= end && end - start < 4096 {
                out.extend(start..=end);
            } else if start <= end {
                log::info(
                    "hash",
                    &format!("CPU range {start}-{end} skipped, span is at least 4096"),
                );
            }
        } else if let Ok(id) = part.parse() {
            out.push(id);
        }
    }
    out
}

pub(super) fn arm_parts(text: &str) -> std::collections::BTreeMap<usize, u32> {
    let mut current = None;
    let mut parts = std::collections::BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if key == "processor" {
            current = value.parse().ok();
        } else if key == "CPU part" {
            let Some(id) = current else {
                continue;
            };
            let hex = value
                .strip_prefix("0x")
                .or_else(|| value.strip_prefix("0X"))
                .unwrap_or(value);
            if let Ok(part) = u32::from_str_radix(hex, 16) {
                parts.insert(id, part);
            }
        }
    }
    parts
}

/// Higher is a faster ARM core. Unknown parts stay at 0 so frequency and
/// capacity decide when this table has no entry.
fn part_rank(part: u32) -> u64 {
    match part {
        0xd03 | 0xd05 => 1,                         // A53, A55
        0xd07..=0xd09 => 2,                         // A57, A72, A73
        0xd0a | 0xd0b | 0xd0d | 0xd41 => 3,         // A75, A76, A77, A78
        0xd44 | 0xd47 | 0xd48 | 0xd4d | 0xd4e => 4, // X1, A710, X2, A715, X3
        0xd80 => 1,                                 // A520
        0xd81 => 3,                                 // A720
        0xd82 => 4,                                 // X4
        _ => 0,
    }
}
