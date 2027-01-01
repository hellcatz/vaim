// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Saved startup picks beside the binary (`vaim-tune.txt`).
//!
//! CPU records and GPU records share the file. Each rewrite keeps the other
//! section. A missing file means measure again. An unreadable or invalid CPU
//! section, or one measured on a different CPU, layout, worker count, version,
//! or target, means the same for the CPU. GPU records stay when the version
//! and target still match. A GPU section for another version or target is
//! measured again. A folder that cannot be written logs a warning and the
//! miner keeps the measured picks.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use crate::affinity::{self, CoreCluster};
use crate::hash::CpuMode;
use crate::log;

pub const FILE_NAME: &str = "vaim-tune.txt";

const READ_FAIL: &str = "Cannot read vaim-tune.txt";
const BAD_FILE: &str = "CPU tune file is not usable";
const MAX_BYTES: u64 = 65_536;

/// One cluster's chosen mode and the rates from that measurement.
/// Rates are the modes that were timed. A direct core assignment has none.
pub struct Record {
    pub cores: String,
    pub mode: CpuMode,
    pub rates: Vec<(CpuMode, f64)>,
    pub line: String,
}

impl Record {
    /// A measured pick has the rates that were timed. A direct core
    /// assignment has no rates, because that core was not probed.
    fn saveable(&self) -> bool {
        if !self.rates.is_empty() {
            return true;
        }
        self.mode.has_parts()
    }
}

pub enum Loaded {
    Missing,
    Unusable(&'static str),
    Ready(Vec<Record>),
}

/// Read picks when the file matches this process. Missing stays quiet.
pub fn load(workers: usize, clusters: &[CoreCluster]) -> Loaded {
    let Some(path) = tune_path() else {
        return Loaded::Unusable(READ_FAIL);
    };
    let text = match fs::metadata(&path) {
        Err(err) if err.kind() == ErrorKind::NotFound => return Loaded::Missing,
        Err(_) => return Loaded::Unusable(READ_FAIL),
        Ok(meta) if !meta.is_file() || meta.len() > MAX_BYTES => {
            return Loaded::Unusable(BAD_FILE);
        }
        Ok(_) => match fs::read_to_string(&path) {
            Ok(text) => text,
            Err(_) => return Loaded::Unusable(READ_FAIL),
        },
    };
    match parse(&text, workers, clusters) {
        Some(records) => Loaded::Ready(records),
        None => Loaded::Unusable(BAD_FILE),
    }
}

/// Replace the file with these picks. A write failure logs a warning.
/// A measured record keeps the rates that were timed. A direct core
/// assignment has no rates and is still saved. Anything else is skipped,
/// and the next start measures again.
pub fn store(workers: usize, clusters: &[CoreCluster], records: &[Record]) {
    if records.iter().any(|record| !record.saveable()) {
        return;
    }
    let Some(path) = tune_path() else {
        log::warn("hash", "Cannot save vaim-tune.txt: program path is unknown");
        return;
    };
    if records.len() != expected_cores(clusters).len() {
        log::warn(
            "hash",
            "Cannot save vaim-tune.txt: cluster count does not match",
        );
        return;
    }
    let Some(dir) = path.parent() else {
        log::warn("hash", "Cannot save vaim-tune.txt: program path is unknown");
        return;
    };
    let mut body = render(workers, clusters, records);
    match existing_tune_text(&path) {
        Ok(text) if header_matches(&text) => body.push_str(&gpu_section(&text)),
        Ok(_) => {}
        Err(err) => {
            log::warn("hash", &format!("Cannot save vaim-tune.txt: {err}"));
            return;
        }
    }
    if let Err(err) = write_atomic(dir, &path, &body) {
        log::warn("hash", &format!("Cannot save vaim-tune.txt: {err}"));
    }
}

fn tune_path() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    Some(exe.parent()?.join(FILE_NAME))
}

fn write_atomic(dir: &Path, path: &Path, body: &str) -> Result<(), std::io::Error> {
    let tmp = dir.join(format!("vaim-tune.{}.tmp", std::process::id()));
    let result = (|| {
        let mut file = create_tune_temp(&tmp)?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

/// Create the temp file only. A name that already exists is removed once and
/// the create is retried. Removing a symlink does not follow it.
fn create_tune_temp(path: &Path) -> Result<File, std::io::Error> {
    match open_exclusive(path) {
        Err(err) if temp_name_taken(&err) => {
            let _ = fs::remove_file(path);
            open_exclusive(path)
        }
        other => other,
    }
}

fn temp_name_taken(err: &std::io::Error) -> bool {
    if err.kind() == ErrorKind::AlreadyExists {
        return true;
    }
    // O_NOFOLLOW reports a symlink as ELOOP. remove_file drops that link.
    #[cfg(unix)]
    {
        err.raw_os_error() == Some(libc::ELOOP)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn open_exclusive(path: &Path) -> Result<File, std::io::Error> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
        options.custom_flags(libc::O_NOFOLLOW);
    }
    let file = options.open(path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.set_permissions(std::fs::Permissions::from_mode(0o600))?;
    }
    Ok(file)
}

fn render(workers: usize, clusters: &[CoreCluster], records: &[Record]) -> String {
    let mut body = String::new();
    push(&mut body, "version", env!("CARGO_PKG_VERSION"));
    push(&mut body, "target", build_target());
    push(&mut body, "workers", &workers.to_string());
    push(&mut body, "model", &affinity::cpu_model());
    push(&mut body, "layout", &affinity::layout_stamp(clusters));
    let stamp = crate::hash::kernels_stamp();
    push(&mut body, "kernels", &stamp);
    push(&mut body, "count", &records.len().to_string());
    for (index, record) in records.iter().enumerate() {
        push(&mut body, &format!("{index}.cores"), &record.cores);
        push(&mut body, &format!("{index}.mode"), record.mode.name());
        for (mode, rate) in &record.rates {
            push(
                &mut body,
                &format!("{index}.{}", mode.name()),
                &rate.to_string(),
            );
        }
        push(&mut body, &format!("{index}.line"), &record.line);
    }
    body
}

fn push(body: &mut String, key: &str, value: &str) {
    let value = value.replace(['\n', '\r'], " ");
    body.push_str(key);
    body.push('=');
    body.push_str(&value);
    body.push('\n');
}

fn build_target() -> &'static str {
    env!("VAIM_BUILD_TARGET")
}

/// Modes that carry a self-check or a core assignment. An older file has
/// no key. A build with none of those modes still matches. A build that
/// has them rejects a file measured before those modes.
fn expected_cores(clusters: &[CoreCluster]) -> Vec<String> {
    if clusters.is_empty() {
        return vec!["unpinned".to_string()];
    }
    clusters
        .iter()
        .map(|cluster| {
            cluster
                .ids
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",")
        })
        .collect()
}

struct Slot {
    cores: Option<String>,
    mode: Option<CpuMode>,
    rates: Vec<(CpuMode, f64)>,
    line: Option<String>,
}

impl Slot {
    fn empty() -> Self {
        Self {
            cores: None,
            mode: None,
            rates: Vec::new(),
            line: None,
        }
    }

    fn finish(self) -> Option<Record> {
        let mode = self.mode?;
        if self.rates.is_empty() && !mode.has_parts() {
            return None;
        }
        Some(Record {
            cores: self.cores?,
            mode,
            rates: self.rates,
            line: self.line?,
        })
    }
}

fn parse(text: &str, workers: usize, clusters: &[CoreCluster]) -> Option<Vec<Record>> {
    let cores = expected_cores(clusters);
    let mut version = None;
    let mut target = None;
    let mut file_workers = None;
    let mut model = None;
    let mut layout = None;
    let mut kernels = None;
    let mut count = None;
    let mut seen = HashSet::new();
    let mut slots: Vec<Slot> = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            return None;
        }
        let (key, value) = line.split_once('=')?;
        let key = key.trim();
        let value = value.trim();
        if key.is_empty() || value.is_empty() || !seen.insert(key.to_string()) {
            return None;
        }
        match key {
            "version" => version = Some(value.to_string()),
            "target" => target = Some(value.to_string()),
            "workers" => file_workers = Some(parse_index(value)?),
            "model" => model = Some(value.to_string()),
            "layout" => layout = Some(value.to_string()),
            "kernels" => kernels = Some(value.to_string()),
            "count" => {
                let parsed = parse_index(value)?;
                if parsed != cores.len() {
                    return None;
                }
                count = Some(parsed);
                slots.resize_with(parsed, Slot::empty);
            }
            _ => {
                // GPU records share this file. A GPU key must not reject a CPU section.
                if key == "gpu.count" || key.starts_with("gpu.") {
                    continue;
                }
                let (index, field) = key.split_once('.')?;
                let index = parse_index(index)?;
                if count != Some(cores.len()) || index >= slots.len() {
                    return None;
                }
                fill(&mut slots[index], field, value)?;
            }
        }
    }
    let stamp = crate::hash::kernels_stamp();
    let kernels_ok = match kernels.as_deref() {
        Some(value) => value == stamp,
        None => stamp == "none",
    };
    if !kernels_ok
        || version.as_deref() != Some(env!("CARGO_PKG_VERSION"))
        || target.as_deref() != Some(build_target())
        || file_workers != Some(workers)
        || model.as_deref() != Some(affinity::cpu_model().as_str())
        || layout.as_deref() != Some(affinity::layout_stamp(clusters).as_str())
        || count != Some(cores.len())
    {
        return None;
    }
    let mut records = Vec::with_capacity(slots.len());
    for (slot, expect) in slots.into_iter().zip(cores) {
        let record = slot.finish()?;
        if record.cores != expect {
            return None;
        }
        records.push(record);
    }
    Some(records)
}

fn fill(slot: &mut Slot, field: &str, value: &str) -> Option<()> {
    match field {
        "cores" => slot.cores = Some(value.to_string()),
        "mode" => slot.mode = Some(CpuMode::from_name(value)?),
        "line" => slot.line = Some(value.to_string()),
        _ => {
            let mode = CpuMode::from_name(field)?;
            slot.rates.push((mode, parse_rate(value)?));
        }
    }
    Some(())
}

fn parse_index(value: &str) -> Option<usize> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    if value.len() > 1 && value.starts_with('0') {
        return None;
    }
    value.parse().ok()
}

fn parse_rate(value: &str) -> Option<f64> {
    let rate: f64 = value.parse().ok()?;
    rate.is_finite().then_some(rate)
}

#[cfg(feature = "opencl")]
const GPU_BAD: &str = "GPU tune file is not usable";
#[cfg(feature = "opencl")]
const GPU_MODES: [&str; 3] = ["single", "lanes", "sparse"];

/// One GPU's chosen kernel and the rates from that measurement.
#[cfg(feature = "opencl")]
#[derive(Clone)]
pub struct GpuRecord {
    pub pci: String,
    pub name: String,
    pub platform: String,
    /// 0 single, 1 lanes, 2 sparse.
    pub mode: i32,
    /// single, lanes, sparse. Zero was not timed.
    pub rates: [f64; 3],
    pub line: String,
}

#[cfg(feature = "opencl")]
pub enum GpuLoaded {
    Missing,
    Unusable(&'static str),
    Ready(Vec<GpuRecord>),
}

/// GPU picks when version and target match. A missing file or a missing GPU
/// section stays quiet. A malformed GPU section warns at the call site.
#[cfg(feature = "opencl")]
pub fn load_gpus() -> GpuLoaded {
    let Some(path) = tune_path() else {
        return GpuLoaded::Unusable(GPU_BAD);
    };
    let text = match existing_tune_text(&path) {
        Ok(text) if text.is_empty() => return GpuLoaded::Missing,
        Ok(text) => text,
        Err(_) => return GpuLoaded::Unusable(GPU_BAD),
    };
    match parse_gpus(&text) {
        GpuParse::Absent => GpuLoaded::Missing,
        GpuParse::Bad => GpuLoaded::Unusable(GPU_BAD),
        GpuParse::Ready(records) => GpuLoaded::Ready(records),
    }
}

/// Replace the GPU section. CPU lines stay when version and target match.
/// A GPU-only file still carries version and target.
#[cfg(feature = "opencl")]
pub fn store_gpus(records: &[GpuRecord]) {
    let Some(path) = tune_path() else {
        log::warn("gpu", "Cannot save vaim-tune.txt: program path is unknown");
        return;
    };
    let Some(dir) = path.parent() else {
        log::warn("gpu", "Cannot save vaim-tune.txt: program path is unknown");
        return;
    };
    let existing = match existing_tune_text(&path) {
        Ok(text) => text,
        Err(err) => {
            log::warn("gpu", &format!("Cannot save vaim-tune.txt: {err}"));
            return;
        }
    };
    let mut body = if header_matches(&existing) {
        cpu_section(&existing)
    } else {
        let mut fresh = String::new();
        push(&mut fresh, "version", env!("CARGO_PKG_VERSION"));
        push(&mut fresh, "target", build_target());
        fresh
    };
    body.push_str(&render_gpus(records));
    if let Err(err) = write_atomic(dir, &path, &body) {
        log::warn("gpu", &format!("Cannot save vaim-tune.txt: {err}"));
    }
}

#[cfg(feature = "opencl")]
pub fn gpu_mode_name(mode: i32) -> Option<&'static str> {
    let index = usize::try_from(mode).ok()?;
    GPU_MODES.get(index).copied()
}

/// PCI identifies a card. An empty PCI falls back to the device name.
#[cfg(feature = "opencl")]
pub fn same_gpu(record: &GpuRecord, pci: &str, name: &str) -> bool {
    let pci = pci.trim();
    let name = name.trim();
    if !record.pci.is_empty() || !pci.is_empty() {
        return !pci.is_empty() && record.pci == pci;
    }
    !name.is_empty() && record.name == name
}

/// One measured GPU. Rates are rounded the same way as the CPU file.
#[cfg(feature = "opencl")]
pub fn gpu_record(
    pci: &str,
    name: &str,
    platform: &str,
    index: u32,
    mode: i32,
    rates: [f64; 3],
) -> Option<GpuRecord> {
    gpu_mode_name(mode)?;
    let pci = pci.trim().to_string();
    let name = name.trim().to_string();
    if pci.is_empty() && name.is_empty() {
        return None;
    }
    let mut rounded = [0.0; 3];
    for (slot, rate) in rounded.iter_mut().zip(rates) {
        let shown = log::round3(rate);
        if shown > 0.0 {
            *slot = shown;
        }
    }
    let line = gpu_tune_line(&pci, &name, index, mode, &rounded);
    Some(GpuRecord {
        pci,
        name,
        platform: platform.trim().to_string(),
        mode,
        rates: rounded,
        line,
    })
}

#[cfg(feature = "opencl")]
pub fn gpu_tune_line(pci: &str, name: &str, index: u32, mode: i32, rates: &[f64; 3]) -> String {
    let who = if !pci.is_empty() {
        format!("pci={pci}")
    } else if !name.is_empty() {
        format!("name={name}")
    } else {
        format!("index={index}")
    };
    let mode_name = gpu_mode_name(mode).unwrap_or("lanes");
    let mut shown = Vec::new();
    for (kind, rate) in GPU_MODES.iter().zip(rates) {
        if *rate > 0.0 {
            shown.push(format!("{kind}={} MH/s", log::round3(*rate)));
        }
    }
    if shown.is_empty() {
        format!("GPU tune {who} mode={mode_name}")
    } else {
        format!("GPU tune {who} mode={mode_name} ({})", shown.join(", "))
    }
}

fn existing_tune_text(path: &Path) -> Result<String, std::io::Error> {
    match fs::metadata(path) {
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(String::new()),
        Err(err) => Err(err),
        Ok(meta) if !meta.is_file() || meta.len() > MAX_BYTES => Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "tune file is not usable",
        )),
        Ok(_) => fs::read_to_string(path),
    }
}

fn header_field<'a>(text: &'a str, field: &str) -> Option<&'a str> {
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        if key.trim() == field {
            return Some(value.trim());
        }
    }
    None
}

fn header_matches(text: &str) -> bool {
    header_field(text, "version") == Some(env!("CARGO_PKG_VERSION"))
        && header_field(text, "target") == Some(build_target())
}

fn is_gpu_key(key: &str) -> bool {
    key == "gpu.count" || key.starts_with("gpu.")
}

fn gpu_section(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        let key = line
            .split_once('=')
            .map(|(key, _)| key.trim())
            .unwrap_or("");
        if is_gpu_key(key) {
            out.push_str(line.trim_end_matches('\r'));
            out.push('\n');
        }
    }
    out
}

#[cfg(feature = "opencl")]
fn cpu_section(text: &str) -> String {
    let mut out = String::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let key = line
            .split_once('=')
            .map(|(key, _)| key.trim())
            .unwrap_or("");
        if key.is_empty() || is_gpu_key(key) {
            continue;
        }
        out.push_str(line.trim_end_matches('\r'));
        out.push('\n');
    }
    out
}

#[cfg(feature = "opencl")]
fn gpu_saveable(record: &GpuRecord) -> bool {
    gpu_mode_name(record.mode).is_some() && (!record.pci.is_empty() || !record.name.is_empty())
}

#[cfg(feature = "opencl")]
fn render_gpus(records: &[GpuRecord]) -> String {
    let kept: Vec<&GpuRecord> = records
        .iter()
        .filter(|record| gpu_saveable(record))
        .collect();
    let mut body = String::new();
    push(&mut body, "gpu.count", &kept.len().to_string());
    for (index, record) in kept.iter().enumerate() {
        if !record.pci.is_empty() {
            push(&mut body, &format!("gpu.{index}.pci"), &record.pci);
        }
        if !record.name.is_empty() {
            push(&mut body, &format!("gpu.{index}.name"), &record.name);
        }
        if !record.platform.is_empty() {
            push(
                &mut body,
                &format!("gpu.{index}.platform"),
                &record.platform,
            );
        }
        let Some(mode) = gpu_mode_name(record.mode) else {
            continue;
        };
        push(&mut body, &format!("gpu.{index}.mode"), mode);
        for (kind, rate) in GPU_MODES.iter().zip(record.rates) {
            if rate > 0.0 {
                push(&mut body, &format!("gpu.{index}.{kind}"), &rate.to_string());
            }
        }
        let line = if record.line.is_empty() {
            gpu_tune_line(
                &record.pci,
                &record.name,
                index as u32,
                record.mode,
                &record.rates,
            )
        } else {
            record.line.clone()
        };
        push(&mut body, &format!("gpu.{index}.line"), &line);
    }
    body
}

#[cfg(feature = "opencl")]
enum GpuParse {
    Absent,
    Bad,
    Ready(Vec<GpuRecord>),
}

#[cfg(feature = "opencl")]
fn parse_gpus(text: &str) -> GpuParse {
    let mut version = None;
    let mut target = None;
    let mut saw_gpu = false;
    let mut seen = HashSet::new();
    let mut gpu_lines = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if key.is_empty() {
            continue;
        }
        if key == "version" && version.is_none() {
            version = Some(value.to_string());
            continue;
        }
        if key == "target" && target.is_none() {
            target = Some(value.to_string());
            continue;
        }
        if !is_gpu_key(key) {
            continue;
        }
        saw_gpu = true;
        if value.is_empty()
            && key != "gpu.count"
            && !key.ends_with(".pci")
            && !key.ends_with(".name")
            && !key.ends_with(".platform")
        {
            return GpuParse::Bad;
        }
        if !seen.insert(key.to_string()) {
            return GpuParse::Bad;
        }
        gpu_lines.push((key.to_string(), value.to_string()));
    }
    let header_ok = version.as_deref() == Some(env!("CARGO_PKG_VERSION"))
        && target.as_deref() == Some(build_target());
    if !header_ok {
        return if saw_gpu {
            GpuParse::Bad
        } else {
            GpuParse::Absent
        };
    }
    if !saw_gpu {
        return GpuParse::Absent;
    }
    finish_gpus(&gpu_lines)
}

#[cfg(feature = "opencl")]
struct GpuSlot {
    pci: Option<String>,
    name: Option<String>,
    platform: Option<String>,
    mode: Option<i32>,
    rates: [f64; 3],
    line: Option<String>,
}

#[cfg(feature = "opencl")]
impl GpuSlot {
    fn empty() -> Self {
        Self {
            pci: None,
            name: None,
            platform: None,
            mode: None,
            rates: [0.0; 3],
            line: None,
        }
    }
}

#[cfg(feature = "opencl")]
fn finish_gpus(lines: &[(String, String)]) -> GpuParse {
    let mut count = None;
    for (key, value) in lines {
        if key != "gpu.count" {
            continue;
        }
        let Some(parsed) = parse_index(value) else {
            return GpuParse::Bad;
        };
        if parsed > 64 {
            return GpuParse::Bad;
        }
        count = Some(parsed);
    }
    let Some(count) = count else {
        return GpuParse::Bad;
    };
    let mut slots = Vec::new();
    slots.resize_with(count, GpuSlot::empty);
    for (key, value) in lines {
        if key == "gpu.count" {
            continue;
        }
        let Some(rest) = key.strip_prefix("gpu.") else {
            return GpuParse::Bad;
        };
        let Some((index_text, field)) = rest.split_once('.') else {
            return GpuParse::Bad;
        };
        let Some(index) = parse_index(index_text) else {
            return GpuParse::Bad;
        };
        if index >= slots.len() {
            return GpuParse::Bad;
        }
        if !fill_gpu(&mut slots[index], field, value) {
            return GpuParse::Bad;
        }
    }
    let mut records = Vec::with_capacity(slots.len());
    for slot in slots {
        let Some(record) = finish_gpu_slot(slot) else {
            return GpuParse::Bad;
        };
        records.push(record);
    }
    GpuParse::Ready(records)
}

#[cfg(feature = "opencl")]
fn fill_gpu(slot: &mut GpuSlot, field: &str, value: &str) -> bool {
    match field {
        "pci" => slot.pci = Some(value.to_string()),
        "name" => slot.name = Some(value.to_string()),
        "platform" => slot.platform = Some(value.to_string()),
        "mode" => match gpu_mode_code(value) {
            Some(mode) => slot.mode = Some(mode),
            None => return false,
        },
        "line" => {
            if value.is_empty() {
                return false;
            }
            slot.line = Some(value.to_string());
        }
        "single" | "lanes" | "sparse" => {
            let Some(rate) = parse_rate(value) else {
                return false;
            };
            if rate < 0.0 {
                return false;
            }
            let index = match field {
                "single" => 0,
                "lanes" => 1,
                _ => 2,
            };
            if rate > 0.0 {
                slot.rates[index] = rate;
            }
        }
        _ => return false,
    }
    true
}

#[cfg(feature = "opencl")]
fn gpu_mode_code(name: &str) -> Option<i32> {
    GPU_MODES
        .iter()
        .position(|mode| *mode == name)
        .map(|index| index as i32)
}

#[cfg(feature = "opencl")]
fn finish_gpu_slot(slot: GpuSlot) -> Option<GpuRecord> {
    let mode = slot.mode?;
    let pci = slot.pci.unwrap_or_default();
    let name = slot.name.unwrap_or_default();
    if pci.is_empty() && name.is_empty() {
        return None;
    }
    let line = match slot.line {
        Some(line) => line,
        None => gpu_tune_line(&pci, &name, 0, mode, &slot.rates),
    };
    Some(GpuRecord {
        pci,
        name,
        platform: slot.platform.unwrap_or_default(),
        mode,
        rates: slot.rates,
        line,
    })
}
