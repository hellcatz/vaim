// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Saved startup picks beside the binary (`vaim-tune.txt`).
//!
//! The file is rewritten in full. A missing file means measure again. An
//! unreadable or invalid file, or one measured on a different CPU, layout,
//! worker count, version, or target, means the same. A folder that cannot
//! be written logs a warning and the miner keeps the measured picks.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};

use crate::affinity::{self, CoreCluster};
use crate::hash::ClusterMode;
use crate::log;

pub const FILE_NAME: &str = "vaim-tune.txt";

const READ_FAIL: &str = "Cannot read vaim-tune.txt";
const BAD_FILE: &str = "CPU tune file is not usable";
const MAX_BYTES: u64 = 65_536;

/// One cluster's chosen mode and the rates from that measurement.
pub struct Record {
    pub cores: String,
    pub mode: ClusterMode,
    pub stock: Option<f64>,
    pub lanes_rate: Option<f64>,
    pub single_rate: Option<f64>,
    pub line: String,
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
/// A record with no single rate is skipped. The loader would reject the
/// file, and the next start would measure again anyway.
pub fn store(workers: usize, clusters: &[CoreCluster], records: &[Record]) {
    if records.iter().any(|record| record.single_rate.is_none()) {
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
    let body = render(workers, clusters, records);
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
        let mut file = File::create(&tmp)?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
        fs::rename(&tmp, path)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn render(workers: usize, clusters: &[CoreCluster], records: &[Record]) -> String {
    let mut body = String::new();
    push(&mut body, "version", env!("CARGO_PKG_VERSION"));
    push(&mut body, "target", build_target());
    push(&mut body, "workers", &workers.to_string());
    push(&mut body, "model", &affinity::cpu_model());
    push(&mut body, "layout", &affinity::layout_stamp(clusters));
    push(&mut body, "count", &records.len().to_string());
    for (index, record) in records.iter().enumerate() {
        push(&mut body, &format!("{index}.cores"), &record.cores);
        push(&mut body, &format!("{index}.mode"), record.mode.name());
        if let Some(rate) = record.stock {
            push(&mut body, &format!("{index}.stock"), &rate.to_string());
        }
        if let Some(rate) = record.lanes_rate {
            push(&mut body, &format!("{index}.lanes"), &rate.to_string());
        }
        if let Some(rate) = record.single_rate {
            push(&mut body, &format!("{index}.single"), &rate.to_string());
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
    mode: Option<ClusterMode>,
    stock: Option<f64>,
    lanes_rate: Option<f64>,
    single_rate: Option<f64>,
    line: Option<String>,
}

impl Slot {
    fn empty() -> Self {
        Self {
            cores: None,
            mode: None,
            stock: None,
            lanes_rate: None,
            single_rate: None,
            line: None,
        }
    }

    fn finish(self) -> Option<Record> {
        Some(Record {
            cores: self.cores?,
            mode: self.mode?,
            stock: self.stock,
            lanes_rate: self.lanes_rate,
            single_rate: Some(self.single_rate?),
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
            "count" => {
                let parsed = parse_index(value)?;
                if parsed != cores.len() {
                    return None;
                }
                count = Some(parsed);
                slots.resize_with(parsed, Slot::empty);
            }
            _ => {
                let (index, field) = key.split_once('.')?;
                let index = parse_index(index)?;
                if count != Some(cores.len()) || index >= slots.len() {
                    return None;
                }
                fill(&mut slots[index], field, value)?;
            }
        }
    }
    if version.as_deref() != Some(env!("CARGO_PKG_VERSION"))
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
        "mode" => {
            slot.mode = Some(match value {
                "single" => ClusterMode::Single,
                "lanes" => ClusterMode::Lanes,
                "stock" => ClusterMode::Stock,
                _ => return None,
            })
        }
        "stock" => slot.stock = Some(parse_rate(value)?),
        "lanes" => slot.lanes_rate = Some(parse_rate(value)?),
        "single" => slot.single_rate = Some(parse_rate(value)?),
        "line" => slot.line = Some(value.to_string()),
        _ => return None,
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
