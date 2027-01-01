// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Sensor readings shared by the miner state and the control socket.
//!
//! This module has no poll loop and does not import state or telemetry.

use serde_json::{json, Value};

use crate::log::round3;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuSensors {
    pub temp_c: Option<f32>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    /// Live CPU hashes per watt. Absent until both power and hashrate exist.
    pub hs_per_w: Option<f64>,
    pub throttled: bool,
    pub paused_reason: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct ClocksMhz {
    pub core: Option<u32>,
    pub memory: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuSensors {
    /// OpenCL device index, counting from 0.
    pub index: u32,
    pub pci_bus_id: Option<String>,
    pub temp_c: Option<f32>,
    pub fan_pct: Option<u32>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    pub clocks_mhz: Option<ClocksMhz>,
    pub throttled: bool,
    pub paused_reason: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct WorkerSensors {
    pub index: usize,
    pub name: String,
    pub mhs: f64,
    pub zero_hashrate: bool,
    pub throttled: bool,
    pub paused_reason: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SensorReport {
    pub cpu: CpuSensors,
    pub gpus: Vec<GpuSensors>,
    pub workers: Vec<WorkerSensors>,
    pub uptime_s: u64,
    /// Compact suffix for the periodic status line. Empty when nothing is known.
    pub suffix: String,
}

pub fn format_suffix(cpu: &CpuSensors, gpus: &[GpuSensors]) -> String {
    let mut parts = Vec::new();
    if let Some(text) = format_cpu(cpu) {
        parts.push(text);
    }
    for gpu in gpus {
        if let Some(text) = format_gpu(gpu) {
            parts.push(text);
        }
    }
    parts.join(" | ")
}

fn format_cpu(cpu: &CpuSensors) -> Option<String> {
    let mut tokens = Vec::new();
    if let Some(temp) = cpu.temp_c {
        tokens.push(format!("{}C", rounded_c(temp)));
    }
    if let Some(rpm) = cpu.fan_rpm {
        tokens.push(format!("{rpm}rpm"));
    }
    push_watts(&mut tokens, cpu.power_w);
    if let Some(text) = efficiency_token(cpu.hs_per_w) {
        tokens.push(text);
    }
    if cpu.throttled {
        tokens.push("throttle".to_string());
    }
    if cpu.paused_reason.is_some() {
        tokens.push("paused".to_string());
    }
    if tokens.is_empty() {
        None
    } else {
        Some(format!("cpu {}", tokens.join(" ")))
    }
}

fn format_gpu(gpu: &GpuSensors) -> Option<String> {
    let mut tokens = Vec::new();
    if let Some(temp) = gpu.temp_c {
        tokens.push(format!("{}C", rounded_c(temp)));
    }
    if let Some(pct) = gpu.fan_pct {
        tokens.push(format!("{pct}%"));
    }
    if let Some(rpm) = gpu.fan_rpm {
        tokens.push(format!("{rpm}rpm"));
    }
    push_watts(&mut tokens, gpu.power_w);
    if gpu.throttled {
        tokens.push("throttle".to_string());
    }
    if gpu.paused_reason.is_some() {
        tokens.push("paused".to_string());
    }
    if tokens.is_empty() {
        None
    } else {
        Some(format!("gpu{} {}", gpu.index, tokens.join(" ")))
    }
}

fn push_watts(tokens: &mut Vec<String>, watts: Option<f32>) {
    let Some(watts) = watts else {
        return;
    };
    if watts >= 10.0 {
        tokens.push(format!("{}W", watts.round() as i32));
    } else if watts >= 0.1 {
        tokens.push(format!("{watts:.1}W"));
    }
}

fn efficiency_token(hs_per_w: Option<f64>) -> Option<String> {
    let hs = hs_per_w.filter(|value| value.is_finite() && *value >= 0.0)?;
    let mhs = hs / 1_000_000.0;
    if mhs >= 10.0 {
        Some(format!("{mhs:.0}MH/W"))
    } else if mhs >= 0.05 {
        Some(format!("{mhs:.1}MH/W"))
    } else {
        Some(format!("{}H/W", hs.round() as u64))
    }
}

fn rounded_c(temp: f32) -> i32 {
    temp.round() as i32
}

fn round1(value: f32) -> f64 {
    (f64::from(value) * 10.0).round() / 10.0
}

fn json_temp(value: Option<f32>) -> Value {
    value
        .map(round1)
        .map(|number| json!(number))
        .unwrap_or(Value::Null)
}

fn json_watts(value: Option<f32>) -> Value {
    value
        .filter(|watts| watts.is_finite() && *watts >= 0.0)
        .map(round1)
        .map(|number| json!(number))
        .unwrap_or(Value::Null)
}

fn json_u32(value: Option<u32>) -> Value {
    value.map(|number| json!(number)).unwrap_or(Value::Null)
}

fn json_hs(value: Option<f64>) -> Value {
    let Some(value) = value else {
        return Value::Null;
    };
    if !value.is_finite() || !(0.0..=1.0e15).contains(&value) {
        return Value::Null;
    }
    json!(value.round() as u64)
}

fn json_clocks(clocks: &Option<ClocksMhz>) -> Value {
    match clocks {
        Some(clocks) if clocks.core.is_some() || clocks.memory.is_some() => json!({
            "core": clocks.core,
            "memory": clocks.memory,
        }),
        _ => Value::Null,
    }
}

/// Control-socket `sensors` object. Unknown readings are null.
pub fn sensors_value(report: &SensorReport) -> Value {
    json!({
        "cpu": {
            "temp_c": json_temp(report.cpu.temp_c),
            "fan_rpm": json_u32(report.cpu.fan_rpm),
            "power_w": json_watts(report.cpu.power_w),
            "hs_per_w": json_hs(report.cpu.hs_per_w),
            "throttled": report.cpu.throttled,
            "paused_reason": report.cpu.paused_reason,
        },
        "gpus": report.gpus.iter().map(|gpu| {
            json!({
                "index": gpu.index,
                "pci_bus_id": gpu.pci_bus_id,
                "temp_c": json_temp(gpu.temp_c),
                "fan_pct": json_u32(gpu.fan_pct),
                "fan_rpm": json_u32(gpu.fan_rpm),
                "power_w": json_watts(gpu.power_w),
                "clocks_mhz": json_clocks(&gpu.clocks_mhz),
                "throttled": gpu.throttled,
                "paused_reason": gpu.paused_reason,
            })
        }).collect::<Vec<_>>(),
        "workers": report.workers.iter().map(|worker| {
            json!({
                "index": worker.index,
                "name": worker.name,
                "mhs": round3(worker.mhs),
                "zero_hashrate": worker.zero_hashrate,
                "throttled": worker.throttled,
                "paused_reason": worker.paused_reason,
            })
        }).collect::<Vec<_>>(),
        "uptime_s": report.uptime_s,
    })
}

pub fn sensors_json(report: &SensorReport) -> String {
    serde_json::to_string(&sensors_value(report)).unwrap_or_else(|_| "{}".to_string())
}

/// The control socket body: one JSON object and the usual trailing `|`.
pub fn sensors_payload(report: &SensorReport) -> String {
    let mut body = sensors_json(report);
    body.push('|');
    body
}

pub(crate) fn finish_report(report: &mut SensorReport) {
    report.suffix = format_suffix(&report.cpu, &report.gpus);
}
