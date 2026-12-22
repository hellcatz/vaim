// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! CPU and GPU sensors, polled off the hash threads.
//!
//! Linux reads sysfs directly. NVIDIA cards also try `libnvidia-ml.so.1` at
//! runtime, and a missing library leaves those fields empty. Other platforms
//! keep the same types and return no readings. Nothing here writes fan curves,
//! clocks, or power limits.

use std::path::Path;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

#[cfg(target_os = "linux")]
mod sysfs;

#[cfg(all(target_os = "linux", feature = "opencl"))]
mod nvml;

#[cfg(not(all(target_os = "linux", feature = "opencl")))]
mod nvml {
    use super::{GpuReading, PciAddr};

    pub(crate) struct Nvml;

    impl Nvml {
        pub(crate) fn open() -> Option<Self> {
            None
        }

        pub(crate) fn read(&self, _addr: PciAddr) -> Option<GpuReading> {
            None
        }
    }
}

/// Degrees below the limit where a paused worker is allowed to hash again.
pub const DEFAULT_MARGIN_C: f32 = 10.0;

/// Unreadable samples that release a thermal pause. The poll is several
/// seconds apart, so this is a short grace period, not a hang.
pub const MISS_LIMIT: u8 = 3;

const FIRST_SAMPLE: Duration = Duration::from_secs(1);
const SAMPLE_EVERY: Duration = Duration::from_secs(8);
/// A worker with no hashes yet is still starting. Zero hashrate counts after this.
const ZERO_AFTER_SECS: u64 = 30;

/// PCI address used to match an OpenCL device to sysfs or NVML.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PciAddr {
    pub domain: u32,
    pub bus: u8,
    pub device: u8,
    pub function: u8,
}

impl PciAddr {
    /// `0000:01:00.0`, the form used by sysfs and the control socket.
    pub fn canonical(self) -> String {
        format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            self.domain & 0xffff,
            self.bus,
            self.device,
            self.function
        )
    }

    /// NVML wants an 8-digit domain.
    #[cfg(all(target_os = "linux", feature = "opencl"))]
    fn nvml_id(self) -> String {
        format!(
            "{:08x}:{:02x}:{:02x}.{:x}",
            self.domain, self.bus, self.device, self.function
        )
    }
}

/// `01:00.0`, `0000:01:00.0`, or the 8-digit NVML domain form.
pub fn parse_pci(text: &str) -> Option<PciAddr> {
    let text = text.trim();
    let (body, function) = text.rsplit_once('.')?;
    if function.len() != 1 {
        return None;
    }
    let function = u8::from_str_radix(function, 16).ok()?;
    let mut parts: Vec<&str> = body.split(':').collect();
    if parts.len() == 2 {
        parts.insert(0, "0");
    }
    if parts.len() != 3 {
        return None;
    }
    let domain = u32::from_str_radix(parts[0], 16).ok()?;
    let bus = u8::from_str_radix(parts[1], 16).ok()?;
    let device = u8::from_str_radix(parts[2], 16).ok()?;
    Some(PciAddr {
        domain,
        bus,
        device,
        function,
    })
}

/// Empty text stays empty. A parsed address is rewritten in canonical form.
pub fn pci_text(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if raw.is_empty() {
        None
    } else if let Some(addr) = parse_pci(raw) {
        Some(addr.canonical())
    } else {
        Some(raw.to_string())
    }
}

/// Previous energy and throttle counters for one process.
///
/// Only the Linux sysfs reader calls these methods. Other targets keep the
/// type so the poll loop stays one path.
#[derive(Default)]
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub struct SampleCursor {
    energy: std::collections::HashMap<String, (u64, Instant)>,
    throttle: Option<u64>,
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
impl SampleCursor {
    pub(crate) fn observe_energy(&mut self, key: &str, uj: u64, now: Instant) -> Option<f32> {
        let watts = self
            .energy
            .get(key)
            .and_then(|(prev, at)| watts_from_delta(*prev, uj, now.saturating_duration_since(*at)));
        self.energy.insert(key.to_string(), (uj, now));
        watts
    }

    /// True when the counter moved up since the previous sample.
    pub(crate) fn observe_throttle(&mut self, total: Option<u64>) -> bool {
        let Some(total) = total else {
            return false;
        };
        let tripped = self.throttle.is_some_and(|prev| total > prev);
        self.throttle = Some(total);
        tripped
    }
}

/// Package watts from a microjoule counter. A backwards counter or a tiny
/// window returns none so the next sample can start clean.
pub fn watts_from_delta(prev_uj: u64, next_uj: u64, elapsed: Duration) -> Option<f32> {
    if next_uj < prev_uj {
        return None;
    }
    let secs = elapsed.as_secs_f64();
    if secs < 0.5 {
        return None;
    }
    let watts = (next_uj - prev_uj) as f64 / 1_000_000.0 / secs;
    if watts.is_finite() && (0.0..=2_000.0).contains(&watts) {
        Some(watts as f32)
    } else {
        None
    }
}

/// One thermal decision. The pause stays until the sensor is below the limit
/// by the margin, and a run of missing reads lets mining continue.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ThermalTrack {
    tripped: bool,
    misses: u8,
}

impl ThermalTrack {
    pub fn new() -> Self {
        Self {
            tripped: false,
            misses: 0,
        }
    }

    pub fn tripped(&self) -> bool {
        self.tripped
    }

    pub fn update(
        &mut self,
        temp_c: Option<f32>,
        limit_c: Option<f32>,
        margin_c: f32,
    ) -> ThermalStep {
        let Some(limit) = limit_c else {
            let changed = self.tripped;
            self.tripped = false;
            self.misses = 0;
            return ThermalStep {
                tripped: false,
                changed,
                unread: false,
            };
        };
        let Some(temp) = temp_c else {
            if !self.tripped {
                self.misses = 0;
                return ThermalStep {
                    tripped: false,
                    changed: false,
                    unread: false,
                };
            }
            self.misses = self.misses.saturating_add(1);
            if self.misses >= MISS_LIMIT {
                self.tripped = false;
                self.misses = 0;
                return ThermalStep {
                    tripped: false,
                    changed: true,
                    unread: true,
                };
            }
            return ThermalStep {
                tripped: true,
                changed: false,
                unread: false,
            };
        };
        self.misses = 0;
        let margin = margin_c.max(0.0);
        let next = if self.tripped {
            temp >= limit - margin
        } else {
            temp > limit
        };
        let changed = next != self.tripped;
        self.tripped = next;
        ThermalStep {
            tripped: next,
            changed,
            unread: false,
        }
    }
}

impl Default for ThermalTrack {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThermalStep {
    pub tripped: bool,
    pub changed: bool,
    /// The pause ended because the sensor stayed unreadable.
    pub unread: bool,
}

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

/// Hardware fields from one sysfs pass. Pause, efficiency, and names are filled later.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuReading {
    pub temp_c: Option<f32>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    pub throttled: bool,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct GpuReading {
    pub temp_c: Option<f32>,
    pub fan_pct: Option<u32>,
    pub fan_rpm: Option<u32>,
    pub power_w: Option<f32>,
    pub clocks_mhz: Option<ClocksMhz>,
    pub throttled: bool,
}

pub fn read_cpu_sensors(root: &Path, cursor: &mut SampleCursor, now: Instant) -> CpuReading {
    #[cfg(target_os = "linux")]
    {
        sysfs::read_cpu(root, cursor, now)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (root, cursor, now);
        CpuReading::default()
    }
}

pub fn read_gpu_sensors(
    root: &Path,
    pci: &str,
    cursor: &mut SampleCursor,
    now: Instant,
) -> GpuReading {
    #[cfg(all(target_os = "linux", feature = "opencl"))]
    {
        sysfs::read_gpu(root, pci, cursor, now)
    }
    #[cfg(not(all(target_os = "linux", feature = "opencl")))]
    {
        let _ = (root, pci, cursor, now);
        GpuReading::default()
    }
}

/// One watched GPU. `worker` is the meter index. `index` is the OpenCL index.
#[derive(Clone, Debug)]
pub(crate) struct GpuWatch {
    pub worker: usize,
    pub index: u32,
    pub pci: String,
    pub name: String,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Policy {
    pub max_cpu_c: Option<f32>,
    pub max_gpu_c: Option<f32>,
    pub margin_c: f32,
}

pub(crate) fn spawn(
    shared: std::sync::Arc<crate::state::Shared>,
    policy: Policy,
    cpu_workers: usize,
    gpus: Vec<GpuWatch>,
) -> Option<std::thread::JoinHandle<()>> {
    shared.store_sensors(blank_report(cpu_workers, &gpus));
    match std::thread::Builder::new()
        .name("sensors".to_string())
        .spawn(move || poll(shared, policy, cpu_workers, gpus))
    {
        Ok(handle) => Some(handle),
        Err(err) => {
            crate::log::error("temp", &sensor_start_message(&err, &policy));
            None
        }
    }
}

fn sensor_start_message(err: &std::io::Error, policy: &Policy) -> String {
    let which = match (policy.max_cpu_c.is_some(), policy.max_gpu_c.is_some()) {
        (false, false) => None,
        (true, false) => Some("--max-cpu-temp is not enforced"),
        (false, true) => Some("--max-gpu-temp is not enforced"),
        (true, true) => Some("--max-cpu-temp and --max-gpu-temp are not enforced"),
    };
    match which {
        Some(which) => {
            format!("Sensor thread did not start: {err}; {which} and mining continues")
        }
        None => format!("Sensor thread did not start: {err}"),
    }
}

fn blank_report(cpu_workers: usize, gpus: &[GpuWatch]) -> SensorReport {
    let mut workers = Vec::with_capacity(cpu_workers + gpus.len());
    for index in 0..cpu_workers {
        workers.push(WorkerSensors {
            index,
            name: format!("cpu{:02}", index + 1),
            ..WorkerSensors::default()
        });
    }
    let mut rows = Vec::with_capacity(gpus.len());
    for gpu in gpus {
        workers.push(WorkerSensors {
            index: gpu.worker,
            name: gpu.name.clone(),
            ..WorkerSensors::default()
        });
        rows.push(GpuSensors {
            index: gpu.index,
            pci_bus_id: pci_text(&gpu.pci),
            ..GpuSensors::default()
        });
    }
    SensorReport {
        workers,
        gpus: rows,
        ..SensorReport::default()
    }
}

fn poll(
    shared: std::sync::Arc<crate::state::Shared>,
    policy: Policy,
    cpu_workers: usize,
    gpus: Vec<GpuWatch>,
) {
    let nvml = nvml::Nvml::open();
    let mut told_nvml = false;
    let mut cursor = SampleCursor::default();
    let mut cpu_track = ThermalTrack::new();
    let mut gpu_tracks = vec![ThermalTrack::new(); gpus.len()];
    let root = Path::new("/");
    let mut next = Instant::now() + FIRST_SAMPLE;
    while !shared.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
        std::thread::sleep(Duration::from_millis(200));
        if shared.shutdown.load(std::sync::atomic::Ordering::Relaxed) {
            break;
        }
        if Instant::now() < next {
            continue;
        }
        next = Instant::now() + SAMPLE_EVERY;
        let now = Instant::now();
        let cpu_hw = read_cpu_sensors(root, &mut cursor, now);
        note_missing_nvml(nvml.as_ref(), root, &gpus, &mut told_nvml);
        let mut gpu_hw = Vec::with_capacity(gpus.len());
        for gpu in &gpus {
            gpu_hw.push(sample_gpu_live(
                root,
                &gpu.pci,
                &mut cursor,
                now,
                nvml.as_ref(),
            ));
        }
        let rates = shared.recent_mhs_list();
        let uptime_s = shared.uptime_secs();
        let cpu = finish_cpu(&cpu_hw, &rates, cpu_workers);
        apply_cpu_guard(&shared, &policy, cpu_workers, &cpu, &mut cpu_track);
        for (offset, gpu) in gpus.iter().enumerate() {
            let reading = gpu_hw.get(offset).cloned().unwrap_or_default();
            let track = &mut gpu_tracks[offset];
            apply_gpu_guard(&shared, &policy, gpu, &reading, track);
        }
        let mut report = blank_report(cpu_workers, &gpus);
        report.cpu = cpu;
        report.uptime_s = uptime_s;
        for (offset, gpu) in gpus.iter().enumerate() {
            let reading = gpu_hw.get(offset).cloned().unwrap_or_default();
            if let Some(row) = report.gpus.get_mut(offset) {
                row.temp_c = reading.temp_c;
                row.fan_pct = reading.fan_pct;
                row.fan_rpm = reading.fan_rpm;
                row.power_w = reading.power_w;
                row.clocks_mhz = reading.clocks_mhz;
                row.throttled = reading.throttled;
            }
            if let Some(worker) = report
                .workers
                .iter_mut()
                .find(|item| item.index == gpu.worker)
            {
                worker.throttled = reading.throttled;
            }
        }
        for worker in &mut report.workers {
            let mhs = rates.get(worker.index).copied().unwrap_or(0.0);
            worker.mhs = round3(mhs);
            let held = shared.worker_held(worker.index);
            worker.zero_hashrate = !held && uptime_s >= ZERO_AFTER_SECS && worker.mhs == 0.0;
            if worker.index < cpu_workers {
                worker.throttled = cpu_hw.throttled;
            }
        }
        shared.store_sensors(report);
    }
}

fn finish_cpu(reading: &CpuReading, rates: &[f64], cpu_workers: usize) -> CpuSensors {
    let mut cpu = CpuSensors {
        temp_c: reading.temp_c,
        fan_rpm: reading.fan_rpm,
        power_w: reading.power_w,
        throttled: reading.throttled,
        ..CpuSensors::default()
    };
    if cpu_workers == 0 {
        return cpu;
    }
    let Some(watts) = reading.power_w.filter(|watts| *watts >= 0.1) else {
        return cpu;
    };
    let mhs: f64 = rates.iter().take(cpu_workers).sum();
    if mhs > 0.0 {
        cpu.hs_per_w = Some(mhs * 1_000_000.0 / f64::from(watts));
    }
    cpu
}

fn apply_cpu_guard(
    shared: &crate::state::Shared,
    policy: &Policy,
    cpu_workers: usize,
    cpu: &CpuSensors,
    track: &mut ThermalTrack,
) {
    if cpu_workers == 0 || policy.max_cpu_c.is_none() {
        return;
    }
    let step = track.update(cpu.temp_c, policy.max_cpu_c, policy.margin_c);
    let code = if step.tripped {
        crate::state::THERMAL_CPU
    } else {
        crate::state::THERMAL_NONE
    };
    for index in 0..cpu_workers {
        shared.set_thermal(index, code);
    }
    if !step.changed {
        return;
    }
    if step.unread {
        crate::log::info(
            "temp",
            "CPU temperature is unreadable; resuming CPU workers",
        );
        return;
    }
    let Some(limit) = policy.max_cpu_c else {
        return;
    };
    let shown = cpu.temp_c.map(rounded_c).unwrap_or(0);
    if step.tripped {
        crate::log::warn(
            "temp",
            &format!("CPU temperature {shown}C is above {limit:.0}C; pausing CPU workers"),
        );
    } else {
        let resume = limit - policy.margin_c.max(0.0);
        crate::log::info(
            "temp",
            &format!("CPU temperature {shown}C is below {resume:.0}C; resuming CPU workers"),
        );
    }
}

fn apply_gpu_guard(
    shared: &crate::state::Shared,
    policy: &Policy,
    gpu: &GpuWatch,
    reading: &GpuReading,
    track: &mut ThermalTrack,
) {
    if policy.max_gpu_c.is_none() {
        return;
    }
    let step = track.update(reading.temp_c, policy.max_gpu_c, policy.margin_c);
    shared.set_thermal(
        gpu.worker,
        if step.tripped {
            crate::state::THERMAL_GPU
        } else {
            crate::state::THERMAL_NONE
        },
    );
    if !step.changed {
        return;
    }
    if step.unread {
        crate::log::info(
            "temp",
            &format!(
                "GPU {} temperature is unreadable; resuming {}",
                gpu.index, gpu.name
            ),
        );
        return;
    }
    let Some(limit) = policy.max_gpu_c else {
        return;
    };
    let shown = reading.temp_c.map(rounded_c).unwrap_or(0);
    if step.tripped {
        crate::log::warn(
            "temp",
            &format!(
                "GPU {} temperature {shown}C is above {limit:.0}C; pausing {}",
                gpu.index, gpu.name
            ),
        );
    } else {
        let resume = limit - policy.margin_c.max(0.0);
        crate::log::info(
            "temp",
            &format!(
                "GPU {} temperature {shown}C is below {resume:.0}C; resuming {}",
                gpu.index, gpu.name
            ),
        );
    }
}

fn note_missing_nvml(nvml: Option<&nvml::Nvml>, root: &Path, gpus: &[GpuWatch], told: &mut bool) {
    #[cfg(all(target_os = "linux", feature = "opencl"))]
    {
        if *told || nvml.is_some() || gpus.is_empty() {
            return;
        }
        let nvidia = gpus
            .iter()
            .any(|gpu| sysfs::vendor_is_nvidia(root, &gpu.pci));
        if nvidia {
            crate::log::info(
                "temp",
                "NVIDIA management library is not available; GPU sensors use sysfs",
            );
            *told = true;
        }
    }
    #[cfg(not(all(target_os = "linux", feature = "opencl")))]
    {
        let _ = (nvml, root, gpus, told);
    }
}

fn sample_gpu_live(
    root: &Path,
    pci: &str,
    cursor: &mut SampleCursor,
    now: Instant,
    nvml: Option<&nvml::Nvml>,
) -> GpuReading {
    let reading = read_gpu_sensors(root, pci, cursor, now);
    let Some(nvml) = nvml else {
        return reading;
    };
    let Some(addr) = parse_pci(pci) else {
        return reading;
    };
    match nvml.read(addr) {
        Some(nv) => merge_gpu(reading, nv),
        None => reading,
    }
}

/// NVML fills a field when it has one. Sysfs keeps the rest.
fn merge_gpu(sys: GpuReading, nv: GpuReading) -> GpuReading {
    GpuReading {
        temp_c: nv.temp_c.or(sys.temp_c),
        fan_pct: nv.fan_pct.or(sys.fan_pct),
        fan_rpm: nv.fan_rpm.or(sys.fan_rpm),
        power_w: nv.power_w.or(sys.power_w),
        clocks_mhz: match (nv.clocks_mhz, sys.clocks_mhz) {
            (Some(nv_clocks), Some(sys_clocks)) => Some(ClocksMhz {
                core: nv_clocks.core.or(sys_clocks.core),
                memory: nv_clocks.memory.or(sys_clocks.memory),
            }),
            (Some(clocks), None) | (None, Some(clocks)) => Some(clocks),
            (None, None) => None,
        },
        throttled: nv.throttled || sys.throttled,
    }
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

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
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
    if !value.is_finite() || value < 0.0 || value > 1.0e15 {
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
