// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! CPU cluster probe and GPU open/tune at startup.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::Barrier;
use std::thread;
use std::time::{Duration, Instant};

use crate::affinity;
use crate::config::{Config, GpuPlan, HashMode};
use crate::error::Error;
use crate::hash;
use crate::log;
use crate::tune;

/// Hasher settings for one CPU worker.
#[derive(Clone, Copy)]
pub(crate) struct CpuPlan {
    pub(crate) mode: hash::CpuMode,
    pub(crate) lanes_width: u32,
}

impl CpuPlan {
    fn of(mode: hash::CpuMode, width: u32) -> Self {
        Self {
            mode,
            lanes_width: if mode.is_lanes() { width } else { 0 },
        }
    }

    pub(crate) fn stock() -> Self {
        Self::of(hash::CpuMode::stock(), 0)
    }
}

fn plan_for(mode: hash::CpuMode, width: u32) -> CpuPlan {
    CpuPlan::of(mode, width)
}

/// A worker whose core is not in a cluster takes `fallback`. A pinned
/// worker keeps the mode already stored. Stock is a measured choice, not
/// the value left for a worker the loop skipped.
fn cover_unpinned(
    plans: Vec<Option<CpuPlan>>,
    fallback: hash::CpuMode,
    lanes_widths: &[Option<u32>],
) -> Vec<CpuPlan> {
    plans
        .into_iter()
        .enumerate()
        .map(|(worker, plan)| {
            if let Some(plan) = plan {
                return plan;
            }
            let width = if fallback.is_lanes() {
                lanes_widths.get(worker).copied().flatten().unwrap_or(0)
            } else {
                0
            };
            plan_for(fallback, width)
        })
        .collect()
}

fn empty_pace() -> hash::ClusterPace {
    hash::ClusterPace::empty()
}

fn record_of(cores: &str, pace: &hash::ClusterPace, pick: &hash::ClusterPick) -> tune::Record {
    tune::Record {
        cores: cores.to_string(),
        mode: pick.mode,
        rates: pace.timed(),
        line: pick.line.clone(),
    }
}

/// Width for each CPU worker. A set `--lanes-width` fills every seat,
/// including workers that are not pinned. Otherwise lanes mode and an
/// unset mode keep the L2 widths.
pub(crate) fn lanes_width_list(config: &Config, pin_to: &[affinity::Core]) -> Vec<Option<u32>> {
    if config.threads == 0 {
        return Vec::new();
    }
    if let Some(width) = config.lanes_width {
        return vec![Some(width); config.threads];
    }
    let explicit_lanes = config.mode_set && config.mode.is_lanes();
    if explicit_lanes || !config.mode_set {
        affinity::lanes_widths(pin_to)
    } else {
        Vec::new()
    }
}

fn lanes_all(threads: usize, lanes_widths: &[Option<u32>]) -> Vec<CpuPlan> {
    (0..threads)
        .map(|index| {
            let width = lanes_widths.get(index).copied().flatten().unwrap_or(0);
            CpuPlan::of(
                hash::CpuMode::lanes().unwrap_or_else(hash::CpuMode::stock),
                width,
            )
        })
        .collect()
}

fn apply_records(
    records: &[tune::Record],
    clusters: &[affinity::CoreCluster],
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
    threads: usize,
) -> Vec<CpuPlan> {
    if clusters.is_empty() {
        let Some(record) = records.first() else {
            return vec![CpuPlan::stock(); threads];
        };
        log::info("hash", &record.line);
        let width = lanes_widths.first().copied().flatten().unwrap_or(0);
        return vec![plan_for(record.mode, width); threads];
    }
    let mut plans = vec![None; threads];
    for (cluster, record) in clusters.iter().zip(records) {
        log::info("hash", &record.line);
        for (worker, core) in pin_to.iter().enumerate() {
            if worker >= plans.len() || !cluster.ids.contains(&core.id) {
                continue;
            }
            let width = if record.mode.is_lanes() {
                lanes_widths.get(worker).copied().flatten().unwrap_or(0)
            } else {
                0
            };
            plans[worker] = Some(plan_for(record.mode, width));
        }
    }
    let fallback = records
        .first()
        .map(|record| record.mode)
        .unwrap_or_else(hash::CpuMode::stock);
    cover_unpinned(plans, fallback, lanes_widths)
}

/// Two counted passes, so a mode that runs first in one pass runs second
/// in the other. Each pass uses the full probe window.
const CLUSTER_ROUNDS: usize = 2;

const CLUSTER_WARMUP: Duration = Duration::from_millis(20);

fn log_probe(cores: &str, round: usize, kind: hash::CpuMode, sample: (u64, u64), threads: usize) {
    log::info(
        "hash",
        &format!(
            "CPU probe cores={cores} round={round} kind={} hashes={} us={} threads={threads}",
            kind.name(),
            sample.0,
            sample.1
        ),
    );
}

/// One line when a mode's self-check fails. Same shape as `CPU hash mode=single`.
fn mode_check_failed(mode: hash::CpuMode, cpu: usize, part: u32) -> String {
    if part == 0 {
        format!("CPU hash mode={} check failed", mode.name())
    } else {
        format!(
            "CPU hash mode={} check failed cpu={cpu} part=0x{part:x}",
            mode.name()
        )
    }
}

fn log_mode_check_failed(mode: hash::CpuMode, cpu: usize, part: u32) {
    static LOGGED: [AtomicBool; hash::MAX_MODES] =
        [const { AtomicBool::new(false) }; hash::MAX_MODES];
    let slot = mode.index();
    if slot >= hash::MAX_MODES || LOGGED[slot].swap(true, Ordering::AcqRel) {
        return;
    }
    log::info("hash", &mode_check_failed(mode, cpu, part));
}

fn kind_order(kinds: &[hash::CpuMode], round: usize) -> Vec<hash::CpuMode> {
    let mut order = kinds.to_vec();
    if round % 2 == 1 {
        order.reverse();
    }
    order
}

fn add_rounds(
    sums: &mut PaceSum,
    kinds: &[hash::CpuMode],
    label: &str,
    workers: usize,
    mut sample: impl FnMut(hash::CpuMode) -> Option<(u64, u64)>,
) {
    for round in 0..CLUSTER_ROUNDS {
        for kind in kind_order(kinds, round) {
            if let Some(sample) = sample(kind) {
                log_probe(label, round, kind, sample, workers);
                sums.add(kind, sample);
            }
        }
    }
}

struct PaceSum {
    samples: Vec<(u64, u64)>,
}

impl PaceSum {
    fn new() -> Self {
        Self {
            samples: vec![(0, 0); hash::mode_count()],
        }
    }

    fn add(&mut self, kind: hash::CpuMode, sample: (u64, u64)) {
        let Some(slot) = self.samples.get_mut(kind.index()) else {
            return;
        };
        slot.0 = slot.0.saturating_add(sample.0);
        slot.1 = slot.1.saturating_add(sample.1);
    }

    fn pace(&self) -> hash::ClusterPace {
        let mut pace = hash::ClusterPace::empty();
        for (index, sample) in self.samples.iter().copied().enumerate() {
            let Some(mode) = hash::CpuMode::from_code(index as u8) else {
                continue;
            };
            pace.record(mode, sample);
        }
        pace
    }
}

fn empty_pick(cores: &str) -> hash::ClusterPick {
    hash::choose_cluster(cores, &empty_pace())
}

fn warm_meter(meter: &mut hash::ClusterMeter, kinds: &[hash::CpuMode]) {
    for kind in kinds {
        let _ = meter.warm(*kind, CLUSTER_WARMUP);
    }
}

/// One plan per CPU worker. An unset mode reuses `vaim-tune.txt` when the
/// CPU, layout, worker count, version, and target still match. Otherwise it
/// times each cluster. An explicit mode skips that measurement. A sample
/// that cannot run keeps stock. A set mode does not rewrite the file.
pub(crate) fn cpu_plans(
    config: &Config,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
) -> Result<Vec<CpuPlan>, Error> {
    let threads = config.threads;
    if threads == 0 {
        return Ok(Vec::new());
    }
    if config.mode_set {
        return explicit_plans(config, pin_to, lanes_widths);
    }
    if !hash::lanes_can_run() && !hash::single_can_run() {
        log::info("hash", "CPU hash mode=stock");
        return Ok(vec![CpuPlan::stock(); threads]);
    }
    Ok(reuse_or_measure(config, pin_to, lanes_widths))
}

fn explicit_plans(
    config: &Config,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
) -> Result<Vec<CpuPlan>, Error> {
    let threads = config.threads;
    match config.mode {
        HashMode::Portable => {
            log::info("hash", "CPU hash mode=portable");
            Ok(vec![CpuPlan::stock(); threads])
        }
        HashMode::SingleFallback => {
            log::info("hash", "CPU hash mode=single");
            Ok(vec![CpuPlan::stock(); threads])
        }
        HashMode::Cpu(mode) => explicit_mode(mode, pin_to, threads, lanes_widths),
    }
}

fn explicit_mode(
    mode: hash::CpuMode,
    pin_to: &[affinity::Core],
    threads: usize,
    lanes_widths: &[Option<u32>],
) -> Result<Vec<CpuPlan>, Error> {
    if !hash::kernel_ready(mode) {
        let (cpu, part) = pin_to
            .first()
            .map(|core| (core.id, core.part()))
            .unwrap_or((0, 0));
        return Err(Error::internal("hash", mode_check_failed(mode, cpu, part)));
    }
    log::info("hash", &format!("CPU hash mode={}", mode.name()));
    if mode.is_lanes() {
        Ok(lanes_all(threads, lanes_widths))
    } else {
        Ok(vec![CpuPlan::of(mode, 0); threads])
    }
}

/// Unset mode. Reuse a matching file, or measure and save.
fn reuse_or_measure(
    config: &Config,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
) -> Vec<CpuPlan> {
    let mut clusters = affinity::worker_clusters(pin_to);
    if let Some(width) = config.lanes_width {
        for cluster in &mut clusters {
            cluster.width = Some(width);
        }
    }
    if !config.retune {
        match tune::load(config.threads, &clusters) {
            tune::Loaded::Ready(records) if saved_kernels_ok(&records, &clusters) => {
                log::info("hash", "CPU tune source=saved");
                return apply_records(&records, &clusters, pin_to, lanes_widths, config.threads);
            }
            tune::Loaded::Ready(_) => {
                log::info("hash", "CPU tune file does not match these modes");
            }
            tune::Loaded::Missing => {}
            tune::Loaded::Unusable(message) => log::warn("hash", message),
        }
    }
    let fallback = config.lanes_width.unwrap_or(0);
    let (plans, records) = cluster_plans(config.threads, pin_to, lanes_widths, &clusters, fallback);
    let source = if records.iter().all(direct_record) {
        "core"
    } else {
        "measured"
    };
    log::info("hash", &format!("CPU tune source={source}"));
    if config.lanes_width.is_some() {
        log::info("hash", "CPU tune file not written");
    } else {
        tune::store(config.threads, &clusters, &records);
    }
    plans
}

/// Every cluster took its assigned core kernel, so no probe ran.
fn direct_record(record: &tune::Record) -> bool {
    record.rates.is_empty() && record.mode.has_parts()
}

/// A saved pick for an exact core must name that core's kernel. A mode
/// with a self-check is kept only when that check still passes.
fn saved_kernels_ok(records: &[tune::Record], clusters: &[affinity::CoreCluster]) -> bool {
    let ready = hash::kernel_ready;
    if clusters.is_empty() {
        return records.first().is_some_and(|record| ready(record.mode));
    }
    if records.len() != clusters.len() {
        return false;
    }
    clusters.iter().zip(records).all(|(cluster, record)| {
        if !ready(record.mode) {
            return false;
        }
        match hash::assigned_kernel(cluster.part) {
            Some(kernel) => record.mode == kernel,
            None => true,
        }
    })
}

/// Workers take `ready` after open, then one `start`/`finish` pair per window.
/// A worker that cannot pin still takes both, or the coordinator waits forever.
struct ProbeShare {
    ready: Barrier,
    start: Barrier,
    finish: Barrier,
    stop: AtomicBool,
    totals: AtomicU64,
    skipped: AtomicUsize,
    failed: AtomicUsize,
    quit: AtomicBool,
    kind_code: AtomicU8,
}

impl ProbeShare {
    fn new(workers: usize) -> Self {
        let places = workers + 1;
        Self {
            ready: Barrier::new(places),
            start: Barrier::new(places),
            finish: Barrier::new(places),
            stop: AtomicBool::new(false),
            totals: AtomicU64::new(0),
            skipped: AtomicUsize::new(0),
            failed: AtomicUsize::new(0),
            quit: AtomicBool::new(false),
            kind_code: AtomicU8::new(0),
        }
    }
}

fn pinned_session(core: affinity::Core, width: u32, share: &ProbeShare) {
    let pinned = affinity::on_core(core, || {
        let meter = match hash::ClusterMeter::open(width) {
            Ok(meter) => Some(meter),
            Err(_) => {
                share.failed.fetch_add(1, Ordering::Release);
                None
            }
        };
        worker_loop(share, meter);
    });
    if pinned.is_err() {
        share.failed.fetch_add(1, Ordering::Release);
        worker_loop(share, None);
    }
}

fn worker_loop(share: &ProbeShare, mut meter: Option<hash::ClusterMeter>) {
    share.ready.wait();
    loop {
        share.start.wait();
        if share.quit.load(Ordering::Acquire) {
            share.finish.wait();
            break;
        }
        let kind = hash::CpuMode::from_code(share.kind_code.load(Ordering::Acquire));
        let ran = match (meter.as_mut(), kind) {
            (Some(meter), Some(kind)) => meter.drive(kind, &share.stop, &share.totals),
            _ => false,
        };
        if !ran {
            share.skipped.fetch_add(1, Ordering::Release);
        }
        share.finish.wait();
    }
}

fn release_workers(share: &ProbeShare) {
    share.quit.store(true, Ordering::Release);
    share.stop.store(true, Ordering::Release);
    share.start.wait();
    share.finish.wait();
}

fn run_window(
    share: &ProbeShare,
    workers: usize,
    kind: hash::CpuMode,
    min_hashes: u64,
    min_time: Duration,
    max_time: Duration,
) -> (u64, u64, usize) {
    share.totals.store(0, Ordering::Release);
    share.skipped.store(0, Ordering::Release);
    share.stop.store(false, Ordering::Release);
    share.kind_code.store(kind.code(), Ordering::Release);
    share.start.wait();
    let started = Instant::now();
    loop {
        let elapsed = started.elapsed();
        let hashes = share.totals.load(Ordering::Acquire);
        let skipped = share.skipped.load(Ordering::Acquire);
        if skipped == workers
            || elapsed >= max_time
            || (hashes >= min_hashes && elapsed >= min_time)
        {
            break;
        }
        thread::sleep(Duration::from_millis(1));
    }
    share.stop.store(true, Ordering::Release);
    share.finish.wait();
    let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let hashes = share.totals.load(Ordering::Acquire);
    let skipped = share.skipped.load(Ordering::Acquire);
    (hashes, micros, skipped)
}

/// Warm once, then time two rounds. One thread per core, one combined line.
fn time_cluster(
    cores: &[affinity::Core],
    width: u32,
    kinds: &[hash::CpuMode],
    label: &str,
) -> Result<PaceSum, ()> {
    let workers = cores.len();
    if workers == 0 {
        return Err(());
    }
    let share = ProbeShare::new(workers);
    thread::scope(|scope| {
        for core in cores {
            let share = &share;
            scope.spawn(move || pinned_session(*core, width, share));
        }
        share.ready.wait();
        if share.failed.load(Ordering::Acquire) > 0 {
            release_workers(&share);
            return Err(());
        }
        for kind in kinds {
            let _ = run_window(&share, workers, *kind, 0, CLUSTER_WARMUP, CLUSTER_WARMUP);
        }
        let mut sums = PaceSum::new();
        add_rounds(&mut sums, kinds, label, workers, |kind| {
            let (hashes, micros, skipped) = run_window(
                &share,
                workers,
                kind,
                hash::PROBE_HASHES,
                hash::PROBE_MIN,
                hash::PROBE_MAX,
            );
            (skipped == 0 && hashes > 0 && micros > 0).then_some((hashes, micros))
        });
        release_workers(&share);
        Ok(sums)
    })
}

fn cluster_plans(
    threads: usize,
    pin_to: &[affinity::Core],
    lanes_widths: &[Option<u32>],
    clusters: &[affinity::CoreCluster],
    fallback_width: u32,
) -> (Vec<CpuPlan>, Vec<tune::Record>) {
    if clusters.is_empty() {
        let (pick, pace) = measure_unpinned(fallback_width);
        log::info("hash", &pick.line);
        let record = record_of("unpinned", &pace, &pick);
        return (
            vec![plan_for(pick.mode, fallback_width); threads],
            vec![record],
        );
    }
    let mut logged = false;
    let mut plans = vec![None; threads];
    let mut records = Vec::with_capacity(clusters.len());
    for cluster in clusters {
        let label = cluster
            .ids
            .iter()
            .map(|id| id.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let assigned = hash::assigned_kernel(cluster.part);
        let direct = match assigned {
            Some(mode) if kernel_ok(mode, cluster) => Some(mode),
            _ => None,
        };
        let (pace, pick) = if let Some(mode) = direct {
            (empty_pace(), hash::direct_pick(&label, mode))
        } else {
            if !logged {
                log::info("hash", "Measuring CPU hash mode...");
                logged = true;
            }
            let cores = affinity::probe_cores(cluster, pin_to);
            let width = cluster.width.unwrap_or(0);
            let kinds = probe_kinds(assigned, cluster);
            let pace = match time_cluster(&cores, width, &kinds, &label) {
                Ok(sums) => sums.pace(),
                Err(()) => empty_pace(),
            };
            let pick = hash::choose_cluster(&label, &pace);
            (pace, pick)
        };
        log::info("hash", &pick.line);
        records.push(record_of(&label, &pace, &pick));
        for (worker, core) in pin_to.iter().enumerate() {
            if worker >= plans.len() || !cluster.ids.contains(&core.id) {
                continue;
            }
            let width = if pick.mode.is_lanes() {
                lanes_widths.get(worker).copied().flatten().unwrap_or(0)
            } else {
                0
            };
            plans[worker] = Some(plan_for(pick.mode, width));
        }
    }
    let fallback = records
        .first()
        .map(|record| record.mode)
        .unwrap_or_else(hash::CpuMode::stock);
    (cover_unpinned(plans, fallback, lanes_widths), records)
}

/// True when the mode matches the shared walk. A failure logs the mode line.
fn kernel_ok(mode: hash::CpuMode, cluster: &affinity::CoreCluster) -> bool {
    if hash::kernel_ready(mode) {
        true
    } else {
        log_mode_check_failed(mode, cluster.sample.id, cluster.part);
        false
    }
}

/// Every mode whose self-check passed.
/// `skip` is a core kernel that already failed and must not be timed.
fn probe_kinds(skip: Option<hash::CpuMode>, cluster: &affinity::CoreCluster) -> Vec<hash::CpuMode> {
    hash::all_modes()
        .into_iter()
        .filter(|mode| Some(*mode) != skip && kernel_ok(*mode, cluster))
        .collect()
}

fn measure_unpinned(width: u32) -> (hash::ClusterPick, hash::ClusterPace) {
    let kinds = unpinned_kinds();
    let mut meter = match hash::ClusterMeter::open(width) {
        Ok(meter) => meter,
        Err(_) => return (empty_pick("unpinned"), empty_pace()),
    };
    log::info("hash", "Measuring CPU hash mode...");
    warm_meter(&mut meter, &kinds);
    let mut sums = PaceSum::new();
    add_rounds(&mut sums, &kinds, "unpinned", 1, |kind| meter.time(kind));
    let pace = sums.pace();
    let pick = hash::choose_cluster("unpinned", &pace);
    (pick, pace)
}

fn unpinned_kinds() -> Vec<hash::CpuMode> {
    let mut kinds = Vec::new();
    for mode in hash::all_modes() {
        if hash::kernel_ready(mode) {
            kinds.push(mode);
        } else {
            log_mode_check_failed(mode, 0, 0);
        }
    }
    kinds
}

/// Meter name for one opened GPU. A lone first device keeps the name `gpu`.
pub(crate) fn gpu_meter_name(index: u32, opened: usize) -> String {
    if opened == 1 && index == 0 {
        "gpu".to_string()
    } else {
        format!("gpu{index:02}")
    }
}

pub(crate) fn require_opencl() -> Result<(), Error> {
    #[cfg(feature = "opencl")]
    {
        Ok(())
    }
    #[cfg(not(feature = "opencl"))]
    {
        Err(Error::gpu("OpenCL is not available in this build"))
    }
}

pub(crate) struct OpenedDevice {
    pub(crate) index: u32,
    pub(crate) name: String,
    pub(crate) pci: String,
    pub(crate) slot: i32,
}

/// Open limit, the same cap as the native slot table.
#[cfg(feature = "opencl")]
const GPU_OPEN_LIMIT: usize = 8;

/// A flag, a config key, or a non-empty VAIM_OPENCL_MODE names one kernel for every GPU.
#[cfg(feature = "opencl")]
fn opencl_mode_locked(mode: Option<&str>) -> bool {
    if mode.is_some() {
        return true;
    }
    std::env::var("VAIM_OPENCL_MODE").is_ok_and(|value| !value.trim().is_empty())
}

#[cfg(feature = "opencl")]
fn opened_devices(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    device_modes: &[i32],
) -> Result<Vec<OpenedDevice>, Error> {
    Ok(open_plan(
        plan,
        platform,
        opencl_mode,
        opencl_bench,
        opencl_batch,
        device_modes,
    )?
    .into_iter()
    .map(|device| OpenedDevice {
        index: device.index,
        name: device.name,
        pci: device.pci,
        slot: device.slot.expect("an opened GPU has a slot"),
    })
    .collect())
}

#[cfg(feature = "opencl")]
fn wanted_gpu_indexes(plan: &GpuPlan, listed: &[hash::OpenClDevice]) -> Vec<u32> {
    match plan {
        GpuPlan::Off => Vec::new(),
        GpuPlan::All => listed
            .iter()
            .take(GPU_OPEN_LIMIT)
            .map(|device| device.index)
            .collect(),
        GpuPlan::Indexes(list) => {
            let mut out = Vec::new();
            for index in list {
                if out.len() == GPU_OPEN_LIMIT {
                    break;
                }
                if out.contains(index) {
                    continue;
                }
                out.push(*index);
            }
            out
        }
    }
}

#[cfg(feature = "opencl")]
fn saved_gpu<'a>(
    saved: &'a [tune::GpuRecord],
    pci: &str,
    name: &str,
) -> Option<&'a tune::GpuRecord> {
    saved
        .iter()
        .find(|record| tune::same_gpu(record, pci, name))
}

/// Unset mode. Reuse a matching GPU, measure the rest, and write one GPU section.
#[cfg(feature = "opencl")]
fn open_tuned_gpus(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    retune: bool,
) -> Result<Vec<OpenedDevice>, Error> {
    let saved = match tune::load_gpus() {
        tune::GpuLoaded::Ready(records) => records,
        tune::GpuLoaded::Missing => Vec::new(),
        tune::GpuLoaded::Unusable(message) => {
            log::warn("gpu", message);
            Vec::new()
        }
    };
    let listed = hash::list_devices(platform)?;
    let wanted = wanted_gpu_indexes(plan, &listed);
    let listed_wanted: Vec<&hash::OpenClDevice> = wanted
        .iter()
        .filter_map(|index| listed.iter().find(|device| device.index == *index))
        .collect();
    let all_saved = !retune
        && !listed_wanted.is_empty()
        && listed_wanted.iter().all(|device| {
            saved_gpu(&saved, &device.pci, &device.name)
                .is_some_and(|record| tune::gpu_mode_name(record.mode).is_some())
        });
    // -1 measures that listed device. A zero would select single.
    let mut device_modes = vec![-1i32; listed.len()];
    for index in &wanted {
        let mode = if retune {
            -1
        } else {
            listed
                .iter()
                .find(|device| device.index == *index)
                .and_then(|device| saved_gpu(&saved, &device.pci, &device.name))
                .filter(|record| tune::gpu_mode_name(record.mode).is_some())
                .map(|record| record.mode)
                .unwrap_or(-1)
        };
        if let Some(slot) = device_modes.get_mut(*index as usize) {
            *slot = mode;
        }
    }
    if all_saved {
        log::info("gpu", "GPU tune source=saved");
        for device in &listed_wanted {
            if let Some(record) = saved_gpu(&saved, &device.pci, &device.name) {
                log::info("gpu", &record.line);
            }
        }
    }
    let opened = opened_devices(
        plan,
        platform,
        None,
        opencl_bench,
        opencl_batch,
        &device_modes,
    )?;
    let mut attempted = vec![false; saved.len()];
    for device in &listed_wanted {
        for (index, record) in saved.iter().enumerate() {
            if tune::same_gpu(record, &device.pci, &device.name) {
                attempted[index] = true;
            }
        }
    }
    let mut merged = Vec::new();
    for (index, record) in saved.iter().enumerate() {
        if !attempted[index] {
            upsert_gpu(&mut merged, record.clone());
        }
    }
    let mut measured_lines = Vec::new();
    for device in &opened {
        let Some(result) = hash::gpu_tune_result(device.slot) else {
            continue;
        };
        if result.measured {
            if let Some(record) = tune::gpu_record(
                &device.pci,
                &device.name,
                &result.platform,
                device.index,
                result.mode,
                result.rates,
            ) {
                measured_lines.push(record.line.clone());
                upsert_gpu(&mut merged, record);
            }
        } else if let Some(record) = saved_gpu(&saved, &device.pci, &device.name) {
            upsert_gpu(&mut merged, record.clone());
        }
    }
    let dropped = saved.iter().enumerate().any(|(index, record)| {
        attempted[index]
            && !merged
                .iter()
                .any(|kept| tune::same_gpu(kept, &record.pci, &record.name))
    });
    if !measured_lines.is_empty() || dropped {
        if !measured_lines.is_empty() {
            log::info("gpu", "GPU tune source=measured");
            for line in &measured_lines {
                log::info("gpu", line);
            }
        }
        tune::store_gpus(&merged);
    }
    Ok(opened)
}

#[cfg(feature = "opencl")]
fn upsert_gpu(merged: &mut Vec<tune::GpuRecord>, record: tune::GpuRecord) {
    if let Some(slot) = merged
        .iter_mut()
        .find(|kept| tune::same_gpu(kept, &record.pci, &record.name))
    {
        *slot = record;
    } else {
        merged.push(record);
    }
}

#[cfg(feature = "opencl")]
pub(crate) fn collect_devices(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    retune: bool,
) -> Result<Vec<OpenedDevice>, Error> {
    if matches!(plan, GpuPlan::Off) {
        return Ok(Vec::new());
    }
    if opencl_mode_locked(opencl_mode) {
        return opened_devices(plan, platform, opencl_mode, opencl_bench, opencl_batch, &[]);
    }
    open_tuned_gpus(plan, platform, opencl_bench, opencl_batch, retune)
}

#[cfg(not(feature = "opencl"))]
pub(crate) fn collect_devices(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    retune: bool,
) -> Result<Vec<OpenedDevice>, Error> {
    let _ = (
        plan,
        platform,
        opencl_mode,
        opencl_bench,
        opencl_batch,
        retune,
    );
    Ok(Vec::new())
}

/// One `vaim -n` row. The index is printed as stored, counting from 0.
#[cfg(feature = "opencl")]
fn format_listed_device(index: u32, name: &str, pci: &str) -> String {
    if pci.is_empty() {
        format!("{index}\t{name}")
    } else {
        format!("{index}\t{name}\t{pci}")
    }
}

#[cfg(feature = "opencl")]
pub(crate) fn print_devices(platform: Option<&str>) -> Result<(), Error> {
    let listed = hash::list_devices(platform)?;
    if listed.is_empty() {
        println!("No OpenCL device");
        return Ok(());
    }
    for device in listed {
        println!(
            "{}",
            format_listed_device(device.index, &device.name, &device.pci)
        );
    }
    Ok(())
}

#[cfg(feature = "opencl")]
fn open_plan(
    plan: &GpuPlan,
    platform: Option<&str>,
    opencl_mode: Option<&str>,
    opencl_bench: bool,
    opencl_batch: u32,
    device_modes: &[i32],
) -> Result<Vec<hash::OpenClDevice>, Error> {
    match plan {
        GpuPlan::Off => Ok(Vec::new()),
        GpuPlan::All => hash::open_gpus(
            &[],
            platform,
            opencl_mode,
            opencl_bench,
            opencl_batch,
            device_modes,
        ),
        GpuPlan::Indexes(list) => hash::open_gpus(
            list,
            platform,
            opencl_mode,
            opencl_bench,
            opencl_batch,
            device_modes,
        ),
    }
}

fn missing_gpu_message(detail: &str) -> String {
    if detail.is_empty() {
        "GPU was requested but no device is open".to_string()
    } else {
        format!("GPU was requested but no device is open: {detail}")
    }
}

#[cfg(feature = "opencl")]
pub(crate) fn missing_gpu_detail() -> String {
    missing_gpu_message(&hash::gpu_check_message())
}

#[cfg(not(feature = "opencl"))]
pub(crate) fn missing_gpu_detail() -> String {
    missing_gpu_message("")
}
