// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Cluster pacing and the CPU batch size.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use crate::error::Error;

use super::modes::{mode_count, mode_rows, probe_block, CpuMode};
use super::{ffi, init, Hasher};

fn mega_per_sec(hashes: u64, micros: u64) -> f64 {
    if micros == 0 {
        return 0.0;
    }
    (hashes as f64) / (micros as f64 / 1_000_000.0) / 1_000_000.0
}

/// `candidate` is at least 0.5% faster than `baseline`. A zero baseline loses
/// only when the candidate actually hashed.
fn faster_by_margin(candidate: f64, baseline: f64) -> bool {
    if baseline <= 0.0 {
        return candidate > 0.0;
    }
    candidate >= baseline * 1.005
}

/// Nonces hashed in one startup probe call. Large enough that returning
/// to Rust is not most of the sample.
const CLUSTER_BATCH: usize = 32_768;

/// A counted sample keeps going until both of these are true.
pub(crate) const PROBE_HASHES: u64 = 1_000_000;
pub(crate) const PROBE_MIN: Duration = Duration::from_millis(500);
/// A slow core stops here even when it has hashed fewer nonces.
pub(crate) const PROBE_MAX: Duration = Duration::from_millis(2_000);

/// Rates from one cluster, in mode-table order. `None` was not timed.
pub struct ClusterPace {
    rates: Vec<Option<f64>>,
}

impl ClusterPace {
    pub fn empty() -> Self {
        Self {
            rates: vec![None; mode_count()],
        }
    }

    pub fn record(&mut self, mode: CpuMode, sample: (u64, u64)) {
        let Some(rate) = paced(sample) else {
            return;
        };
        if let Some(slot) = self.rates.get_mut(mode.index()) {
            *slot = Some(rate);
        }
    }

    pub fn timed(&self) -> Vec<(CpuMode, f64)> {
        self.rates
            .iter()
            .enumerate()
            .filter_map(|(index, rate)| rate.map(|rate| (CpuMode(index as u8), rate)))
            .collect()
    }
}

/// Chosen mode for one cluster, plus the startup log line.
pub struct ClusterPick {
    pub mode: CpuMode,
    pub line: String,
}

/// Hasher used to time one cluster. Dropped by the caller, so the sample
/// leaves no key or counter for a later hash.
pub struct ClusterMeter {
    hasher: Hasher,
    nonce: u64,
    target: [u8; 32],
    lanes: bool,
    single: bool,
}

impl ClusterMeter {
    /// `width` outside 8..=64 leaves the process-wide lanes width.
    pub fn open(width: u32) -> Result<Self, Error> {
        let mut hasher = Hasher::new()?;
        if (8..=64).contains(&width) {
            hasher.set_lanes_width(width);
        }
        hasher.prepare(&probe_block())?;
        let lanes = hasher.lanes_ready();
        let single = hasher.single_ready();
        Ok(Self {
            hasher,
            nonce: 0,
            target: [0u8; 32],
            lanes,
            single,
        })
    }

    /// Time `kind` until one million nonces and half a second have both
    /// elapsed, or until two seconds. `None` when lanes was requested and
    /// this hasher has no lanes path.
    pub fn time(&mut self, kind: CpuMode) -> Option<(u64, u64)> {
        self.probe(kind, PROBE_HASHES, PROBE_MIN, PROBE_MAX)
    }

    /// Short run before the counted samples. Stops at `budget`.
    pub fn warm(&mut self, kind: CpuMode, budget: Duration) -> Option<(u64, u64)> {
        self.probe(kind, 0, budget, budget)
    }

    /// Hash `kind` until `stop` is set or two seconds pass. Adds this
    /// worker's nonce count to `totals`. False when this hasher cannot run
    /// `kind`.
    pub fn drive(&mut self, kind: CpuMode, stop: &AtomicBool, totals: &AtomicU64) -> bool {
        if !self.kind_ready(kind) {
            return false;
        }
        self.apply_kind(kind);
        let started = Instant::now();
        let mut ignore = |_: u32, _: &[u8; 32]| {};
        loop {
            if stop.load(Ordering::Acquire) || started.elapsed() >= PROBE_MAX {
                break;
            }
            let batch = self
                .hasher
                .batch(self.nonce, CLUSTER_BATCH, &self.target, &mut ignore);
            let done = u64::from(batch.hashes);
            self.nonce = self.nonce.saturating_add(done);
            if done == 0 {
                break;
            }
            totals.fetch_add(done, Ordering::Release);
        }
        true
    }

    fn probe(
        &mut self,
        kind: CpuMode,
        min_hashes: u64,
        min_time: Duration,
        max_time: Duration,
    ) -> Option<(u64, u64)> {
        if !self.kind_ready(kind) {
            return None;
        }
        self.apply_kind(kind);
        let started = Instant::now();
        let mut hashes = 0u64;
        let mut ignore = |_: u32, _: &[u8; 32]| {};
        loop {
            let batch = self
                .hasher
                .batch(self.nonce, CLUSTER_BATCH, &self.target, &mut ignore);
            let done = u64::from(batch.hashes);
            self.nonce = self.nonce.saturating_add(done);
            hashes = hashes.saturating_add(done);
            let elapsed = started.elapsed();
            if done == 0 || elapsed >= max_time {
                break;
            }
            if hashes >= min_hashes && elapsed >= min_time {
                break;
            }
        }
        let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        if hashes == 0 || micros == 0 {
            None
        } else {
            Some((hashes, micros))
        }
    }

    fn kind_ready(&self, kind: CpuMode) -> bool {
        if kind.is_lanes() {
            self.lanes
        } else if kind.is_single() {
            self.single
        } else {
            true
        }
    }

    fn apply_kind(&mut self, kind: CpuMode) {
        self.hasher.use_mode(kind);
    }
}

fn paced(sample: (u64, u64)) -> Option<f64> {
    let (hashes, micros) = sample;
    if hashes == 0 || micros == 0 {
        None
    } else {
        Some(mega_per_sec(hashes, micros))
    }
}

/// Startup log line for one cluster. Rates that were not timed are left out.
pub fn cluster_line(cores: &str, pace: &ClusterPace, mode: CpuMode) -> String {
    let mode_name = mode.name();
    let mut rates = Vec::new();
    for (index, rate) in pace.rates.iter().enumerate() {
        let Some(rate) = rate else {
            continue;
        };
        let Some(named) = CpuMode::from_code(index as u8) else {
            continue;
        };
        rates.push(format!(
            "{}={} MH/s",
            named.name(),
            crate::log::round3(*rate)
        ));
    }
    if rates.is_empty() {
        format!("CPU cluster cores={cores} mode={mode_name}")
    } else {
        format!(
            "CPU cluster cores={cores} mode={mode_name} ({})",
            rates.join(", ")
        )
    }
}

/// Start from stock. Each later path replaces the pick when it is at least
/// 0.5% faster. The order is the mode table. A missing rate cannot win.
/// When every rate is missing, the pick stays stock.
pub fn choose_cluster(cores: &str, pace: &ClusterPace) -> ClusterPick {
    let mut mode = CpuMode::stock();
    let mut best = 0.0;
    let mut have = false;
    for (index, _) in mode_rows().iter().enumerate() {
        let candidate = CpuMode(index as u8);
        let rate = pace.rates.get(index).copied().flatten();
        if candidate.is_stock() {
            if let Some(rate) = rate {
                best = rate;
                have = true;
            }
            continue;
        }
        consider(&mut mode, &mut best, &mut have, candidate, rate);
    }
    ClusterPick {
        mode,
        line: cluster_line(cores, pace, mode),
    }
}

fn consider(
    mode: &mut CpuMode,
    best: &mut f64,
    have: &mut bool,
    candidate: CpuMode,
    rate: Option<f64>,
) {
    let Some(rate) = rate else {
        return;
    };
    let baseline = if *have { *best } else { 0.0 };
    if faster_by_margin(rate, baseline) {
        *mode = candidate;
        *best = rate;
        *have = true;
    }
}

/// A core kernel, with no sample rates.
pub fn direct_pick(cores: &str, mode: CpuMode) -> ClusterPick {
    ClusterPick {
        mode,
        line: format!("CPU cluster cores={cores} mode={}", mode.name()),
    }
}

pub fn work_size() -> usize {
    init();
    // SAFETY: vaim_cpu_optimized reads CPU feature bits. No pointer.
    if unsafe { ffi::vaim_cpu_optimized() } == 1 {
        524_288 * 4
    } else {
        portable_batch()
    }
}

/// Batch size for one-nonce portable hashing. The AES path uses `work_size`.
pub fn portable_batch() -> usize {
    131_072 * 4
}

/// Next CPU batch so the hash loop stays near 100 ms.
///
/// A faster core grows the batch, which keeps more time inside the hasher.
/// A slower core shrinks it, so the worker returns to check for a new job.
/// A batch that stops early, or a short tail at the end of a span, is left
/// alone. The step moves at most four times in one update. `micros` is the
/// time the hash loop actually ran.
pub fn scale_cpu_step(step: usize, hashes: u32, micros: u64) -> usize {
    const TARGET_US: u128 = 100_000;
    const MIN_STEP: usize = 1 << 16;
    const MAX_STEP: usize = 1 << 28;
    if hashes == 0 || micros == 0 || step == 0 {
        return step.clamp(MIN_STEP, MAX_STEP);
    }
    if (hashes as usize) < step / 2 {
        return step;
    }
    let mut scaled = (hashes as u128).saturating_mul(TARGET_US) / (micros as u128);
    let lo = (step / 4).max(1) as u128;
    let hi = (step as u128).saturating_mul(4);
    if scaled < lo {
        scaled = lo;
    }
    if scaled > hi {
        scaled = hi;
    }
    let next = scaled as usize;
    next.clamp(MIN_STEP, MAX_STEP)
}
