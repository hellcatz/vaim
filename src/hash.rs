// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! VerusHash 2.3 through the C++ hasher in `native/hash_abi.cpp`.
//!
//! Every nonce runs the full hash. The counter walks this worker's span, and
//! the grind word advances when that span is used up. The same key prefix
//! resumes the counter instead of starting over. `--gpu` runs that same full
//! hash on an OpenCL device when this build includes the `opencl` feature.
//! Without CPU workers, a missing device or a limb mismatch does not hash
//! the batch on the CPU.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Once;
use std::time::{Duration, Instant};

use crate::job::{self, Job, BLOCK_SIZE};

static INIT: Once = Once::new();

pub struct Hasher {
    ptr: *mut ffi::VaimHasher,
}

pub struct Batch {
    pub hashes: u32,
    pub shares: u32,
    /// Time spent hashing, in microseconds. Zero when the round did not hash.
    pub micros: u64,
}

/// Same three-decimal rounding as the hashrate log lines.
fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

/// Per-worker place in the nonce span.
pub struct LockCursor {
    /// Key bytes of the block now being hashed. A matching job keeps the counter.
    prefix: [u8; job::KEY_PREFIX_LEN],
    /// Next counter inside this worker's span.
    counter: u64,
    /// Grind word paired with `counter`.
    resume_grind: u32,
}

impl LockCursor {
    pub fn new() -> Self {
        Self {
            prefix: [0; job::KEY_PREFIX_LEN],
            counter: 0,
            resume_grind: 0,
        }
    }
}

fn forget_key(cursor: &mut LockCursor) {
    let prefix = cursor.prefix;
    *cursor = LockCursor::new();
    cursor.prefix = prefix;
}

/// Remember the next counter. A later parse of the same key starts the job
/// fields at zero, and `mine_round` copies this back.
fn note_progress(cursor: &mut LockCursor, job: &Job) {
    let next = job.offset.saturating_add(job.hashes);
    // The same grind never walks backward. A repeated notify then continues
    // instead of sending the solutions from the start of the span again.
    if job.grind == cursor.resume_grind && next < cursor.counter {
        return;
    }
    cursor.counter = next;
    cursor.resume_grind = job.grind;
}

impl Hasher {
    pub fn new() -> Result<Self, String> {
        init();
        // SAFETY: this Hasher owns the pointer. Null is checked before it is stored.
        let ptr = unsafe { ffi::vaim_hasher_new() };
        if ptr.is_null() {
            return Err("Failed to allocate the VerusHash worker".into());
        }
        Ok(Self { ptr })
    }

    pub fn as_ptr(&self) -> *mut ffi::VaimHasher {
        self.ptr
    }

    pub fn set_counter_offset(&mut self, offset: usize) {
        // A counter past u32::MAX is not a position in the 64-byte block.
        let Ok(offset) = u32::try_from(offset) else {
            return;
        };
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        unsafe { ffi::vaim_hasher_set_counter_at(self.ptr, offset) };
    }

    /// Hash one nonce at a time through the vendored clhasher.
    /// Call this before the first batch. The lanes path stays the default.
    /// Portable mode also calls this. Its clhash pointer was chosen earlier,
    /// by `set_portable` before `Hasher::new`.
    pub fn use_stock(&mut self) {
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        unsafe { ffi::vaim_hasher_set_stock(self.ptr, 1) };
    }

    /// Leave stock and single, and use the lanes batch built for this hasher.
    pub fn use_lanes(&mut self) {
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        unsafe { ffi::vaim_hasher_set_stock(self.ptr, 0) };
    }

    /// One nonce at a time on vaim's AES path.
    /// Call this before the first batch. Lanes and stock stay allocated and
    /// are skipped while this mode is set.
    pub fn use_single(&mut self) {
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        unsafe { ffi::vaim_hasher_set_single(self.ptr, 1) };
    }

    /// How many nonces this worker runs at once.
    /// Zero, and any count outside 8..=64, keeps the process-wide width.
    pub fn set_lanes_width(&mut self, width: u32) {
        // A width that does not fit in i32 is outside 8..=64, so the native
        // side keeps the process-wide width.
        let width = i32::try_from(width).unwrap_or(0);
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        unsafe { ffi::vaim_hasher_set_lanes_width(self.ptr, width) };
    }

    fn lanes_ready(&mut self) -> bool {
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        unsafe { ffi::vaim_hasher_lanes_ready(self.ptr) == 1 }
    }

    fn single_ready(&mut self) -> bool {
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        // The call does not change the hasher mode.
        unsafe { ffi::vaim_hasher_single_ready(self.ptr) == 1 }
    }

    pub fn prepare(&mut self, block: &[u8; BLOCK_SIZE]) -> Result<(), String> {
        // SAFETY: self.ptr is the live hasher from new. block is BLOCK_SIZE
        // bytes and stays alive for the call. Drop has not run.
        let ok = unsafe { ffi::vaim_hasher_prepare(self.ptr, block.as_ptr(), block.len()) };
        if ok == 0 {
            Err("Failed to prepare the hash state".into())
        } else {
            Ok(())
        }
    }

    /// One full hash after `prepare`. The nonce is written at the counter offset.
    pub fn hash_one(&mut self, nonce: u32) -> [u8; 32] {
        let mut out = [0u8; 32];
        // SAFETY: self.ptr is the live hasher from new. out is a 32-byte stack
        // array that stays alive for the call. Drop has not run.
        unsafe { ffi::vaim_hasher_hash_one(self.ptr, nonce, out.as_mut_ptr()) };
        out
    }

    pub fn batch(
        &mut self,
        start_nonce: u64,
        count: usize,
        target: &[u8; 32],
        on_share: &mut dyn FnMut(u32, &[u8; 32]),
    ) -> Batch {
        let mut shares = 0u32;
        let mut ctx = DigestShare {
            callback: on_share,
            hasher: self.ptr,
        };
        let started = Instant::now();
        // SAFETY: self.ptr is the live hasher from new. target is 32 bytes.
        // ctx lives for the call. The thunk matches the C callback and runs on
        // this thread before the call returns. Drop has not run.
        let Ok(count) = u32::try_from(count) else {
            return Batch {
                hashes: 0,
                shares: 0,
                micros: 0,
            };
        };
        let hashes = unsafe {
            ffi::vaim_hasher_batch(
                self.ptr,
                start_nonce,
                count,
                target.as_ptr(),
                digest_share_thunk,
                &mut ctx as *mut DigestShare as *mut std::ffi::c_void,
                &mut shares,
            )
        };
        let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
        Batch {
            hashes,
            shares,
            micros,
        }
    }
}

impl Drop for Hasher {
    fn drop(&mut self) {
        // SAFETY: self.ptr came from vaim_hasher_new and this is the only free.
        // The C function is null-safe.
        unsafe { ffi::vaim_hasher_free(self.ptr) };
    }
}

/// Copyable handle the pool thread uses to stop a worker's current batch.
/// Unregister it before the hasher is freed. `set` writes the hasher's stop
/// flag, and a freed hasher is not null.
#[derive(Clone, Copy)]
pub struct StopFlag {
    ptr: *mut ffi::VaimHasher,
}

// SAFETY: `set` stores into one atomic on the hasher. The owner unregisters
// this handle before `vaim_hasher_free` runs, and `interrupt` holds the same
// list lock across that store.
unsafe impl Send for StopFlag {}

impl StopFlag {
    pub fn from_hasher(hasher: &Hasher) -> Self {
        Self {
            ptr: hasher.as_ptr(),
        }
    }

    pub fn same_hasher(self, other: Self) -> bool {
        self.ptr == other.ptr
    }

    pub fn set(&self, stop: bool) {
        // SAFETY: the hasher is still registered, so this pointer is live.
        // `vaim_hasher_set_stop` stores an atomic.
        unsafe { ffi::vaim_hasher_set_stop(self.ptr, i32::from(stop)) };
    }
}

/// CPU batch share. `hash` is copied here because the hasher reuses its buffer.
struct DigestShare<'a> {
    callback: &'a mut dyn FnMut(u32, &[u8; 32]),
    hasher: *mut ffi::VaimHasher,
}

// SAFETY: vaim_hasher_batch passes user as the DigestShare that lives for
// the call. The callback runs on this thread before the call returns. hash is
// null or 32 bytes the hasher owns until the callback returns.
extern "C" fn digest_share_thunk(nonce: u32, hash: *const u8, user: *mut std::ffi::c_void) {
    // SAFETY: user is the DigestShare passed to vaim_hasher_batch.
    let ctx = unsafe { &mut *(user as *mut DigestShare) };
    let mut bytes = [0u8; 32];
    if !hash.is_null() {
        // SAFETY: hash is non-null and points at 32 bytes the hasher owns
        // until this callback returns.
        unsafe {
            std::ptr::copy_nonoverlapping(hash, bytes.as_mut_ptr(), 32);
        }
    }
    // A panic must not unwind into the C batch. Non-zero is the stop value
    // vaim_hasher_set_stop stores, so the batch ends at its next check.
    let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        (ctx.callback)(nonce, &bytes);
    }));
    if called.is_err() {
        // SAFETY: hasher is the live hasher for this batch. Drop has not run.
        unsafe { ffi::vaim_hasher_set_stop(ctx.hasher, i32::from(true)) };
    }
}

/// `hash` is the digest in hasher order when the CPU batch already computed it.
/// A GPU hit passes `None`. The caller hashes that nonce after the round.
type OnShare<'a> = dyn FnMut(&Job, u32, Option<&[u8; 32]>) + 'a;

pub fn init() {
    // SAFETY: vaim_hash_init takes no pointers. Once runs it one time.
    INIT.call_once(|| unsafe { ffi::vaim_hash_init() });
}

/// The next `Hasher::new` on this thread uses the portable clhash.
/// Call it before `Hasher::new`, then clear it so later hashers stay on AES.
pub fn set_portable(on: bool) {
    // SAFETY: vaim_hash_set_portable writes a thread-local int. No pointer.
    unsafe { ffi::vaim_hash_set_portable(i32::from(on)) };
}

/// Lanes is compiled in and this CPU can run it.
pub fn lanes_can_run() -> bool {
    init();
    // SAFETY: vaim_cpu_optimized reads CPU feature bits. No pointer.
    cfg!(vaim_has_lanes) && unsafe { ffi::vaim_cpu_optimized() } == 1
}

/// The single-nonce AES path is compiled in and this CPU can run it.
pub fn single_can_run() -> bool {
    init();
    // SAFETY: vaim_cpu_optimized reads CPU feature bits. No pointer.
    cfg!(vaim_has_aes) && unsafe { ffi::vaim_cpu_optimized() } == 1
}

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

fn probe_block() -> [u8; BLOCK_SIZE] {
    let mut block = [0u8; BLOCK_SIZE];
    for (i, byte) in block.iter_mut().enumerate() {
        *byte = i.wrapping_mul(17).wrapping_add(3) as u8;
    }
    block
}

/// Nonces hashed in one startup probe call. Large enough that returning
/// to Rust is not most of the sample.
const CLUSTER_BATCH: usize = 32_768;

/// A counted sample keeps going until both of these are true.
pub(crate) const PROBE_HASHES: u64 = 1_000_000;
pub(crate) const PROBE_MIN: Duration = Duration::from_millis(500);
/// A slow core stops here even when it has hashed fewer nonces.
pub(crate) const PROBE_MAX: Duration = Duration::from_millis(2_000);

/// One timed path in a cluster sample.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeKind {
    Stock,
    Lanes,
    Single,
}

/// Which path a cluster keeps after the startup samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterMode {
    Stock,
    Lanes,
    Single,
}

impl ClusterMode {
    pub fn name(self) -> &'static str {
        match self {
            ClusterMode::Stock => "stock",
            ClusterMode::Lanes => "lanes",
            ClusterMode::Single => "single",
        }
    }
}

/// Rates from one cluster. `None` means that path was not timed.
pub struct ClusterPace {
    pub stock_mhs: Option<f64>,
    pub lanes_mhs: Option<f64>,
    pub single_mhs: Option<f64>,
}

/// Chosen mode for one cluster, plus the startup log line.
pub struct ClusterPick {
    pub mode: ClusterMode,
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
    pub fn open(width: u32) -> Result<Self, String> {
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
    pub fn time(&mut self, kind: ProbeKind) -> Option<(u64, u64)> {
        self.probe(kind, PROBE_HASHES, PROBE_MIN, PROBE_MAX)
    }

    /// Short run before the counted samples. Stops at `budget`.
    pub fn warm(&mut self, kind: ProbeKind, budget: Duration) -> Option<(u64, u64)> {
        self.probe(kind, 0, budget, budget)
    }

    /// Hash `kind` until `stop` is set or two seconds pass. Adds this
    /// worker's nonce count to `totals`. False when this hasher cannot run
    /// `kind`.
    pub fn drive(&mut self, kind: ProbeKind, stop: &AtomicBool, totals: &AtomicU64) -> bool {
        if matches!(kind, ProbeKind::Lanes) && !self.lanes {
            return false;
        }
        if matches!(kind, ProbeKind::Single) && !self.single {
            return false;
        }
        match kind {
            ProbeKind::Stock => self.hasher.use_stock(),
            ProbeKind::Lanes => self.hasher.use_lanes(),
            ProbeKind::Single => self.hasher.use_single(),
        }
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
        kind: ProbeKind,
        min_hashes: u64,
        min_time: Duration,
        max_time: Duration,
    ) -> Option<(u64, u64)> {
        if matches!(kind, ProbeKind::Lanes) && !self.lanes {
            return None;
        }
        if matches!(kind, ProbeKind::Single) && !self.single {
            return None;
        }
        match kind {
            ProbeKind::Stock => self.hasher.use_stock(),
            ProbeKind::Lanes => self.hasher.use_lanes(),
            ProbeKind::Single => self.hasher.use_single(),
        }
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
}

/// Variants a cluster sample times, in round-0 order.
/// Odd rounds reverse this. Lanes is omitted when it is not compiled.
/// Single is omitted when the AES objects are not compiled.
pub fn cluster_kinds() -> Vec<ProbeKind> {
    let mut kinds = vec![ProbeKind::Stock];
    if cfg!(vaim_has_lanes) {
        kinds.push(ProbeKind::Lanes);
    }
    if cfg!(vaim_has_aes) {
        kinds.push(ProbeKind::Single);
    }
    kinds
}

pub fn pace_from(stock: (u64, u64), lanes: (u64, u64), single: (u64, u64)) -> ClusterPace {
    ClusterPace {
        stock_mhs: paced(stock),
        lanes_mhs: paced(lanes),
        single_mhs: paced(single),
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
pub fn cluster_line(cores: &str, pace: &ClusterPace, mode: ClusterMode, in_order: bool) -> String {
    let mode_name = mode.name();
    let mut rates = Vec::new();
    if let Some(rate) = pace.stock_mhs {
        rates.push(format!("stock={} MH/s", round3(rate)));
    }
    if let Some(rate) = pace.lanes_mhs {
        rates.push(format!("lanes={} MH/s", round3(rate)));
    }
    if let Some(rate) = pace.single_mhs {
        rates.push(format!("single={} MH/s", round3(rate)));
    }
    if rates.is_empty() && in_order {
        format!("CPU cluster cores={cores} mode={mode_name} part=0xd03")
    } else if rates.is_empty() {
        format!("CPU cluster cores={cores} mode={mode_name}")
    } else {
        format!(
            "CPU cluster cores={cores} mode={mode_name} ({})",
            rates.join(", ")
        )
    }
}

/// Start from stock. Lanes replaces the pick when it is at least 0.5% faster
/// than the current pick. Single is checked after lanes and replaces the pick
/// on the same margin. A missing rate cannot win. When every rate is missing,
/// the pick stays stock.
pub fn choose_cluster(cores: &str, pace: &ClusterPace, in_order: bool) -> ClusterPick {
    let mut mode = ClusterMode::Stock;
    let mut best = 0.0;
    let mut have = false;
    if let Some(stock_mhs) = pace.stock_mhs {
        best = stock_mhs;
        have = true;
    }
    if let Some(lanes_mhs) = pace.lanes_mhs {
        let baseline = if have { best } else { 0.0 };
        if faster_by_margin(lanes_mhs, baseline) {
            mode = ClusterMode::Lanes;
            best = lanes_mhs;
            have = true;
        }
    }
    if let Some(single_mhs) = pace.single_mhs {
        let baseline = if have { best } else { 0.0 };
        if faster_by_margin(single_mhs, baseline) {
            mode = ClusterMode::Single;
        }
    }
    ClusterPick {
        mode,
        line: cluster_line(cores, pace, mode, in_order),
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

/// One row from the OpenCL device list.
#[cfg(feature = "opencl")]
pub struct OpenClDevice {
    /// 0-based index after platform selection.
    pub index: u32,
    pub name: String,
    /// PCI address from the device row. Empty when the driver omitted it.
    pub pci: String,
    /// Slot assigned when this device opened. `None` when it was not selected.
    pub slot: Option<i32>,
}

/// Parse `index \t name \t pci \t slot` rows. Slot `-1` means that GPU was not opened.
#[cfg(feature = "opencl")]
pub fn parse_opencl_list(text: &str) -> Vec<OpenClDevice> {
    let mut out = Vec::new();
    for line in text.lines() {
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split('\t');
        let Some(index) = parts.next().and_then(|part| part.parse::<u32>().ok()) else {
            continue;
        };
        let name = parts.next().unwrap_or("").trim().to_string();
        let pci = parts.next().unwrap_or("").trim().to_string();
        let slot = parts
            .next()
            .and_then(|part| part.trim().parse::<i32>().ok())
            .filter(|slot| *slot >= 0);
        out.push(OpenClDevice {
            index,
            name,
            pci,
            slot,
        });
    }
    out
}

/// Load the job into the native hasher before a full-hash batch.
fn prepare_job(hasher: &mut Hasher, job: &mut Job) -> Result<(), String> {
    job::apply_template(job);
    hasher.set_counter_offset(job::counter_buf_offset(job));
    let block = job::build_block(job);
    hasher.prepare(&block)?;
    Ok(())
}

struct Window {
    start: u64,
    count: usize,
}

/// Pick this worker's next counters. A finished span advances the grind word
/// and starts again. Lock bytes stay zero. Returns an empty window when no
/// counter is left to hash.
fn claim_window(
    job: &mut Job,
    cpu: u32,
    workers: u32,
    gpus: u32,
    cursor: &mut LockCursor,
    work_size: usize,
) -> Option<Window> {
    let workers = workers.max(1);
    if job.update_required {
        job::apply_template(job);
        let prefix = job::key_prefix(job);
        if prefix != cursor.prefix {
            forget_key(cursor);
            cursor.prefix = prefix;
            job.grind = 0;
            job.lock = [0; 7];
            job.offset = 0;
            job.hashes = 0;
        } else if job.offset == 0 && job.hashes == 0 {
            // A new notify, or a target update, parses this key from the
            // start. Keep walking the span this worker already hashed.
            job.offset = cursor.counter;
            job.grind = cursor.resume_grind;
        }
    }
    job.lock = [0; 7];

    let span = job::counter_span(cpu, workers, gpus);
    let mut count = job::batch_len(job, work_size, span);
    if count == 0 {
        job.offset = 0;
        job.hashes = 0;
        job.grind = job.grind.wrapping_add(1);
        count = job::batch_len(job, work_size, span);
    }
    if count == 0 {
        job.hashes = 0;
        note_progress(cursor, job);
        return None;
    }
    let start = job::counter_start(cpu, workers, gpus, job.offset);
    Some(Window { start, count })
}

fn empty_batch() -> Batch {
    Batch {
        hashes: 0,
        shares: 0,
        micros: 0,
    }
}

/// Hash one window of the job.
///
/// The full hash runs on this worker's next counters. Lock bytes stay zero.
/// A finished span advances the grind word and starts again.
#[allow(clippy::too_many_arguments)]
pub fn mine_round(
    hasher: &mut Hasher,
    job: &mut Job,
    cpu: u32,
    workers: u32,
    gpus: u32,
    cursor: &mut LockCursor,
    work_size: usize,
    target: &[u8; 32],
    on_share: &mut OnShare<'_>,
) -> Result<Batch, String> {
    let Some(window) = claim_window(job, cpu, workers, gpus, cursor, work_size) else {
        return Ok(empty_batch());
    };
    if let Err(err) = prepare_job(hasher, job) {
        release_window(job);
        return Err(err);
    }
    let batch = hasher.batch(window.start, window.count, target, &mut |nonce, digest| {
        on_share(job, nonce, Some(digest));
    });
    job.hashes = u64::from(batch.hashes);
    note_progress(cursor, job);
    Ok(batch)
}

#[cfg(feature = "opencl")]
fn target_limb(target: &[u8; 32]) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&target[24..32]);
    u64::from_le_bytes(bytes)
}

// VAIM_OPENCL_LIST_BYTES from native/opencl_hash.h, written by build.rs.
#[cfg(feature = "opencl")]
include!(concat!(env!("OUT_DIR"), "/opencl_list.rs"));

/// List OpenCL devices without opening one.
#[cfg(feature = "opencl")]
pub fn list_devices(platform: Option<&str>) -> Result<Vec<OpenClDevice>, String> {
    init();
    set_opencl_platform(platform);
    // SAFETY: vaim_gpu_set_enabled takes no pointer.
    unsafe { ffi::vaim_gpu_set_enabled(1) };
    let mut buf = vec![0u8; OPENCL_LIST_BYTES];
    // SAFETY: buf is a writable OPENCL_LIST_BYTES vec that stays alive for the call.
    let count = unsafe { ffi::vaim_gpu_list(buf.as_mut_ptr(), buf.len()) };
    if count < 0 {
        return Err(opencl_list_error());
    }
    Ok(parse_opencl_list(&c_buf_string(&buf)))
}

/// Open the requested GPUs. An empty list opens the first device.
/// Devices that fail the limb check are left out.
#[cfg(feature = "opencl")]
pub fn open_gpus(indexes: &[u32], platform: Option<&str>) -> Result<Vec<OpenClDevice>, String> {
    set_opencl_platform(platform);
    Ok(parse_opencl_list(&gpu_lines(indexes)?)
        .into_iter()
        .filter(|device| device.slot.is_some())
        .collect())
}

#[cfg(feature = "opencl")]
fn set_opencl_platform(platform: Option<&str>) {
    let text = platform.unwrap_or("");
    let c_text =
        std::ffi::CString::new(text).unwrap_or_else(|_| std::ffi::CString::new("").unwrap());
    // SAFETY: c_text is a nul-terminated string that stays alive for the call.
    unsafe { ffi::vaim_gpu_set_platform(c_text.as_ptr()) };
}

#[cfg(feature = "opencl")]
fn gpu_lines(indexes: &[u32]) -> Result<String, String> {
    init();
    // SAFETY: vaim_gpu_set_enabled takes no pointer.
    unsafe { ffi::vaim_gpu_set_enabled(1) };
    let mut buf = vec![0u8; OPENCL_LIST_BYTES];
    let ptr = if indexes.is_empty() {
        std::ptr::null()
    } else {
        indexes.as_ptr()
    };
    let Ok(count) = u32::try_from(indexes.len()) else {
        return Ok(String::new());
    };
    // SAFETY: buf is a writable OPENCL_LIST_BYTES vec that stays alive for the call.
    // indexes is null, or it points at count elements.
    let opened = unsafe { ffi::vaim_gpu_open(ptr, count, buf.as_mut_ptr(), buf.len()) };
    if opened < 0 {
        return Err(opencl_list_error());
    }
    Ok(c_buf_string(&buf))
}

#[cfg(feature = "opencl")]
fn opencl_list_error() -> String {
    let detail = gpu_check_message();
    if detail.is_empty() {
        crate::log::fail("gpu", "OpenCL device list was truncated")
    } else {
        crate::log::fail("gpu", detail)
    }
}

#[cfg(feature = "opencl")]
fn c_buf_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

#[cfg(feature = "opencl")]
pub fn gpu_check_message() -> String {
    let mut buf = vec![0u8; 512];
    // SAFETY: buf is a writable 512-byte vec that stays alive for the call.
    unsafe { ffi::vaim_gpu_check_message(buf.as_mut_ptr(), buf.len()) };
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

#[cfg(feature = "opencl")]
pub fn gpu_step(slot: i32) -> usize {
    // SAFETY: slot came from an opened device. The call takes no pointer.
    unsafe { ffi::vaim_gpu_step(slot) as usize }
}

#[cfg(feature = "opencl")]
struct GpuJobShare<'a> {
    generation: u64,
    live: &'a dyn Fn() -> u64,
    job: &'a Job,
    on_share: &'a mut OnShare<'a>,
    shares: u32,
    stop: bool,
}

// SAFETY: vaim_gpu_batch passes user as the GpuJobShare that lives for the
// call. The callback runs on this thread before the call returns and may
// mutate the share count.
#[cfg(feature = "opencl")]
extern "C" fn gpu_job_share_thunk(nonce: u32, user: *mut std::ffi::c_void) {
    // SAFETY: user is the GpuJobShare passed to vaim_gpu_batch.
    let ctx = unsafe { &mut *(user as *mut GpuJobShare) };
    // A panic must not unwind into the C caller. This callback returns void.
    // publish advances the live generation by one, so a generation bump is
    // not a stop. The flag drops a later share in this delivery, and
    // gpu_job_stop_thunk reads the same flag.
    let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if ctx.stop || (ctx.live)() != ctx.generation {
            return;
        }
        (ctx.on_share)(ctx.job, nonce, None);
        ctx.shares = ctx.shares.saturating_add(1);
    }));
    if called.is_err() {
        ctx.stop = true;
    }
}

// SAFETY: vaim_gpu_batch passes user as the GpuJobShare that lives for the
// call. The callback runs on this thread before the call returns and only reads.
#[cfg(feature = "opencl")]
extern "C" fn gpu_job_stop_thunk(user: *mut std::ffi::c_void) -> i32 {
    // SAFETY: user is the GpuJobShare passed to vaim_gpu_batch.
    let ctx = unsafe { &*(user as *mut GpuJobShare) };
    i32::from(ctx.stop || (ctx.live)() != ctx.generation)
}

#[cfg(feature = "opencl")]
fn gpu_failure() -> String {
    let message = gpu_check_message();
    if message.is_empty() {
        "GPU hash failed".to_string()
    } else {
        message
    }
}

/// Leave the claimed window unhashed so a later round starts at the same counter.
fn release_window(job: &mut Job) {
    job.hashes = 0;
}

/// One GPU window. The device already passed the limb check. A generation
/// change before the launch hashes nothing and keeps the counter. Hits from
/// a launch that was already running are dropped when the generation moved.
///
/// `Err` means the device did not finish the window. `job.offset` stays at
/// the start of that window and `job.hashes` is 0, so a CPU round can hash
/// the same counters.
#[cfg(feature = "opencl")]
#[expect(
    clippy::too_many_arguments,
    reason = "one GPU round is a single call, not a stored context"
)]
pub fn mine_round_gpu(
    slot: i32,
    hasher: &mut Hasher,
    job: &mut Job,
    cpu: u32,
    workers: u32,
    gpus: u32,
    cursor: &mut LockCursor,
    work_size: usize,
    generation: u64,
    live: &dyn Fn() -> u64,
    target: &[u8; 32],
    on_share: &mut OnShare<'_>,
) -> Result<Batch, String> {
    let Some(window) = claim_window(job, cpu, workers, gpus, cursor, work_size) else {
        return Ok(empty_batch());
    };
    if live() != generation {
        release_window(job);
        note_progress(cursor, job);
        return Ok(empty_batch());
    }
    if let Err(err) = prepare_job(hasher, job) {
        release_window(job);
        return Err(err);
    }
    let mut block = [0u8; 64];
    let mut key = [0u8; 8832];
    let mut counter_at = 0u32;
    // SAFETY: the hasher is live and prepared. block is 64 bytes, key is 8832
    // bytes, and counter_at is a local u32. All stay alive for the call.
    let exported = unsafe {
        ffi::vaim_hasher_export_job(
            hasher.as_ptr(),
            block.as_mut_ptr(),
            key.as_mut_ptr(),
            &mut counter_at,
        )
    };
    if exported == 0 {
        release_window(job);
        return Err("Failed to export the hash state".into());
    }
    // SAFETY: block and key are the buffers just filled by export. Lengths
    // match the C arrays (64 and 8832). Both stay alive for the call.
    let uploaded = unsafe {
        ffi::vaim_gpu_set_job(
            slot,
            block.as_ptr(),
            key.as_ptr(),
            counter_at,
            target_limb(target),
        )
    };
    if uploaded == 0 {
        release_window(job);
        return Err(gpu_failure());
    }
    let mut done = 0u32;
    let started = Instant::now();
    let shares = {
        let mut share_ctx = GpuJobShare {
            generation,
            live,
            job,
            on_share,
            shares: 0,
            stop: false,
        };
        // SAFETY: share_ctx lives for the call. Both thunks match the C
        // callbacks and run on this thread before the call returns. done is
        // a local u32. The share-count pointer is null. vaim_gpu_batch
        // accepts that and the share callback already counts hits.
        let Ok(count) = u32::try_from(window.count) else {
            release_window(job);
            return Err("GPU window does not fit".into());
        };
        let ran = unsafe {
            ffi::vaim_gpu_batch(
                slot,
                window.start,
                count,
                gpu_job_share_thunk,
                &mut share_ctx as *mut GpuJobShare as *mut std::ffi::c_void,
                gpu_job_stop_thunk,
                &mut share_ctx as *mut GpuJobShare as *mut std::ffi::c_void,
                &mut done,
                std::ptr::null_mut(),
            )
        };
        if ran == 0 {
            None
        } else {
            Some(share_ctx.shares)
        }
    };
    let micros = u64::try_from(started.elapsed().as_micros()).unwrap_or(u64::MAX);
    let Some(shares) = shares else {
        release_window(job);
        return Err(gpu_failure());
    };
    job.hashes = u64::from(done);
    note_progress(cursor, job);
    Ok(Batch {
        hashes: done,
        shares,
        micros,
    })
}

mod ffi {
    use std::ffi::c_void;

    #[repr(C)]
    pub struct VaimHasher {
        _private: [u8; 0],
    }

    // SAFETY: these symbols are defined in native/hash_abi.cpp. Callers pass
    // a live hasher and buffers whose sizes match these declarations.
    extern "C" {
        pub fn vaim_hash_init();
        pub fn vaim_hash_set_portable(on: i32);
        pub fn vaim_cpu_optimized() -> i32;
        pub fn vaim_hasher_new() -> *mut VaimHasher;
        pub fn vaim_hasher_set_stock(hasher: *mut VaimHasher, on: i32);
        pub fn vaim_hasher_set_single(hasher: *mut VaimHasher, on: i32);
        pub fn vaim_hasher_set_lanes_width(hasher: *mut VaimHasher, width: i32);
        pub fn vaim_hasher_lanes_ready(hasher: *mut VaimHasher) -> i32;
        pub fn vaim_hasher_single_ready(hasher: *mut VaimHasher) -> i32;
        pub fn vaim_hasher_set_counter_at(hasher: *mut VaimHasher, offset: u32);
        pub fn vaim_hasher_free(hasher: *mut VaimHasher);
        pub fn vaim_hasher_set_stop(hasher: *mut VaimHasher, stop: i32);
        pub fn vaim_hasher_prepare(hasher: *mut VaimHasher, block: *const u8, len: usize) -> i32;
        pub fn vaim_hasher_hash_one(hasher: *mut VaimHasher, nonce: u32, out: *mut u8);
        pub fn vaim_hasher_batch(
            hasher: *mut VaimHasher,
            start_nonce: u64,
            count: u32,
            target: *const u8,
            on_share: extern "C" fn(u32, *const u8, *mut c_void),
            user: *mut c_void,
            shares_out: *mut u32,
        ) -> u32;
    }

    // SAFETY: these symbols are defined in native/hash_abi.cpp and the OpenCL
    // bridge. Callers pass a live hasher or an opened slot, and buffers whose
    // sizes match these declarations.
    #[cfg(feature = "opencl")]
    extern "C" {
        pub fn vaim_hasher_export_job(
            hasher: *mut VaimHasher,
            block: *mut u8,
            key: *mut u8,
            counter_at: *mut u32,
        ) -> i32;
        pub fn vaim_gpu_set_enabled(on: i32);
        pub fn vaim_gpu_set_platform(name: *const std::ffi::c_char);
        pub fn vaim_gpu_check_message(out: *mut u8, len: usize) -> i32;
        pub fn vaim_gpu_list(lines: *mut u8, len: usize) -> i32;
        pub fn vaim_gpu_open(indexes: *const u32, count: u32, lines: *mut u8, len: usize) -> i32;
        pub fn vaim_gpu_set_job(
            slot: i32,
            block: *const u8,
            key: *const u8,
            counter_at: u32,
            target_limb: u64,
        ) -> i32;
        pub fn vaim_gpu_step(slot: i32) -> u32;
        pub fn vaim_gpu_batch(
            slot: i32,
            start_nonce: u64,
            count: u32,
            on_share: extern "C" fn(u32, *mut c_void),
            share_user: *mut c_void,
            stop: extern "C" fn(*mut c_void) -> i32,
            stop_user: *mut c_void,
            done_out: *mut u32,
            shares_out: *mut u32,
        ) -> i32;
    }
}

#[cfg(test)]
mod tune_margin {
    use super::{choose_cluster, ClusterMode, ClusterPace};

    fn pick(stock: Option<f64>, lanes: Option<f64>, single: Option<f64>) -> super::ClusterPick {
        choose_cluster(
            "0",
            &ClusterPace {
                stock_mhs: stock,
                lanes_mhs: lanes,
                single_mhs: single,
            },
            false,
        )
    }

    #[test]
    fn tune_margin_half_a_percent_replaces_the_pick() {
        let stock = 80.0;
        let ahead = stock * 1.005;
        let lanes = pick(Some(stock), Some(ahead), Some(stock));
        assert_eq!(lanes.mode, ClusterMode::Lanes);
        assert!(lanes.line.contains("mode=lanes"), "{}", lanes.line);
        let single = pick(Some(stock), Some(stock), Some(ahead));
        assert_eq!(single.mode, ClusterMode::Single);
        assert!(single.line.contains("mode=single"), "{}", single.line);
    }

    #[test]
    fn tune_margin_under_half_a_percent_keeps_the_pick() {
        let stock = 80.0;
        let ahead = stock * 1.004;
        let got = pick(Some(stock), Some(ahead), Some(ahead));
        assert_eq!(got.mode, ClusterMode::Stock);
        assert!(got.line.contains("mode=stock"), "{}", got.line);
    }

    #[test]
    fn tune_margin_zero_baseline_needs_a_real_rate() {
        let got = pick(Some(0.0), Some(0.0), Some(1.0));
        assert_eq!(got.mode, ClusterMode::Single);
        let got = pick(None, Some(0.0), None);
        assert_eq!(got.mode, ClusterMode::Stock);
        let got = pick(None, Some(0.2), None);
        assert_eq!(got.mode, ClusterMode::Lanes);
        let got = pick(Some(10.0), None, None);
        assert_eq!(got.mode, ClusterMode::Stock);
    }
}

#[cfg(test)]
mod ffi_panic {
    use super::{digest_share_thunk, probe_block, DigestShare, Hasher};

    #[test]
    fn digest_share_thunk_delivers_the_share() {
        let mut hasher = Hasher::new().expect("hasher");
        let hash = [9u8; 32];
        let mut got = None;
        let mut callback = |nonce: u32, bytes: &[u8; 32]| {
            got = Some((nonce, *bytes));
        };
        let mut ctx = DigestShare {
            callback: &mut callback,
            hasher: hasher.as_ptr(),
        };
        digest_share_thunk(
            11,
            hash.as_ptr(),
            &mut ctx as *mut DigestShare as *mut std::ffi::c_void,
        );
        assert_eq!(got, Some((11, hash)));
        hasher.prepare(&probe_block()).expect("prepare");
        let batch = hasher.batch(0, 4, &[0xff; 32], &mut |_nonce, _hash| {});
        assert_eq!(batch.hashes, 4, "a delivered share does not stop the batch");
    }

    #[test]
    fn digest_share_thunk_panic_stops_the_batch() {
        let mut hasher = Hasher::new().expect("hasher");
        hasher.prepare(&probe_block()).expect("prepare");
        let mut callback = |_nonce: u32, _hash: &[u8; 32]| {
            panic!("share callback");
        };
        let mut ctx = DigestShare {
            callback: &mut callback,
            hasher: hasher.as_ptr(),
        };
        digest_share_thunk(
            7,
            std::ptr::null(),
            &mut ctx as *mut DigestShare as *mut std::ffi::c_void,
        );
        let batch = hasher.batch(0, 128, &[0xff; 32], &mut |_nonce, _hash| {});
        assert!(
            batch.hashes < 128,
            "a panicked share should stop the batch, hashed {}",
            batch.hashes
        );
    }

    #[cfg(feature = "opencl")]
    #[test]
    fn gpu_job_share_thunk_panic_skips_later_shares() {
        let job = crate::job::Job::default();
        let live = || 1u64;
        let mut calls = 0u32;
        let mut on_share = |_job: &crate::job::Job, _nonce: u32, _hash: Option<&[u8; 32]>| {
            calls += 1;
            panic!("gpu share callback");
        };
        let mut ctx = super::GpuJobShare {
            generation: 1,
            live: &live,
            job: &job,
            on_share: &mut on_share,
            shares: 0,
            stop: false,
        };
        let user = &mut ctx as *mut super::GpuJobShare as *mut std::ffi::c_void;
        super::gpu_job_share_thunk(4, user);
        let shares_after_panic = ctx.shares;
        let stopped = super::gpu_job_stop_thunk(user);
        super::gpu_job_share_thunk(5, user);
        let shares_after_second = ctx.shares;
        assert_eq!(calls, 1, "a panicked share should skip later shares");
        assert_eq!(shares_after_panic, 0);
        assert_eq!(shares_after_second, 0);
        assert_eq!(stopped, 1);
    }
}
