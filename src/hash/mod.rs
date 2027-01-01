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

use std::sync::{Arc, Mutex, Once};
use std::time::Instant;

use crate::error::{Error, ErrorKind};
use crate::job::{self, Job, BLOCK_SIZE};

mod cpu;
mod ffi;
mod modes;
#[cfg(feature = "opencl")]
mod opencl;

pub use cpu::{
    choose_cluster, direct_pick, portable_batch, scale_cpu_step, work_size, ClusterMeter,
    ClusterPace, ClusterPick,
};
pub(crate) use cpu::{PROBE_HASHES, PROBE_MAX, PROBE_MIN};
pub use modes::{
    all_modes, assigned_kernel, kernel_ready, kernels_stamp, lanes_can_run, lanes_width_help,
    mode_choices, mode_count, mode_help, mode_words, set_portable, single_can_run, CpuMode,
    MAX_MODES,
};
#[cfg(feature = "opencl")]
pub use opencl::{
    gpu_check_message, gpu_step, gpu_tune_result, list_devices, mine_round_gpu, open_gpus,
    GpuRoundArgs, OpenClDevice,
};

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
    pub fn new() -> Result<Self, Error> {
        init();
        // SAFETY: this Hasher owns the pointer. Null is checked before it is stored.
        let ptr = unsafe { ffi::vaim_hasher_new() };
        if ptr.is_null() {
            return Err(Error::bare(
                ErrorKind::Internal,
                "Failed to allocate the VerusHash worker",
            ));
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

    /// Select `mode` before the first batch. Lanes is the hasher default.
    /// A single-shaped mode stores its batch function. Portable mode calls
    /// this with stock. Its clhash pointer was chosen earlier, by
    /// `set_portable` before `Hasher::new`.
    pub fn use_mode(&mut self, mode: CpuMode) {
        // SAFETY: self.ptr is the live hasher from new. Drop has not run.
        // The batch function is the one named by this mode's row. Stock and
        // lanes pass none.
        unsafe {
            ffi::vaim_hasher_set_mode(self.ptr, mode.shape().code(), mode.batch());
        }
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

    pub fn prepare(&mut self, block: &[u8; BLOCK_SIZE]) -> Result<(), Error> {
        // SAFETY: self.ptr is the live hasher from new. block is BLOCK_SIZE
        // bytes and stays alive for the call. Drop has not run.
        let ok = unsafe { ffi::vaim_hasher_prepare(self.ptr, block.as_ptr(), block.len()) };
        if ok == 0 {
            Err(Error::bare(
                ErrorKind::Internal,
                "Failed to prepare the hash state",
            ))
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

/// Handle the pool thread uses to stop a worker's current batch.
///
/// This is not `Copy`. The registration guard owns one handle and the
/// registry holds an alias for the same hasher. Unregister that alias
/// before the hasher is freed. `set` writes the hasher's stop flag, and
/// a freed hasher is not null.
pub struct StopFlag {
    ptr: *mut ffi::VaimHasher,
}

// SAFETY: `set` stores into one atomic on the hasher. The owner unregisters
// this handle before `vaim_hasher_free` runs, and `signal_stops` holds the
// same list lock across that store.
unsafe impl Send for StopFlag {}

impl StopFlag {
    fn from_hasher(hasher: &Hasher) -> Self {
        Self {
            ptr: hasher.as_ptr(),
        }
    }

    /// A second handle for the same hasher. Only the registration guard
    /// makes one, so the flag stays non-`Clone` everywhere else.
    fn alias(&self) -> Self {
        Self { ptr: self.ptr }
    }

    pub(crate) fn same_hasher(&self, other: &Self) -> bool {
        self.ptr == other.ptr
    }

    /// # Safety
    /// `ptr` must address a live hasher. The caller holds the registry lock,
    /// or the registration guard has not dropped, so `vaim_hasher_free` has
    /// not run.
    unsafe fn set(&self, stop: bool) {
        // SAFETY: the caller guarantees the hasher is still live.
        // `vaim_hasher_set_stop` stores an atomic.
        unsafe { ffi::vaim_hasher_set_stop(self.ptr, i32::from(stop)) };
    }
}

/// Where a stop handle is recorded. The miner registry is the shared stop
/// list. The solver uses `()` and keeps the handle local.
pub trait StopRegistry {
    fn register_stop(&self, flag: StopFlag);
    fn unregister_stop(&self, flag: &StopFlag);
}

impl StopRegistry for () {
    fn register_stop(&self, _flag: StopFlag) {}

    fn unregister_stop(&self, _flag: &StopFlag) {}
}

/// Store stop on every registered hasher.
///
/// # Safety
/// The caller holds the registry lock for the whole call. Each flag was
/// registered while its hasher was live, and `unregister_stop` removes a
/// flag under that same lock before the hasher is freed.
pub unsafe fn signal_stops(stops: &[StopFlag]) {
    for stop in stops {
        // SAFETY: the caller holds the registry lock. See the function docs.
        unsafe { stop.set(true) };
    }
}

/// Registers a hasher stop flag and removes it on drop.
///
/// Declare the guard after the hasher so drop clears the flag first.
/// The miner path stores one flag here and an alias in the registry, and
/// `set` writes that owned flag directly. The solver path shares a slot
/// with the stdin reader, and `set` takes that slot's lock.
pub struct StopGuard<R: StopRegistry> {
    registry: R,
    flag: StopFlag,
    slot: Option<Arc<Mutex<Option<StopFlag>>>>,
}

/// Solver reader handle. `set` does nothing after the guard drops.
pub struct StopHandle {
    slot: Arc<Mutex<Option<StopFlag>>>,
}

impl<R: StopRegistry> StopGuard<R> {
    /// Register `hasher`. Drop unregisters it.
    pub fn register(registry: R, hasher: &Hasher) -> Self {
        let flag = StopFlag::from_hasher(hasher);
        registry.register_stop(flag.alias());
        Self {
            registry,
            flag,
            slot: None,
        }
    }

    pub fn set(&self, stop: bool) {
        if let Some(slot) = &self.slot {
            let guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(flag) = guard.as_ref() {
                // SAFETY: the slot stays filled until this guard drops, and
                // drop clears it under this lock before the hasher is freed.
                unsafe { flag.set(stop) };
            }
        } else {
            // SAFETY: this flag was taken from a live hasher. Drop
            // unregisters the alias under the registry lock before the
            // hasher is freed, and this owned flag is not used after drop.
            unsafe { self.flag.set(stop) };
        }
    }
}

impl StopGuard<()> {
    /// Local stop for the solver reader. Nothing is registered. Drop
    /// clears the shared slot before the hasher is freed. The reader is
    /// not joined: it blocks on stdin, and a join would keep the process
    /// running.
    pub fn local(hasher: &Hasher) -> (Self, StopHandle) {
        let flag = StopFlag::from_hasher(hasher);
        let slot = Arc::new(Mutex::new(Some(flag.alias())));
        let handle = StopHandle {
            slot: Arc::clone(&slot),
        };
        (
            Self {
                registry: (),
                flag,
                slot: Some(slot),
            },
            handle,
        )
    }
}

impl StopHandle {
    pub fn set(&self, stop: bool) {
        let guard = self
            .slot
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(flag) = guard.as_ref() {
            // SAFETY: the guard clears this slot under the lock before the
            // hasher is freed. A cleared slot is not signaled.
            unsafe { flag.set(stop) };
        }
    }
}

impl<R: StopRegistry> Drop for StopGuard<R> {
    fn drop(&mut self) {
        if let Some(slot) = &self.slot {
            let mut guard = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = None;
        }
        self.registry.unregister_stop(&self.flag);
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

/// Load the job into the native hasher before a full-hash batch.
fn prepare_job(hasher: &mut Hasher, job: &mut Job) -> Result<(), Error> {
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
) -> Result<Batch, Error> {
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

/// Leave the claimed window unhashed so a later round starts at the same counter.
fn release_window(job: &mut Job) {
    job.hashes = 0;
}
