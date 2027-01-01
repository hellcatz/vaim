// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! OpenCL device list and one GPU hash round.

use std::time::Instant;

use crate::error::{Error, ErrorKind};
use crate::job::Job;

use super::{
    claim_window, empty_batch, ffi, init, note_progress, prepare_job, release_window, Batch,
    Hasher, LockCursor, OnShare,
};

/// One row from the OpenCL device list.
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

fn target_limb(target: &[u8; 32]) -> u64 {
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&target[24..32]);
    u64::from_le_bytes(bytes)
}

// VAIM_OPENCL_LIST_BYTES from native/opencl_hash.h, written by build.rs.
include!(concat!(env!("OUT_DIR"), "/opencl_list.rs"));

/// List OpenCL devices without opening one.
pub fn list_devices(platform: Option<&str>) -> Result<Vec<OpenClDevice>, Error> {
    init();
    let platform_c = c_text(platform);
    // SAFETY: vaim_gpu_set_enabled takes no pointer.
    unsafe { ffi::vaim_gpu_set_enabled(1) };
    let mut buf = vec![0u8; OPENCL_LIST_BYTES];
    // SAFETY: platform_c is a nul-terminated string and stays alive for the call.
    // Empty means automatic platform selection. buf is a writable OPENCL_LIST_BYTES
    // vec that stays alive for the call.
    let count = unsafe { ffi::vaim_gpu_list(platform_c.as_ptr(), buf.as_mut_ptr(), buf.len()) };
    if count < 0 {
        return Err(opencl_list_error());
    }
    Ok(parse_opencl_list(&c_buf_string(&buf)))
}

/// Open the requested GPUs. An empty list opens every listed device, up to 8.
/// Devices that fail the limb check are left out.
/// `device_modes[i]` is the saved kernel for listed device `i`. `-1` measures it.
/// An empty slice measures every device.
pub fn open_gpus(
    indexes: &[u32],
    platform: Option<&str>,
    mode: Option<&str>,
    bench: bool,
    batch: u32,
    device_modes: &[i32],
) -> Result<Vec<OpenClDevice>, Error> {
    let platform_c = c_text(platform);
    let mode_c = c_text(mode);
    // A negative bench leaves VAIM_OPENCL_BENCH in charge. False is that default.
    let bench_flag = if bench { 1 } else { -1 };
    Ok(parse_opencl_list(&gpu_lines(
        indexes,
        &platform_c,
        &mode_c,
        bench_flag,
        batch,
        device_modes,
    )?)
    .into_iter()
    .filter(|device| device.slot.is_some())
    .collect())
}

fn c_text(text: Option<&str>) -> std::ffi::CString {
    let text = text.unwrap_or("");
    std::ffi::CString::new(text).unwrap_or_else(|_| std::ffi::CString::new("").unwrap())
}

/// Auto-tune choice for an opened slot. `None` when an explicit mode chose it.
pub struct GpuTune {
    /// 0 single, 1 lanes, 2 sparse.
    pub mode: i32,
    pub measured: bool,
    /// single, lanes, sparse. Zero was not timed.
    pub rates: [f64; 3],
    pub platform: String,
}

pub fn gpu_tune_result(slot: i32) -> Option<GpuTune> {
    let mut mode = -1i32;
    let mut measured = 0i32;
    let mut rates = [0f64; 3];
    let mut platform = [0u8; 256];
    // SAFETY: rates and platform stay alive for the call. slot is an opened device.
    let ok = unsafe {
        ffi::vaim_gpu_tune_result(
            slot,
            &mut mode,
            rates.as_mut_ptr(),
            3,
            &mut measured,
            platform.as_mut_ptr(),
            platform.len(),
        )
    };
    if ok != 1 {
        return None;
    }
    Some(GpuTune {
        mode,
        measured: measured != 0,
        rates,
        platform: c_buf_string(&platform),
    })
}

fn gpu_lines(
    indexes: &[u32],
    platform: &std::ffi::CString,
    mode: &std::ffi::CString,
    bench: i32,
    batch: u32,
    device_modes: &[i32],
) -> Result<String, Error> {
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
    let (modes_ptr, modes_count) = if device_modes.is_empty() {
        (std::ptr::null(), 0)
    } else {
        let Ok(modes_count) = u32::try_from(device_modes.len()) else {
            return Ok(String::new());
        };
        (device_modes.as_ptr(), modes_count)
    };
    // 0 leaves VAIM_OPENCL_BATCH, which defaults to 131072.
    let opts = ffi::VaimGpuOpenOpts {
        platform: platform.as_ptr(),
        mode: mode.as_ptr(),
        bench,
        batch,
        device_modes: modes_ptr,
        device_mode_count: modes_count,
    };
    // SAFETY: opts stays alive for the call. Its platform and mode pointers
    // address the CStrings passed in, which also stay alive for the call.
    // An empty platform keeps automatic selection. An empty mode keeps
    // VAIM_OPENCL_MODE. device_modes is null, or it points at modes_count
    // values that stay alive for the call. indexes is null, or it points at
    // count elements. buf is a writable OPENCL_LIST_BYTES vec that stays
    // alive for the call. The native open copies what it needs before return.
    let opened = unsafe { ffi::vaim_gpu_open(&opts, ptr, count, buf.as_mut_ptr(), buf.len()) };
    if opened < 0 {
        return Err(opencl_list_error());
    }
    Ok(c_buf_string(&buf))
}

fn opencl_list_error() -> Error {
    let detail = gpu_check_message();
    if detail.is_empty() {
        Error::gpu("OpenCL device list was truncated")
    } else {
        Error::gpu(detail)
    }
}

fn c_buf_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

pub fn gpu_check_message() -> String {
    let mut buf = vec![0u8; 512];
    // SAFETY: buf is a writable 512-byte vec that stays alive for the call.
    unsafe { ffi::vaim_gpu_check_message(buf.as_mut_ptr(), buf.len()) };
    let end = buf.iter().position(|byte| *byte == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).trim().to_string()
}

pub fn gpu_step(slot: i32) -> usize {
    // SAFETY: slot came from an opened device. The call takes no pointer.
    unsafe { ffi::vaim_gpu_step(slot) as usize }
}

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
// call. The callback runs on this thread before the call returns.
extern "C" fn gpu_job_stop_thunk(user: *mut std::ffi::c_void) -> i32 {
    // SAFETY: user is the GpuJobShare passed to vaim_gpu_batch.
    let ctx = unsafe { &mut *(user as *mut GpuJobShare) };
    // A panic must not unwind into the C batch. Returning 1 stops the launch.
    let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        ctx.stop || (ctx.live)() != ctx.generation
    }));
    match called {
        Ok(stop) => i32::from(stop),
        Err(_) => {
            ctx.stop = true;
            1
        }
    }
}

fn gpu_failure() -> Error {
    let message = gpu_check_message();
    if message.is_empty() {
        Error::bare(ErrorKind::Gpu, "GPU hash failed")
    } else {
        Error::bare(ErrorKind::Gpu, message)
    }
}

/// Inputs for one GPU hash round, including the hasher, job, and cursor borrows.
pub struct GpuRoundArgs<'a> {
    pub slot: i32,
    pub cpu: u32,
    pub workers: u32,
    pub gpus: u32,
    pub work_size: usize,
    pub generation: u64,
    pub live: &'a dyn Fn() -> u64,
    pub target: &'a [u8; 32],
    pub hasher: &'a mut Hasher,
    pub job: &'a mut Job,
    pub cursor: &'a mut LockCursor,
    pub on_share: &'a mut OnShare<'a>,
}

/// One GPU window. The device already passed the limb check. A generation
/// change before the launch hashes nothing and keeps the counter. Hits from
/// a launch that was already running are dropped when the generation moved.
///
/// `Err` means the device did not finish the window. `job.offset` stays at
/// the start of that window and `job.hashes` is 0, so a CPU round can hash
/// the same counters.
pub fn mine_round_gpu(round: GpuRoundArgs<'_>) -> Result<Batch, Error> {
    let Some(window) = claim_window(
        round.job,
        round.cpu,
        round.workers,
        round.gpus,
        round.cursor,
        round.work_size,
    ) else {
        return Ok(empty_batch());
    };
    if (round.live)() != round.generation {
        release_window(round.job);
        note_progress(round.cursor, round.job);
        return Ok(empty_batch());
    }
    if let Err(err) = prepare_job(round.hasher, round.job) {
        release_window(round.job);
        return Err(err);
    }
    let mut block = [0u8; 64];
    let mut key = [0u8; 8832];
    let mut counter_at = 0u32;
    // SAFETY: the hasher is live and prepared. block is 64 bytes, key is 8832
    // bytes, and counter_at is a local u32. All stay alive for the call.
    let exported = unsafe {
        ffi::vaim_hasher_export_job(
            round.hasher.as_ptr(),
            block.as_mut_ptr(),
            key.as_mut_ptr(),
            &mut counter_at,
        )
    };
    if exported == 0 {
        release_window(round.job);
        return Err(Error::bare(
            ErrorKind::Internal,
            "Failed to export the hash state",
        ));
    }
    // SAFETY: block and key are the buffers just filled by export. Lengths
    // match the C arrays (64 and 8832). Both stay alive for the call.
    let uploaded = unsafe {
        ffi::vaim_gpu_set_job(
            round.slot,
            block.as_ptr(),
            key.as_ptr(),
            counter_at,
            target_limb(round.target),
        )
    };
    if uploaded == 0 {
        release_window(round.job);
        return Err(gpu_failure());
    }
    let mut done = 0u32;
    let started = Instant::now();
    let shares = {
        let mut share_ctx = GpuJobShare {
            generation: round.generation,
            live: round.live,
            job: round.job,
            on_share: round.on_share,
            shares: 0,
            stop: false,
        };
        // SAFETY: share_ctx lives for the call. Both thunks match the C
        // callbacks and run on this thread before the call returns. done is
        // a local u32. The share-count pointer is null. vaim_gpu_batch
        // accepts that and the share callback already counts hits.
        let Ok(count) = u32::try_from(window.count) else {
            release_window(round.job);
            return Err(Error::bare(ErrorKind::Gpu, "GPU window does not fit"));
        };
        let ran = unsafe {
            ffi::vaim_gpu_batch(
                round.slot,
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
        release_window(round.job);
        return Err(gpu_failure());
    };
    round.job.hashes = u64::from(done);
    note_progress(round.cursor, round.job);
    Ok(Batch {
        hashes: done,
        shares,
        micros,
    })
}
