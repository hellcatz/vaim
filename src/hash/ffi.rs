// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! C declarations for the hasher in `native/hash_abi.cpp`.

use std::ffi::c_void;

#[repr(C)]
pub struct VaimHasher {
    _private: [u8; 0],
}

pub type SingleBatchFn = unsafe extern "C" fn(*const c_void) -> u32;
pub type SingleAcceptFn = unsafe extern "C" fn(*const c_void) -> i32;

// SAFETY: these symbols are defined in native/hash_abi.cpp. Callers pass
// a live hasher and buffers whose sizes match these declarations.
extern "C" {
    pub fn vaim_hash_init();
    pub fn vaim_hash_set_portable(on: i32);
    pub fn vaim_cpu_optimized() -> i32;
    pub fn vaim_hasher_new() -> *mut VaimHasher;
    pub fn vaim_hasher_set_mode(hasher: *mut VaimHasher, shape: i32, batch: Option<SingleBatchFn>);
    pub fn vaim_hasher_check_single(hasher: *mut VaimHasher, accept: SingleAcceptFn) -> i32;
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

#[cfg(vaim_has_aes)]
extern "C" {
    pub fn vaim_single_batch(job: *const c_void) -> u32;
}

#[cfg(all(target_arch = "aarch64", vaim_has_aes))]
extern "C" {
    pub fn vaim_a53_batch(job: *const c_void) -> u32;
    pub fn vaim_a72_batch(job: *const c_void) -> u32;
    pub fn vaim_a53_accept(job: *const c_void) -> i32;
    pub fn vaim_a72_accept(job: *const c_void) -> i32;
}

// SAFETY: these symbols are defined in native/hash_abi.cpp and the OpenCL
// bridge. Callers pass a live hasher or an opened slot, and buffers whose
// sizes match these declarations.
#[cfg(feature = "opencl")]
#[repr(C)]
pub struct VaimGpuOpenOpts {
    pub platform: *const std::ffi::c_char,
    pub mode: *const std::ffi::c_char,
    pub bench: i32,
    pub batch: u32,
    pub device_modes: *const i32,
    pub device_mode_count: u32,
}

#[cfg(feature = "opencl")]
extern "C" {
    pub fn vaim_hasher_export_job(
        hasher: *mut VaimHasher,
        block: *mut u8,
        key: *mut u8,
        counter_at: *mut u32,
    ) -> i32;
    pub fn vaim_gpu_set_enabled(on: i32);
    pub fn vaim_gpu_tune_result(
        slot: i32,
        mode_out: *mut i32,
        rates: *mut f64,
        rate_n: i32,
        measured: *mut i32,
        platform: *mut u8,
        platform_len: usize,
    ) -> i32;
    pub fn vaim_gpu_check_message(out: *mut u8, len: usize) -> i32;
    pub fn vaim_gpu_list(platform: *const std::ffi::c_char, lines: *mut u8, len: usize) -> i32;
    pub fn vaim_gpu_open(
        opts: *const VaimGpuOpenOpts,
        indexes: *const u32,
        count: u32,
        lines: *mut u8,
        len: usize,
    ) -> i32;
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
