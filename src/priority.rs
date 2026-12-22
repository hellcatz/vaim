// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Scheduling priority for one CPU hashing thread.
//!
//! Call `apply` on that thread after it starts. On Linux, a process id of 0
//! changes the calling thread, so the pool and control threads stay put.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::log;

/// OS default. No scheduler call.
pub const DEFAULT: u8 = 2;

pub fn apply(level: u8) {
    #[cfg(target_os = "linux")]
    linux(level);
    #[cfg(target_os = "windows")]
    windows(level);
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    other(level);
}

fn notice_once(message: &'static str) {
    static ONCE: AtomicBool = AtomicBool::new(false);
    if ONCE.swap(true, Ordering::Relaxed) {
        return;
    }
    log::warn("hash", message);
}

#[cfg(target_os = "linux")]
fn linux(level: u8) {
    match level {
        0 => linux_idle(),
        1 => linux_nice(10),
        DEFAULT => {}
        3 => linux_raise(-5),
        4 => linux_raise(-10),
        5 => linux_raise(-15),
        _ => {}
    }
}

#[cfg(target_os = "linux")]
fn linux_idle() {
    let param = libc::sched_param { sched_priority: 0 };
    // SAFETY: param is local and stays alive for the call. A process id of 0
    // is this thread. SCHED_IDLE requires sched_priority 0.
    let rc = unsafe { libc::sched_setscheduler(0, libc::SCHED_IDLE, &param) };
    if rc == 0 {
        return;
    }
    if linux_set_nice(19).is_err() {
        notice_once("CPU priority 0 was not applied");
    }
}

#[cfg(target_os = "linux")]
fn linux_nice(nice: i32) {
    if linux_set_nice(nice).is_err() {
        notice_once("CPU priority was not applied");
    }
}

#[cfg(target_os = "linux")]
fn linux_raise(nice: i32) {
    let Err(err) = linux_set_nice(nice) else {
        return;
    };
    let raw = err.raw_os_error();
    if raw == Some(libc::EACCES) || raw == Some(libc::EPERM) {
        notice_once("CPU priority was not raised; CAP_SYS_NICE is required");
    } else {
        notice_once("CPU priority was not raised");
    }
}

#[cfg(target_os = "linux")]
fn linux_set_nice(nice: i32) -> Result<(), std::io::Error> {
    // SAFETY: a process id of 0 is this thread. The nice value is an integer.
    let rc = unsafe { libc::setpriority(libc::PRIO_PROCESS, 0, nice) };
    if rc == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "windows")]
fn windows(level: u8) {
    let priority = match level {
        0 => -15,
        1 => -1,
        DEFAULT => return,
        3 => 1,
        4 => 2,
        5 => 15,
        _ => return,
    };
    if set_thread_priority(priority) {
        return;
    }
    if level == 5 {
        if set_thread_priority(2) {
            notice_once("CPU priority 5 was not applied; thread priority stayed at highest");
        } else {
            notice_once("CPU priority 5 was not applied");
        }
        return;
    }
    notice_once("CPU priority was not applied");
}

#[cfg(target_os = "windows")]
fn set_thread_priority(priority: i32) -> bool {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
    // SAFETY: GetCurrentThread is this thread. The priority is an integer.
    // A zero result leaves the thread unchanged and does not stop the miner.
    unsafe { SetThreadPriority(GetCurrentThread(), priority) != 0 }
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn other(level: u8) {
    if level != DEFAULT {
        notice_once("CPU priority is not set on this system");
    }
}
