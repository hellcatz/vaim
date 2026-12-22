// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Process interrupt flag. A signal handler may only store it.

use std::sync::atomic::{AtomicBool, Ordering};

static INTERRUPT: AtomicBool = AtomicBool::new(false);

/// Signal handlers may call this. It only stores a relaxed atomic.
pub fn note() {
    INTERRUPT.store(true, Ordering::Relaxed);
}

pub fn requested() -> bool {
    INTERRUPT.load(Ordering::Relaxed)
}

#[no_mangle]
pub extern "C" fn vaim_interrupt_requested() -> i32 {
    if requested() {
        1
    } else {
        0
    }
}
