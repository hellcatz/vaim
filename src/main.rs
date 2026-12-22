// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
#[cfg(target_arch = "x86_64")]
extern "C" {
    fn vaim_cpu_check();
}

fn main() {
    // Pulls native/cpu_level.c into the link. Its constructor already ran
    // before C++ static initialization; this call repeats the same check.
    #[cfg(target_arch = "x86_64")]
    unsafe {
        vaim_cpu_check();
    }
    if let Err(err) = vaim::run() {
        let (component, message) = vaim::split_error(&err);
        vaim::error(component, message);
        std::process::exit(1);
    }
}
