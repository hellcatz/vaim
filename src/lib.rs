// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! VerusHash miner. Every job is hashed and submitted as VerusHash 2.3.
//!
//! The pool session and nonce layout live in Rust. Hashing stays in the C++
//! implementation under `native/`. A solution version below 9 disables that
//! pool. The miner switches to the next enabled pool, and it stops when no
//! enabled pool remains. A newer version is hashed and submitted as the pool
//! sent it.
//! A launch with no device flag and no `--cpu` or `-t` uses every CPU.
//! CPU workers pin one thread to each physical core first, then SMT siblings,
//! fastest first. Using every core logs a note.
//! More workers than cores logs a warning and still runs. Each pinned worker
//! sizes its lane count from 80% of that core's share of the L2 and how many
//! workers share it, rounded to the nearest multiple of 8 and clamped to
//! 8..=64. `--lanes-width N` uses N for every CPU worker.
//! `--mode portable` hashes one nonce at a time with the portable implementation.
//! `--mode stock` runs the vendored VerusHash groups of nonces on the AES path.
//! `--mode lanes` runs several nonces at once.
//! `--mode single` hashes one nonce at a time on vaim's AES path.
//! With no `--mode`, startup times stock, lanes, and single together on every
//! core of a shared L2 cluster, and on one core of any other cluster. A build
//! with AES and without lanes still times stock and single.
//! A build without AES keeps stock. Each counted sample runs until one million
//! nonces and half a second, and stops at two seconds. Two rounds time every
//! mode. The miner starts from stock. Lanes replaces that pick when it is at
//! least 0.5% faster, then single replaces the pick when it is at least 0.5%
//! faster than the current pick. A skipped check keeps `stock`.
//! Matching picks in `vaim-tune.txt` beside the binary are reused without
//! measuring. `--retune` measures again. A set `--mode` is kept and does not
//! change that file. `--lanes-width` does not write that file. It is ignored
//! with `--mode single`.
//! `--cpu` and `-t` set the CPU worker count. `--gpu` selects 0-based devices
//! and, without a CPU count, leaves the CPU idle.
//! With no pool URL the miner uses `na.luckpool.net`, `eu.luckpool.net`, and
//! `ap.luckpool.net` on SSL port 3958, then `pool.verus.io` on SSL port 19999.
//! With no wallet it mines to the Verus Coin Foundation and logs a warning.
//! OpenCL is compiled in with `--features opencl`. Without that feature a
//! device request fails, and the binary has no OpenCL code.
//! A device that cannot be opened logs a warning and is skipped. The miner
//! stops, and does not hash on the CPU, only when none of the requested
//! devices open, including when CPU workers were also requested.
//! `--clean-on-prevhash` takes a job only when the previous block hash changes.
//! Any other job is a pool ping and does not change the work in progress.
//! The control socket is off unless `-b` or `api-bind` sets an address.
//! A loopback bind accepts every local connection unless `--api-allow` names hosts.
//! `127.0.0.1` allows any local user on this machine. There is no password, so
//! any local process can connect. A non-loopback bind is refused when that list
//! is empty.
//! Linux polls CPU and GPU temperatures, fans, and power off the hash threads.
//! `--max-cpu-temp` and `--max-gpu-temp` pause the hot workers until the sensor
//! falls below the limit by `--temp-resume-margin`. The `sensors` command
//! prints that snapshot as JSON. `pause` and `resume` hold workers without
//! dropping the pool.
//! `vaim --solver` reads jobs on stdin and writes candidate shares on stdout.

mod affinity;
mod completions;
mod control;
mod hash;
mod help;
mod interrupt;
mod job;
pub(crate) mod log;
mod miner;
#[cfg(feature = "opencl")]
mod opencl_pick;
mod priority;
mod socks;
mod solver;
mod state;
mod stratum;
pub mod telemetry;
mod tune;

pub use log::error;
pub use log::split_error;

/// Publish the rusticl driver list before any worker exists.
/// A value already in the environment is left alone. Later OpenCL setup
/// must not call setenv, because that races with getenv.
#[cfg(all(unix, feature = "opencl"))]
fn ensure_rusticl_enable() {
    if std::env::var_os("RUSTICL_ENABLE").is_some() {
        return;
    }
    // SAFETY: vaim_default_rusticl_enable returns a process-lifetime C string.
    // set_var runs on the thread that entered run, before workers exist, and
    // it is the only set_var in the process. Rust 1.87 marks set_var unsafe
    // because a later call would race with getenv.
    let value = unsafe { std::ffi::CStr::from_ptr(opencl_pick::vaim_default_rusticl_enable()) };
    let text = value
        .to_str()
        .unwrap_or(opencl_pick::RUSTICL_ENABLE_DEFAULT);
    unsafe {
        std::env::set_var("RUSTICL_ENABLE", text);
    }
}

pub fn run() -> Result<(), String> {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    if completions::requested(&args) {
        return completions::run(&args);
    }
    #[cfg(all(unix, feature = "opencl"))]
    ensure_rusticl_enable();
    log::anchor();
    log::configure(&args);
    if let Some(index) = args.iter().position(|arg| arg == "--solver") {
        args.remove(index);
        solver::run_args(args)
    } else {
        miner::run_args(args)
    }
}

#[cfg(test)]
mod notices_text {
    use std::path::PathBuf;

    fn read_repo(name: &str) -> String {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(name);
        std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("reading {}: {err}", path.display()))
    }

    #[test]
    fn third_party_notices_follow_the_cleanup() {
        let text = read_repo("THIRD_PARTY_NOTICES");
        assert!(text.contains("Third-Party Code Built Into vaim"));
        assert!(text.contains("Rust Crates"));
        assert!(text.contains("Shipped Runtime Libraries (Windows)"));
        assert!(text.contains("Source Availability (GPLv3 Section 6(d) / Release Source)"));
        assert!(text.contains(
            "binary package gcc-mingw-w64-x86-64-posix-runtime version 13.2.0-6ubuntu1+26.1"
        ));
        assert!(text.contains("zmij 1.0.23: Copyright (c) David Tolnay. MIT."));
        assert!(text.contains("rustls-webpki 0.103.17: Copyright 2015 Brian Smith. ISC."));
        assert!(text.contains("Mathias Panzenb\u{00f6}ck"));
        assert!(!text.contains("128 lanes"));
        assert!(!text.contains("Unicode replacement character"));
        assert!(text.contains(
            "Permission is hereby granted, free of charge, to any person obtaining a copy"
        ));
        assert!(text.contains("GNU LESSER GENERAL PUBLIC LICENSE"));
        let header = read_repo("native/crypto/portable_endian.h");
        assert!(
            header.contains("Panzenb\u{00f6}ck"),
            "the portable_endian.h author name should use o-umlaut"
        );
        assert!(
            !header.contains('\u{FFFD}'),
            "the portable_endian.h author name should not use the replacement character"
        );
    }
}
