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
//! fastest first. `--cpu 0` turns the CPU off. With the CPU off and no GPU
//! selected, the miner stops. The maximum is twice the allowed core count,
//! and a higher count is an error. Using every core logs a note. A count
//! above the core count, up to that maximum, logs a warning and still runs.
//! Each pinned worker sizes its lane count from 80% of that core's share of the L2 and how many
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
//! change the CPU records. `--lanes-width` does not write that file. It is
//! ignored with `--mode single`.
//! GPU picks live in the same file, one per PCI device. An unset OpenCL mode
//! reuses a matching GPU and measures the rest. `--retune` measures those GPUs
//! again. A set `--opencl-mode` or `VAIM_OPENCL_MODE` is kept and does not
//! change the GPU records.
//! `--cpu` with no count uses every core. `-t` sets the same count. 0 turns the CPU off.
//! `--gpu` with no list opens every device, up to 8. A list selects 0-based
//! devices and, without a CPU count, leaves the CPU idle.
//! `--opencl-mode` selects single, lanes, or sparse for every GPU.
//! With no mode, each GPU is timed and the fastest kernel is saved.
//! A kernel that cannot launch uses single when single matches the CPU.
//! `--opencl-bench` times each kernel that matched the CPU when a mode was set.
//! `--opencl-batch` caps one GPU launch at a power of two from 65536 to 2097152 nonces.
//! `VAIM_OPENCL_MODE` selects one kernel for every GPU when the flag and the config key are absent.
//! `VAIM_OPENCL_BENCH` and `VAIM_OPENCL_BATCH` apply when those flags are absent.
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
//! A loopback bind with no list accepts local reads and does not change the miner.
//! A bare address or `W:` on `--api-allow` may quit, seturl, switchpool, pause, and resume.
//! `R:` may only read. A non-loopback bind is refused when that list is empty.
//! Linux polls CPU and GPU temperatures, fans, and power off the hash threads.
//! `--max-cpu-temp` and `--max-gpu-temp` pause the hot workers until the sensor
//! falls below the limit by `--temp-resume-margin`. The `sensors` command
//! prints that snapshot as JSON. `pause` and `resume` hold workers without
//! dropping the pool.
//! `vaim --solver` reads jobs on stdin and writes candidate shares on stdout.

mod affinity;
mod completions;
mod config;
mod control;
mod error;
mod hash;
mod help;
mod interrupt;
mod job;
pub(crate) mod log;
mod miner;
#[cfg(feature = "opencl")]
mod opencl_pick;
mod priority;
mod probe;
mod sensors;
mod session;
mod socks;
mod solver;
mod state;
mod stratum;
pub mod telemetry;
mod tls;
mod tune;

pub use config::{
    config_redirect_stays_on_host, load_config_json, reject_config_userinfo, LoadedConfig,
};
pub use control::{control_pool_fields, parse_allow, scrub_control_field, writes_allowed};
pub use error::Error;
pub use job::{parsed_solution_hex, splice_solution};
pub use log::error;
pub use session::{SentSolutions, ShareQueue, SENT_SOLUTION_CAP, SHARE_QUEUE_CAP};
pub use stratum::{
    classify_share_target, hash_meets_nbits, redirect_address_allowed, REDIRECT_HOP_CAP,
};

/// Publish the rusticl driver list before any worker exists.
/// A value already in the environment is left alone. Later OpenCL setup
/// must not call setenv, because that races with getenv.
#[cfg(all(unix, feature = "opencl"))]
fn ensure_rusticl_enable() {
    if std::env::var_os("RUSTICL_ENABLE").is_some() {
        return;
    }
    // SAFETY: set_var runs on the thread that entered run, before workers
    // exist, and it is the only set_var in the process. Rust 1.87 marks
    // set_var unsafe because a later call would race with getenv.
    unsafe {
        std::env::set_var("RUSTICL_ENABLE", opencl_pick::RUSTICL_ENABLE_DEFAULT);
    }
}

pub fn run() -> Result<(), Error> {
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
