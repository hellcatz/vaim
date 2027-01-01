// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! CPU kernel table and the text that names those kernels.

use std::sync::atomic::{AtomicI8, Ordering};
use std::sync::OnceLock;

use crate::job::BLOCK_SIZE;

use super::{ffi, init, Hasher};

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

pub(super) fn probe_block() -> [u8; BLOCK_SIZE] {
    let mut block = [0u8; BLOCK_SIZE];
    for (i, byte) in block.iter_mut().enumerate() {
        *byte = i.wrapping_mul(17).wrapping_add(3) as u8;
    }
    block
}

/// Self-check results, one slot per mode. The mode index is the slot.
pub const MAX_MODES: usize = 8;
static CHECKS: [AtomicI8; MAX_MODES] = [const { AtomicI8::new(0) }; MAX_MODES];

const NO_PARTS: &[u32] = &[];
#[cfg(all(target_arch = "aarch64", vaim_has_aes))]
const A53_PARTS: &[u32] = &[0xd03];
#[cfg(all(target_arch = "aarch64", vaim_has_aes))]
const A72_PARTS: &[u32] = &[0xd08];

/// Lanes hashes many nonces. Single hashes one nonce, or a pair that still
/// uses the single job. Values match `VaimCpuShape` in `native/hash_abi.cpp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Shape {
    Stock = 0,
    Lanes = 1,
    Single = 2,
}

impl Shape {
    pub(super) fn code(self) -> i32 {
        self as i32
    }
}

pub(super) struct ModeRow {
    name: &'static str,
    shape: Shape,
    /// Exact MIDR parts that take this row and skip the probe.
    parts: &'static [u32],
    batch: Option<ffi::SingleBatchFn>,
    accept: Option<ffi::SingleAcceptFn>,
    /// Help fragment with no period, such as "An A53 core uses a53".
    assign: Option<&'static str>,
}

/// CPU kernels in this binary, in probe order. Stock is first.
/// A new kernel is one row here, its header, and its `.cpp` in `build.rs`.
/// The row names the batch shape, the batch function, and any self-check
/// or cores that skip the probe.
pub(super) fn mode_rows() -> &'static [ModeRow] {
    static TABLE: OnceLock<Vec<ModeRow>> = OnceLock::new();
    TABLE.get_or_init(build_modes)
}

fn build_modes() -> Vec<ModeRow> {
    let mut rows = Vec::new();
    rows.push(ModeRow {
        name: "stock",
        shape: Shape::Stock,
        parts: NO_PARTS,
        batch: None,
        accept: None,
        assign: None,
    });
    if cfg!(vaim_has_lanes) {
        rows.push(ModeRow {
            name: "lanes",
            shape: Shape::Lanes,
            parts: NO_PARTS,
            batch: None,
            accept: None,
            assign: None,
        });
    }
    #[cfg(vaim_has_aes)]
    {
        rows.push(ModeRow {
            name: "single",
            shape: Shape::Single,
            parts: NO_PARTS,
            batch: Some(ffi::vaim_single_batch),
            accept: None,
            assign: None,
        });
    }
    #[cfg(all(target_arch = "aarch64", vaim_has_aes))]
    {
        rows.push(ModeRow {
            name: "a53",
            shape: Shape::Single,
            parts: A53_PARTS,
            batch: Some(ffi::vaim_a53_batch),
            accept: Some(ffi::vaim_a53_accept),
            assign: Some("An A53 core uses a53"),
        });
        rows.push(ModeRow {
            name: "a72",
            shape: Shape::Single,
            parts: A72_PARTS,
            batch: Some(ffi::vaim_a72_batch),
            accept: Some(ffi::vaim_a72_accept),
            assign: Some("An A72 core uses a72"),
        });
    }
    assert!(
        rows.len() <= MAX_MODES,
        "mode table exceeds the check cache"
    );
    rows
}

/// One compiled CPU kernel. The index is its place in the mode table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuMode(pub(super) u8);

impl CpuMode {
    pub fn stock() -> Self {
        Self::from_name("stock").expect("stock")
    }

    pub fn lanes() -> Option<Self> {
        Self::from_name("lanes")
    }

    pub fn from_name(name: &str) -> Option<Self> {
        mode_rows()
            .iter()
            .position(|row| row.name.eq_ignore_ascii_case(name))
            .map(|index| Self(index as u8))
    }

    pub fn from_code(code: u8) -> Option<Self> {
        ((code as usize) < mode_rows().len()).then_some(Self(code))
    }

    pub fn index(self) -> usize {
        self.0 as usize
    }

    pub fn code(self) -> u8 {
        self.0
    }

    pub fn name(self) -> &'static str {
        self.row().name
    }

    pub fn is_stock(self) -> bool {
        self.row().shape == Shape::Stock
    }

    pub fn is_lanes(self) -> bool {
        self.row().shape == Shape::Lanes
    }

    pub fn is_single(self) -> bool {
        self.row().shape == Shape::Single
    }

    /// This row names MIDR parts, so a matching core skips the probe.
    pub fn has_parts(self) -> bool {
        !self.row().parts.is_empty()
    }

    pub(super) fn shape(self) -> Shape {
        self.row().shape
    }

    pub(super) fn batch(self) -> Option<ffi::SingleBatchFn> {
        self.row().batch
    }

    fn accept(self) -> Option<ffi::SingleAcceptFn> {
        self.row().accept
    }

    fn row(self) -> &'static ModeRow {
        &mode_rows()[self.0 as usize]
    }
}

pub fn mode_count() -> usize {
    mode_rows().len()
}

/// `portable` plus each kernel this binary contains.
pub fn mode_choices() -> String {
    let mut names = vec!["portable"];
    names.extend(mode_rows().iter().map(|row| row.name));
    english_or(&names)
}

pub fn mode_words() -> String {
    let mut names = vec!["portable"];
    names.extend(mode_rows().iter().map(|row| row.name));
    names.join(" ")
}

pub fn mode_help() -> String {
    let mut text = format!("{}. An unset mode times each core cluster.", mode_choices());
    let assigned: Vec<&str> = mode_rows().iter().filter_map(|row| row.assign).collect();
    if !assigned.is_empty() {
        text.push(' ');
        text.push_str(&assigned.join(" and "));
        text.push('.');
    }
    text
}

pub fn lanes_width_help() -> String {
    let mut names: Vec<&str> = mode_rows()
        .iter()
        .filter(|row| row.shape == Shape::Single)
        .map(|row| row.name)
        .collect();
    if !names.contains(&"single") {
        names.insert(0, "single");
    }
    format!(
        "Lane count for every CPU worker, from 8 to 64. Does not write vaim-tune.txt. Ignored with --mode {}.",
        english_or(&names)
    )
}

/// Modes that carry a self-check or a core assignment. `none` when this
/// binary only has the plain walks. A tune file records the stamp so a
/// build that gained one of these modes does not reuse an older pick.
pub fn kernels_stamp() -> String {
    let names: Vec<&str> = mode_rows()
        .iter()
        .filter(|row| row.accept.is_some() || !row.parts.is_empty())
        .map(|row| row.name)
        .collect();
    if names.is_empty() {
        "none".to_string()
    } else {
        names.join(",")
    }
}

fn english_or(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => (*one).to_string(),
        [first, second] => format!("{first} or {second}"),
        _ => {
            let (last, rest) = names.split_last().unwrap();
            format!("{}, or {last}", rest.join(", "))
        }
    }
}

/// True when this mode can run. A mode with no self-check is ready.
/// A mode with a check runs it once. A mismatch is logged by the kernel.
pub fn kernel_ready(mode: CpuMode) -> bool {
    let Some(accept) = mode.accept() else {
        return true;
    };
    let slot = mode.index();
    if slot >= MAX_MODES {
        return false;
    }
    match CHECKS[slot].load(Ordering::Acquire) {
        1 => return true,
        -1 => return false,
        _ => {}
    }
    let ok = run_kernel_check(accept);
    CHECKS[slot].store(if ok { 1 } else { -1 }, Ordering::Release);
    ok
}

fn run_kernel_check(accept: ffi::SingleAcceptFn) -> bool {
    let mut hasher = match Hasher::new() {
        Ok(hasher) => hasher,
        Err(_) => return false,
    };
    if hasher.prepare(&probe_block()).is_err() {
        return false;
    }
    // SAFETY: hasher.ptr is the live hasher from new. The check hashes two
    // nonces on that key and restores it. Drop has not run.
    unsafe { ffi::vaim_hasher_check_single(hasher.ptr, accept) == 1 }
}

/// Every compiled mode, in table order.
pub fn all_modes() -> Vec<CpuMode> {
    mode_rows()
        .iter()
        .enumerate()
        .map(|(index, _)| CpuMode(index as u8))
        .collect()
}

/// A kernel written for this exact core. The first matching part wins.
pub fn assigned_kernel(part: u32) -> Option<CpuMode> {
    mode_rows()
        .iter()
        .position(|row| row.parts.contains(&part))
        .map(|index| CpuMode(index as u8))
}
