// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Pin each CPU worker to one logical CPU. The order takes one thread from
//! each physical core first, fastest cores first, then appends SMT siblings
//! in that same order.
//!
//! A count that uses every allowed core is an info note. A count above that
//! is a warning the caller logs while still starting the requested workers.
//! A pinned worker's lane count is 80% of that core's L2 share, divided by
//! the bytes one lane keeps hot, rounded to the nearest multiple of 8, and
//! clamped to 8..=64.

use crate::error::{Error, ErrorKind};

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "windows")]
mod windows;

fn pin_err(message: impl Into<String>) -> Error {
    Error::bare(ErrorKind::Internal, message)
}

/// One logical CPU the process is allowed to run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Core {
    pub id: usize,
    capacity: u64,
    max_khz: u64,
    /// ARM `CPU part`, or 0 when the platform has none.
    part: u32,
    part_rank: u64,
    /// Windows processor group. Linux leaves this at 0.
    group: u16,
    /// Bit inside that group's affinity mask.
    bit: u8,
    /// Lowest logical CPU id on this physical core. Equals `id` when the
    /// platform reports no siblings.
    phys: usize,
}

/// Cores that share an L2, or the same CPU part, or the same capacity.
/// The sample core is the first one in pin order. `width` is that worker's
/// lanes width. `None` leaves detection to the hasher.
#[derive(Clone, Debug)]
pub struct CoreCluster {
    pub ids: Vec<usize>,
    pub sample: Core,
    pub width: Option<u32>,
    pub part: u32,
}

impl Core {
    /// ARM `CPU part`, or 0 when the platform has none.
    pub fn part(self) -> u32 {
        self.part
    }
}

/// What to log when the worker count meets or passes the allowed cores.
#[derive(Debug)]
pub enum LoadNote {
    Info(String),
    Warn(String),
}

pub fn load_note(workers: usize, cores: usize) -> Option<LoadNote> {
    if cores == 0 || workers < cores {
        None
    } else if workers == cores {
        Some(LoadNote::Info(format!(
            "CPU workers use every core workers={workers} cores={cores}"
        )))
    } else {
        Some(LoadNote::Warn(format!(
            "CPU workers exceed available cores workers={workers} cores={cores}"
        )))
    }
}

/// One logical CPU from each physical core, fastest first, then the SMT
/// siblings in that same core order. Capacity wins, then the maximum
/// frequency, then the ARM part rank, then the CPU id. A missing frequency
/// on any core is ignored so a core with no cpufreq file does not sort as
/// slower than one that has a file.
pub fn rank_cores(mut cores: Vec<Core>) -> Vec<Core> {
    if cores.iter().any(|core| core.max_khz == 0) {
        for core in &mut cores {
            core.max_khz = 0;
        }
    }
    cores.sort_by(|left, right| left.phys.cmp(&right.phys).then(left.id.cmp(&right.id)));
    let mut groups: Vec<Vec<Core>> = Vec::new();
    for core in cores {
        if let Some(group) = groups.last_mut() {
            if group[0].phys == core.phys {
                group.push(core);
                continue;
            }
        }
        groups.push(vec![core]);
    }
    groups.sort_by(|left, right| cmp_core(&left[0], &right[0]));
    let mut ranked = Vec::new();
    for group in &groups {
        ranked.push(group[0]);
    }
    for group in &groups {
        ranked.extend(group.iter().skip(1).copied());
    }
    ranked
}

fn cmp_core(left: &Core, right: &Core) -> std::cmp::Ordering {
    right
        .capacity
        .cmp(&left.capacity)
        .then(right.max_khz.cmp(&left.max_khz))
        .then(right.part_rank.cmp(&left.part_rank))
        .then(left.id.cmp(&right.id))
}

pub fn ranked_cores() -> Vec<Core> {
    rank_cores(detect_cores())
}

/// Worker 0 takes the fastest core. Extra workers past the last core share
/// cores from the front of the list again.
pub fn pin_assignment(order: &[Core], workers: usize) -> Vec<Core> {
    if order.is_empty() || workers == 0 {
        return Vec::new();
    }
    (0..workers)
        .map(|index| order[index % order.len()])
        .collect()
}

pub fn format_pin(assignment: &[Core]) -> String {
    let ids = assignment
        .iter()
        .map(|core| core.id.to_string())
        .collect::<Vec<_>>()
        .join(",");
    format!("CPU pin order={ids}")
}

/// One width per pinned worker. `None` leaves the process-wide lanes width
/// in place. Linux tries the cache directory, then a known board whose
/// kernel does not publish one. Windows reads the processor cache list.
pub fn lanes_widths(assignment: &[Core]) -> Vec<Option<u32>> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        lanes_widths_from(assignment, l2_of)
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        vec![None; assignment.len()]
    }
}

/// Worker order, matching `CPU pin order=`. An unknown cache is `auto`.
pub fn format_widths(widths: &[Option<u32>]) -> String {
    let order = widths
        .iter()
        .map(|width| match width {
            Some(width) => width.to_string(),
            None => "auto".to_string(),
        })
        .collect::<Vec<_>>()
        .join(",");
    format!("CPU lanes width order={order}")
}

/// Group pinned workers. Shared L2 wins, then CPU part, then capacity.
/// A private L2 does not split cores that still match on part or capacity.
pub fn worker_clusters(assignment: &[Core]) -> Vec<CoreCluster> {
    if assignment.is_empty() {
        return Vec::new();
    }
    let widths = lanes_widths(assignment);
    let keys = cluster_keys(assignment);
    let mut clusters: Vec<(ClusterKey, CoreCluster)> = Vec::new();
    for (index, core) in assignment.iter().copied().enumerate() {
        let key = keys[index].clone();
        if let Some((_, cluster)) = clusters.iter_mut().find(|(have, _)| *have == key) {
            if !cluster.ids.contains(&core.id) {
                cluster.ids.push(core.id);
            }
            continue;
        }
        clusters.push((
            key,
            CoreCluster {
                ids: vec![core.id],
                sample: core,
                width: widths.get(index).copied().flatten(),
                part: core.part,
            },
        ));
    }
    clusters.into_iter().map(|(_, cluster)| cluster).collect()
}

/// Cores timed together for one cluster. A shared L2 times every assigned
/// core in that cluster. A private L2, or a part or capacity cluster, times
/// the sample core only.
pub fn probe_cores(cluster: &CoreCluster, assignment: &[Core]) -> Vec<Core> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        if shared_l2_cluster(&cluster.ids) {
            let mut cores: Vec<Core> = Vec::new();
            for id in &cluster.ids {
                if cores.iter().any(|core| core.id == *id) {
                    continue;
                }
                if let Some(core) = assignment.iter().copied().find(|core| core.id == *id) {
                    cores.push(core);
                }
            }
            if !cores.is_empty() {
                return cores;
            }
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = assignment;
    }
    vec![cluster.sample]
}

/// CPU model this process is running on.
/// x86-64 reads the CPUID brand string first. Linux then prefers model name,
/// Hardware, Model, the device-tree model, then unique CPU parts. Windows
/// falls back to `PROCESSOR_IDENTIFIER`. Anything else is `unknown`.
pub fn cpu_model() -> String {
    if let Some(brand) = x86_brand() {
        return brand;
    }
    #[cfg(target_os = "linux")]
    {
        linux::linux_cpu_model()
    }
    #[cfg(target_os = "windows")]
    {
        windows::windows_cpu_model()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        "unknown".to_string()
    }
}

/// Brand string from leaves `0x80000002` through `0x80000004`.
/// `None` when this build is not x86-64, the extended leaves stop early,
/// or the decoded string is empty.
/// `__cpuid` is safe on the current compiler and unsafe on older ones this
/// crate still names in rust-version. The allow covers the safe case.
#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)]
fn x86_brand() -> Option<String> {
    // SAFETY: CPUID leaf 0x80000000 returns the highest extended leaf in
    // eax and does not write memory. The brand leaves are read only after
    // that limit includes 0x80000004.
    let limit = unsafe { core::arch::x86_64::__cpuid(0x8000_0000) };
    if limit.eax < 0x8000_0004 {
        return None;
    }
    let mut bytes = [0u8; 48];
    for (step, leaf) in (0x8000_0002u32..=0x8000_0004).enumerate() {
        // SAFETY: leaf is one of the three brand-string leaves, which the
        // check above showed are present. Each leaf returns 16 data bytes.
        let info = unsafe { core::arch::x86_64::__cpuid(leaf) };
        let words = [info.eax, info.ebx, info.ecx, info.edx];
        for (word_index, word) in words.iter().enumerate() {
            let start = step * 16 + word_index * 4;
            bytes[start..start + 4].copy_from_slice(&word.to_le_bytes());
        }
    }
    let raw = bytes
        .iter()
        .filter(|byte| **byte != 0)
        .copied()
        .collect::<Vec<_>>();
    let text = String::from_utf8_lossy(&raw);
    let collapsed = collapse_ws(text.trim());
    if collapsed.is_empty() {
        None
    } else {
        Some(collapsed)
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn x86_brand() -> Option<String> {
    None
}

#[cfg(target_arch = "x86_64")]
fn collapse_ws(value: &str) -> String {
    let mut out = String::new();
    let mut gap = false;
    for ch in value.chars() {
        if ch.is_whitespace() {
            gap = true;
            continue;
        }
        if gap && !out.is_empty() {
            out.push(' ');
        }
        gap = false;
        out.push(ch);
    }
    out
}

/// Core ids, CPU part, and capacity for each worker cluster.
/// An empty list means the workers are not pinned.
pub fn layout_stamp(clusters: &[CoreCluster]) -> String {
    if clusters.is_empty() {
        return "unpinned".to_string();
    }
    clusters
        .iter()
        .map(|cluster| {
            let ids = cluster
                .ids
                .iter()
                .map(|id| id.to_string())
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{ids}:part={:#x}:cap={}",
                cluster.part, cluster.sample.capacity
            )
        })
        .collect::<Vec<_>>()
        .join("|")
}

fn one_line(value: &str) -> String {
    value.lines().next().unwrap_or("").trim().to_string()
}

/// Run `body` on `core`, then restore this thread's previous affinity.
pub fn on_core<T>(core: Core, body: impl FnOnce() -> T) -> Result<T, Error> {
    #[cfg(target_os = "linux")]
    {
        let saved = linux::linux_allowed()?;
        linux::linux_set_affinity(&[core.id])?;
        let _restore = linux::RestoreLinux { cpus: saved };
        Ok(body())
    }
    #[cfg(target_os = "windows")]
    {
        let saved = windows::windows_pin(core)?;
        let _restore = windows::RestoreWindows { saved };
        Ok(body())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = core;
        Ok(body())
    }
}

pub fn pin_current(core: Core) -> Result<(), Error> {
    #[cfg(target_os = "linux")]
    {
        linux::linux_set_affinity(&[core.id])
    }
    #[cfg(target_os = "windows")]
    {
        windows::windows_pin(core).map(|_| ())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = core;
        Ok(())
    }
}

fn detect_cores() -> Vec<Core> {
    #[cfg(target_os = "linux")]
    {
        linux::linux_cores()
    }
    #[cfg(target_os = "windows")]
    {
        windows::windows_cores()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

#[derive(Clone, PartialEq, Eq)]
enum ClusterKey {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    SharedL2(Vec<usize>),
    Part(u32),
    Capacity(u64),
}

fn plain_key(core: &Core) -> ClusterKey {
    if core.part != 0 {
        ClusterKey::Part(core.part)
    } else {
        ClusterKey::Capacity(core.capacity)
    }
}

fn cluster_keys(assignment: &[Core]) -> Vec<ClusterKey> {
    #[cfg(any(target_os = "linux", target_os = "windows"))]
    {
        assignment
            .iter()
            .map(|core| {
                if let Some(slice) = l2_of(core.id) {
                    if slice.cpus.len() > 1 {
                        let mut cpus = slice.cpus.clone();
                        cpus.sort_unstable();
                        cpus.dedup();
                        return ClusterKey::SharedL2(cpus);
                    }
                }
                plain_key(core)
            })
            .collect()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        assignment.iter().map(plain_key).collect()
    }
}

/// 80% of one sharer's slice of the cache, in nonce-sized steps, rounded to
/// the nearest multiple of 8. One lane keeps 9152 bytes hot. The live count
/// stays inside 8..=64.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn lanes_width(l2_bytes: u64, sharers: usize) -> Option<u32> {
    const NONCE_BYTES: u64 = 9152;
    const MIN_WIDTH: u64 = 8;
    const MAX_WIDTH: u64 = 64;
    if l2_bytes == 0 || sharers == 0 {
        return None;
    }
    let share = l2_bytes / sharers as u64;
    let budget = share.saturating_mul(4) / 5;
    let each = budget / NONCE_BYTES;
    let rounded = each.saturating_add(4) / 8 * 8;
    Some(rounded.clamp(MIN_WIDTH, MAX_WIDTH) as u32)
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[derive(Clone)]
struct L2Slice {
    bytes: u64,
    cpus: Vec<usize>,
}

/// Sharers are our pinned workers whose core is on that cache's CPU list.
/// The same core listed twice, because extra workers wrap, counts twice.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn lanes_widths_from(
    assignment: &[Core],
    mut lookup: impl FnMut(usize) -> Option<L2Slice>,
) -> Vec<Option<u32>> {
    assignment
        .iter()
        .map(|core| {
            let slice = lookup(core.id)?;
            let sharers = assignment
                .iter()
                .filter(|worker| slice.cpus.contains(&worker.id))
                .count();
            lanes_width(slice.bytes, sharers)
        })
        .collect()
}

/// This CPU's level-2 cache. Linux uses sysfs, then a known board. Windows
/// uses the processor cache list.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn l2_of(cpu: usize) -> Option<L2Slice> {
    #[cfg(target_os = "linux")]
    {
        linux::sysfs_l2(cpu).or_else(|| {
            let parts = linux::arm_parts(&linux::read_text("/proc/cpuinfo"));
            linux::cluster_l2(&linux::board_compatible(), cpu, &parts)
        })
    }
    #[cfg(target_os = "windows")]
    {
        windows::windows_l2(cpu)
    }
}

/// True when every id sits on one shared level-2 cache.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn shared_l2_cluster(ids: &[usize]) -> bool {
    if ids.len() < 2 {
        return false;
    }
    let Some(first) = l2_of(ids[0]) else {
        return false;
    };
    if first.cpus.len() <= 1 {
        return false;
    }
    let mut key = first.cpus;
    key.sort_unstable();
    key.dedup();
    ids.iter().skip(1).all(|id| {
        l2_of(*id).is_some_and(|slice| {
            let mut cpus = slice.cpus;
            cpus.sort_unstable();
            cpus.dedup();
            cpus == key
        })
    })
}
