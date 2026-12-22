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

#[cfg(target_os = "linux")]
use crate::log;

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

/// Cortex-A53. Only a hint when a cluster could not be measured.
pub fn in_order_part(part: u32) -> bool {
    part == 0xd03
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
        linux_cpu_model()
    }
    #[cfg(target_os = "windows")]
    {
        windows_cpu_model()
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

#[cfg(target_os = "windows")]
fn windows_cpu_model() -> String {
    std::env::var("PROCESSOR_IDENTIFIER")
        .ok()
        .map(|value| one_line(value.trim()))
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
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

#[cfg(target_os = "linux")]
fn linux_cpu_model() -> String {
    let text = read_text("/proc/cpuinfo");
    let mut model_name = None;
    let mut hardware = None;
    let mut model = None;
    let mut parts = Vec::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = one_line(value);
        if value.is_empty() {
            continue;
        }
        match key {
            "model name" if model_name.is_none() => model_name = Some(value),
            "Hardware" if hardware.is_none() => hardware = Some(value),
            "Model" if model.is_none() => model = Some(value),
            "CPU part" => {
                let part = value.to_ascii_lowercase();
                if !parts.contains(&part) {
                    parts.push(part);
                }
            }
            _ => {}
        }
    }
    if let Some(name) = model_name.or(hardware).or(model).or_else(device_tree_model) {
        return name;
    }
    if parts.is_empty() {
        "unknown".to_string()
    } else {
        parts.join(",")
    }
}

#[cfg(target_os = "linux")]
fn device_tree_model() -> Option<String> {
    for path in [
        "/proc/device-tree/model",
        "/sys/firmware/devicetree/base/model",
    ] {
        let line = one_line(&read_text(path).replace('\0', ""));
        if !line.is_empty() {
            return Some(line);
        }
    }
    None
}

/// Run `body` on `core`, then restore this thread's previous affinity.
pub fn on_core<T>(core: Core, body: impl FnOnce() -> T) -> Result<T, String> {
    #[cfg(target_os = "linux")]
    {
        let saved = linux_allowed()?;
        linux_set_affinity(&[core.id])?;
        let _restore = RestoreLinux { cpus: saved };
        Ok(body())
    }
    #[cfg(target_os = "windows")]
    {
        let saved = windows_pin(core)?;
        let _restore = RestoreWindows { saved };
        Ok(body())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = core;
        Ok(body())
    }
}

pub fn pin_current(core: Core) -> Result<(), String> {
    #[cfg(target_os = "linux")]
    {
        linux_set_affinity(&[core.id])
    }
    #[cfg(target_os = "windows")]
    {
        windows_pin(core).map(|_| ())
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        let _ = core;
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn core(id: usize, capacity: u64, max_khz: u64, part: u32, phys: usize) -> Core {
    Core {
        id,
        capacity,
        max_khz,
        part,
        part_rank: part_rank(part),
        group: 0,
        bit: (id % 64) as u8,
        phys,
    }
}

/// `VAIM_CPU_SYSFS` replaces `/sys/devices/system/cpu` so a test can supply
/// an SMT layout. An unset or empty value reads the real sysfs. The process
/// affinity mask is skipped while the override is set, and the online file
/// in that directory is the allowed set.
#[cfg(target_os = "linux")]
fn cpu_sysfs_override() -> Option<String> {
    let value = std::env::var("VAIM_CPU_SYSFS").ok()?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(target_os = "linux")]
fn cpu_fs(suffix: &str) -> String {
    let root = cpu_sysfs_override().unwrap_or_else(|| "/sys/devices/system/cpu".to_string());
    if suffix.is_empty() {
        root
    } else {
        format!("{root}/{suffix}")
    }
}

fn detect_cores() -> Vec<Core> {
    #[cfg(target_os = "linux")]
    {
        linux_cores()
    }
    #[cfg(target_os = "windows")]
    {
        windows_cores()
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        Vec::new()
    }
}

#[cfg(target_os = "linux")]
fn linux_cores() -> Vec<Core> {
    let ids = if cpu_sysfs_override().is_some() {
        parse_cpu_list(&read_text(&cpu_fs("online")))
    } else {
        match linux_allowed() {
            Ok(ids) if !ids.is_empty() => ids,
            _ => parse_cpu_list(&read_text(&cpu_fs("online"))),
        }
    };
    let ids = if ids.is_empty() {
        let count = std::thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1);
        log::info(
            "hash",
            &format!("CPU affinity list is empty, using 0..{count}"),
        );
        (0..count).collect()
    } else {
        ids
    };
    let parts = arm_parts(&read_text("/proc/cpuinfo"));
    let mut cores: Vec<Core> = ids
        .into_iter()
        .map(|id| {
            core(
                id,
                read_u64(&cpu_fs(&format!("cpu{id}/cpu_capacity"))),
                cpu_max_khz(id),
                parts.get(&id).copied().unwrap_or(0),
                id,
            )
        })
        .collect();
    assign_linux_phys(&mut cores);
    cores
}

/// Sibling list wins. A missing list groups by package and core id. A CPU
/// with neither is its own physical core. The key is the lowest allowed id
/// in the group, which is the primary thread.
#[cfg(target_os = "linux")]
fn assign_linux_phys(cores: &mut [Core]) {
    let allowed: std::collections::BTreeSet<usize> = cores.iter().map(|core| core.id).collect();
    let mut phys_of: std::collections::BTreeMap<usize, usize> = std::collections::BTreeMap::new();
    let mut missing = Vec::new();
    for &id in &allowed {
        let text = read_text(&cpu_fs(&format!("cpu{id}/topology/thread_siblings_list")));
        let mut sibs: Vec<usize> = parse_cpu_list(&text)
            .into_iter()
            .filter(|sib| allowed.contains(sib))
            .collect();
        sibs.sort_unstable();
        sibs.dedup();
        if let Some(&key) = sibs.first() {
            phys_of.insert(id, key);
        } else {
            missing.push(id);
        }
    }
    let mut buckets: std::collections::BTreeMap<(u64, u64), Vec<usize>> =
        std::collections::BTreeMap::new();
    for id in missing {
        let pkg = read_u64_opt(&cpu_fs(&format!("cpu{id}/topology/physical_package_id")));
        let core_id = read_u64_opt(&cpu_fs(&format!("cpu{id}/topology/core_id")));
        if let (Some(pkg), Some(core_id)) = (pkg, core_id) {
            buckets.entry((pkg, core_id)).or_default().push(id);
        } else {
            phys_of.insert(id, id);
        }
    }
    for ids in buckets.into_values() {
        let key = ids.iter().copied().min().unwrap_or(0);
        for id in ids {
            phys_of.insert(id, key);
        }
    }
    for core in cores.iter_mut() {
        if let Some(key) = phys_of.get(&core.id) {
            core.phys = *key;
        }
    }
}

#[cfg(target_os = "linux")]
fn cpu_max_khz(id: usize) -> u64 {
    let info = read_u64(&cpu_fs(&format!("cpu{id}/cpufreq/cpuinfo_max_freq")));
    if info > 0 {
        info
    } else {
        read_u64(&cpu_fs(&format!("cpu{id}/cpufreq/scaling_max_freq")))
    }
}

#[cfg(target_os = "linux")]
fn read_text(path: &str) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

#[cfg(target_os = "linux")]
fn read_u64(path: &str) -> u64 {
    read_text(path).trim().parse().unwrap_or(0)
}

#[cfg(target_os = "linux")]
fn read_u64_opt(path: &str) -> Option<u64> {
    let text = read_text(path);
    let text = text.trim();
    if text.is_empty() {
        None
    } else {
        text.parse().ok()
    }
}

/// Kernel affinity mask. The first try is 1024 CPUs, the glibc `CPU_SETSIZE`
/// used by `sched_setaffinity`. A larger kernel mask returns `EINVAL`, so the
/// buffer grows. If that still fails, `Cpus_allowed_list` keeps a cpuset that
/// sysfs `online` would hide.
#[cfg(target_os = "linux")]
fn linux_allowed() -> Result<Vec<usize>, String> {
    let mut words = 16usize;
    let mut last_error;
    loop {
        let mut mask = vec![0u64; words];
        let bytes = std::mem::size_of_val(mask.as_slice());
        // SAFETY: mask has `bytes` bytes and stays alive for the call.
        // pid 0 is this thread. The kernel writes at most `bytes` bytes.
        let rc = unsafe { libc::syscall(libc::SYS_sched_getaffinity, 0, bytes, mask.as_mut_ptr()) };
        if rc >= 0 {
            return Ok(cpus_in_mask(&mask, rc as usize));
        }
        let err = std::io::Error::last_os_error();
        last_error = err.to_string();
        if err.raw_os_error() != Some(libc::EINVAL) || words >= 1024 {
            break;
        }
        words *= 2;
    }
    if let Ok(text) = std::fs::read_to_string("/proc/self/status") {
        for line in text.lines() {
            let Some(rest) = line.strip_prefix("Cpus_allowed_list:") else {
                continue;
            };
            let ids = parse_cpu_list(rest);
            if !ids.is_empty() {
                return Ok(ids);
            }
            break;
        }
    }
    Err(last_error)
}

#[cfg(target_os = "linux")]
struct RestoreLinux {
    cpus: Vec<usize>,
}

#[cfg(target_os = "linux")]
impl Drop for RestoreLinux {
    fn drop(&mut self) {
        let _ = linux_set_affinity(&self.cpus);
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

#[cfg(target_os = "linux")]
fn linux_set_affinity(cpus: &[usize]) -> Result<(), String> {
    let mut mask = [0u64; 16];
    for &cpu in cpus {
        let word = cpu / 64;
        if word >= mask.len() {
            return Err(format!("CPU {cpu} is outside the affinity mask"));
        }
        mask[word] |= 1u64 << (cpu % 64);
    }
    // SAFETY: mask is 16 u64s and the length is that size. pid 0 is this
    // thread. The kernel reads at most that many bytes.
    let rc = unsafe {
        libc::syscall(
            libc::SYS_sched_setaffinity,
            0,
            std::mem::size_of_val(&mask),
            mask.as_ptr(),
        )
    };
    if rc < 0 {
        Err(std::io::Error::last_os_error().to_string())
    } else {
        Ok(())
    }
}

#[cfg(target_os = "linux")]
fn cpus_in_mask(mask: &[u64], bytes: usize) -> Vec<usize> {
    let words = bytes.div_ceil(8).min(mask.len());
    let mut ids = Vec::new();
    for (word, bits) in mask.iter().take(words).copied().enumerate() {
        let mut rest = bits;
        while rest != 0 {
            let bit = rest.trailing_zeros() as usize;
            ids.push(word * 64 + bit);
            rest &= rest - 1;
        }
    }
    ids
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

/// `512K` and `1024K` are what Linux writes. `1M` is accepted too. A trailing
/// `B` is optional. A bare number is already bytes.
#[cfg(target_os = "linux")]
fn parse_cache_size(text: &str) -> Option<u64> {
    let text = text.trim().trim_end_matches(['B', 'b']);
    let (number, scale) =
        if let Some(number) = text.strip_suffix('K').or_else(|| text.strip_suffix('k')) {
            (number, 1024u64)
        } else if let Some(number) = text.strip_suffix('M').or_else(|| text.strip_suffix('m')) {
            (number, 1024 * 1024)
        } else {
            (text, 1u64)
        };
    let n = number.trim().parse::<u64>().ok()?;
    if n == 0 {
        return None;
    }
    n.checked_mul(scale)
}

#[cfg(target_os = "linux")]
struct CacheIndex {
    level: u32,
    bytes: u64,
    cpus: Vec<usize>,
}

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[derive(Clone)]
struct L2Slice {
    bytes: u64,
    cpus: Vec<usize>,
}

/// The largest level-2 cache. An empty CPU list means this file only
/// describes `cpu`. A broken index is skipped.
#[cfg(target_os = "linux")]
fn choose_l2(cpu: usize, indexes: &[CacheIndex]) -> Option<L2Slice> {
    let mut best: Option<L2Slice> = None;
    for index in indexes {
        if index.level != 2 || index.bytes == 0 {
            continue;
        }
        let cpus = if index.cpus.is_empty() {
            vec![cpu]
        } else {
            index.cpus.clone()
        };
        let take = match &best {
            Some(have) => index.bytes > have.bytes,
            None => true,
        };
        if take {
            best = Some(L2Slice {
                bytes: index.bytes,
                cpus,
            });
        }
    }
    best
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

/// Boards whose running kernel has no cache directory. The RK3399 device
/// tree gained cache nodes in 2024, so Ubuntu 22 leaves sysfs empty. The
/// A53 cluster is 512 KB and the A72 cluster is 1 MB, one L2 per part.
#[cfg(target_os = "linux")]
struct SocClusters {
    names: &'static [&'static str],
    parts: &'static [(u32, u64)],
}

#[cfg(target_os = "linux")]
const SOC_CLUSTERS: &[SocClusters] = &[SocClusters {
    names: &["rockchip,rk3399", "pine64,rockpro64"],
    parts: &[(0xd03, 512 * 1024), (0xd08, 1024 * 1024)],
}];

#[cfg(target_os = "linux")]
fn cluster_l2(
    compatible: &str,
    cpu: usize,
    parts: &std::collections::BTreeMap<usize, u32>,
) -> Option<L2Slice> {
    let soc = SOC_CLUSTERS
        .iter()
        .find(|soc| compatible.split('\0').any(|name| soc.names.contains(&name)))?;
    let part = parts.get(&cpu).copied()?;
    let bytes = soc.parts.iter().find(|(id, _)| *id == part)?.1;
    let cpus = parts
        .iter()
        .filter(|(_, other)| **other == part)
        .map(|(id, _)| *id)
        .collect();
    Some(L2Slice { bytes, cpus })
}

#[cfg(target_os = "linux")]
fn board_compatible() -> String {
    let from_sys = read_text("/sys/firmware/devicetree/base/compatible");
    if from_sys.is_empty() {
        read_text("/proc/device-tree/compatible")
    } else {
        from_sys
    }
}

#[cfg(target_os = "linux")]
fn sysfs_l2(cpu: usize) -> Option<L2Slice> {
    let dir = cpu_fs(&format!("cpu{cpu}/cache"));
    let entries = std::fs::read_dir(dir).ok()?;
    let mut indexes = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.starts_with("index") {
            continue;
        }
        let path = entry.path();
        let level = read_path(&path.join("level")).trim().parse().unwrap_or(0);
        let bytes = parse_cache_size(&read_path(&path.join("size"))).unwrap_or(0);
        let cpus = parse_cpu_list(&read_path(&path.join("shared_cpu_list")));
        indexes.push(CacheIndex { level, bytes, cpus });
    }
    choose_l2(cpu, &indexes)
}

#[cfg(target_os = "linux")]
fn read_path(path: &std::path::Path) -> String {
    std::fs::read_to_string(path).unwrap_or_default()
}

#[cfg(target_os = "linux")]
fn parse_cpu_list(text: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in text.split(|ch: char| ch == ',' || ch.is_whitespace()) {
        if part.is_empty() {
            continue;
        }
        if let Some((start, end)) = part.split_once('-') {
            let Ok(start) = start.parse::<usize>() else {
                continue;
            };
            let Ok(end) = end.parse::<usize>() else {
                continue;
            };
            if start <= end && end - start < 4096 {
                out.extend(start..=end);
            } else if start <= end {
                log::info(
                    "hash",
                    &format!("CPU range {start}-{end} skipped, span is at least 4096"),
                );
            }
        } else if let Ok(id) = part.parse() {
            out.push(id);
        }
    }
    out
}

#[cfg(target_os = "linux")]
fn arm_parts(text: &str) -> std::collections::BTreeMap<usize, u32> {
    let mut current = None;
    let mut parts = std::collections::BTreeMap::new();
    for line in text.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let key = key.trim();
        let value = value.trim();
        if key == "processor" {
            current = value.parse().ok();
        } else if key == "CPU part" {
            let Some(id) = current else {
                continue;
            };
            let hex = value
                .strip_prefix("0x")
                .or_else(|| value.strip_prefix("0X"))
                .unwrap_or(value);
            if let Ok(part) = u32::from_str_radix(hex, 16) {
                parts.insert(id, part);
            }
        }
    }
    parts
}

/// This CPU's level-2 cache. Linux uses sysfs, then a known board. Windows
/// uses the processor cache list.
#[cfg(any(target_os = "linux", target_os = "windows"))]
fn l2_of(cpu: usize) -> Option<L2Slice> {
    #[cfg(target_os = "linux")]
    {
        sysfs_l2(cpu).or_else(|| {
            let parts = arm_parts(&read_text("/proc/cpuinfo"));
            cluster_l2(&board_compatible(), cpu, &parts)
        })
    }
    #[cfg(target_os = "windows")]
    {
        windows_l2(cpu)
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

/// Higher is a faster ARM core. Unknown parts stay at 0 so frequency and
/// capacity decide when this table has no entry.
#[cfg(target_os = "linux")]
fn part_rank(part: u32) -> u64 {
    match part {
        0xd03 | 0xd05 => 1,                         // A53, A55
        0xd07..=0xd09 => 2,                         // A57, A72, A73
        0xd0a | 0xd0b | 0xd0d | 0xd41 => 3,         // A75, A76, A77, A78
        0xd44 | 0xd47 | 0xd48 | 0xd4d | 0xd4e => 4, // X1, A710, X2, A715, X3
        0xd80 => 1,                                 // A520
        0xd81 => 3,                                 // A720
        0xd82 => 4,                                 // X4
        _ => 0,
    }
}

/// `RelationProcessorCore` records. The 8-byte header is the relationship
/// and the byte length. The body is flags, efficiency class, 20 reserved
/// bytes, the group count, then 16-byte group masks. The mask is 8 bytes,
/// which matches the 64-bit Windows target.
#[cfg(target_os = "windows")]
fn cores_from_processor_info(buf: &[u8]) -> Vec<Core> {
    let mut cores = Vec::new();
    let mut offset = 0;
    while offset + 8 <= buf.len() {
        let relationship = u32::from_ne_bytes(buf[offset..offset + 4].try_into().unwrap());
        let length = u32::from_ne_bytes(buf[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if length < 8 || offset + length > buf.len() {
            break;
        }
        if relationship == 0 {
            push_processor_core(&buf[offset + 8..offset + length], &mut cores);
        }
        offset += length;
    }
    cores
}

#[cfg(target_os = "windows")]
fn push_processor_core(body: &[u8], cores: &mut Vec<Core>) {
    if body.len() < 24 {
        return;
    }
    let class = u64::from(body[1]);
    let groups = u16::from_ne_bytes([body[22], body[23]]) as usize;
    let mut found = Vec::new();
    let mut pos = 24;
    for _ in 0..groups {
        if pos + 16 > body.len() {
            break;
        }
        let mask = u64::from_ne_bytes(body[pos..pos + 8].try_into().unwrap());
        let group = u16::from_ne_bytes([body[pos + 8], body[pos + 9]]);
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            found.push((group as usize * 64 + bit as usize, group, bit as u8));
            bits &= bits - 1;
        }
        pos += 16;
    }
    let Some(phys) = found.iter().map(|(id, _, _)| *id).min() else {
        return;
    };
    for (id, group, bit) in found {
        cores.push(Core {
            id,
            capacity: class,
            max_khz: 0,
            part: 0,
            part_rank: 0,
            group,
            bit,
            phys,
        });
    }
}

#[cfg(target_os = "windows")]
fn windows_cores() -> Vec<Core> {
    let discovered = windows_processor_cores();
    let cores = if !discovered.is_empty() {
        discovered
    } else {
        let count = windows_processor_count();
        (0..count)
            .map(|id| Core {
                id,
                capacity: 0,
                max_khz: 0,
                part: 0,
                part_rank: 0,
                group: 0,
                bit: (id % 64) as u8,
                phys: id,
            })
            .collect()
    };
    limit_to_process_mask(cores)
}

/// `GetProcessAffinityMask` is the single-group process mask. A full mask
/// keeps every discovered CPU. `start /affinity` and a job limit clear bits,
/// and those CPUs are left out so a later pin does not fail.
#[cfg(target_os = "windows")]
fn limit_to_process_mask(cores: Vec<Core>) -> Vec<Core> {
    let Some(mask) = process_affinity_mask() else {
        return cores;
    };
    if mask == 0 {
        return cores;
    }
    let mut groups = std::collections::BTreeSet::new();
    for core in &cores {
        groups.insert(core.group);
    }
    if groups.len() != 1 {
        return cores;
    }
    cores
        .into_iter()
        .filter(|core| mask & (1usize << core.bit) != 0)
        .collect()
}

#[cfg(target_os = "windows")]
fn process_affinity_mask() -> Option<usize> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn GetProcessAffinityMask(
            process: *mut std::ffi::c_void,
            process_mask: *mut usize,
            system_mask: *mut usize,
        ) -> i32;
    }
    let mut process_mask = 0usize;
    let mut system_mask = 0usize;
    // SAFETY: both masks are local usize values. The handle is this process.
    // kernel32 writes both masks when the call succeeds.
    let ok =
        unsafe { GetProcessAffinityMask(GetCurrentProcess(), &mut process_mask, &mut system_mask) };
    let _ = system_mask;
    if ok == 0 {
        None
    } else {
        Some(process_mask)
    }
}

#[cfg(target_os = "windows")]
fn windows_processor_cores() -> Vec<Core> {
    // RelationProcessorCore is 0.
    let Some(buf) = logical_processor_buf(0) else {
        return Vec::new();
    };
    cores_from_processor_info(&buf)
}

/// `GetLogicalProcessorInformationEx`. `None` when the call fails.
#[cfg(target_os = "windows")]
fn logical_processor_buf(relationship: u32) -> Option<Vec<u8>> {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalProcessorInformationEx(
            relationship: u32,
            buffer: *mut u8,
            length: *mut u32,
        ) -> i32;
    }
    let mut length = 0u32;
    // SAFETY: a null buffer is the documented length query. length is local.
    unsafe {
        GetLogicalProcessorInformationEx(relationship, std::ptr::null_mut(), &mut length);
    }
    if length == 0 {
        return None;
    }
    let mut buf = vec![0u8; length as usize];
    // SAFETY: buf has `length` bytes and stays alive for the call.
    let ok =
        unsafe { GetLogicalProcessorInformationEx(relationship, buf.as_mut_ptr(), &mut length) };
    if ok == 0 {
        return None;
    }
    let used = length as usize;
    if used > buf.len() {
        return None;
    }
    buf.truncate(used);
    Some(buf)
}

/// One level-2 cache record. Unified wins over a data cache of the same CPU.
#[cfg(target_os = "windows")]
struct CacheSlice {
    bytes: u64,
    cpus: Vec<usize>,
    unified: bool,
}

#[cfg(target_os = "windows")]
fn windows_cache_records() -> &'static [CacheSlice] {
    static CACHE: std::sync::OnceLock<Vec<CacheSlice>> = std::sync::OnceLock::new();
    // RelationCache is 2. An empty list leaves widths unset.
    CACHE.get_or_init(|| match logical_processor_buf(2) {
        Some(buf) => cache_slices_from(&buf),
        None => Vec::new(),
    })
}

#[cfg(target_os = "windows")]
fn cache_slices_from(buf: &[u8]) -> Vec<CacheSlice> {
    let mut slices = Vec::new();
    let mut offset = 0;
    while offset + 8 <= buf.len() {
        let relationship = u32::from_ne_bytes(buf[offset..offset + 4].try_into().unwrap());
        let length = u32::from_ne_bytes(buf[offset + 4..offset + 8].try_into().unwrap()) as usize;
        if length < 8 || offset + length > buf.len() {
            break;
        }
        if relationship == 2 {
            if let Some(slice) = cache_slice_from_body(&buf[offset + 8..offset + length]) {
                slices.push(slice);
            }
        }
        offset += length;
    }
    slices
}

/// Cache body. Level is byte 0, size is the dword at 4, and type is the dword
/// at 8. The first group mask starts at byte 32. Byte 30 is a group count on
/// newer headers and zero on older ones, which means one mask.
#[cfg(target_os = "windows")]
fn cache_slice_from_body(body: &[u8]) -> Option<CacheSlice> {
    if body.len() < 48 || body[0] != 2 {
        return None;
    }
    let bytes = u64::from(u32::from_ne_bytes(body[4..8].try_into().ok()?));
    if bytes == 0 {
        return None;
    }
    let kind = u32::from_ne_bytes(body[8..12].try_into().ok()?);
    // 0 is unified, 2 is data. Instruction and trace caches are skipped.
    let unified = match kind {
        0 => true,
        2 => false,
        _ => return None,
    };
    let cpus = cache_group_cpus(body);
    if cpus.is_empty() {
        return None;
    }
    Some(CacheSlice {
        bytes,
        cpus,
        unified,
    })
}

#[cfg(target_os = "windows")]
fn cache_group_cpus(body: &[u8]) -> Vec<usize> {
    if body.len() < 48 {
        return Vec::new();
    }
    let mut groups = u16::from_ne_bytes([body[30], body[31]]) as usize;
    if groups == 0 {
        groups = 1;
    }
    let mut cpus = Vec::new();
    let mut pos = 32;
    for _ in 0..groups {
        if pos + 16 > body.len() {
            break;
        }
        let mask = u64::from_ne_bytes(body[pos..pos + 8].try_into().unwrap());
        let group = u16::from_ne_bytes([body[pos + 8], body[pos + 9]]);
        let mut bits = mask;
        while bits != 0 {
            let bit = bits.trailing_zeros();
            cpus.push(group as usize * 64 + bit as usize);
            bits &= bits - 1;
        }
        pos += 16;
    }
    cpus.sort_unstable();
    cpus.dedup();
    cpus
}

#[cfg(target_os = "windows")]
fn windows_l2(cpu: usize) -> Option<L2Slice> {
    let mut unified: Option<&CacheSlice> = None;
    let mut data: Option<&CacheSlice> = None;
    for record in windows_cache_records() {
        if !record.cpus.contains(&cpu) {
            continue;
        }
        let slot = if record.unified {
            &mut unified
        } else {
            &mut data
        };
        let replace = match *slot {
            Some(have) => record.bytes > have.bytes,
            None => true,
        };
        if replace {
            *slot = Some(record);
        }
    }
    let best = unified.or(data)?;
    Some(L2Slice {
        bytes: best.bytes,
        cpus: best.cpus.clone(),
    })
}

#[cfg(target_os = "windows")]
fn windows_processor_count() -> usize {
    #[repr(C)]
    struct SystemInfo {
        _oem_id: u32,
        _page_size: u32,
        _minimum_application_address: *mut u8,
        _maximum_application_address: *mut u8,
        _active_processor_mask: usize,
        number_of_processors: u32,
        _processor_type: u32,
        _allocation_granularity: u32,
        _processor_level: u16,
        _processor_revision: u16,
    }
    // SAFETY: kernel32 GetSystemInfo writes a full SYSTEM_INFO. Field order
    // and types match that layout. Unread fields keep their places.
    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemInfo(info: *mut SystemInfo);
    }
    let mut info = SystemInfo {
        _oem_id: 0,
        _page_size: 0,
        _minimum_application_address: std::ptr::null_mut(),
        _maximum_application_address: std::ptr::null_mut(),
        _active_processor_mask: 0,
        number_of_processors: 1,
        _processor_type: 0,
        _allocation_granularity: 0,
        _processor_level: 0,
        _processor_revision: 0,
    };
    // SAFETY: info is a full SYSTEM_INFO on the stack and stays alive.
    unsafe { GetSystemInfo(&mut info) };
    info.number_of_processors.max(1) as usize
}

#[cfg(target_os = "windows")]
#[repr(C)]
struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

#[cfg(target_os = "windows")]
struct RestoreWindows {
    saved: GroupAffinity,
}

#[cfg(target_os = "windows")]
impl Drop for RestoreWindows {
    fn drop(&mut self) {
        let _ = windows_set_affinity(&self.saved, None);
    }
}

#[cfg(target_os = "windows")]
fn windows_pin(core: Core) -> Result<GroupAffinity, String> {
    let affinity = GroupAffinity {
        mask: 1usize << core.bit,
        group: core.group,
        reserved: [0; 3],
    };
    let mut saved = GroupAffinity {
        mask: 0,
        group: 0,
        reserved: [0; 3],
    };
    windows_set_affinity(&affinity, Some(&mut saved))?;
    Ok(saved)
}

#[cfg(target_os = "windows")]
fn windows_set_affinity(
    affinity: &GroupAffinity,
    mut previous: Option<&mut GroupAffinity>,
) -> Result<(), String> {
    // SAFETY: kernel32 thread-affinity calls. previous may be null. The
    // affinity argument is a GroupAffinity for the current thread.
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadGroupAffinity(
            thread: *mut std::ffi::c_void,
            affinity: *const GroupAffinity,
            previous: *mut GroupAffinity,
        ) -> i32;
    }
    let previous = previous
        .as_mut()
        .map(|slot| *slot as *mut GroupAffinity)
        .unwrap_or(std::ptr::null_mut());
    // SAFETY: affinity is a GroupAffinity that stays alive for the call.
    // previous is null or a local GroupAffinity. The handle is this thread.
    let ok = unsafe { SetThreadGroupAffinity(GetCurrentThread(), affinity, previous) };
    if ok == 0 {
        Err(std::io::Error::last_os_error().to_string())
    } else {
        Ok(())
    }
}
