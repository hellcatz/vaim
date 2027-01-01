// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Windows processor topology and thread affinity.

use super::{one_line, pin_err, Core, L2Slice};
use crate::error::Error;

pub(super) fn windows_cpu_model() -> String {
    std::env::var("PROCESSOR_IDENTIFIER")
        .ok()
        .map(|value| one_line(value.trim()))
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// `RelationProcessorCore` records. The 8-byte header is the relationship
/// and the byte length. The body is flags, efficiency class, 20 reserved
/// bytes, the group count, then 16-byte group masks. The mask is 8 bytes,
/// which matches the 64-bit Windows target.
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

pub(super) fn windows_cores() -> Vec<Core> {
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

fn windows_processor_cores() -> Vec<Core> {
    // RelationProcessorCore is 0.
    let Some(buf) = logical_processor_buf(0) else {
        return Vec::new();
    };
    cores_from_processor_info(&buf)
}

/// `GetLogicalProcessorInformationEx`. `None` when the call fails.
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
struct CacheSlice {
    bytes: u64,
    cpus: Vec<usize>,
    unified: bool,
}

fn windows_cache_records() -> &'static [CacheSlice] {
    static CACHE: std::sync::OnceLock<Vec<CacheSlice>> = std::sync::OnceLock::new();
    // RelationCache is 2. An empty list leaves widths unset.
    CACHE.get_or_init(|| match logical_processor_buf(2) {
        Some(buf) => cache_slices_from(&buf),
        None => Vec::new(),
    })
}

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

pub(super) fn windows_l2(cpu: usize) -> Option<L2Slice> {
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

#[repr(C)]
pub(super) struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

pub(super) struct RestoreWindows {
    pub(super) saved: GroupAffinity,
}

impl Drop for RestoreWindows {
    fn drop(&mut self) {
        let _ = windows_set_affinity(&self.saved, None);
    }
}

pub(super) fn windows_pin(core: Core) -> Result<GroupAffinity, Error> {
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

fn windows_set_affinity(
    affinity: &GroupAffinity,
    mut previous: Option<&mut GroupAffinity>,
) -> Result<(), Error> {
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
        Err(pin_err(std::io::Error::last_os_error().to_string()))
    } else {
        Ok(())
    }
}
