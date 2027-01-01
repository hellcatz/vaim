// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! Choose one OpenCL device per GPU.
//!
//! Rusticl and a vendor runtime can both expose the same card. The vendor
//! runtime stays. CPU devices, including llvmpipe, do not get a number.

use std::collections::HashMap;
use std::ffi::{c_char, CStr};

/// Drivers rusticl will expose when `RUSTICL_ENABLE` is unset.
#[cfg(unix)]
pub const RUSTICL_ENABLE_DEFAULT: &str = "iris,radeonsi,nouveau";

#[repr(C)]
pub struct VaimOpenClCandidate {
    pub platform: *const c_char,
    pub name: *const c_char,
    pub pci: *const c_char,
    pub cpu: i32,
}

pub struct OpenClCandidate {
    pub platform: String,
    pub name: String,
    pub pci: String,
    pub cpu: bool,
}

/// Indexes to keep, in list order. `forced` keeps platforms whose name
/// contains that text, ignoring case.
pub fn pick_opencl_devices(devices: &[OpenClCandidate], forced: Option<&str>) -> Vec<usize> {
    let forced = forced.map(str::trim).filter(|text| !text.is_empty());
    let eligible: Vec<usize> = devices
        .iter()
        .enumerate()
        .filter(|(_, device)| !skip_device(device))
        .filter(|(_, device)| match forced {
            Some(name) => platform_matches(&device.platform, name),
            None => true,
        })
        .map(|(index, _)| index)
        .collect();

    let mut dropped = vec![false; devices.len()];
    let mut chosen_for: HashMap<(u32, u32, u32, u32), usize> = HashMap::new();
    for index in &eligible {
        let Some(key) = pci_key(&devices[*index].pci) else {
            continue;
        };
        if let Some(previous) = chosen_for.get(&key).copied() {
            if prefer_vendor(&devices[*index], &devices[previous]) {
                dropped[previous] = true;
                chosen_for.insert(key, *index);
            } else {
                dropped[*index] = true;
            }
        } else {
            chosen_for.insert(key, *index);
        }
    }

    let mut kept: Vec<usize> = eligible
        .into_iter()
        .filter(|index| !dropped[*index])
        .collect();
    kept.sort_by(|left, right| {
        order_key(&devices[*left].pci, *left).cmp(&order_key(&devices[*right].pci, *right))
    });
    kept
}

fn skip_device(device: &OpenClCandidate) -> bool {
    device.cpu || device.name.to_ascii_lowercase().contains("llvmpipe")
}

fn is_rusticl(platform: &str) -> bool {
    platform.to_ascii_lowercase().contains("rusticl")
}

fn platform_matches(platform: &str, forced: &str) -> bool {
    platform
        .to_ascii_lowercase()
        .contains(&forced.to_ascii_lowercase())
}

/// A vendor runtime replaces rusticl. Two runtimes of the same kind keep the
/// earlier device, which the caller records by only accepting a vendor win here.
fn prefer_vendor(candidate: &OpenClCandidate, current: &OpenClCandidate) -> bool {
    !is_rusticl(&candidate.platform) && is_rusticl(&current.platform)
}

fn pci_key(pci: &str) -> Option<(u32, u32, u32, u32)> {
    let pci = pci.trim();
    if pci.is_empty() {
        return None;
    }
    let mut parts = pci.split(':');
    let first = parts.next()?;
    let second = parts.next()?;
    let third = parts.next();
    if parts.next().is_some() {
        return None;
    }
    let (domain, bus, dev_func) = if let Some(third) = third {
        (first, second, third)
    } else {
        ("0", first, second)
    };
    let (dev, func) = dev_func.split_once('.')?;
    Some((
        u32::from_str_radix(domain, 16).ok()?,
        u32::from_str_radix(bus, 16).ok()?,
        u32::from_str_radix(dev, 16).ok()?,
        u32::from_str_radix(func, 16).ok()?,
    ))
}

fn order_key(pci: &str, index: usize) -> (u8, u32, u32, u32, u32, usize) {
    match pci_key(pci) {
        Some((domain, bus, dev, func)) => (0, domain, bus, dev, func, index),
        None => (1, 0, 0, 0, 0, index),
    }
}

fn c_text(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    // SAFETY: the caller passes a nul-terminated C string or null. The bytes
    // stay alive for this read.
    let text = unsafe { CStr::from_ptr(ptr) };
    text.to_string_lossy().into_owned()
}

/// C++ passes one row per enumerated device. The returned indexes are the
/// devices to keep, already in list order.
#[no_mangle]
pub extern "C" fn vaim_pick_opencl_devices(
    items: *const VaimOpenClCandidate,
    count: usize,
    forced: *const c_char,
    kept: *mut u32,
    kept_cap: usize,
) -> i32 {
    // A panic must not unwind into native code. Zero keeps no devices.
    let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        pick_opencl_devices_body(items, count, forced, kept, kept_cap)
    }));
    called.unwrap_or(0)
}

fn pick_opencl_devices_body(
    items: *const VaimOpenClCandidate,
    count: usize,
    forced: *const c_char,
    kept: *mut u32,
    kept_cap: usize,
) -> i32 {
    if count == 0 {
        return 0;
    }
    if items.is_null() {
        return 0;
    }
    if kept_cap > 0 && kept.is_null() {
        return 0;
    }
    // SAFETY: count is non-zero and items points at that many rows for this
    // call. kept is non-null when kept_cap is non-zero.
    let rows = unsafe { std::slice::from_raw_parts(items, count) };
    let devices: Vec<OpenClCandidate> = rows
        .iter()
        .map(|row| OpenClCandidate {
            platform: c_text(row.platform),
            name: c_text(row.name),
            pci: c_text(row.pci),
            cpu: row.cpu != 0,
        })
        .collect();
    let forced = if forced.is_null() {
        None
    } else {
        let text = c_text(forced);
        if text.is_empty() {
            None
        } else {
            Some(text)
        }
    };
    let chosen = pick_opencl_devices(&devices, forced.as_deref());
    let limit = chosen.len().min(kept_cap);
    if limit > 0 {
        // SAFETY: kept points at kept_cap slots. limit is at most that.
        let out = unsafe { std::slice::from_raw_parts_mut(kept, kept_cap) };
        for (slot, index) in chosen.iter().take(limit).enumerate() {
            out[slot] = *index as u32;
        }
    }
    limit as i32
}
