// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
//! NVIDIA Management Library, loaded at runtime. The miner does not link it.

use std::ffi::{CStr, CString};

use super::{ClocksMhz, GpuReading, PciAddr};

const NVML_SUCCESS: i32 = 0;
const NVML_TEMPERATURE_GPU: i32 = 0;
const NVML_CLOCK_GRAPHICS: i32 = 0;
const NVML_CLOCK_MEM: i32 = 2;
/// Power cap and thermal slowdown. Idle and display clocks are not a throttle.
const THROTTLE_MASK: u64 = 0x0000_0000_0000_00ec;

type InitFn = unsafe extern "C" fn() -> i32;
type ShutdownFn = unsafe extern "C" fn() -> i32;
type ByPciFn = unsafe extern "C" fn(*const libc::c_char, *mut *mut libc::c_void) -> i32;
type TempFn = unsafe extern "C" fn(*mut libc::c_void, i32, *mut u32) -> i32;
type FanFn = unsafe extern "C" fn(*mut libc::c_void, *mut u32) -> i32;
type PowerFn = unsafe extern "C" fn(*mut libc::c_void, *mut u32) -> i32;
type ClockFn = unsafe extern "C" fn(*mut libc::c_void, i32, *mut u32) -> i32;
type ReasonsFn = unsafe extern "C" fn(*mut libc::c_void, *mut u64) -> i32;

pub(crate) struct Nvml {
    lib: *mut libc::c_void,
    shutdown: ShutdownFn,
    by_pci: ByPciFn,
    temp: Option<TempFn>,
    fan: Option<FanFn>,
    power: Option<PowerFn>,
    clock: Option<ClockFn>,
    reasons: Option<ReasonsFn>,
}

// SAFETY: the poll thread opens the library and drops it. The handle is not
// shared with the hash threads.
unsafe impl Send for Nvml {}

impl Nvml {
    pub(crate) fn open() -> Option<Self> {
        let name = CString::new("libnvidia-ml.so.1").ok()?;
        // SAFETY: the name is a local C string. A null handle means the library
        // is absent, and the miner keeps using sysfs.
        let lib = unsafe { libc::dlopen(name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return None;
        }
        let init: InitFn = match load(lib, c"nvmlInit_v2") {
            Some(init) => init,
            None => {
                close(lib);
                return None;
            }
        };
        let shutdown: ShutdownFn = match load(lib, c"nvmlShutdown") {
            Some(shutdown) => shutdown,
            None => {
                close(lib);
                return None;
            }
        };
        let by_pci: ByPciFn = match load(lib, c"nvmlDeviceGetHandleByPciBusId_v2") {
            Some(by_pci) => by_pci,
            None => {
                close(lib);
                return None;
            }
        };
        // SAFETY: init takes no pointer. A failure closes the library.
        if unsafe { init() } != NVML_SUCCESS {
            close(lib);
            return None;
        }
        Some(Self {
            lib,
            shutdown,
            by_pci,
            temp: load(lib, c"nvmlDeviceGetTemperature"),
            fan: load(lib, c"nvmlDeviceGetFanSpeed"),
            power: load(lib, c"nvmlDeviceGetPowerUsage"),
            clock: load(lib, c"nvmlDeviceGetClockInfo"),
            reasons: load(lib, c"nvmlDeviceGetCurrentClocksThrottleReasons"),
        })
    }

    pub(crate) fn read(&self, addr: PciAddr) -> Option<GpuReading> {
        let device = self.device(addr)?;
        let mut reading = GpuReading::default();
        if let Some(temp) = self.temp {
            let mut value = 0u32;
            // SAFETY: `device` came from NVML and `value` is a local u32.
            if unsafe { temp(device, NVML_TEMPERATURE_GPU, &mut value) } == NVML_SUCCESS {
                let temp_c = value as f32;
                if (-40.0..=150.0).contains(&temp_c) {
                    reading.temp_c = Some(temp_c);
                }
            }
        }
        if let Some(fan) = self.fan {
            let mut value = 0u32;
            // SAFETY: `device` came from NVML and `value` is a local u32.
            if unsafe { fan(device, &mut value) } == NVML_SUCCESS {
                reading.fan_pct = Some(value.min(100));
            }
        }
        if let Some(power) = self.power {
            let mut milliwatts = 0u32;
            // SAFETY: `device` came from NVML and `milliwatts` is a local u32.
            if unsafe { power(device, &mut milliwatts) } == NVML_SUCCESS {
                let watts = milliwatts as f32 / 1000.0;
                if (0.0..=2_000.0).contains(&watts) {
                    reading.power_w = Some(watts);
                }
            }
        }
        if let Some(clock) = self.clock {
            let core = clock_mhz(clock, device, NVML_CLOCK_GRAPHICS);
            let memory = clock_mhz(clock, device, NVML_CLOCK_MEM);
            if core.is_some() || memory.is_some() {
                reading.clocks_mhz = Some(ClocksMhz { core, memory });
            }
        }
        if let Some(reasons) = self.reasons {
            let mut bits = 0u64;
            // SAFETY: `device` came from NVML and `bits` is a local u64.
            if unsafe { reasons(device, &mut bits) } == NVML_SUCCESS {
                reading.throttled = bits & THROTTLE_MASK != 0;
            }
        }
        Some(reading)
    }

    fn device(&self, addr: PciAddr) -> Option<*mut libc::c_void> {
        for text in [addr.nvml_id(), addr.canonical()] {
            let Ok(id) = CString::new(text) else {
                continue;
            };
            let mut device = std::ptr::null_mut();
            // SAFETY: `id` is a local C string. NVML writes the device pointer.
            let rc = unsafe { (self.by_pci)(id.as_ptr(), &mut device) };
            if rc == NVML_SUCCESS && !device.is_null() {
                return Some(device);
            }
        }
        None
    }
}

impl Drop for Nvml {
    fn drop(&mut self) {
        // SAFETY: shutdown runs once, on the thread that opened the library,
        // and then the handle is closed.
        unsafe {
            (self.shutdown)();
            libc::dlclose(self.lib);
        }
    }
}

fn clock_mhz(clock: ClockFn, device: *mut libc::c_void, kind: i32) -> Option<u32> {
    let mut mhz = 0u32;
    // SAFETY: `device` came from NVML and `mhz` is a local u32.
    if unsafe { clock(device, kind, &mut mhz) } == NVML_SUCCESS && mhz > 0 && mhz < 20_000 {
        Some(mhz)
    } else {
        None
    }
}

fn load<T: Copy>(lib: *mut libc::c_void, name: &CStr) -> Option<T> {
    assert!(
        std::mem::size_of::<T>() == std::mem::size_of::<*mut libc::c_void>(),
        "NVML symbol type must be one pointer wide"
    );
    // SAFETY: dlsym returns null or a function pointer for `name`. The assert
    // above keeps the copy inside that pointer.
    let ptr = unsafe { libc::dlsym(lib, name.as_ptr()) };
    if ptr.is_null() {
        None
    } else {
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

fn close(lib: *mut libc::c_void) {
    // SAFETY: `lib` is a handle this function is abandoning.
    unsafe {
        libc::dlclose(lib);
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use super::load;

    #[test]
    fn nvml_load_rejects_a_type_wider_than_a_pointer() {
        let name = CString::new("nvmlInit_v2").expect("name");
        let caught = std::panic::catch_unwind(|| {
            let _ = load::<[u8; 64]>(std::ptr::null_mut(), &name);
        });
        assert!(
            caught.is_err(),
            "a wide NVML symbol type should be rejected"
        );
    }
}
