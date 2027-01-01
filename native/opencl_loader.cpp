// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz

#include "opencl_internal.h"

#include "vaim_log.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

using namespace vaim_ocl;

// File scope so these Rust exports have external linkage. An anonymous
// namespace would give the declarations internal linkage.
struct VaimOpenClCandidate {
    const char* platform;
    const char* name;
    const char* pci;
    int32_t cpu;
};

extern "C" int vaim_pick_opencl_devices(const VaimOpenClCandidate* items, size_t count, const char* forced,
                                        uint32_t* kept, size_t kept_cap);

namespace {

constexpr cl_device_type CL_DEVICE_TYPE_CPU = 1ull << 1;
constexpr cl_device_type CL_DEVICE_TYPE_GPU = 1ull << 2;
constexpr cl_uint CL_DEVICE_TYPE_INFO = 0x1000;
constexpr cl_uint CL_DEVICE_ENDIAN_LITTLE = 0x1026;
constexpr cl_uint CL_DEVICE_AVAILABLE = 0x1027;
constexpr cl_uint CL_DEVICE_COMPILER_AVAILABLE = 0x1028;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_PLATFORM_NAME = 0x0902;
constexpr cl_uint CL_DEVICE_PCI_BUS_INFO_KHR = 0x410F;
constexpr cl_uint CL_DEVICE_PCI_BUS_ID_NV = 0x4008;
constexpr cl_uint CL_DEVICE_PCI_SLOT_ID_NV = 0x4009;
constexpr cl_uint CL_DEVICE_TOPOLOGY_AMD = 0x4037;
constexpr cl_uint CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD = 1;

template <typename T>
bool load_sym(void* lib, const char* name, T* out) {
#ifdef _WIN32
    // FARPROC to each OpenCL type trips -Wcast-function-type under MinGW.
    FARPROC proc = GetProcAddress(static_cast<HMODULE>(lib), name);
    *out = reinterpret_cast<T>(reinterpret_cast<void (*)(void)>(proc));
#else
    *out = reinterpret_cast<T>(dlsym(lib, name));
#endif
    return *out != nullptr;
}

void* load_opencl() {
#ifdef _WIN32
    return static_cast<void*>(LoadLibraryA("OpenCL.dll"));
#else
    void* lib = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        lib = dlopen("libOpenCL.so", RTLD_NOW | RTLD_LOCAL);
    }
    return lib;
#endif
}

void unload_loader() {
    if (!g.lib) {
        return;
    }
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(g.lib));
#else
    dlclose(g.lib);
#endif
    g.lib = nullptr;
    g.clGetPlatformIDs = nullptr;
    g.clGetPlatformInfo = nullptr;
    g.clGetDeviceIDs = nullptr;
    g.clGetDeviceInfo = nullptr;
    g.clCreateContext = nullptr;
    g.clCreateCommandQueue = nullptr;
    g.clCreateCommandQueueWithProperties = nullptr;
    g.clCreateProgramWithSource = nullptr;
    g.clBuildProgram = nullptr;
    g.clGetProgramBuildInfo = nullptr;
    g.clCreateKernel = nullptr;
    g.clCreateBuffer = nullptr;
    g.clSetKernelArg = nullptr;
    g.clEnqueueNDRangeKernel = nullptr;
    g.clEnqueueReadBuffer = nullptr;
    g.clEnqueueWriteBuffer = nullptr;
    g.clGetKernelWorkGroupInfo = nullptr;
    g.clReleaseMemObject = nullptr;
    g.clReleaseKernel = nullptr;
    g.clReleaseProgram = nullptr;
    g.clReleaseCommandQueue = nullptr;
    g.clReleaseContext = nullptr;
}

// A second OpenCL info call with a buffer shorter than the queried length
// returns CL_INVALID_VALUE and drops the text. Read `len`, then copy what fits.
template <typename Query>
void read_sized_text(Query query, char* out, size_t cap) {
    if (out == nullptr || cap == 0) {
        return;
    }
    out[0] = 0;
    size_t len = 0;
    if (query(0, nullptr, &len) != CL_SUCCESS || len == 0 || len == SIZE_MAX) {
        return;
    }
    std::vector<char> full(len + 1, '\0');
    if (query(len, full.data(), nullptr) != CL_SUCCESS) {
        return;
    }
    full[len] = '\0';
    size_t n = 0;
    while (n + 1 < cap && full[n] != '\0') {
        out[n] = full[n];
        n += 1;
    }
    out[n] = '\0';
}

bool load_loader() {
    if (g.lib && g.clGetPlatformIDs) {
        return true;
    }
    // RUSTICL_ENABLE is published on the main thread before workers start.
    // This function can run later, so it must not change the process environment.
    void* lib = load_opencl();
    if (!lib) {
        set_fail("OpenCL loader did not open");
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL was requested but the loader did not open");
        return false;
    }
    g.lib = lib;
    const bool symbols =
        load_sym(lib, "clGetPlatformIDs", &g.clGetPlatformIDs) &&
        load_sym(lib, "clGetDeviceIDs", &g.clGetDeviceIDs) &&
        load_sym(lib, "clGetDeviceInfo", &g.clGetDeviceInfo) &&
        load_sym(lib, "clCreateContext", &g.clCreateContext) &&
        load_sym(lib, "clCreateProgramWithSource", &g.clCreateProgramWithSource) &&
        load_sym(lib, "clBuildProgram", &g.clBuildProgram) &&
        load_sym(lib, "clGetProgramBuildInfo", &g.clGetProgramBuildInfo) &&
        load_sym(lib, "clCreateKernel", &g.clCreateKernel) &&
        load_sym(lib, "clCreateBuffer", &g.clCreateBuffer) &&
        load_sym(lib, "clSetKernelArg", &g.clSetKernelArg) &&
        load_sym(lib, "clEnqueueNDRangeKernel", &g.clEnqueueNDRangeKernel) &&
        load_sym(lib, "clEnqueueReadBuffer", &g.clEnqueueReadBuffer) &&
        load_sym(lib, "clEnqueueWriteBuffer", &g.clEnqueueWriteBuffer) &&
        load_sym(lib, "clGetKernelWorkGroupInfo", &g.clGetKernelWorkGroupInfo) &&
        load_sym(lib, "clReleaseMemObject", &g.clReleaseMemObject) &&
        load_sym(lib, "clReleaseKernel", &g.clReleaseKernel) &&
        load_sym(lib, "clReleaseProgram", &g.clReleaseProgram) &&
        load_sym(lib, "clReleaseCommandQueue", &g.clReleaseCommandQueue) &&
        load_sym(lib, "clReleaseContext", &g.clReleaseContext);
    load_sym(lib, "clCreateCommandQueueWithProperties", &g.clCreateCommandQueueWithProperties);
    load_sym(lib, "clCreateCommandQueue", &g.clCreateCommandQueue);
    if (!symbols || (!g.clCreateCommandQueue && !g.clCreateCommandQueueWithProperties)) {
        set_fail("OpenCL loader is missing entry points");
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL was requested but the loader is missing entry points");
        unload_loader();
        return false;
    }
    load_sym(lib, "clGetPlatformInfo", &g.clGetPlatformInfo);
    return true;
}

void read_pci(cl_device_id device, char* out, size_t cap) {
    if (!out || cap == 0) {
        return;
    }
    out[0] = 0;
    struct {
        cl_uint domain;
        cl_uint bus;
        cl_uint device_id;
        cl_uint function;
    } khr = {};
    size_t got = 0;
    if (g.clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(khr), &khr, &got) == CL_SUCCESS &&
        got >= sizeof(khr)) {
        if (khr.domain == 0) {
            std::snprintf(out, cap, "%02x:%02x.%x", khr.bus, khr.device_id, khr.function);
        } else {
            std::snprintf(out, cap, "%04x:%02x:%02x.%x", khr.domain, khr.bus, khr.device_id, khr.function);
        }
        return;
    }
    cl_int bus = -1;
    cl_int slot = -1;
    const bool have_bus =
        g.clGetDeviceInfo(device, CL_DEVICE_PCI_BUS_ID_NV, sizeof(bus), &bus, nullptr) == CL_SUCCESS && bus >= 0;
    const bool have_slot =
        g.clGetDeviceInfo(device, CL_DEVICE_PCI_SLOT_ID_NV, sizeof(slot), &slot, nullptr) == CL_SUCCESS && slot >= 0;
    if (have_bus && have_slot) {
        std::snprintf(out, cap, "%02x:%02x.0", bus, slot);
        return;
    }
    // cl_device_topology_amd: 4-byte type, 17 unused bytes, then bus, device, function.
    struct AmdPcieTopology {
        cl_uint type;
        unsigned char unused[17];
        unsigned char bus;
        unsigned char device;
        unsigned char function;
    };
    static_assert(sizeof(AmdPcieTopology) == 24, "AMD PCI topology is 24 bytes");
    static_assert(offsetof(AmdPcieTopology, bus) == 21, "AMD PCI bus byte");
    AmdPcieTopology amd = {};
    got = 0;
    if (g.clGetDeviceInfo(device, CL_DEVICE_TOPOLOGY_AMD, sizeof(amd), &amd, &got) == CL_SUCCESS &&
        got >= sizeof(amd) && amd.type == CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD) {
        std::snprintf(out, cap, "%02x:%02x.%x", amd.bus, amd.device, amd.function);
    }
}

constexpr int kMaxRaw = 64;

}  // namespace

namespace vaim_ocl {

Loader g;
ListedGpu g_listed[kMaxListed];
int g_listed_count = 0;
bool g_listed_ready = false;

bool list_gpus() {
    if (g_listed_ready) {
        return g_listed_count > 0;
    }
    g_listed_ready = true;
    g_listed_count = 0;
    if (!load_loader()) {
        return false;
    }
    cl_uint nplat = 0;
    if (g.clGetPlatformIDs(0, nullptr, &nplat) != CL_SUCCESS || nplat == 0) {
        set_fail("no OpenCL platform");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL was requested but no platform was found");
        return false;
    }
    if (nplat > 8) {
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL platform list is capped at 8 of %u", nplat);
        nplat = 8;
    }
    cl_platform_id plats[8] = {};
    if (g.clGetPlatformIDs(nplat, plats, nullptr) != CL_SUCCESS) {
        set_fail("no OpenCL platform");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL was requested but no platform was found");
        return false;
    }
    ListedGpu raw[kMaxRaw];
    int raw_count = 0;
    const cl_device_type queries[] = {CL_DEVICE_TYPE_GPU, CL_DEVICE_TYPE_CPU};
    for (cl_uint p = 0; p < nplat && raw_count < kMaxRaw; ++p) {
        char platform_name[256];
        read_platform_name(plats[p], platform_name, sizeof(platform_name));
        // Query GPU and CPU apart. A platform that rejects a combined mask
        // still returns its GPUs. The same device id is recorded once.
        for (cl_device_type query : queries) {
            if (raw_count >= kMaxRaw) {
                break;
            }
            cl_uint ndev = 0;
            cl_int err = g.clGetDeviceIDs(plats[p], query, 0, nullptr, &ndev);
            if (err != CL_SUCCESS || ndev == 0) {
                continue;
            }
            if (ndev > static_cast<cl_uint>(kMaxRaw)) {
                vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL device list is capped at %d of %u", kMaxRaw, ndev);
                ndev = static_cast<cl_uint>(kMaxRaw);
            }
            cl_device_id devs[kMaxRaw] = {};
            if (g.clGetDeviceIDs(plats[p], query, ndev, devs, nullptr) != CL_SUCCESS) {
                continue;
            }
            for (cl_uint d = 0; d < ndev && raw_count < kMaxRaw; ++d) {
                bool seen = false;
                for (int s = 0; s < raw_count; ++s) {
                    if (raw[s].device == devs[d]) {
                        seen = true;
                        break;
                    }
                }
                if (seen) {
                    continue;
                }
                cl_uint little = 0;
                cl_uint available = 0;
                cl_uint compiler = 0;
                cl_int info_err =
                    g.clGetDeviceInfo(devs[d], CL_DEVICE_ENDIAN_LITTLE, sizeof(little), &little, nullptr);
                if (info_err == CL_SUCCESS) {
                    info_err = g.clGetDeviceInfo(devs[d], CL_DEVICE_AVAILABLE, sizeof(available), &available, nullptr);
                }
                if (info_err == CL_SUCCESS) {
                    info_err = g.clGetDeviceInfo(devs[d], CL_DEVICE_COMPILER_AVAILABLE, sizeof(compiler), &compiler,
                                                 nullptr);
                }
                if (info_err != CL_SUCCESS) {
                    vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL device query failed code=%d; skipping it", int(info_err));
                    continue;
                }
                if (!little || !available || !compiler) {
                    continue;
                }
                cl_device_type kind = 0;
                const cl_int kind_err =
                    g.clGetDeviceInfo(devs[d], CL_DEVICE_TYPE_INFO, sizeof(kind), &kind, nullptr);
                if (kind_err != CL_SUCCESS) {
                    vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL device query failed code=%d; skipping it", int(kind_err));
                    continue;
                }
                ListedGpu& item = raw[raw_count];
                item.device = devs[d];
                item.platform = plats[p];
                item.name[0] = 0;
                item.pci[0] = 0;
                item.platform_name[0] = 0;
                item.cpu = ((kind & CL_DEVICE_TYPE_CPU) != 0 && (kind & CL_DEVICE_TYPE_GPU) == 0) ? 1 : 0;
                read_sized_text(
                    [&](size_t size, void* dest, size_t* got) {
                        return g.clGetDeviceInfo(devs[d], CL_DEVICE_NAME, size, dest, got);
                    },
                    item.name, sizeof(item.name));
                std::snprintf(item.platform_name, sizeof(item.platform_name), "%s", platform_name);
                read_pci(devs[d], item.pci, sizeof(item.pci));
                raw_count += 1;
            }
        }
    }
    VaimOpenClCandidate rows[kMaxRaw];
    for (int i = 0; i < raw_count; ++i) {
        rows[i].platform = raw[i].platform_name;
        rows[i].name = raw[i].name;
        rows[i].pci = raw[i].pci;
        rows[i].cpu = raw[i].cpu;
    }
    uint32_t kept[kMaxRaw];
    const char* forced = g_forced_platform[0] != 0 ? g_forced_platform : nullptr;
    const int picked = vaim_pick_opencl_devices(rows, static_cast<size_t>(raw_count), forced, kept, kMaxRaw);
    for (int i = 0; i < picked && g_listed_count < kMaxListed; ++i) {
        const uint32_t index = kept[i];
        if (index >= static_cast<uint32_t>(raw_count)) {
            continue;
        }
        g_listed[g_listed_count] = raw[index];
        g_listed_count += 1;
    }
    if (g_listed_count == 0) {
        set_fail("no usable GPU");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL was requested but no usable GPU was found");
        return false;
    }
    return true;
}

void read_platform_name(cl_platform_id platform, char* out, size_t cap) {
    if (out == nullptr || cap == 0) {
        return;
    }
    out[0] = 0;
    if (g.clGetPlatformInfo == nullptr) {
        return;
    }
    read_sized_text(
        [&](size_t size, void* dest, size_t* got) {
            return g.clGetPlatformInfo(platform, CL_PLATFORM_NAME, size, dest, got);
        },
        out, cap);
}

}  // namespace vaim_ocl
