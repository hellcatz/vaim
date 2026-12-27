// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// OpenCL VerusHash 2.3. The CPU uploads one job. Three kernels hash it:
// single, lanes, and sparse. vaim_gpu_set_mode picks one kernel for every
// GPU. With no mode and no VAIM_OPENCL_MODE, each GPU is timed and the
// fastest kernel is saved. A kernel that cannot launch uses single when
// single matches the CPU. vaim_gpu_set_bench or VAIM_OPENCL_BENCH times
// the kernels that matched when a mode was requested.

#include "opencl_hash.h"

#include "build_watch.h"
#include "verus_opencl_source.h"
#include "vaim_log.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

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
extern "C" int vaim_interrupt_requested(void);

namespace {

constexpr uint32_t kKeyBytes = VAIM_KEY_BYTES;
// Sparse keeps the header lanes in registers, so scratch is the key only.
constexpr uint32_t kScratchBytes = kKeyBytes;
constexpr uint32_t kHitCap = 4096;
constexpr uint32_t kLimbCap = 32;
constexpr uint32_t kInitialStep = 2048;
constexpr uint32_t kMinStep = 128;
// One mutable key per nonce. The automatic cap is 131072 keys in one
// scratch buffer, kept inside a quarter of the device. A 3 GB GPU stays
// at 65536. An explicit power of two up to 2097152 still uses one buffer
// and steps down to the largest allocation the driver accepts.
constexpr uint32_t kMaxStep = 1u << 17;
constexpr uint32_t kBatchMax = 1u << 21;
constexpr uint32_t kStepTargetMs = 100;
constexpr int kMaxListed = 16;
static_assert(kMaxListed == VAIM_OPENCL_LISTED, "the Rust list holds kMaxListed rows");
static_assert(VAIM_OPENCL_ROW_BYTES == 400, "each device row fits in 400 bytes");
constexpr int kMaxSlots = 8;

constexpr int kKernelSingle = 0;
constexpr int kKernelLanes = 1;
constexpr int kKernelSparse = 2;
constexpr int kKernelCount = 3;

struct OpenClKernel {
    const char* symbol;
    const char* name;
};

constexpr OpenClKernel kOpenClKernels[kKernelCount] = {
    {"vaim_verus_single", "single"},
    {"vaim_verus_lanes", "lanes"},
    {"vaim_verus_sparse", "sparse"},
};

using cl_int = int32_t;
using cl_uint = uint32_t;
using cl_ulong = uint64_t;
using cl_bitfield = uint64_t;
using cl_device_type = cl_bitfield;
using cl_context_properties = intptr_t;
using cl_command_queue_properties = cl_bitfield;
using cl_mem_flags = cl_bitfield;

struct _cl_platform_id;
struct _cl_device_id;
struct _cl_context;
struct _cl_command_queue;
struct _cl_mem;
struct _cl_program;
struct _cl_kernel;
using cl_platform_id = _cl_platform_id*;
using cl_device_id = _cl_device_id*;
using cl_context = _cl_context*;
using cl_command_queue = _cl_command_queue*;
using cl_mem = _cl_mem*;
using cl_program = _cl_program*;
using cl_kernel = _cl_kernel*;

constexpr cl_int CL_SUCCESS = 0;
constexpr cl_device_type CL_DEVICE_TYPE_CPU = 1ull << 1;
constexpr cl_device_type CL_DEVICE_TYPE_GPU = 1ull << 2;
constexpr cl_uint CL_DEVICE_TYPE_INFO = 0x1000;
constexpr cl_uint CL_DEVICE_GLOBAL_MEM_SIZE = 0x101F;
constexpr cl_uint CL_DEVICE_MAX_MEM_ALLOC_SIZE = 0x1010;
constexpr cl_uint CL_DEVICE_ENDIAN_LITTLE = 0x1026;
constexpr cl_uint CL_DEVICE_AVAILABLE = 0x1027;
constexpr cl_uint CL_DEVICE_COMPILER_AVAILABLE = 0x1028;
constexpr cl_uint CL_DEVICE_NAME = 0x102B;
constexpr cl_uint CL_DEVICE_LOCAL_MEM_SIZE = 0x1023;
constexpr cl_uint CL_DRIVER_VERSION = 0x102D;
constexpr cl_uint CL_PLATFORM_NAME = 0x0902;
constexpr cl_uint CL_DEVICE_PCI_BUS_INFO_KHR = 0x410F;
constexpr cl_uint CL_DEVICE_PCI_BUS_ID_NV = 0x4008;
constexpr cl_uint CL_DEVICE_PCI_SLOT_ID_NV = 0x4009;
constexpr cl_uint CL_DEVICE_TOPOLOGY_AMD = 0x4037;
constexpr cl_uint CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD = 1;
constexpr cl_uint CL_CONTEXT_PLATFORM = 0x1084;
constexpr cl_uint CL_PROGRAM_BUILD_LOG = 0x1183;
constexpr cl_uint CL_KERNEL_WORK_GROUP_SIZE = 0x11B0;
constexpr cl_uint CL_KERNEL_LOCAL_MEM_SIZE = 0x11B2;
constexpr cl_uint CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE = 0x11B3;
constexpr cl_uint CL_KERNEL_PRIVATE_MEM_SIZE = 0x11B4;
constexpr cl_uint CL_DEVICE_VENDOR = 0x102C;
constexpr cl_mem_flags CL_MEM_READ_WRITE = 1u << 0;
constexpr cl_mem_flags CL_MEM_READ_ONLY = 1u << 2;
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = 1u << 5;
constexpr cl_uint CL_TRUE = 1;
// __local in vaim_verus_lanes: 1024 uint tables, the key, two
// 256-ulong accumulators, 8 uint counts, and 8 lists of 256 uints.
// vaim_verus_sparse is smaller: the AES table and the 18*128 mask,
// 13312 bytes. It must stay under this gate.
constexpr cl_ulong kKernelLocalBytes = 25248;
static_assert(kKernelLocalBytes == (1024u * 4u) + kKeyBytes + (256u * 8u) + (256u * 8u) + (8u * 4u) +
                                        (8u * 256u * 4u),
              "local memory constant drifted from the kernel arrays");

using clGetPlatformIDs_fn = cl_int (*)(cl_uint, cl_platform_id*, cl_uint*);
using clGetPlatformInfo_fn = cl_int (*)(cl_platform_id, cl_uint, size_t, void*, size_t*);
using clGetDeviceIDs_fn = cl_int (*)(cl_platform_id, cl_device_type, cl_uint, cl_device_id*, cl_uint*);
using clGetDeviceInfo_fn = cl_int (*)(cl_device_id, cl_uint, size_t, void*, size_t*);
using clCreateContext_fn = cl_context (*)(const cl_context_properties*, cl_uint, const cl_device_id*,
                                          void (*)(const char*, const void*, size_t, void*), void*, cl_int*);
using clCreateCommandQueue_fn = cl_command_queue (*)(cl_context, cl_device_id, cl_command_queue_properties, cl_int*);
using clCreateCommandQueueWithProperties_fn = cl_command_queue (*)(cl_context, cl_device_id,
                                                                   const cl_context_properties*, cl_int*);
using clCreateProgramWithSource_fn = cl_program (*)(cl_context, cl_uint, const char**, const size_t*, cl_int*);
using clBuildProgram_fn = cl_int (*)(cl_program, cl_uint, const cl_device_id*, const char*,
                                     void (*)(cl_program, void*), void*);
using clGetProgramBuildInfo_fn = cl_int (*)(cl_program, cl_device_id, cl_uint, size_t, void*, size_t*);
using clCreateKernel_fn = cl_kernel (*)(cl_program, const char*, cl_int*);
using clCreateBuffer_fn = cl_mem (*)(cl_context, cl_mem_flags, size_t, void*, cl_int*);
using clSetKernelArg_fn = cl_int (*)(cl_kernel, cl_uint, size_t, const void*);
using clEnqueueNDRangeKernel_fn = cl_int (*)(cl_command_queue, cl_kernel, cl_uint, const size_t*, const size_t*,
                                             const size_t*, cl_uint, const void*, void*);
using clEnqueueReadBuffer_fn = cl_int (*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, void*, cl_uint,
                                          const void*, void*);
using clEnqueueWriteBuffer_fn = cl_int (*)(cl_command_queue, cl_mem, cl_uint, size_t, size_t, const void*, cl_uint,
                                           const void*, void*);
using clGetKernelWorkGroupInfo_fn = cl_int (*)(cl_kernel, cl_device_id, cl_uint, size_t, void*, size_t*);
using clReleaseMemObject_fn = cl_int (*)(cl_mem);
using clReleaseKernel_fn = cl_int (*)(cl_kernel);
using clReleaseProgram_fn = cl_int (*)(cl_program);
using clReleaseCommandQueue_fn = cl_int (*)(cl_command_queue);
using clReleaseContext_fn = cl_int (*)(cl_context);

struct Loader {
    void* lib = nullptr;
    clGetPlatformIDs_fn clGetPlatformIDs = nullptr;
    clGetPlatformInfo_fn clGetPlatformInfo = nullptr;
    clGetDeviceIDs_fn clGetDeviceIDs = nullptr;
    clGetDeviceInfo_fn clGetDeviceInfo = nullptr;
    clCreateContext_fn clCreateContext = nullptr;
    clCreateCommandQueue_fn clCreateCommandQueue = nullptr;
    clCreateCommandQueueWithProperties_fn clCreateCommandQueueWithProperties = nullptr;
    clCreateProgramWithSource_fn clCreateProgramWithSource = nullptr;
    clBuildProgram_fn clBuildProgram = nullptr;
    clGetProgramBuildInfo_fn clGetProgramBuildInfo = nullptr;
    clCreateKernel_fn clCreateKernel = nullptr;
    clCreateBuffer_fn clCreateBuffer = nullptr;
    clSetKernelArg_fn clSetKernelArg = nullptr;
    clEnqueueNDRangeKernel_fn clEnqueueNDRangeKernel = nullptr;
    clEnqueueReadBuffer_fn clEnqueueReadBuffer = nullptr;
    clEnqueueWriteBuffer_fn clEnqueueWriteBuffer = nullptr;
    clGetKernelWorkGroupInfo_fn clGetKernelWorkGroupInfo = nullptr;
    clReleaseMemObject_fn clReleaseMemObject = nullptr;
    clReleaseKernel_fn clReleaseKernel = nullptr;
    clReleaseProgram_fn clReleaseProgram = nullptr;
    clReleaseCommandQueue_fn clReleaseCommandQueue = nullptr;
    clReleaseContext_fn clReleaseContext = nullptr;
};

struct ListedGpu {
    cl_device_id device = nullptr;
    cl_platform_id platform = nullptr;
    char name[256] = {};
    char pci[32] = {};
    char platform_name[256] = {};
    int cpu = 0;
};

struct Slot {
    std::mutex mu;
    int ready = 0;
    cl_context ctx = nullptr;
    cl_command_queue queue = nullptr;
    cl_program program = nullptr;
    cl_kernel kernel = nullptr;
    cl_kernel kernels[kKernelCount] = {};
    size_t locals[kKernelCount] = {};
    // 1 after that kernel matched the CPU on this open.
    int kernel_ok[kKernelCount] = {};
    int kernel_pick = 1;
    cl_device_id device = nullptr;
    cl_mem block_mem = nullptr;
    cl_mem key_mem = nullptr;
    cl_mem scratch = nullptr;
    cl_mem tables = nullptr;
    cl_mem hits = nullptr;
    cl_mem limbs = nullptr;
    size_t local = 32;
    uint32_t step = kInitialStep;
    // Each settled-step line is one log per open, not one per launch.
    int hash_logged = 0;
    uint32_t scratch_n = 0;
    uint32_t counter_at = 0;
    uint64_t target = 0;
    int have_job = 0;
    int local_ok = 0;
    int list_index = 0;
    char name[256] = {};
    char pci[32] = {};
    char platform[256] = {};
    // 1 when auto-tune chose the kernel. An explicit mode leaves this at 0.
    int tune_set = 0;
    // 1 when this open timed the device.
    int tune_measured = 0;
    int tune_mode = -1;
    double tune_rates[kKernelCount] = {};
};

Loader g;
ListedGpu g_listed[kMaxListed];
int g_listed_count = 0;
bool g_listed_ready = false;
char g_forced_platform[128] = {};
Slot g_slots[kMaxSlots];
int g_nslots = 0;
int g_enable = -1;
// -1 keeps VAIM_OPENCL_MODE. An empty VAIM_OPENCL_MODE measures each GPU.
// 0, 1, and 2 are single, lanes, and sparse for every GPU.
int g_mode_override = -1;
// -1 measures that listed device. 0, 1, and 2 reuse a saved kernel.
// Cleared at the end of vaim_gpu_open. An explicit mode ignores these.
// A zero-filled array would select single, so the constructor writes -1.
struct DeviceModes {
    int values[kMaxListed];
    DeviceModes() { clear(); }
    void clear() {
        for (int& value : values) {
            value = -1;
        }
    }
};
DeviceModes g_device_mode;
// -1 keeps VAIM_OPENCL_BENCH. 0 is off. 1 times the three kernels.
int g_bench_override = -1;
// 0 keeps VAIM_OPENCL_BATCH, else the automatic 131072 ceiling.
uint32_t g_batch_cap = 0;
char g_fail[512] = {};
uint32_t g_tables[1024];
bool g_tables_ready = false;
std::mutex g_mu;
// Guards g_fail only. A worker calls this while it holds its slot mutex,
// and open holds g_mu before that slot mutex. Never take g_mu or a slot
// mutex while holding g_diag.
std::mutex g_diag;

constexpr uint8_t kSbox[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9,
    0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f,
    0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07,
    0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3,
    0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58,
    0xcf, 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3,
    0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f,
    0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88,
    0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac,
    0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a,
    0xae, 0x08, 0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70,
    0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11,
    0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf, 0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42,
    0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
};

void set_fail(const char* text) {
    std::lock_guard<std::mutex> lock(g_diag);
    if (!text) {
        g_fail[0] = 0;
        return;
    }
    std::snprintf(g_fail, sizeof(g_fail), "%s", text);
}

void set_fail_if_empty(const char* text) {
    if (!text) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_diag);
    if (g_fail[0] != 0) {
        return;
    }
    std::snprintf(g_fail, sizeof(g_fail), "%s", text);
}

int copy_fail(char* out, size_t len) {
    std::lock_guard<std::mutex> lock(g_diag);
    const int present = g_fail[0] ? 1 : 0;
    if (out && len > 0) {
        std::snprintf(out, len, "%s", g_fail);
    }
    return present;
}

bool env_off() {
    const char* env = std::getenv("VAIM_OPENCL");
    return env && env[0] == '0' && env[1] == 0;
}

bool probe_allowed() {
    if (env_off() || g_enable == 0) {
        return false;
    }
    return g_enable == 1;
}

uint8_t xtime(uint8_t x) {
    return static_cast<uint8_t>((x << 1) ^ ((x & 0x80) ? 0x1b : 0));
}

uint32_t pack_bytes(uint8_t a, uint8_t b, uint8_t c, uint8_t d) {
    return uint32_t(a) | (uint32_t(b) << 8) | (uint32_t(c) << 16) | (uint32_t(d) << 24);
}

void build_tables() {
    if (g_tables_ready) {
        return;
    }
    for (int x = 0; x < 256; ++x) {
        const uint8_t s = kSbox[x];
        const uint8_t s2 = xtime(s);
        const uint8_t s3 = static_cast<uint8_t>(s2 ^ s);
        g_tables[x] = pack_bytes(s2, s, s, s3);
        g_tables[256 + x] = pack_bytes(s3, s2, s, s);
        g_tables[512 + x] = pack_bytes(s, s3, s2, s);
        g_tables[768 + x] = pack_bytes(s, s, s3, s2);
    }
    g_tables_ready = true;
}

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

void release_slot(Slot& s) {
    if (g.clReleaseMemObject) {
        if (s.block_mem) g.clReleaseMemObject(s.block_mem);
        if (s.key_mem) g.clReleaseMemObject(s.key_mem);
        if (s.scratch) g.clReleaseMemObject(s.scratch);
        if (s.tables) g.clReleaseMemObject(s.tables);
        if (s.hits) g.clReleaseMemObject(s.hits);
        if (s.limbs) g.clReleaseMemObject(s.limbs);
    }
    if (g.clReleaseKernel) {
        for (cl_kernel kernel : s.kernels) {
            if (kernel) {
                g.clReleaseKernel(kernel);
            }
        }
    }
    if (g.clReleaseProgram && s.program) g.clReleaseProgram(s.program);
    if (g.clReleaseCommandQueue && s.queue) g.clReleaseCommandQueue(s.queue);
    if (g.clReleaseContext && s.ctx) g.clReleaseContext(s.ctx);
    s.ready = 0;
    s.ctx = nullptr;
    s.queue = nullptr;
    s.program = nullptr;
    s.kernel = nullptr;
    for (cl_kernel& kernel : s.kernels) {
        kernel = nullptr;
    }
    s.kernel_pick = 1;
    for (int& ok : s.kernel_ok) {
        ok = 0;
    }
    s.device = nullptr;
    s.block_mem = nullptr;
    s.key_mem = nullptr;
    s.scratch = nullptr;
    s.tables = nullptr;
    s.hits = nullptr;
    s.limbs = nullptr;
    s.have_job = 0;
    s.local_ok = 0;
    s.local = 32;
    s.step = kInitialStep;
    s.scratch_n = 0;
    s.hash_logged = 0;
    s.list_index = 0;
    s.name[0] = 0;
    s.pci[0] = 0;
    s.platform[0] = 0;
    s.tune_set = 0;
    s.tune_measured = 0;
    s.tune_mode = -1;
    for (double& rate : s.tune_rates) {
        rate = 0;
    }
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

void log_build(cl_program program, cl_device_id device) {
    if (!g.clGetProgramBuildInfo) {
        set_fail("OpenCL kernel failed to build");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL kernel failed to build");
        return;
    }
    size_t len = 0;
    char buf[1400];
    buf[0] = 0;
    const cl_int sized = g.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len);
    if (sized == CL_SUCCESS && len > 0 && len < SIZE_MAX) {
        std::vector<char> full(len + 1, '\0');
        const cl_int read =
            g.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, len, full.data(), nullptr);
        if (read == CL_SUCCESS) {
            full[len] = '\0';
            size_t n = 0;
            while (n + 1 < sizeof(buf) && full[n] != '\0') {
                char c = full[n];
                if (c == '\n' || c == '\r' || c == '\t') {
                    c = ' ';
                }
                buf[n] = c;
                n += 1;
            }
            buf[n] = '\0';
        }
    }
    if (buf[0] == 0) {
        set_fail("OpenCL kernel failed to build");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL kernel failed to build");
    } else {
        set_fail(buf);
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL kernel failed to build: %s", buf);
    }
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

void read_platform_name(cl_platform_id platform, char* out, size_t cap);

constexpr int kMaxRaw = 64;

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

uint32_t choose_batch(cl_device_id device);
bool alloc_scratch(Slot& s, cl_device_id device, int list_index);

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

bool read_driver_version(cl_device_id device, char* out, size_t cap) {
    if (out == nullptr || cap == 0) {
        return false;
    }
    out[0] = 0;
    if (g.clGetDeviceInfo == nullptr) {
        return false;
    }
    const cl_int err = g.clGetDeviceInfo(device, CL_DRIVER_VERSION, cap - 1, out, nullptr);
    out[cap - 1] = 0;
    return err == CL_SUCCESS;
}

struct BuildCall {
    cl_program program;
    cl_device_id device;
    int nvidia;
};

bool text_has_nvidia(const char* text) {
    if (text == nullptr) {
        return false;
    }
    const char needle[] = "nvidia";
    for (size_t i = 0; text[i] != 0; ++i) {
        size_t k = 0;
        while (needle[k] != 0) {
            char c = text[i + k];
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            }
            if (c != needle[k]) {
                break;
            }
            k += 1;
        }
        if (needle[k] == 0) {
            return true;
        }
    }
    return false;
}

int run_cl_build(void* user) {
    auto* call = static_cast<BuildCall*>(user);
    // KEY_LANES is VAIM_KEY_BYTES/16. The kernel keeps the same fallback
    // only when this option is absent. -cl-nv-verbose is NVIDIA-only; other
    // compilers reject an unknown option and the build fails.
    char options[128];
    if (call->nvidia) {
        std::snprintf(options, sizeof(options), "-cl-std=CL1.2 -DKEY_LANES=(%u/16) -cl-nv-verbose",
                      static_cast<unsigned>(VAIM_KEY_BYTES));
    } else {
        std::snprintf(options, sizeof(options), "-cl-std=CL1.2 -DKEY_LANES=(%u/16)",
                      static_cast<unsigned>(VAIM_KEY_BYTES));
    }
    return g.clBuildProgram(call->program, 1, &call->device, options, nullptr, nullptr);
}

struct BuildNote {
    int index;
};

void log_build_progress(const char* message, void* user) {
    auto* note = static_cast<BuildNote*>(user);
    if (message == nullptr || note == nullptr) {
        return;
    }
    vaim_logf(VAIM_LOG_INFO, "gpu", "%s index=%d", message, note->index);
}

int build_was_interrupted(void) { return vaim_interrupt_requested(); }

void exit_during_build(void) {
    vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL kernel build interrupted");
    std::_Exit(0);
}

bool local_mem_covers(cl_device_id device, int list_index) {
    cl_ulong bytes = 0;
    size_t got = 0;
    if (g.clGetDeviceInfo == nullptr) {
        set_fail("OpenCL local memory size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL local memory size was not read index=%d; skipping it",
                  list_index);
        return false;
    }
    const cl_int err = g.clGetDeviceInfo(device, CL_DEVICE_LOCAL_MEM_SIZE, sizeof(bytes), &bytes, &got);
    if (err != CL_SUCCESS || got < sizeof(bytes)) {
        set_fail("OpenCL local memory size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL local memory size was not read index=%d code=%d; skipping it", list_index, int(err));
        return false;
    }
    if (bytes < kKernelLocalBytes) {
        set_fail("OpenCL local memory is too small");
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL local memory is %llu bytes, need %llu index=%d; skipping it",
                  static_cast<unsigned long long>(bytes), static_cast<unsigned long long>(kKernelLocalBytes),
                  list_index);
        return false;
    }
    return true;
}

// -1 when `name` is empty or not one of the three kernel names.
int kernel_named(const char* name) {
    if (name == nullptr || name[0] == 0) {
        return -1;
    }
    for (int i = 0; i < kKernelCount; ++i) {
        if (std::strcmp(name, kOpenClKernels[i].name) == 0) {
            return i;
        }
    }
    return -1;
}

// Copies `text` into `buf` without leading or trailing ASCII space.
const char* trimmed_copy(const char* text, char* buf, size_t cap) {
    if (buf == nullptr || cap == 0) {
        return "";
    }
    buf[0] = 0;
    if (text == nullptr) {
        return buf;
    }
    while (*text == ' ' || *text == '\t' || *text == '\n' || *text == '\r') {
        text += 1;
    }
    std::snprintf(buf, cap, "%s", text);
    size_t n = std::strlen(buf);
    while (n > 0 && (buf[n - 1] == ' ' || buf[n - 1] == '\t' || buf[n - 1] == '\n' || buf[n - 1] == '\r')) {
        n -= 1;
        buf[n] = 0;
    }
    return buf;
}

// -1 when VAIM_OPENCL_MODE is unset. An unknown name warns once and uses lanes.
int kernel_from_env() {
    char buf[64];
    const char* mode = trimmed_copy(std::getenv("VAIM_OPENCL_MODE"), buf, sizeof(buf));
    if (mode[0] == 0) {
        return -1;
    }
    const int named = kernel_named(mode);
    if (named < 0) {
        static int warned = 0;
        if (warned == 0) {
            warned = 1;
            vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL mode %s is unknown; using lanes", mode);
        }
        return kKernelLanes;
    }
    return named;
}

// A flag, config key, or VAIM_OPENCL_MODE names one kernel for every GPU.
bool mode_is_explicit() {
    if (g_mode_override >= 0 && g_mode_override < kKernelCount) {
        return true;
    }
    return kernel_from_env() >= 0;
}

int explicit_mode() {
    if (g_mode_override >= 0 && g_mode_override < kKernelCount) {
        return g_mode_override;
    }
    return kernel_from_env();
}

// Saved kernel for this listed device, or -1 when this open should measure it.
int saved_mode(int list_index) {
    if (list_index < 0 || list_index >= kMaxListed) {
        return -1;
    }
    const int mode = g_device_mode.values[list_index];
    if (mode >= 0 && mode < kKernelCount) {
        return mode;
    }
    return -1;
}

bool batch_allowed(uint32_t n) {
    return n >= (1u << 16) && n <= kBatchMax && (n & (n - 1u)) == 0u;
}

enum class EnvBatch { Absent, Ok, Bad };

EnvBatch read_env_batch(uint32_t* out) {
    const char* text = std::getenv("VAIM_OPENCL_BATCH");
    if (text == nullptr || text[0] == 0) {
        return EnvBatch::Absent;
    }
    uint32_t named = 0;
    if (std::strcmp(text, "64k") == 0 || std::strcmp(text, "64K") == 0) {
        named = 1u << 16;
    } else if (std::strcmp(text, "128k") == 0 || std::strcmp(text, "128K") == 0 || std::strcmp(text, "132k") == 0 ||
               std::strcmp(text, "132K") == 0) {
        named = 1u << 17;
    } else if (std::strcmp(text, "256k") == 0 || std::strcmp(text, "256K") == 0) {
        named = 1u << 18;
    } else if (std::strcmp(text, "512k") == 0 || std::strcmp(text, "512K") == 0) {
        named = 1u << 19;
    } else if (std::strcmp(text, "1m") == 0 || std::strcmp(text, "1M") == 0) {
        named = 1u << 20;
    } else if (std::strcmp(text, "2m") == 0 || std::strcmp(text, "2M") == 0) {
        named = kBatchMax;
    }
    if (batch_allowed(named)) {
        *out = named;
        return EnvBatch::Ok;
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(text, &end, 10);
    if (end != text && end != nullptr && *end == 0 && parsed <= kBatchMax &&
        batch_allowed(static_cast<uint32_t>(parsed))) {
        *out = static_cast<uint32_t>(parsed);
        return EnvBatch::Ok;
    }
    return EnvBatch::Bad;
}

// True when the flag, config, or env named a size. Otherwise the launch
// stays on the automatic 131072 cap and one buffer.
bool explicit_batch(uint32_t* requested) {
    if (batch_allowed(g_batch_cap)) {
        *requested = g_batch_cap;
        return true;
    }
    uint32_t named = 0;
    if (read_env_batch(&named) == EnvBatch::Ok) {
        *requested = named;
        return true;
    }
    *requested = kMaxStep;
    return false;
}

// Largest nonce count for one launch. A set cap still shrinks to the
// scratch that was actually allocated.
uint32_t batch_cap() {
    uint32_t requested = kMaxStep;
    if (explicit_batch(&requested)) {
        return requested;
    }
    uint32_t ignored = 0;
    if (read_env_batch(&ignored) == EnvBatch::Bad) {
        const char* text = std::getenv("VAIM_OPENCL_BATCH");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL batch %s is unknown; using %u", text != nullptr ? text : "",
                  kMaxStep);
    }
    return kMaxStep;
}

bool bench_requested() {
    if (g_bench_override == 0) {
        return false;
    }
    if (g_bench_override > 0) {
        return true;
    }
    return std::getenv("VAIM_OPENCL_BENCH") != nullptr;
}

bool line_has(const char* lower, size_t m, const char* key) {
    size_t kn = 0;
    while (key[kn] != 0) {
        kn += 1;
    }
    if (kn == 0 || m < kn) {
        return false;
    }
    for (size_t i = 0; i + kn <= m; ++i) {
        size_t k = 0;
        while (k < kn && lower[i + k] == key[k]) {
            k += 1;
        }
        if (k == kn) {
            return true;
        }
    }
    return false;
}

// Register lines, and spill lines that are not the zero-spill report.
bool line_mentions_resources(const char* line, size_t n) {
    char lower[200];
    size_t m = n < sizeof(lower) - 1 ? n : sizeof(lower) - 1;
    for (size_t i = 0; i < m; ++i) {
        char c = line[i];
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<char>(c - 'A' + 'a');
        }
        lower[i] = c;
    }
    lower[m] = 0;
    if (line_has(lower, m, "used") && line_has(lower, m, "regist")) {
        return true;
    }
    return line_has(lower, m, "spill") && !line_has(lower, m, "0 bytes spill");
}

void note_ptxas(cl_program program, cl_device_id device, int list_index) {
    if (!g.clGetProgramBuildInfo || program == nullptr) {
        return;
    }
    size_t len = 0;
    if (g.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &len) != CL_SUCCESS || len == 0 ||
        len >= (1u << 22)) {
        return;
    }
    std::vector<char> full(len + 1, '\0');
    if (g.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, len, full.data(), nullptr) != CL_SUCCESS) {
        return;
    }
    full[len] = 0;
    int logged = 0;
    const char* cursor = full.data();
    while (*cursor != 0 && logged < 16) {
        const char* end = cursor;
        while (*end != 0 && *end != '\n' && *end != '\r') {
            end += 1;
        }
        const size_t n = static_cast<size_t>(end - cursor);
        if (n > 0 && line_mentions_resources(cursor, n)) {
            char line[180];
            size_t copy = n < sizeof(line) - 1 ? n : sizeof(line) - 1;
            for (size_t i = 0; i < copy; ++i) {
                char c = cursor[i];
                if (c == '\t') {
                    c = ' ';
                }
                line[i] = c;
            }
            line[copy] = 0;
            vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL build index=%d %s", list_index, line);
            logged += 1;
        }
        cursor = end;
        while (*cursor == '\n' || *cursor == '\r') {
            cursor += 1;
        }
    }
}

void note_kernel_resources(const Slot& s, cl_device_id device, int list_index) {
    if (g.clGetKernelWorkGroupInfo == nullptr) {
        return;
    }
    for (int i = 0; i < kKernelCount; ++i) {
        if (s.kernels[i] == nullptr) {
            continue;
        }
        cl_ulong local_bytes = 0;
        cl_ulong private_bytes = 0;
        const cl_int local_err = g.clGetKernelWorkGroupInfo(
            s.kernels[i], device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(local_bytes), &local_bytes, nullptr);
        const cl_int private_err = g.clGetKernelWorkGroupInfo(
            s.kernels[i], device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(private_bytes), &private_bytes, nullptr);
        if (local_err != CL_SUCCESS && private_err != CL_SUCCESS) {
            continue;
        }
        vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL resources kernel=%s index=%d local_bytes=%llu private_bytes=%llu",
                  kOpenClKernels[i].symbol, list_index, static_cast<unsigned long long>(local_err == CL_SUCCESS ? local_bytes : 0),
                  static_cast<unsigned long long>(private_err == CL_SUCCESS ? private_bytes : 0));
    }
}

bool create_kernels(Slot& s, cl_device_id device, int list_index) {
    if (g.clGetKernelWorkGroupInfo == nullptr) {
        set_fail("OpenCL work-group size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL work-group size was not read index=%d; skipping it", list_index);
        return false;
    }
    for (int i = 0; i < kKernelCount; ++i) {
        cl_int err = CL_SUCCESS;
        s.kernels[i] = g.clCreateKernel(s.program, kOpenClKernels[i].symbol, &err);
        if (!s.kernels[i] || err != CL_SUCCESS) {
            set_fail("OpenCL kernel is missing");
            vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL kernel %s is missing index=%d code=%d; skipping it",
                      kOpenClKernels[i].symbol, list_index, int(err));
            return false;
        }
        size_t max_wg = 0;
        size_t pref = 0;
        const cl_int max_err = g.clGetKernelWorkGroupInfo(
            s.kernels[i], device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);
        const cl_int pref_err = g.clGetKernelWorkGroupInfo(
            s.kernels[i], device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(pref), &pref, nullptr);
        if (max_err != CL_SUCCESS || pref_err != CL_SUCCESS) {
            const cl_int shown = max_err != CL_SUCCESS ? max_err : pref_err;
            set_fail("OpenCL work-group size was not read");
            vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL work-group size was not read index=%d code=%d; skipping it",
                      list_index, int(shown));
            return false;
        }
        s.locals[i] = vaim_opencl_local_size(max_wg, pref);
        // The sparse kernel uses a 128-wide group and a dirty-lane mask for that width.
        if (i == kKernelSparse && max_wg >= 128 && (pref <= 1 || (128 % pref) == 0)) {
            s.locals[i] = 128;
        }
    }
    return true;
}

bool open_device(Slot& s, const ListedGpu& gpu, int list_index) {
    release_slot(s);
    std::snprintf(s.name, sizeof(s.name), "%s", gpu.name);
    std::snprintf(s.pci, sizeof(s.pci), "%s", gpu.pci);
    std::snprintf(s.platform, sizeof(s.platform), "%s", gpu.platform_name);
    s.list_index = list_index;
    s.device = gpu.device;
    cl_int err = CL_SUCCESS;
    const cl_context_properties props[] = {
        static_cast<cl_context_properties>(CL_CONTEXT_PLATFORM),
        reinterpret_cast<cl_context_properties>(gpu.platform),
        0,
    };
    const cl_device_id chosen = gpu.device;
    s.ctx = g.clCreateContext(props, 1, &chosen, nullptr, nullptr, &err);
    if (!s.ctx || err != CL_SUCCESS) {
        set_fail("OpenCL context failed");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL context failed index=%d code=%d; skipping it", list_index, int(err));
        release_slot(s);
        return false;
    }
    err = CL_SUCCESS;
    if (g.clCreateCommandQueueWithProperties) {
        s.queue = g.clCreateCommandQueueWithProperties(s.ctx, chosen, nullptr, &err);
    }
    if (!s.queue && g.clCreateCommandQueue) {
        err = CL_SUCCESS;
        s.queue = g.clCreateCommandQueue(s.ctx, chosen, 0, &err);
    }
    if (!s.queue || err != CL_SUCCESS) {
        set_fail("OpenCL queue failed");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL queue failed index=%d code=%d; skipping it", list_index, int(err));
        release_slot(s);
        return false;
    }
    if (!local_mem_covers(chosen, list_index)) {
        release_slot(s);
        return false;
    }
    s.local_ok = 1;
    const char* source = kVerusOpenCl;
    s.program = g.clCreateProgramWithSource(s.ctx, 1, &source, nullptr, &err);
    if (!s.program || err != CL_SUCCESS) {
        set_fail("OpenCL program failed");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL program failed index=%d code=%d; skipping it", list_index, int(err));
        release_slot(s);
        return false;
    }
    char platform_name[256];
    char driver[128];
    read_platform_name(gpu.platform, platform_name, sizeof(platform_name));
    if (!read_driver_version(chosen, driver, sizeof(driver))) {
        set_fail("OpenCL driver version was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL driver version was not read index=%d; skipping it", list_index);
        release_slot(s);
        return false;
    }
    char device_line[768];
    vaim_format_opencl_device_line(device_line, sizeof(device_line), list_index, platform_name, s.name, driver);
    vaim_logf(VAIM_LOG_INFO, "gpu", "%s", device_line);
    char vendor[128] = {};
    if (g.clGetDeviceInfo != nullptr) {
        g.clGetDeviceInfo(chosen, CL_DEVICE_VENDOR, sizeof(vendor) - 1, vendor, nullptr);
        vendor[sizeof(vendor) - 1] = 0;
    }
    BuildCall call;
    call.program = s.program;
    call.device = chosen;
    call.nvidia = (text_has_nvidia(platform_name) || text_has_nvidia(vendor)) ? 1 : 0;
    BuildNote note;
    note.index = list_index;
    err = vaim_watch_work(run_cl_build, &call, build_was_interrupted, exit_during_build, log_build_progress, &note,
                          vaim_build_progress_seconds());
    if (err != CL_SUCCESS) {
        log_build(s.program, chosen);
        release_slot(s);
        return false;
    }
    if (!create_kernels(s, chosen, list_index)) {
        release_slot(s);
        return false;
    }
    note_ptxas(s.program, chosen, list_index);
    note_kernel_resources(s, chosen, list_index);

    build_tables();
    s.block_mem = g.clCreateBuffer(s.ctx, CL_MEM_READ_ONLY, 64, nullptr, &err);
    s.key_mem = g.clCreateBuffer(s.ctx, CL_MEM_READ_ONLY, kKeyBytes, nullptr, &err);
    if (!alloc_scratch(s, chosen, list_index)) {
        release_slot(s);
        return false;
    }
    s.tables = g.clCreateBuffer(s.ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeof(g_tables), g_tables, &err);
    s.hits = g.clCreateBuffer(s.ctx, CL_MEM_READ_WRITE, (2u + kHitCap) * sizeof(uint32_t), nullptr, &err);
    s.limbs = g.clCreateBuffer(s.ctx, CL_MEM_READ_WRITE, kLimbCap * sizeof(uint64_t), nullptr, &err);
    if (!s.block_mem || !s.key_mem || !s.scratch || !s.tables || !s.hits || !s.limbs) {
        set_fail("OpenCL buffers failed");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL buffers failed index=%d; skipping it", list_index);
        release_slot(s);
        return false;
    }
    if (s.step > s.scratch_n) {
        s.step = s.scratch_n;
    }
    return true;
}

bool set_arg_mem(cl_kernel kernel, cl_uint index, cl_mem mem) {
    return g.clSetKernelArg(kernel, index, sizeof(mem), &mem) == CL_SUCCESS;
}

bool launch(Slot& s, uint64_t start_nonce, uint32_t count, uint32_t mode) {
    if (!s.kernel || !s.have_job || count == 0 || s.counter_at > 44 || s.scratch == nullptr) {
        return false;
    }
    if (count > s.scratch_n) {
        count = s.scratch_n;
    }
    if ((mode == 1 || mode == 2) && count > kLimbCap) {
        return false;
    }
    const uint32_t target_lo = static_cast<uint32_t>(s.target);
    const uint32_t target_hi = static_cast<uint32_t>(s.target >> 32);
    const uint32_t hit_cap = kHitCap;
    cl_uint arg = 0;
    if (!set_arg_mem(s.kernel, arg++, s.block_mem) || !set_arg_mem(s.kernel, arg++, s.key_mem) ||
        !set_arg_mem(s.kernel, arg++, s.scratch) || !set_arg_mem(s.kernel, arg++, s.tables) ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(s.counter_at), &s.counter_at) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(target_lo), &target_lo) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(target_hi), &target_hi) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(start_nonce), &start_nonce) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(count), &count) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(mode), &mode) != CL_SUCCESS ||
        g.clSetKernelArg(s.kernel, arg++, sizeof(hit_cap), &hit_cap) != CL_SUCCESS ||
        !set_arg_mem(s.kernel, arg++, s.hits) || !set_arg_mem(s.kernel, arg++, s.limbs)) {
        set_fail("OpenCL argument setup failed");
        return false;
    }
    if (mode == 0) {
        const uint32_t zeros[2] = {0, 0};
        if (g.clEnqueueWriteBuffer(s.queue, s.hits, CL_TRUE, 0, sizeof(zeros), zeros, 0, nullptr, nullptr) !=
            CL_SUCCESS) {
            set_fail("OpenCL hit buffer write failed");
            return false;
        }
    }
    if (s.local_ok != 1 && !local_mem_covers(s.device, s.list_index)) {
        return false;
    }
    size_t local = s.local == 0 ? 1 : s.local;
    size_t global = count;
    if (local > 1) {
        global = ((static_cast<size_t>(count) + local - 1) / local) * local;
    }
    cl_int err = g.clEnqueueNDRangeKernel(s.queue, s.kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    // Single may run one work-item wide. Lanes returns before hashing at
    // that size, and sparse requires 128. The kernel stays the one chosen
    // when the device was opened.
    if (err != CL_SUCCESS && s.kernel_pick == kKernelSingle && local != 1) {
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL launch failed code=%d index=%d; falling back to local=1", int(err), s.list_index);
        local = 1;
        s.local = 1;
        s.locals[kKernelSingle] = 1;
        global = count;
        err = g.clEnqueueNDRangeKernel(s.queue, s.kernel, 1, nullptr, &global, &local, 0, nullptr, nullptr);
    }
    if (err != CL_SUCCESS) {
        char buf[160];
        std::snprintf(buf, sizeof(buf), "OpenCL launch failed code=%d", int(err));
        set_fail(buf);
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL launch failed code=%d", int(err));
        return false;
    }
    return true;
}

bool upload_job(Slot& s, const uint8_t block[64], const uint8_t key[kKeyBytes], uint32_t counter_at,
                uint64_t target_limb) {
    if (!s.kernel || !s.block_mem || !s.key_mem || counter_at > 44) {
        return false;
    }
    if (g.clEnqueueWriteBuffer(s.queue, s.block_mem, CL_TRUE, 0, 64, block, 0, nullptr, nullptr) != CL_SUCCESS) {
        set_fail("OpenCL block upload failed");
        return false;
    }
    if (g.clEnqueueWriteBuffer(s.queue, s.key_mem, CL_TRUE, 0, kKeyBytes, key, 0, nullptr, nullptr) != CL_SUCCESS) {
        set_fail("OpenCL key upload failed");
        return false;
    }
    s.counter_at = counter_at;
    s.target = target_limb;
    s.have_job = 1;
    return true;
}

bool read_values(Slot& s, uint64_t start, uint32_t count, int which, uint64_t* out) {
    if (!out || count == 0 || count > kLimbCap) {
        return false;
    }
    if (!launch(s, start, count, static_cast<uint32_t>(which))) {
        return false;
    }
    if (g.clEnqueueReadBuffer(s.queue, s.limbs, CL_TRUE, 0, sizeof(uint64_t) * count, out, 0, nullptr, nullptr) !=
        CL_SUCCESS) {
        set_fail("OpenCL limb read failed");
        return false;
    }
    return true;
}

uint64_t cpu_limb(VaimHasher* hasher, uint32_t nonce) {
    uint8_t out[32] = {};
    vaim_hasher_hash_one(hasher, nonce, out);
    uint64_t limb = 0;
    std::memcpy(&limb, out + 24, 8);
    return limb;
}

enum class LimbResult { Ok, Unavailable, Mismatch, Fatal };

// Lanes needs a whole number of 32-wide warps. Sparse is the 128-wide mask.
// Single runs at the clamped local size.
bool kernel_size_ok(const Slot& s, int pick) {
    const size_t local = s.locals[pick];
    if (pick == kKernelLanes) {
        return vaim_opencl_cooperative(static_cast<unsigned>(local)) != 0;
    }
    if (pick == kKernelSparse) {
        return local == 128;
    }
    return local >= 1;
}

LimbResult limb_check(Slot& s) {
    LimbResult result = LimbResult::Fatal;
    vaim_hash_init();
    VaimHasher* hasher = vaim_hasher_new();
    if (!hasher) {
        set_fail("CPU hasher allocation failed");
    } else {
        uint8_t block[1487];
        for (size_t i = 0; i < sizeof(block); ++i) {
            block[i] = static_cast<uint8_t>(i * 17u + 3u);
        }
        if (!vaim_hasher_prepare(hasher, block, sizeof(block))) {
            set_fail("CPU prepare failed");
        } else {
            result = LimbResult::Ok;
            const uint32_t version = 9u;
            const uint32_t offsets[3] = {32u, 36u, 44u};
            for (uint32_t offset : offsets) {
                vaim_hasher_set_counter_at(hasher, offset);
                uint8_t image[64];
                uint8_t key[kKeyBytes];
                uint32_t at = 0;
                if (!vaim_hasher_export_job(hasher, image, key, &at) || !upload_job(s, image, key, at, 0)) {
                    set_fail("job upload failed during the limb check");
                    result = LimbResult::Fatal;
                    break;
                }
                uint64_t got[4] = {};
                if (!read_values(s, 0, 4, 2, got)) {
                    result = LimbResult::Unavailable;
                    break;
                }
                for (uint32_t n = 0; n < 4; ++n) {
                    const uint64_t cpu = vaim_hasher_intermediate(hasher, n);
                    if (got[n] != cpu) {
                        char buf[320];
                        std::snprintf(buf, sizeof(buf),
                                      "version=%u offset=%u nonce=%u stage=intermediate gpu=%016llx cpu=%016llx",
                                      version, offset, n, static_cast<unsigned long long>(got[n]),
                                      static_cast<unsigned long long>(cpu));
                        set_fail(buf);
                        vaim_logf(VAIM_LOG_WARN, "gpu", "GPU hash does not match the CPU (%s)", buf);
                        result = LimbResult::Mismatch;
                        break;
                    }
                }
                if (result != LimbResult::Ok) {
                    break;
                }
                if (!read_values(s, 0, 4, 1, got)) {
                    result = LimbResult::Unavailable;
                    break;
                }
                for (uint32_t n = 0; n < 4; ++n) {
                    const uint64_t cpu = cpu_limb(hasher, n);
                    if (got[n] != cpu) {
                        char buf[320];
                        std::snprintf(buf, sizeof(buf),
                                      "version=%u offset=%u nonce=%u stage=final gpu=%016llx cpu=%016llx", version,
                                      offset, n, static_cast<unsigned long long>(got[n]),
                                      static_cast<unsigned long long>(cpu));
                        set_fail(buf);
                        vaim_logf(VAIM_LOG_WARN, "gpu", "GPU hash does not match the CPU (%s)", buf);
                        result = LimbResult::Mismatch;
                        break;
                    }
                }
                if (result != LimbResult::Ok) {
                    break;
                }
            }
        }
        vaim_hasher_free(hasher);
    }
    s.have_job = 0;
    return result;
}

void use_kernel(Slot& s, int pick) {
    s.kernel_pick = pick;
    s.kernel = s.kernels[pick];
    s.local = s.locals[pick];
}

// Limb-check every kernel that can launch. A numeric mismatch closes the device.
bool limb_check_kernels(Slot& s) {
    for (int i = 0; i < kKernelCount; ++i) {
        s.kernel_ok[i] = 0;
        if (!kernel_size_ok(s, i)) {
            continue;
        }
        use_kernel(s, i);
        const LimbResult result = limb_check(s);
        if (result == LimbResult::Ok) {
            s.kernel_ok[i] = 1;
            continue;
        }
        if (result == LimbResult::Unavailable) {
            continue;
        }
        if (result == LimbResult::Mismatch) {
            vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL kernel %s does not match the CPU", kOpenClKernels[i].symbol);
        }
        return false;
    }
    return true;
}

void log_kernel(const Slot& s) {
    vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL kernel %s index=%d local=%llu", kOpenClKernels[s.kernel_pick].symbol,
              s.list_index, static_cast<unsigned long long>(s.local));
}

// The requested kernel mines when it matched. Otherwise single does, when single matched.
bool select_explicit(Slot& s, int requested) {
    const bool requested_fits = requested >= 0 && requested < kKernelCount && kernel_size_ok(s, requested);
    int pick = -1;
    if (requested >= 0 && requested < kKernelCount && s.kernel_ok[requested]) {
        pick = requested;
    } else if (s.kernel_ok[kKernelSingle]) {
        pick = kKernelSingle;
    }
    if (pick < 0) {
        set_fail_if_empty("no OpenCL kernel passed the limb check");
        return false;
    }
    use_kernel(s, pick);
    s.tune_set = 0;
    s.tune_measured = 0;
    set_fail(nullptr);
    if (pick == requested) {
        log_kernel(s);
    } else {
        vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL kernel %s index=%d local=%llu; %s %s", kOpenClKernels[pick].symbol,
                  s.list_index, static_cast<unsigned long long>(s.local), kOpenClKernels[requested].symbol,
                  requested_fits ? "did not launch" : "cannot launch");
    }
    return true;
}

// A candidate replaces the pick when it is at least 0.5% faster.
// A missing baseline loses only when the candidate has a rate.
bool faster_by_margin(double candidate, double baseline) {
    if (!(baseline > 0.0)) {
        return candidate > 0.0;
    }
    return candidate >= baseline * 1.005;
}

void probe_label(const Slot& s, char* out, size_t cap) {
    if (out == nullptr || cap == 0) {
        return;
    }
    if (s.pci[0] != 0) {
        std::snprintf(out, cap, "pci=%s", s.pci);
    } else if (s.name[0] != 0) {
        std::snprintf(out, cap, "name=%s", s.name);
    } else {
        std::snprintf(out, cap, "index=%d", s.list_index);
    }
}

// Scratch the device will mine with, capped and rounded down to this kernel's local size.
uint32_t probe_count(const Slot& s) {
    uint32_t count = s.scratch_n;
    const uint32_t cap = batch_cap();
    if (count > cap) {
        count = cap;
    }
    const size_t local = s.local == 0 ? 1 : s.local;
    if (local > 1) {
        count = static_cast<uint32_t>(count / local * local);
    }
    return count;
}

// One share-recording launch and its blocking read. The read stays inside the timed interval.
bool probe_once(Slot& s, uint32_t count) {
    if (count == 0 || !launch(s, 0, count, 0)) {
        return false;
    }
    uint32_t header[2] = {};
    return g.clEnqueueReadBuffer(s.queue, s.hits, CL_TRUE, 0, sizeof(header), header, 0, nullptr, nullptr) ==
           CL_SUCCESS;
}

bool time_one(Slot& s, int kind, const char* round, uint32_t* count_out, double* ms_out) {
    use_kernel(s, kind);
    const uint32_t count = probe_count(s);
    if (count_out != nullptr) {
        *count_out = count;
    }
    if (ms_out != nullptr) {
        *ms_out = 0;
    }
    char who[320];
    probe_label(s, who, sizeof(who));
    if (count == 0) {
        vaim_logf(VAIM_LOG_WARN, "gpu", "GPU probe %s round=%s kind=%s failed", who, round, kOpenClKernels[kind].name);
        return false;
    }
    const auto started = std::chrono::steady_clock::now();
    const bool ok = probe_once(s, count);
    const auto elapsed = std::chrono::steady_clock::now() - started;
    const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
    const long long us = std::chrono::duration_cast<std::chrono::microseconds>(elapsed).count();
    if (!ok || !(ms > 0.0)) {
        vaim_logf(VAIM_LOG_WARN, "gpu", "GPU probe %s round=%s kind=%s failed", who, round, kOpenClKernels[kind].name);
        return false;
    }
    if (ms_out != nullptr) {
        *ms_out = ms;
    }
    vaim_logf(VAIM_LOG_INFO, "gpu", "GPU probe %s round=%s kind=%s nonces=%u us=%lld", who, round,
              kOpenClKernels[kind].name, count, us);
    return true;
}

// One discarded warmup launch per kernel, then two counted rounds. The second round
// reverses the order. A failed warmup or counted launch drops that kernel.
bool time_kernels(Slot& s) {
    struct ClearJob {
        Slot& slot;
        ~ClearJob() { slot.have_job = 0; }
    } clear_job{s};
    for (double& rate : s.tune_rates) {
        rate = 0;
    }
    vaim_hash_init();
    VaimHasher* hasher = vaim_hasher_new();
    if (hasher == nullptr) {
        return false;
    }
    uint8_t block[1487];
    for (size_t i = 0; i < sizeof(block); ++i) {
        block[i] = static_cast<uint8_t>(i * 17u + 3u);
    }
    uint8_t image[64];
    uint8_t key[kKeyBytes];
    uint32_t at = 0;
    const bool uploaded = vaim_hasher_prepare(hasher, block, sizeof(block)) &&
                          vaim_hasher_export_job(hasher, image, key, &at) && upload_job(s, image, key, at, 0);
    vaim_hasher_free(hasher);
    if (!uploaded) {
        return false;
    }
    int dead[kKernelCount] = {};
    for (int kind = 0; kind < kKernelCount; ++kind) {
        if (!s.kernel_ok[kind]) {
            dead[kind] = 1;
            continue;
        }
        uint32_t count = 0;
        double ms = 0;
        if (!time_one(s, kind, "warmup", &count, &ms)) {
            dead[kind] = 1;
        }
    }
    double nonces[kKernelCount] = {};
    double millis[kKernelCount] = {};
    int rounds_ok[kKernelCount] = {};
    for (int round = 0; round < 2; ++round) {
        int seq[kKernelCount];
        int n = 0;
        for (int kind = 0; kind < kKernelCount; ++kind) {
            if (dead[kind] == 0) {
                seq[n++] = kind;
            }
        }
        if (round == 1) {
            for (int i = 0; i < n / 2; ++i) {
                const int tmp = seq[i];
                seq[i] = seq[n - 1 - i];
                seq[n - 1 - i] = tmp;
            }
        }
        char round_text[8];
        std::snprintf(round_text, sizeof(round_text), "%d", round);
        for (int i = 0; i < n; ++i) {
            const int kind = seq[i];
            uint32_t count = 0;
            double ms = 0;
            if (!time_one(s, kind, round_text, &count, &ms)) {
                dead[kind] = 1;
                continue;
            }
            nonces[kind] += static_cast<double>(count);
            millis[kind] += ms;
            rounds_ok[kind] += 1;
        }
    }
    bool any = false;
    for (int kind = 0; kind < kKernelCount; ++kind) {
        if (dead[kind] != 0 || rounds_ok[kind] != 2 || !(millis[kind] > 0.0)) {
            s.tune_rates[kind] = 0;
            continue;
        }
        s.tune_rates[kind] = nonces[kind] / millis[kind] / 1000.0;
        any = true;
    }
    return any;
}

// Start from lanes. single, then sparse, replaces the pick when it is at least 0.5% faster.
// When lanes has no rate, the baseline is the first timed kernel in table order.
int pick_fastest(const Slot& s) {
    int pick = -1;
    double best = 0;
    if (s.tune_rates[kKernelLanes] > 0.0) {
        pick = kKernelLanes;
        best = s.tune_rates[kKernelLanes];
    } else {
        for (int kind = 0; kind < kKernelCount; ++kind) {
            if (s.tune_rates[kind] > 0.0) {
                pick = kind;
                best = s.tune_rates[kind];
                break;
            }
        }
    }
    if (pick < 0) {
        return -1;
    }
    const int consider[2] = {kKernelSingle, kKernelSparse};
    for (int kind : consider) {
        if (faster_by_margin(s.tune_rates[kind], best)) {
            pick = kind;
            best = s.tune_rates[kind];
        }
    }
    return pick;
}

// A saved kernel is kept when it still matches. Otherwise the kernels that matched are timed.
bool select_auto(Slot& s, int saved) {
    if (saved >= 0 && s.kernel_ok[saved]) {
        use_kernel(s, saved);
        s.tune_set = 1;
        s.tune_measured = 0;
        s.tune_mode = saved;
        set_fail(nullptr);
        log_kernel(s);
        return true;
    }
    if (!time_kernels(s)) {
        set_fail_if_empty("no OpenCL kernel passed the limb check");
        return false;
    }
    const int pick = pick_fastest(s);
    if (pick < 0) {
        set_fail_if_empty("no OpenCL kernel passed the limb check");
        return false;
    }
    use_kernel(s, pick);
    s.tune_set = 1;
    s.tune_measured = 1;
    s.tune_mode = pick;
    set_fail(nullptr);
    log_kernel(s);
    return true;
}

bool select_kernel(Slot& s) {
    if (!limb_check_kernels(s)) {
        return false;
    }
    if (mode_is_explicit()) {
        return select_explicit(s, explicit_mode());
    }
    return select_auto(s, saved_mode(s.list_index));
}

void bench_kernels(Slot& s) {
    if (!bench_requested()) {
        return;
    }
    vaim_hash_init();
    VaimHasher* hasher = vaim_hasher_new();
    if (!hasher) {
        return;
    }
    uint8_t block[1487];
    for (size_t i = 0; i < sizeof(block); ++i) {
        block[i] = static_cast<uint8_t>(i * 17u + 3u);
    }
    if (!vaim_hasher_prepare(hasher, block, sizeof(block))) {
        vaim_hasher_free(hasher);
        return;
    }
    uint8_t image[64];
    uint8_t key[kKeyBytes];
    uint32_t at = 0;
    if (!vaim_hasher_export_job(hasher, image, key, &at)) {
        vaim_hasher_free(hasher);
        return;
    }
    const int saved = s.kernel_pick;
    for (int i = 0; i < kKernelCount; ++i) {
        if (!s.kernel_ok[i]) {
            vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL bench skipped kernel=%s", kOpenClKernels[i].symbol);
            continue;
        }
        use_kernel(s, i);
        if (!upload_job(s, image, key, at, 0)) {
            vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL bench upload failed kernel=%s", kOpenClKernels[i].symbol);
            continue;
        }
        uint32_t count = s.scratch_n;
        const uint32_t cap = batch_cap();
        if (count > cap) {
            count = cap;
        }
        const size_t local = s.local == 0 ? 1 : s.local;
        if (local > 1) {
            count = static_cast<uint32_t>(count / local * local);
        }
        if (count == 0) {
            continue;
        }
        const auto started = std::chrono::steady_clock::now();
        constexpr int kRounds = 3;
        bool ran = true;
        for (int round = 0; round < kRounds; ++round) {
            if (!launch(s, 0, count, 0)) {
                ran = false;
                break;
            }
        }
        uint32_t header[2] = {};
        if (ran &&
            g.clEnqueueReadBuffer(s.queue, s.hits, CL_TRUE, 0, sizeof(header), header, 0, nullptr, nullptr) !=
                CL_SUCCESS) {
            ran = false;
        }
        const auto elapsed = std::chrono::steady_clock::now() - started;
        const double ms = std::chrono::duration<double, std::milli>(elapsed).count();
        if (!ran || !(ms > 0.0)) {
            vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL bench failed kernel=%s", kOpenClKernels[i].symbol);
            continue;
        }
        const double nonces = static_cast<double>(count) * kRounds;
        const double rate = nonces / ms / 1000.0;
        vaim_logf(VAIM_LOG_INFO, "gpu",
                  "OpenCL bench kernel=%s local=%llu count=%u rounds=%d ms=%.3f rate_mhs=%.3f", kOpenClKernels[i].symbol,
                  static_cast<unsigned long long>(s.local), count, kRounds, ms, rate);
    }
    use_kernel(s, saved);
    s.have_job = 0;
    vaim_hasher_free(hasher);
}

// `ms` is fractional. A fast kernel finishes 2048 nonces in well under one
// millisecond, and truncating that to a whole millisecond froze the step.
void tune(Slot& s, uint32_t done, double ms) {
    if (done == 0 || !(ms > 0.0) || s.step == 0) {
        return;
    }
    if (done < s.step / 2) {
        return;
    }
    const double grown = static_cast<double>(done) * static_cast<double>(kStepTargetMs) / ms;
    uint64_t scaled = 0;
    const uint32_t cap = batch_cap();
    if (grown >= static_cast<double>(cap)) {
        scaled = cap;
    } else if (grown > 0.0) {
        scaled = static_cast<uint64_t>(grown);
    }
    uint32_t lo = s.step / 4;
    if (lo < kMinStep) {
        lo = kMinStep;
    }
    uint32_t hi = s.step * 4;
    if (hi > s.scratch_n) {
        hi = s.scratch_n;
    }
    if (hi > cap) {
        hi = cap;
    }
    if (scaled < lo) {
        scaled = lo;
    }
    if (scaled > hi) {
        scaled = hi;
    }
    s.step = static_cast<uint32_t>(scaled);
}

// One line per open, after the step stops moving.
void note_hash_step(Slot& s, uint32_t launched, uint32_t nonces, double ms) {
    if (s.hash_logged || !(ms > 0.0) || launched == 0 || nonces == 0 || nonces < launched / 2) {
        return;
    }
    const uint32_t next = s.step;
    bool hold = false;
    if (launched == s.scratch_n || launched == kMinStep) {
        hold = next == launched;
    } else {
        const double ratio = static_cast<double>(next) / static_cast<double>(launched);
        hold = ratio > 0.75 && ratio < 1.25;
    }
    if (!hold) {
        return;
    }
    s.hash_logged = 1;
    const double rate_mhs = static_cast<double>(nonces) / ms / 1000.0;
    vaim_logf(VAIM_LOG_INFO, "gpu",
              "Full hash launch settled index=%d step=%u nonces=%u launch_ms=%.3f rate_mhs=%.3f", s.list_index, next,
              nonces, ms, rate_mhs);
}

// Largest nonce count that fits in one scratch buffer. An explicit size may
// use the driver's allocation limit. The automatic path stays inside a
// quarter of the device. A device that does not report a size uses 8192.
uint32_t choose_batch(cl_device_id device) {
    cl_ulong global_mem = 0;
    cl_ulong max_alloc = 0;
    if (!device || !g.clGetDeviceInfo) {
        return 8192u;
    }
    const cl_int mem_err =
        g.clGetDeviceInfo(device, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(global_mem), &global_mem, nullptr);
    const cl_int alloc_err =
        g.clGetDeviceInfo(device, CL_DEVICE_MAX_MEM_ALLOC_SIZE, sizeof(max_alloc), &max_alloc, nullptr);
    if (mem_err != CL_SUCCESS || alloc_err != CL_SUCCESS) {
        return 0;
    }
    uint32_t requested = kMaxStep;
    const bool extra = explicit_batch(&requested);
    cl_ulong budget = max_alloc;
    if (!extra && global_mem != 0) {
        const cl_ulong quarter = global_mem / 4;
        if (budget == 0 || quarter < budget) {
            budget = quarter;
        }
    }
    if (budget == 0) {
        return 8192u;
    }
    uint32_t n = batch_cap();
    while (n > kInitialStep && static_cast<cl_ulong>(n) * kScratchBytes > budget) {
        n >>= 1;
    }
    return n;
}

// One scratch buffer. An explicit size above one allocation steps down
// until clCreateBuffer accepts it.
bool alloc_scratch(Slot& s, cl_device_id device, int list_index) {
    s.scratch = nullptr;
    s.scratch_n = 0;
    uint32_t n = choose_batch(device);
    if (n == 0) {
        set_fail("OpenCL device memory size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL device memory size was not read index=%d; skipping it", list_index);
        return false;
    }
    cl_int err = CL_SUCCESS;
    while (n >= kInitialStep) {
        err = CL_SUCCESS;
        cl_mem buf = g.clCreateBuffer(s.ctx, CL_MEM_READ_WRITE, static_cast<size_t>(n) * kScratchBytes, nullptr, &err);
        if (buf != nullptr && err == CL_SUCCESS) {
            s.scratch = buf;
            break;
        }
        if (buf != nullptr) {
            g.clReleaseMemObject(buf);
        }
        if (n == kInitialStep) {
            break;
        }
        n >>= 1;
    }
    if (s.scratch == nullptr) {
        set_fail("OpenCL buffers failed");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL buffers failed index=%d; skipping it", list_index);
        return false;
    }
    s.scratch_n = n;
    uint32_t requested = kMaxStep;
    explicit_batch(&requested);
    vaim_logf(VAIM_LOG_INFO, "gpu", "OpenCL scratch index=%d requested=%u nonces=%u", list_index, requested,
              s.scratch_n);
    return true;
}

bool write_lines(char* lines, size_t len) {
    if (!lines || len == 0) {
        return g_listed_count == 0;
    }
    const char* rows[kMaxListed];
    char storage[kMaxListed][VAIM_OPENCL_ROW_BYTES];
    const int count = g_listed_count;
    if (count > kMaxListed) {
        return false;
    }
    for (int i = 0; i < count; ++i) {
        int slot = -1;
        for (int n = 0; n < g_nslots; ++n) {
            if (g_slots[n].ready == 1 && g_slots[n].list_index == i) {
                slot = n;
                break;
            }
        }
        std::snprintf(storage[i], sizeof(storage[i]), "%d\t%s\t%s\t%d\n", i, g_listed[i].name, g_listed[i].pci, slot);
        rows[i] = storage[i];
    }
    return vaim_pack_opencl_rows(lines, len, rows, count) == 0;
}

int finish_lines(char* lines, size_t len, int count) {
    if (!write_lines(lines, len)) {
        set_fail("OpenCL device list was truncated");
        return -1;
    }
    return count;
}

Slot* slot_at(int slot) {
    if (slot < 0 || slot >= g_nslots) {
        return nullptr;
    }
    return &g_slots[slot];
}

}  // namespace

extern "C" {

void vaim_gpu_set_enabled(int on) {
    std::lock_guard<std::mutex> lock(g_mu);
    g_enable = on ? 1 : 0;
}

void vaim_gpu_set_platform(const char* name) {
    std::lock_guard<std::mutex> lock(g_mu);
    const char* text = (name != nullptr) ? name : "";
    if (std::strcmp(g_forced_platform, text) != 0) {
        std::snprintf(g_forced_platform, sizeof(g_forced_platform), "%s", text);
        g_listed_ready = false;
    }
}

void vaim_gpu_set_mode(const char* name) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (name == nullptr || name[0] == 0) {
        g_mode_override = -1;
        return;
    }
    const int named = kernel_named(name);
    if (named < 0) {
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL mode %s is unknown; using lanes", name);
        g_mode_override = kKernelLanes;
        return;
    }
    g_mode_override = named;
}

void vaim_gpu_set_device_mode(uint32_t index, int mode) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (index >= static_cast<uint32_t>(kMaxListed)) {
        return;
    }
    if (mode >= 0 && mode < kKernelCount) {
        g_device_mode.values[index] = mode;
    } else {
        g_device_mode.values[index] = -1;
    }
}

int vaim_gpu_tune_result(int slot, int* mode_out, double* rates, int rate_n, int* measured, char* platform,
                         size_t platform_len) {
    std::lock_guard<std::mutex> lock(g_mu);
    Slot* s = slot_at(slot);
    if (s == nullptr) {
        return 0;
    }
    std::lock_guard<std::mutex> slot_lock(s->mu);
    if (s->ready != 1 || s->tune_set != 1) {
        return 0;
    }
    if (mode_out != nullptr) {
        *mode_out = s->tune_mode;
    }
    if (rates != nullptr && rate_n > 0) {
        const int n = rate_n < kKernelCount ? rate_n : kKernelCount;
        for (int i = 0; i < n; ++i) {
            rates[i] = s->tune_rates[i];
        }
        for (int i = n; i < rate_n; ++i) {
            rates[i] = 0;
        }
    }
    if (measured != nullptr) {
        *measured = s->tune_measured;
    }
    if (platform != nullptr && platform_len > 0) {
        std::snprintf(platform, platform_len, "%s", s->platform);
    }
    return 1;
}

void vaim_gpu_set_bench(int on) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (on < 0) {
        g_bench_override = -1;
    } else {
        g_bench_override = on ? 1 : 0;
    }
}

void vaim_gpu_set_batch(uint32_t nonces) {
    std::lock_guard<std::mutex> lock(g_mu);
    if (nonces == 0 || batch_allowed(nonces)) {
        g_batch_cap = nonces;
        return;
    }
    vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL batch %u is unknown; using %u", nonces, kMaxStep);
    g_batch_cap = 0;
}

int vaim_gpu_check_message(char* out, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    return copy_fail(out, len);
}

int vaim_gpu_list(char* lines, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    set_fail(nullptr);
    for (int i = 0; i < g_nslots; ++i) {
        std::lock_guard<std::mutex> slot_lock(g_slots[i].mu);
        release_slot(g_slots[i]);
    }
    g_nslots = 0;
    if (!probe_allowed()) {
        if (env_off() || g_enable == 0) {
            set_fail("OpenCL is off");
            vaim_logf(VAIM_LOG_INFO, "gpu", "GPU hashing is off");
        }
        return finish_lines(lines, len, 0);
    }
    list_gpus();
    return finish_lines(lines, len, g_listed_count);
}

int vaim_gpu_open(const uint32_t* indexes, uint32_t count, char* lines, size_t len) {
    std::lock_guard<std::mutex> lock(g_mu);
    // Rust sets per-device modes before this call. Drop them on every return.
    struct ClearDeviceModes {
        ~ClearDeviceModes() { g_device_mode.clear(); }
    } clear_device_modes;
    set_fail(nullptr);
    for (int i = 0; i < g_nslots; ++i) {
        std::lock_guard<std::mutex> slot_lock(g_slots[i].mu);
        release_slot(g_slots[i]);
    }
    g_nslots = 0;
    if (!probe_allowed()) {
        if (env_off() || g_enable == 0) {
            set_fail("OpenCL is off");
            vaim_logf(VAIM_LOG_INFO, "gpu", "GPU hashing is off");
        }
        return finish_lines(lines, len, 0);
    }
    if (!list_gpus()) {
        return finish_lines(lines, len, 0);
    }
    uint32_t wanted_buf[kMaxSlots];
    uint32_t wanted_n = 0;
    if (!indexes || count == 0) {
        const uint32_t listed = static_cast<uint32_t>(g_listed_count);
        const uint32_t limit = static_cast<uint32_t>(kMaxSlots);
        wanted_n = listed < limit ? listed : limit;
        for (uint32_t i = 0; i < wanted_n; ++i) {
            wanted_buf[i] = i;
        }
    } else {
        for (uint32_t i = 0; i < count && wanted_n < kMaxSlots; ++i) {
            const uint32_t index = indexes[i];
            bool seen = false;
            for (uint32_t j = 0; j < wanted_n; ++j) {
                if (wanted_buf[j] == index) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                wanted_buf[wanted_n++] = index;
            }
        }
    }
    bool saw_failure = false;
    for (uint32_t i = 0; i < wanted_n && g_nslots < kMaxSlots; ++i) {
        const uint32_t index = wanted_buf[i];
        if (index >= static_cast<uint32_t>(g_listed_count)) {
            char buf[96];
            std::snprintf(buf, sizeof(buf), "OpenCL device index=%u is not in the list", index);
            set_fail_if_empty(buf);
            vaim_logf(VAIM_LOG_WARN, "gpu", "%s; skipping it", buf);
            saw_failure = true;
            continue;
        }
        Slot& slot = g_slots[g_nslots];
        if (!open_device(slot, g_listed[index], static_cast<int>(index))) {
            saw_failure = true;
            continue;
        }
        if (!select_kernel(slot)) {
            saw_failure = true;
            release_slot(slot);
            continue;
        }
        // Automatic selection already timed the kernels. An explicit mode keeps the bench.
        if (slot.tune_set != 1) {
            bench_kernels(slot);
        }
        slot.ready = 1;
        g_nslots += 1;
    }
    if (g_nslots == 0 && (saw_failure || g_listed_count > 0)) {
        set_fail_if_empty("no device passed the limb check");
    }
    return finish_lines(lines, len, g_nslots);
}

int vaim_gpu_set_job(int slot, const uint8_t block[64], const uint8_t key[VAIM_KEY_BYTES], uint32_t counter_at,
                     uint64_t target_limb) {
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        s = slot_at(slot);
    }
    if (!s || !block || !key) {
        return 0;
    }
    std::lock_guard<std::mutex> lock(s->mu);
    if (s->ready != 1) {
        return 0;
    }
    return upload_job(*s, block, key, counter_at, target_limb) ? 1 : 0;
}

uint32_t vaim_gpu_step(int slot) {
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        s = slot_at(slot);
    }
    if (!s) {
        return 0;
    }
    std::lock_guard<std::mutex> slot_lock(s->mu);
    if (s->ready != 1) {
        return 0;
    }
    return s->step;
}

int vaim_gpu_batch(int slot, uint64_t start_nonce, uint32_t count, void (*on_share)(uint32_t, void*), void* share_user,
                   int (*stop)(void*), void* stop_user, uint32_t* done_out, uint32_t* shares_out) {
    if (done_out) {
        *done_out = 0;
    }
    if (shares_out) {
        *shares_out = 0;
    }
    Slot* s = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_mu);
        s = slot_at(slot);
    }
    if (!s) {
        return 0;
    }
    uint32_t nonces[kHitCap];
    uint32_t shares = 0;
    {
        std::unique_lock<std::mutex> lock(s->mu);
        if (s->ready != 1 || !s->have_job) {
            return 0;
        }
        if (stop) {
            lock.unlock();
            const int halted = stop(stop_user);
            lock.lock();
            if (s->ready != 1 || !s->have_job) {
                return 0;
            }
            if (halted) {
                return 1;
            }
        }
        if (count == 0) {
            return 1;
        }
        if (count > s->scratch_n) {
            count = s->scratch_n;
        }
        const auto started = std::chrono::steady_clock::now();
        if (!launch(*s, start_nonce, count, 0)) {
            s->ready = -1;
            return 0;
        }
        uint32_t header[2] = {};
        if (g.clEnqueueReadBuffer(s->queue, s->hits, CL_TRUE, 0, sizeof(header), header, 0, nullptr, nullptr) !=
            CL_SUCCESS) {
            set_fail("OpenCL hit read failed");
            s->ready = -1;
            return 0;
        }
        uint32_t n = header[0];
        if (n > kHitCap) {
            n = kHitCap;
        }
        if (n > 0) {
            if (g.clEnqueueReadBuffer(s->queue, s->hits, CL_TRUE, 2u * sizeof(uint32_t), n * sizeof(uint32_t), nonces,
                                      0, nullptr, nullptr) != CL_SUCCESS) {
                set_fail("OpenCL hit read failed");
                s->ready = -1;
                return 0;
            }
            if (header[1]) {
                vaim_logf(VAIM_LOG_WARN, "gpu", "GPU hit buffer filled; some matching nonces were not recorded");
            }
            shares = n;
        }
        const auto elapsed = std::chrono::steady_clock::now() - started;
        const double launch_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        const uint32_t launched = s->step;
        tune(*s, count, launch_ms);
        note_hash_step(*s, launched, count, launch_ms);
        if (done_out) {
            *done_out = count;
        }
        if (shares_out) {
            *shares_out = shares;
        }
    }
    if (on_share) {
        for (uint32_t i = 0; i < shares; ++i) {
            on_share(nonces[i], share_user);
        }
    }
    return 1;
}

}  // extern "C"
