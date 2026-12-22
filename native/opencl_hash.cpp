// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// OpenCL VerusHash 2.3. The CPU uploads one job. Each work-item copies the
// key, writes its nonce, and runs the full hash.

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
constexpr uint32_t kHitCap = 4096;
constexpr uint32_t kLimbCap = 32;
constexpr uint32_t kInitialStep = 2048;
constexpr uint32_t kMinStep = 128;
// One mutable key per nonce. 65536 keys is about 552 MB, enough waves to
// hide the random key gathers without asking a small GPU for more.
constexpr uint32_t kMaxStep = 1u << 16;
constexpr uint32_t kStepTargetMs = 100;
constexpr int kMaxListed = 16;
static_assert(kMaxListed == VAIM_OPENCL_LISTED, "the Rust list holds kMaxListed rows");
static_assert(VAIM_OPENCL_ROW_BYTES == 400, "each device row fits in 400 bytes");
constexpr int kMaxSlots = 8;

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
constexpr cl_uint CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE = 0x11B3;
constexpr cl_mem_flags CL_MEM_READ_WRITE = 1u << 0;
constexpr cl_mem_flags CL_MEM_READ_ONLY = 1u << 2;
constexpr cl_mem_flags CL_MEM_COPY_HOST_PTR = 1u << 5;
constexpr cl_uint CL_TRUE = 1;
// __local in vaim_verus_hash: 1024 uint tables, the key, two
// 256-ulong accumulators, 8 uint counts, and 8 lists of 256 uints.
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
};

Loader g;
ListedGpu g_listed[kMaxListed];
int g_listed_count = 0;
bool g_listed_ready = false;
char g_forced_platform[128] = {};
Slot g_slots[kMaxSlots];
int g_nslots = 0;
int g_enable = -1;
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
    if (g.clReleaseKernel && s.kernel) g.clReleaseKernel(s.kernel);
    if (g.clReleaseProgram && s.program) g.clReleaseProgram(s.program);
    if (g.clReleaseCommandQueue && s.queue) g.clReleaseCommandQueue(s.queue);
    if (g.clReleaseContext && s.ctx) g.clReleaseContext(s.ctx);
    s.ready = 0;
    s.ctx = nullptr;
    s.queue = nullptr;
    s.program = nullptr;
    s.kernel = nullptr;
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
};

int run_cl_build(void* user) {
    auto* call = static_cast<BuildCall*>(user);
    // KEY_LANES is VAIM_KEY_BYTES/16. The kernel keeps the same fallback
    // only when this option is absent.
    char options[80];
    std::snprintf(options, sizeof(options), "-cl-std=CL1.2 -DKEY_LANES=(%u/16)",
                  static_cast<unsigned>(VAIM_KEY_BYTES));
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

bool open_device(Slot& s, const ListedGpu& gpu, int list_index) {
    release_slot(s);
    std::snprintf(s.name, sizeof(s.name), "%s", gpu.name);
    std::snprintf(s.pci, sizeof(s.pci), "%s", gpu.pci);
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
    BuildCall call;
    call.program = s.program;
    call.device = chosen;
    BuildNote note;
    note.index = list_index;
    err = vaim_watch_work(run_cl_build, &call, build_was_interrupted, exit_during_build, log_build_progress, &note,
                          vaim_build_progress_seconds());
    if (err != CL_SUCCESS) {
        log_build(s.program, chosen);
        release_slot(s);
        return false;
    }
    s.kernel = g.clCreateKernel(s.program, "vaim_verus_hash", &err);
    if (!s.kernel || err != CL_SUCCESS) {
        set_fail("OpenCL kernel is missing");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL kernel is missing index=%d code=%d; skipping it", list_index, int(err));
        release_slot(s);
        return false;
    }
    size_t max_wg = 0;
    size_t pref = 0;
    if (g.clGetKernelWorkGroupInfo == nullptr) {
        set_fail("OpenCL work-group size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL work-group size was not read index=%d; skipping it", list_index);
        release_slot(s);
        return false;
    }
    const cl_int max_err =
        g.clGetKernelWorkGroupInfo(s.kernel, chosen, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr);
    const cl_int pref_err = g.clGetKernelWorkGroupInfo(
        s.kernel, chosen, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(pref), &pref, nullptr);
    if (max_err != CL_SUCCESS || pref_err != CL_SUCCESS) {
        const cl_int shown = max_err != CL_SUCCESS ? max_err : pref_err;
        set_fail("OpenCL work-group size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL work-group size was not read index=%d code=%d; skipping it",
                  list_index, int(shown));
        release_slot(s);
        return false;
    }
    // Eight warps of 32. A partial warp takes the solo path instead of racing.
    s.local = vaim_opencl_local_size(max_wg, pref);

    build_tables();
    s.block_mem = g.clCreateBuffer(s.ctx, CL_MEM_READ_ONLY, 64, nullptr, &err);
    s.key_mem = g.clCreateBuffer(s.ctx, CL_MEM_READ_ONLY, kKeyBytes, nullptr, &err);
    uint32_t batch = choose_batch(chosen);
    if (batch == 0) {
        set_fail("OpenCL device memory size was not read");
        vaim_logf(VAIM_LOG_WARN, "gpu", "OpenCL device memory size was not read index=%d; skipping it", list_index);
        release_slot(s);
        return false;
    }
    s.scratch = nullptr;
    while (batch >= kInitialStep) {
        err = CL_SUCCESS;
        s.scratch = g.clCreateBuffer(s.ctx, CL_MEM_READ_WRITE, static_cast<size_t>(batch) * kKeyBytes, nullptr, &err);
        if (s.scratch && err == CL_SUCCESS) {
            break;
        }
        s.scratch = nullptr;
        if (batch == kInitialStep) {
            break;
        }
        batch >>= 1;
    }
    s.scratch_n = s.scratch ? batch : 0;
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
    if (!s.kernel || !s.have_job || count == 0 || s.counter_at > 44) {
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
    if (err != CL_SUCCESS && local != 1) {
        vaim_logf(VAIM_LOG_WARN, "gpu",
                  "OpenCL launch failed code=%d index=%d; falling back to local=1", int(err), s.list_index);
        local = 1;
        s.local = 1;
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

bool limb_check(Slot& s) {
    vaim_hash_init();
    VaimHasher* hasher = vaim_hasher_new();
    if (!hasher) {
        set_fail("CPU hasher allocation failed");
        return false;
    }
    uint8_t block[1487];
    for (size_t i = 0; i < sizeof(block); ++i) {
        block[i] = static_cast<uint8_t>(i * 17u + 3u);
    }
    if (!vaim_hasher_prepare(hasher, block, sizeof(block))) {
        vaim_hasher_free(hasher);
        set_fail("CPU prepare failed");
        return false;
    }
    const uint32_t version = 9u;
    const uint32_t offsets[3] = {32u, 36u, 44u};
    bool ok = true;
    for (uint32_t offset : offsets) {
        vaim_hasher_set_counter_at(hasher, offset);
        uint8_t image[64];
        uint8_t key[kKeyBytes];
        uint32_t at = 0;
        if (!vaim_hasher_export_job(hasher, image, key, &at) ||
            !upload_job(s, image, key, at, 0)) {
            ok = false;
            set_fail("job upload failed during the limb check");
            break;
        }
        uint64_t got[4] = {};
        if (!read_values(s, 0, 4, 2, got)) {
            ok = false;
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
                vaim_logf(VAIM_LOG_WARN, "gpu",
                          "GPU hash does not match the CPU (%s)", buf);
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
        if (!read_values(s, 0, 4, 1, got)) {
            ok = false;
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
                vaim_logf(VAIM_LOG_WARN, "gpu",
                          "GPU hash does not match the CPU (%s)", buf);
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
    }
    vaim_hasher_free(hasher);
    s.have_job = 0;
    return ok;
}

void tune(Slot& s, uint32_t done, int64_t ms) {
    if (done == 0 || ms <= 0 || s.step == 0) {
        return;
    }
    if (done < s.step / 2) {
        return;
    }
    uint64_t scaled = static_cast<uint64_t>(done) * kStepTargetMs / static_cast<uint64_t>(ms);
    uint32_t lo = s.step / 4;
    if (lo < kMinStep) {
        lo = kMinStep;
    }
    uint32_t hi = s.step * 4;
    if (hi > s.scratch_n) {
        hi = s.scratch_n;
    }
    if (hi > kMaxStep) {
        hi = kMaxStep;
    }
    if (scaled < lo) {
        scaled = lo;
    }
    if (scaled > hi) {
        scaled = hi;
    }
    s.step = static_cast<uint32_t>(scaled);
}

// One line per open, after the step stops moving. The tuner still uses whole
// milliseconds. This line keeps the fractional time.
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

// Private keys for one batch. Stay inside one allocation and a quarter of
// the device. A device that does not report a size uses 8192.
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
    cl_ulong budget = max_alloc;
    if (global_mem != 0) {
        const cl_ulong quarter = global_mem / 4;
        if (budget == 0 || quarter < budget) {
            budget = quarter;
        }
    }
    if (budget == 0) {
        return 8192u;
    }
    uint32_t n = kMaxStep;
    while (n > kInitialStep && static_cast<cl_ulong>(n) * kKeyBytes > budget) {
        n >>= 1;
    }
    return n;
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
        if (g_listed_count > 0) {
            wanted_buf[0] = 0;
            wanted_n = 1;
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
        if (!limb_check(slot)) {
            saw_failure = true;
            release_slot(slot);
            continue;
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
        const int64_t clock_ms = std::chrono::duration_cast<std::chrono::milliseconds>(elapsed).count();
        const double launch_ms = std::chrono::duration<double, std::milli>(elapsed).count();
        const uint32_t launched = s->step;
        tune(*s, count, clock_ms);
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
