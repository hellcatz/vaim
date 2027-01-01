// SPDX-License-Identifier: MIT
// Copyright (C) 2026 hellcatz
// OpenCL VerusHash 2.3. The CPU uploads one job. Three kernels hash it:
// single, lanes, and sparse. The mode on vaim_gpu_open picks one kernel for
// every GPU. With no mode and no VAIM_OPENCL_MODE, each GPU is timed and the
// fastest kernel is saved. A kernel that cannot launch uses single when
// single matches the CPU. The bench flag on that open, or VAIM_OPENCL_BENCH,
// times the kernels that matched when a mode was requested.
// Private to the OpenCL host units. The public C API stays in opencl_hash.h.

#pragma once

#include "opencl_hash.h"

#include <mutex>

namespace vaim_ocl {

constexpr uint32_t kKeyBytes = VAIM_KEY_BYTES;
constexpr uint32_t kHitCap = 4096;
constexpr uint32_t kLimbCap = 32;
constexpr uint32_t kInitialStep = 2048;
constexpr uint32_t kMinStep = 128;
// One mutable key per nonce. The automatic cap is 131072 keys in one
// scratch buffer, kept inside a quarter of the device. A 3 GB GPU stays
// at 65536. An explicit power of two up to 2097152 still uses one buffer
// and steps down to the largest allocation the driver accepts.
constexpr uint32_t kMaxStep = 1u << 17;
constexpr int kMaxListed = 16;
static_assert(kMaxListed == VAIM_OPENCL_LISTED, "the Rust list holds kMaxListed rows");
static_assert(VAIM_OPENCL_ROW_BYTES == 400, "each device row fits in 400 bytes");

constexpr int kKernelSingle = 0;
constexpr int kKernelLanes = 1;
constexpr int kKernelCount = 3;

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
constexpr cl_uint CL_TRUE = 1;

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
extern Loader g;
extern ListedGpu g_listed[kMaxListed];
extern int g_listed_count;
extern bool g_listed_ready;
extern char g_forced_platform[128];
extern int g_mode_override;
extern int g_bench_override;
extern uint32_t g_batch_cap;

bool list_gpus();
void read_platform_name(cl_platform_id platform, char* out, size_t cap);
bool local_mem_covers(cl_device_id device, int list_index);
int kernel_named(const char* name);
bool batch_allowed(uint32_t n);
bool open_device(Slot& s, const ListedGpu& gpu, int list_index);
bool select_kernel(Slot& s, const int32_t* device_modes, uint32_t device_mode_count);
void bench_kernels(Slot& s);
void tune(Slot& s, uint32_t done, double ms);
void set_fail(const char* text);
void set_fail_if_empty(const char* text);
void release_slot(Slot& s);
bool launch(Slot& s, uint64_t start_nonce, uint32_t count, uint32_t mode);
bool upload_job(Slot& s, const uint8_t block[64], const uint8_t key[kKeyBytes], uint32_t counter_at,
                uint64_t target_limb);

}  // namespace vaim_ocl
