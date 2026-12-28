// include/basalt/hip_shim/cuda_runtime.h - CUDA runtime/device compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <cstdio>
#include <cstdlib>
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#ifdef __noinline__
#undef __noinline__
#endif

#include <cstdint>
#include <cstdlib>
#include <type_traits>

// Device code behind `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= N` compiles to NOTHING under HIP (clang defines no __CUDA_ARCH__), so a
// kernel whose whole body is guarded that way launches, does nothing and leaves its outputs untouched without any error.  Such guards get an
// `#elif defined(__HIP_DEVICE_COMPILE__)` branch with this: the kernel traps (the GPU fault report names it) instead of silently being empty.
// If a body is ported to AMD, replace the marker by the port (or add `|| defined(__HIP_DEVICE_COMPILE__)` to the guard).
//
// The marker is a store to an unmapped address, NOT `__builtin_trap()`: on gfx1100 a trap (s_trap) leaves the wave hanging, `mmvq_wide_parity` ran
// 30+ minutes and killing it ended in a compute-ring timeout and a full GPU reset that took the desktop down (2026-12-19).  A page fault is the clean
// path: the HSA runtime prints
//     Memory access fault by GPU node-1 (Agent handle: ...) on address 0x<DEAD0000 + line*4096>. Reason: Page not present or supervisor privilege.
// and aborts the process (exit 134), and the kernel log gets a `[gfxhub] page fault` entry naming the process.  The address is
// 0xDEAD0000 + (source line << 12) (faults report whole pages), so `grep -n "BASALT_HIP_BODY_UNPORTED()"` finds the site: line = (address - 0xDEAD0000) >> 12.
// tests/kernels/hip_unported_fault_test.cu checks this still ends in a clean abort.
// `__builtin_unreachable()` after the store keeps what `__builtin_trap()` gave the compiler: the code behind a marker (the NVIDIA PTX asm that a marker
// replaces, a missing return) is dead and never emitted.
#define BASALT_HIP_BODY_UNPORTED() \
    ((void) (*(volatile int*) (0xDEAD0000ull + (unsigned long long) (__LINE__) * 4096ull) = 1), __builtin_unreachable())

// Types
using cudaError_t = hipError_t;
using cudaStream_t = hipStream_t;
using cudaEvent_t = hipEvent_t;
using cudaGraph_t = hipGraph_t;
using cudaGraphExec_t = hipGraphExec_t;
using cudaGraphNode_t = hipGraphNode_t;
using cudaHostFn_t = hipHostFn_t;
using cudaGraphNodeType = hipGraphNodeType;
using cudaKernelNodeParams = hipKernelNodeParams;
#define cudaGraphNodeTypeKernel hipGraphNodeTypeKernel
#define cudaGraphNodeTypeEmpty hipGraphNodeTypeEmpty
#define cudaGraphNodeGetType hipGraphNodeGetType
#define cudaGraphKernelNodeGetParams hipGraphKernelNodeGetParams
#ifndef CUDART_CB
#define CUDART_CB   // the Windows calling convention of a host callback
#endif
using cudaDeviceProp = hipDeviceProp_t;
using cudaFuncAttributes = hipFuncAttributes;
using cudaPointerAttributes = hipPointerAttribute_t;
using cudaMemcpyKind = hipMemcpyKind;
using cudaDeviceAttr = hipDeviceAttribute_t;
using cudaFuncAttribute = hipFuncAttribute;
using cudaStreamCaptureStatus = hipStreamCaptureStatus;
using cudaFunction_t = hipFunction_t;

// Error codes
#define cudaSuccess hipSuccess
#define cudaErrorNotReady hipErrorNotReady
#define cudaErrorNoDevice hipErrorNoDevice
#define cudaErrorSetOnActiveProcess hipErrorSetOnActiveProcess
#define cudaErrorInvalidDevice hipErrorInvalidDevice
#define cudaErrorInvalidValue hipErrorInvalidValue
#define cudaErrorLaunchFailure hipErrorLaunchFailure
#define cudaErrorUnknown hipErrorUnknown
#define cudaErrorMemoryAllocation hipErrorMemoryAllocation
#define cudaErrorPeerAccessAlreadyEnabled hipErrorPeerAccessAlreadyEnabled

// Memcpy kinds
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyDefault hipMemcpyDefault

// Stream / event / allocation / capture / pointer flags
#define cudaStreamDefault hipStreamDefault
#define cudaStreamNonBlocking hipStreamNonBlocking
#define cudaEventDisableTiming hipEventDisableTiming
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaHostAllocMapped hipHostMallocMapped
#define cudaHostAllocPortable hipHostMallocPortable
#define cudaHostRegisterMapped hipHostRegisterMapped
#define cudaHostRegisterPortable hipHostRegisterPortable
#define cudaMemoryTypeHost hipMemoryTypeHost
#define cudaMemoryTypeUnregistered hipMemoryTypeUnregistered
#define cudaGetErrorName hipGetErrorName
#define cudaStreamCaptureModeThreadLocal hipStreamCaptureModeThreadLocal
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaStreamCaptureModeGlobal hipStreamCaptureModeGlobal
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamCaptureStatusActive hipStreamCaptureStatusActive
#ifndef cudaEventRecordDefault
#define cudaEventRecordDefault hipEventRecordDefault
#endif
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize

// Device attributes
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaDevAttrMaxThreadsPerMultiProcessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define cudaDevAttrMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define cudaDevAttrGlobalMemoryBusWidth hipDeviceAttributeMemoryBusWidth
#define cudaDevAttrMemoryClockRate hipDeviceAttributeMemoryClockRate
#define cudaDevAttrReservedSharedMemoryPerBlock hipDeviceAttributeReservedSharedMemPerBlock
#define cudaDevAttrMaxSharedMemoryPerBlockOptin hipDeviceAttributeSharedMemPerBlockOptin
#define cudaDevAttrWarpSize hipDeviceAttributeWarpSize
#define cudaDevAttrIntegrated hipDeviceAttributeIntegrated
#define cudaDevAttrUnifiedAddressing hipDeviceAttributeUnifiedAddressing
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaDevAttrMaxSharedMemoryPerBlock hipDeviceAttributeMaxSharedMemoryPerBlock
#define cudaDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#define cudaPeekAtLastError hipPeekAtLastError
#define cudaGetSymbolAddress hipGetSymbolAddress

#ifndef __grid_constant__
#define __grid_constant__
#endif

// Runtime API mappings
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMallocHost hipHostMalloc
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostRegister hipHostRegister
#define cudaHostUnregister hipHostUnregister
#define cudaHostGetDevicePointer hipHostGetDevicePointer
#define cudaMemGetInfo hipMemGetInfo
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyPeerAsync hipMemcpyPeerAsync
#define cudaLaunchHostFunc hipLaunchHostFunc
#define cudaMemcpyAttributes hipMemcpyAttributes
#define cudaMemcpySrcAccessOrderStream hipMemcpySrcAccessOrderStream
// CUDA 13's batched copy has no failure-index out-parameter; HIP's takes one
inline cudaError_t cudaMemcpyBatchAsync(void* const* dsts, const void* const* srcs, size_t* sizes, size_t count, hipMemcpyAttributes* attrs,
                                        size_t* attrs_idxs, size_t n_attrs, hipStream_t stream) {
    size_t fail_idx = 0;
    return hipMemcpyBatchAsync(const_cast<void**>(dsts), const_cast<void**>(srcs), sizes, count, attrs, attrs_idxs, n_attrs, &fail_idx, stream);
}
#define cudaMemset hipMemset
#define cudaMemsetAsync hipMemsetAsync
#define cudaGetDevice hipGetDevice
#define cudaSetDevice hipSetDevice
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetPCIBusId hipDeviceGetPCIBusId
#define cudaDeviceCanAccessPeer hipDeviceCanAccessPeer
#define cudaDeviceEnablePeerAccess hipDeviceEnablePeerAccess
#define cudaDeviceDisablePeerAccess hipDeviceDisablePeerAccess
#define cudaDeviceGraphMemTrim hipDeviceGraphMemTrim
#define cudaDeviceGetStreamPriorityRange hipDeviceGetStreamPriorityRange
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaStreamCreate hipStreamCreate
#define cudaStreamCreateWithFlags hipStreamCreateWithFlags
#define cudaStreamCreateWithPriority hipStreamCreateWithPriority
#define cudaStreamDestroy hipStreamDestroy
#define cudaStreamSynchronize hipStreamSynchronize
#define cudaStreamQuery hipStreamQuery
#define cudaStreamWaitEvent hipStreamWaitEvent
#define cudaStreamBeginCapture hipStreamBeginCapture
#define cudaStreamEndCapture hipStreamEndCapture
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaEventCreate hipEventCreate
#define cudaEventCreateWithFlags hipEventCreateWithFlags
#define cudaEventDestroy hipEventDestroy
#define cudaEventRecord hipEventRecord
#define cudaEventSynchronize hipEventSynchronize
#define cudaEventQuery hipEventQuery
#define cudaEventElapsedTime hipEventElapsedTime
#define cudaGraphDestroy hipGraphDestroy
#define cudaGraphExecDestroy hipGraphExecDestroy
#define cudaGraphGetNodes hipGraphGetNodes
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, unsigned long long flags = 0) {
    return hipGraphInstantiateWithFlags(exec, graph, flags);
}
inline cudaError_t cudaGraphInstantiate(cudaGraphExec_t* exec, cudaGraph_t graph, hipGraphNode_t* errNode,
                                        char* logBuffer, size_t bufferSize) {
    return hipGraphInstantiate(exec, graph, errNode, logBuffer, bufferSize);
}
#define cudaGraphInstantiateWithFlags hipGraphInstantiateWithFlags
#define cudaGraphLaunch hipGraphLaunch
template <typename F>
inline cudaError_t cudaFuncGetAttributes(cudaFuncAttributes* attr, F func) {
    return hipFuncGetAttributes(attr, reinterpret_cast<const void*>(func));
}
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F func, cudaFuncAttribute attr, int value) {
    // AMD workgroups get up to 64 KiB of LDS with no opt-in; asking for more is an error (the caller falls back or reports it)
    if (attr == hipFuncAttributeMaxDynamicSharedMemorySize) {
        if (value > 65536 && std::getenv("BASALT_HIP_LDS_TRACE")) std::fprintf(stderr, "hip: LDS opt-in of %d bytes refused (%s)\n", value, __PRETTY_FUNCTION__);
        return value <= 65536 ? hipSuccess : hipErrorInvalidValue;
    }
    if (attr == hipFuncAttributePreferredSharedMemoryCarveout) return hipSuccess;
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}
template <typename F>
inline cudaError_t cudaOccupancyMaxActiveBlocksPerMultiprocessor(int* numBlocks, F func, int blockSize,
                                                                 size_t dynamicSMemSize) {
    return hipOccupancyMaxActiveBlocksPerMultiprocessor(
        numBlocks, reinterpret_cast<const void*>(func), blockSize, dynamicSMemSize);
}
#define cudaPointerGetAttributes hipPointerGetAttributes
#define cudaDriverGetVersion hipDriverGetVersion
#define cudaRuntimeGetVersion hipRuntimeGetVersion
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString

inline cudaError_t cudaInitDevice(int device, unsigned int /*deviceFlags*/, unsigned int /*flags*/) {
    int prev = 0;
    const cudaError_t g = hipGetDevice(&prev);
    const cudaError_t e = hipSetDevice(device);
    if (e != hipSuccess) return e;
    void* p = nullptr;
    const cudaError_t f = hipFree(p);
    if (g == hipSuccess && prev != device) (void) hipSetDevice(prev);
    return f;
}

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
// PTX takes shared-memory addresses as 32-bit offsets; on AMD that is the LDS address space's own pointer value.
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void* p) {
    return (size_t) (uint32_t) (uintptr_t) (const __attribute__((address_space(3))) char*) p;
}

// CUDA's unsigned overload: the bytes are unsigned (the signed one above would read a byte >= 128 as negative).
__device__ __forceinline__ unsigned __dp4a(unsigned a, unsigned b, unsigned c) {
#if defined(__GFX11__)
    return __builtin_amdgcn_udot4(a, b, c, false);   // v_dot4_u32_u8
#else
    unsigned res = c;
    for (int i = 0; i < 4; ++i) res += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    return res;
#endif
}

// gfx12 uses v_dot4_i32_iu8 (sudot4); sdot4 is not supported on RDNA4.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__GFX11__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    int res = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int8_t sb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        res += static_cast<int>(sa) * static_cast<int>(sb);
    }
    return res;
#endif
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcg(const T* ptr) {
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (sizeof(T) == 4 && alignof(T) >= 4) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint32_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 8 && alignof(T) >= 8) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint64_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 2 && alignof(T) >= 2) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint16_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    } else if constexpr (sizeof(T) == 1) {
        return __builtin_bit_cast(T, __scoped_atomic_load_n(reinterpret_cast<const uint8_t*>(ptr), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE));
    }
#endif
    return *ptr;
}

template <typename T, typename std::enable_if<!std::is_same<T, __half>::value && !std::is_same<T, __half2>::value, int>::type = 0>
__device__ __forceinline__ T __ldcs(const T* ptr) {
    return *ptr;
}

// CUDA's cache-policy loads and stores: a plain access here (the hint is not expressible per instruction).
template <typename T> __device__ __forceinline__ T __ldcv(const T* p) { return *p; }
template <typename T> __device__ __forceinline__ T __ldca(const T* p) { return *p; }
template <typename T> __device__ __forceinline__ T __ldlu(const T* p) { return *p; }
template <typename T> __device__ __forceinline__ void __stcs(T* p, T v) { *p = v; }
template <typename T> __device__ __forceinline__ void __stcg(T* p, T v) { *p = v; }
template <typename T> __device__ __forceinline__ void __stwb(T* p, T v) { *p = v; }
template <typename T> __device__ __forceinline__ void __stwt(T* p, T v) { *p = v; }

// Per-byte compare/subtract as word-wide (SWAR) arithmetic: a few ALU ops instead of a four-iteration loop of shifts, compares and selects
// (gfx11 has no SDWA to make the loop cheap).  Exact for every input (checked against the loop forms on the GPU).
__device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) {
    const unsigned int x = a ^ b;
    const unsigned int t = (((x & 0x7f7f7f7fu) + 0x7f7f7f7fu) | x) & 0x80808080u;   // bit 7 of a byte: the byte is not zero
    return (t << 1) - (t >> 7);                                                       // 0x80 -> 0xff per byte
}
__device__ __forceinline__ unsigned int __vcmpeq4(unsigned int a, unsigned int b) { return ~__vcmpne4(a, b); }
__device__ __forceinline__ unsigned int __vabs4(unsigned int a) {
    unsigned int res = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int v = (int) (signed char) ((a >> (8 * i)) & 0xffu);
        res |= (((unsigned) (v < 0 ? -v : v)) & 0xffu) << (8 * i);
    }
    return res;
}

__device__ __forceinline__ unsigned int __vadd4(unsigned int a, unsigned int b) {
    const unsigned int lo = ((a & 0x00ff00ffu) + (b & 0x00ff00ffu)) & 0x00ff00ffu;
    const unsigned int hi = ((a & 0xff00ff00u) + (b & 0xff00ff00u)) & 0xff00ff00u;
    return lo | hi;
}

__device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b) {
    return ((a | 0x80808080u) - (b & 0x7f7f7f7fu)) ^ ((a ^ ~b) & 0x80808080u);   // per byte a - b mod 256, no borrow across bytes
}

__device__ __forceinline__ int __vsubss4(int a, int b) {
    unsigned int res = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int va = static_cast<int8_t>((a >> (8 * i)) & 0xff);
        const int vb = static_cast<int8_t>((b >> (8 * i)) & 0xff);
        int d = va - vb;
        d = d > 127 ? 127 : (d < -128 ? -128 : d);
        res |= (static_cast<unsigned int>(d) & 0xffu) << (8 * i);
    }
    return static_cast<int>(res);
}

__device__ __forceinline__ void __nanosleep(unsigned int /*ns*/) {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_s_sleep(1);
#endif
}

__device__ __forceinline__ void __trap() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_trap();
#else
    abort();
#endif
}

template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_sync(MaskT mask, T var, int srcLane, int width = warpSize) {
    return ::__shfl_sync(static_cast<unsigned long long>(mask), var, srcLane, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_up_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_up_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_down_sync(MaskT mask, T var, unsigned int delta, int width = warpSize) {
    return ::__shfl_down_sync(static_cast<unsigned long long>(mask), var, delta, width);
}
template <typename MaskT, typename T>
__device__ __forceinline__ T _basalt_shfl_xor_sync(MaskT mask, T var, int laneMask, int width = warpSize) {
    return ::__shfl_xor_sync(static_cast<unsigned long long>(mask), var, laneMask, width);
}
template <typename MaskT>
__device__ __forceinline__ unsigned long long _basalt_ballot_sync(MaskT mask, int predicate) {
    return ::__ballot_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_all_sync(MaskT mask, int predicate) {
    return ::__all_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT>
__device__ __forceinline__ int _basalt_any_sync(MaskT mask, int predicate) {
    return ::__any_sync(static_cast<unsigned long long>(mask), predicate);
}
template <typename MaskT, typename T>
__device__ __forceinline__ unsigned long long _basalt_match_any_sync(MaskT mask, T value) {
    return ::__match_any_sync(static_cast<unsigned long long>(mask), value);
}
#define __shfl_sync _basalt_shfl_sync
#define __shfl_up_sync _basalt_shfl_up_sync
#define __shfl_down_sync _basalt_shfl_down_sync
#define __shfl_xor_sync _basalt_shfl_xor_sync
#define __ballot_sync _basalt_ballot_sync
#define __all_sync _basalt_all_sync
#define __any_sync _basalt_any_sync
#define __match_any_sync _basalt_match_any_sync
#endif

// HIP's *_sync reductions take a 64-bit mask (one bit per lane of a wave64); the kernels pass a 32-bit full-warp mask.
#define __reduce_add_sync(mask, v) __reduce_add_sync((unsigned long long) (mask), (v))
#define __reduce_min_sync(mask, v) __reduce_min_sync((unsigned long long) (mask), (v))
#define __reduce_max_sync(mask, v) __reduce_max_sync((unsigned long long) (mask), (v))

// The correctly rounded divide, reciprocal and square root: plain IEEE operations under HIP's default correctly-rounded
// divide/sqrt, since HIP's own __fdiv_rn and friends call an ocml routine that this ROCm's device library does not export.
// In a TU built with -fno-hip-fp32-correctly-rounded-divide-sqrt (the fast-math list) a plain `/` is approximate, so __fdiv_rn
// is a reciprocal plus one fma correction step, which is the correctly rounded quotient for normal operands; anything
// else (zero/inf/nan, subnormal operands or results) takes the plain divide.
__device__ __forceinline__ float basalt_fdiv_rn(float a, float b) {
    const float ab = __builtin_fabsf(a), bb = __builtin_fabsf(b);
    if (!(bb >= 1.1754944e-38f && bb <= 1.0e38f && ab >= 1.1754944e-30f && ab <= 1.0e38f)) return a / b;
#if defined(__HIP_DEVICE_COMPILE__)
    const float r = __builtin_amdgcn_rcpf(b);
#else
    const float r = 1.0f / b;
#endif
    const float q = a * r;
    const float e = __builtin_fmaf(-q, b, a);
    return __builtin_fmaf(e, r, q);
}
#define __fdiv_rn(a, b) basalt_fdiv_rn((a), (b))
#define __frcp_rn(x) (1.0f / (x))
#define __fsqrt_rn(x) __builtin_sqrtf(x)

// runtime names HIP has under a hip prefix
// hipMemcpy2D / hipMemcpy2DAsync refuse (hipErrorInvalidValue) a pitched copy whose rows span several of a virtual-memory range's separate
// mappings (hipMemCreate / hipMemMap: ElasticArray, the KV arenas): a snapshot of a 576-row, 96 KiB-pitch KV array failed that way, while
// the same bytes copy fine as 1D rows.  A rejected pitched copy is halved until the runtime accepts each block (a single row goes 1D);
// a copy the runtime accepts is unchanged.  Never row by row: ~27 us a call, so parking a 141k-token conversation's cells took ~100 s.
inline hipError_t basalt_memcpy2d(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                  hipMemcpyKind kind, hipStream_t stream, bool is_async) {
    const hipError_t e = is_async ? hipMemcpy2DAsync(dst, dpitch, src, spitch, width, height, kind, stream)
                                  : hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
    if (e != hipErrorInvalidValue || width == 0 || height == 0 || width > dpitch || width > spitch) return e;
    (void) hipGetLastError();
    if (height == 1) return is_async ? hipMemcpyAsync(dst, src, width, kind, stream) : hipMemcpy(dst, src, width, kind);
    const size_t top = height / 2;
    const hipError_t te = basalt_memcpy2d(dst, dpitch, src, spitch, width, top, kind, stream, is_async);
    if (te != hipSuccess) return te;
    return basalt_memcpy2d(static_cast<char*>(dst) + top * dpitch, dpitch, static_cast<const char*>(src) + top * spitch, spitch,
                           width, height - top, kind, stream, is_async);
}
inline hipError_t cudaMemcpy2D(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height, hipMemcpyKind kind) {
    return basalt_memcpy2d(dst, dpitch, src, spitch, width, height, kind, nullptr, false);
}
inline hipError_t cudaMemcpy2DAsync(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width, size_t height,
                                    hipMemcpyKind kind, hipStream_t stream = nullptr) {
    return basalt_memcpy2d(dst, dpitch, src, spitch, width, height, kind, stream, true);
}
// hipMemset2DAsync refuses the same ranges: a refused fill is redone one row at a time
inline hipError_t cudaMemset2DAsync(void* dst, size_t pitch, int value, size_t width, size_t height, hipStream_t stream = nullptr) {
    const hipError_t e = hipMemset2DAsync(dst, pitch, value, width, height, stream);
    if (e != hipErrorInvalidValue || width == 0 || height == 0 || width > pitch) return e;
    (void) hipGetLastError();
    for (size_t r = 0; r < height; ++r) {
        const hipError_t re = hipMemsetAsync(static_cast<char*>(dst) + r * pitch, value, width, stream);
        if (re != hipSuccess) return re;
    }
    return hipSuccess;
}
#ifndef cudaMemcpyPeer
#define cudaMemcpyPeer hipMemcpyPeer
#endif
#ifndef cudaGraphUpload
#define cudaGraphUpload hipGraphUpload
#endif
#ifndef cudaGraphInstantiateFlagUseNodePriority
#define cudaGraphInstantiateFlagUseNodePriority hipGraphInstantiateFlagUseNodePriority
#endif
#ifndef cudaEventRecordWithFlags
#define cudaEventRecordWithFlags hipEventRecordWithFlags
#endif
#ifndef cudaEventRecordExternal
#define cudaEventRecordExternal hipEventRecordExternal
#endif
#ifndef cudaStreamPerThread
#define cudaStreamPerThread hipStreamPerThread
#endif
// the tensor-map parameter qualifier of the TMA kernels: AMD has no tensor maps, and the kernels that take one stay unported
#ifndef __grid_constant__
#define __grid_constant__
#endif
#ifndef cudaStreamLegacy
#define cudaStreamLegacy hipStreamLegacy
#endif
#ifndef cudaStreamBeginCaptureToGraph
#define cudaStreamBeginCaptureToGraph hipStreamBeginCaptureToGraph
#endif
#ifndef cudaMemoryTypeDevice
#define cudaMemoryTypeDevice hipMemoryTypeDevice
#endif
#ifndef cudaLimitStackSize
#define cudaLimitStackSize hipLimitStackSize
#endif
#ifndef cudaDeviceSetLimit
#define cudaDeviceSetLimit hipDeviceSetLimit
#endif
#ifndef cudaEventBlockingSync
#define cudaEventBlockingSync hipEventBlockingSync
#endif
#ifndef cudaDeviceScheduleSpin
#define cudaDeviceScheduleSpin hipDeviceScheduleSpin
#endif
#ifndef cudaDeviceMapHost
#define cudaDeviceMapHost hipDeviceMapHost
#endif
#ifndef cudaDevAttrConcurrentKernels
#define cudaDevAttrConcurrentKernels hipDeviceAttributeConcurrentKernels
#endif
#ifndef cudaDevAttrAsyncEngineCount
#define cudaDevAttrAsyncEngineCount hipDeviceAttributeAsyncEngineCount
#endif
#ifndef cudaGraphExecUpdate
#define cudaGraphExecUpdate hipGraphExecUpdate
#endif
#ifndef cudaGraphAddNode
#define cudaGraphAddNode hipGraphAddNode
#endif
#ifndef cudaGraphAddChildGraphNode
#define cudaGraphAddChildGraphNode hipGraphAddChildGraphNode
#endif
#ifndef cudaGraphNodeParams
#define cudaGraphNodeParams hipGraphNodeParams
#endif
#ifndef cudaGraphCreate
#define cudaGraphCreate hipGraphCreate
#endif
#ifndef CUDART_VERSION
#define CUDART_VERSION 12000   // the CUDA runtime API level the sources are written against
#endif

// ---- cudaLaunchKernelEx: a launch configuration with attributes.  HIP has none, so the attributes are honoured where AMD has
// a counterpart: cooperative launch.  Programmatic stream serialization (PDL) is only an overlap hint and is dropped; a thread-block
// cluster larger than one block has no AMD form and fails with cudaErrorNotSupported (callers fall back to a no-cluster kernel).
#if defined(__cplusplus) && !defined(BASALT_SHIM_NO_LAUNCH_EX)
enum cudaLaunchAttributeID { cudaLaunchAttributeCooperative = 1, cudaLaunchAttributeClusterDimension = 2,
                             cudaLaunchAttributeProgrammaticStreamSerialization = 3 };
union cudaLaunchAttributeValue {
    struct { unsigned x, y, z; } clusterDim;
    int programmaticStreamSerializationAllowed;
    int cooperative;
    char pad[64];
};
struct cudaLaunchAttribute { cudaLaunchAttributeID id; cudaLaunchAttributeValue val; };
struct cudaLaunchConfig_t {
    dim3 gridDim, blockDim;
    size_t dynamicSmemBytes;
    hipStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned numAttrs;
};
template <typename... KArgs, typename... Args>
inline hipError_t cudaLaunchKernelEx(const cudaLaunchConfig_t* cfg, void (*kernel)(KArgs...), Args... args) {
    bool coop = false;
    for (unsigned i = 0; i < cfg->numAttrs; ++i) {
        const cudaLaunchAttribute& a = cfg->attrs[i];
        if (a.id == cudaLaunchAttributeCooperative && a.val.cooperative) coop = true;
        if (a.id == cudaLaunchAttributeClusterDimension &&
            (a.val.clusterDim.x > 1 || a.val.clusterDim.y > 1 || a.val.clusterDim.z > 1))
            return hipErrorNotSupported;
    }
    if (coop) {
        void* argv[] = {(void*) &args...};
        return hipLaunchCooperativeKernel((const void*) kernel, cfg->gridDim, cfg->blockDim, argv, cfg->dynamicSmemBytes, cfg->stream);
    }
    hipLaunchKernelGGL(kernel, cfg->gridDim, cfg->blockDim, cfg->dynamicSmemBytes, cfg->stream, KArgs(args)...);
    return hipGetLastError();
}
template <typename K>
inline hipError_t cudaOccupancyMaxActiveClusters(int* n, K, const cudaLaunchConfig_t*) { *n = 0; return hipErrorNotSupported; }
#endif
#ifndef cudaErrorStreamCaptureUnsupported
#define cudaErrorStreamCaptureUnsupported hipErrorStreamCaptureUnsupported
#define cudaErrorStreamCaptureInvalidated hipErrorStreamCaptureInvalidated
#endif
#ifndef cudaEventWaitExternal
#define cudaEventWaitExternal hipEventWaitExternal
#endif
#ifndef cudaThreadExchangeStreamCaptureMode
#define cudaThreadExchangeStreamCaptureMode hipThreadExchangeStreamCaptureMode
#define cudaStreamCaptureMode hipStreamCaptureMode
#endif
#ifndef cudaFuncAttributePreferredSharedMemoryCarveout
#define cudaFuncAttributePreferredSharedMemoryCarveout hipFuncAttributePreferredSharedMemoryCarveout
#define cudaSharedmemCarveoutMaxShared 100
#endif
#ifndef cudaLaunchKernel
#define cudaLaunchKernel hipLaunchKernel
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#endif

// More 32-bit-mask warp operations: HIP wants a 64-bit mask for every *_sync reduction and for __syncwarp.
#define __reduce_or_sync(mask, v) __reduce_or_sync((unsigned long long) (mask), (v))
#define __reduce_and_sync(mask, v) __reduce_and_sync((unsigned long long) (mask), (v))
#define __reduce_xor_sync(mask, v) __reduce_xor_sync((unsigned long long) (mask), (v))
#if defined(__HIPCC__)   // the HIP compiler only: host C++ compiled by gcc has no device functions
static __device__ __forceinline__ void _basalt_syncwarp(unsigned long long mask = ~0ull) { __syncwarp(mask); }
#define __syncwarp(...) _basalt_syncwarp(__VA_ARGS__)
#endif

// double-precision directed square roots (HIP's call ocml routines this ROCm does not export)
#if defined(__HIPCC__)
#undef __dsqrt_rn
#define __dsqrt_rn(x) __builtin_sqrt(x)
static __device__ __forceinline__ double _basalt_next_up(double x) {   // the next double toward +inf (x finite)
    unsigned long long u = __double_as_longlong(x);
    if (x == 0.0) return __longlong_as_double(1ull);
    return __longlong_as_double((long long) (x > 0.0 ? u + 1 : u - 1));
}
static __device__ __forceinline__ double _basalt_next_down(double x) {
    return -_basalt_next_up(-x);
}
static __device__ __forceinline__ double _basalt_dsqrt_ru(double x) {
    double s = __builtin_sqrt(x);
    return __builtin_fma(s, s, -x) < 0.0 ? _basalt_next_up(s) : s;
}
static __device__ __forceinline__ double _basalt_dsqrt_rd(double x) {
    double s = __builtin_sqrt(x);
    return __builtin_fma(s, s, -x) > 0.0 ? _basalt_next_down(s) : s;
}
#undef __dsqrt_ru
#undef __dsqrt_rd
#define __dsqrt_ru(x) _basalt_dsqrt_ru(x)
#define __dsqrt_rd(x) _basalt_dsqrt_rd(x)
#endif
// the driver entry-point query: there is no CUDA driver here, so nothing is found (TMA descriptor encoders stay null)
#if defined(__cplusplus)
typedef int cudaDriverEntryPointQueryResult;
#define cudaDriverEntryPointSuccess 0
#ifndef cudaEnableDefault
#define cudaEnableDefault 0
#endif
inline hipError_t cudaGetDriverEntryPointByVersion(const char*, void** p, int, unsigned long long, cudaDriverEntryPointQueryResult* q) {
    *p = nullptr; *q = 1; return hipSuccess;
}
inline hipError_t cudaGetDriverEntryPoint(const char*, void** p, unsigned long long, cudaDriverEntryPointQueryResult* q) {
    *p = nullptr; *q = 1; return hipSuccess;
}
#endif

#if defined(__HIPCC__)
#undef __ddiv_rn
#define __ddiv_rn(a, b) ((a) / (b))
#endif
// thread-block clusters: AMD has none.  The attribute is dropped; a kernel that reads cluster state is trapped where it does.
#undef __cluster_dims__
#define __cluster_dims__(...)
#ifndef cudaDevAttrL2CacheSize
#define cudaDevAttrL2CacheSize hipDeviceAttributeL2CacheSize
#endif
#ifndef cudaMemcpyToSymbol
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define cudaMemcpyFromSymbol hipMemcpyFromSymbol
#define cudaMemcpyToSymbolAsync hipMemcpyToSymbolAsync
#endif
#if defined(__HIPCC__)
// programmatic dependent launch (an overlap hint): nothing to do, the dependent grid starts after the kernel ends
static __device__ __forceinline__ void cudaTriggerProgrammaticLaunchCompletion() {}
static __device__ __forceinline__ void cudaGridDependencySynchronize() {}
#endif
#ifdef __cplusplus
typedef hipDataType cudaDataType_t;
typedef hipDataType cudaDataType;
#endif
#ifndef CUDA_R_32F
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define CUDA_R_8I HIP_R_8I
#define CUDA_R_32I HIP_R_32I
#define CUDA_R_8F_E4M3 HIP_R_8F_E4M3
#define CUDA_R_8F_E5M2 HIP_R_8F_E5M2
#endif

// The compute capability the sources test for features (clusters and programmatic launch at 9, Blackwell's FP4 at 12, mma.sync at 8):
// an AMD card answers as an Ampere-class 8.0, the tier of CUDA code that has none of the Hopper and Blackwell machinery.
#ifdef __cplusplus
inline hipError_t cudaDeviceGetAttribute(int* value, hipDeviceAttribute_t attr, int device) {
    const hipError_t e = hipDeviceGetAttribute(value, attr, device);
    if (e == hipSuccess) {
        if (attr == hipDeviceAttributeComputeCapabilityMajor) *value = 8;
        else if (attr == hipDeviceAttributeComputeCapabilityMinor) *value = 0;
    }
    return e;
}
#endif

// HIP's __byte_perm is a software loop (~15 scalar ops a call).  v_perm_b32 does the byte selection in one instruction with a byte selector
// (0..7) per output byte where PTX's prmt has a nibble: {x, y} are the bytes 0..3, 4..7 in both.  The nibble's bit 3 must be DROPPED: it is
// prmt's "replicate the selected byte's sign" mode, but __byte_perm — the intrinsic being replaced — is 3-bit-selector-only (ROCm's own
// software version masks with 0x07, and CUDA callers such as llama.cpp's IQ4 table decode rely on bit 3 being inert).  Sign replication
// belongs to raw prmt asm only (src/kernels/cuda/gu2.cuh).  Replicating here corrupted every data-derived selector: the Q2_0 crumb decoders
// (mmq_load_tiles.cuh and friends) pass adjacent codes' MSBs in bit 3, and the fix-up zeroed codes 2/3 (+d, +2d) whenever it was set —
// 12.9% of lanes on the real FN weights, whose expert downs are Q2_0 in 30/48 layers (prefill_mmq_tiles_test: relative RMS 0.69 before
// this fix, clean after).  A constant selector without bit 3 still costs one instruction.
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
__device__ __forceinline__ unsigned int basalt_byte_perm(unsigned int x, unsigned int y, unsigned int s) {
    const unsigned int sel = (s & 0x7u) | ((s & 0x70u) << 4) | ((s & 0x700u) << 8) | ((s & 0x7000u) << 12);
    return __builtin_amdgcn_perm(y, x, sel);
}
#define __byte_perm(x, y, s) basalt_byte_perm(x, y, s)
#endif
