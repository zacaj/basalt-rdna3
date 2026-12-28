#pragma once

#include "basalt/kernels/dp4a.hpp"

#include <cstdint>

// The word atomics and fences of the kernels that talk to the host or to another block while they run.  Written as the
// PTX instructions that <cuda/atomic> emits: that header alone takes four times as long to compile as an empty kernel file.

namespace basalt::kernels {

#if defined(__HIP_PLATFORM_AMD__)
// Acquire fences and a relaxed device-scope word load, spelled as the CUDA branch's below.
__device__ __forceinline__ void fence_acquire_device() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); }
__device__ __forceinline__ void fence_acquire_system() { __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, ""); }
__device__ __forceinline__ uint32_t device_load_relaxed(const uint32_t* word) {
    return __hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}

__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word) {
    return __hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
    return __hip_atomic_load(const_cast<uint32_t*>(word), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value) {
    __hip_atomic_store(word, value, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value) {
    __hip_atomic_store(word, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// A non-null abort word takes priority on each designated poll; abort_every is positive.
__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (abort && --until_abort == 0) {
            if (doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        if (doorbell_load_relaxed(flag) == want) {
            __threadfence_system();
            return true;
        }
        spin_pause();
    }
}
#else

__device__ __forceinline__ uint32_t doorbell_load_relaxed(const uint32_t* word) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.b32 %0,[%1];" : "=r"(v) : "l"(word) : "memory");
    return v;
}

__device__ __forceinline__ uint32_t doorbell_load_acquire(const uint32_t* word) {
    uint32_t v;
    asm volatile("ld.acquire.sys.b32 %0,[%1];" : "=r"(v) : "l"(word) : "memory");
    return v;
}

__device__ __forceinline__ void doorbell_store_relaxed(uint32_t* word, uint32_t value) {
    asm volatile("st.relaxed.sys.b32 [%0],%1;" :: "l"(word), "r"(value) : "memory");
}

__device__ __forceinline__ void doorbell_store_release(uint32_t* word, uint32_t value) {
    asm volatile("st.release.sys.b32 [%0],%1;" :: "l"(word), "r"(value) : "memory");
}

// A word other blocks of the card write.
__device__ __forceinline__ uint32_t device_load_relaxed(const uint32_t* word) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.b32 %0,[%1];" : "=r"(v) : "l"(word) : "memory");
    return v;
}

// After a relaxed load that saw the writer's word: what it wrote before is visible.  PTX has no weaker acquire fence.
__device__ __forceinline__ void fence_acquire_system() { asm volatile("fence.acq_rel.sys;" ::: "memory"); }
__device__ __forceinline__ void fence_acquire_device() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }

// A non-null abort word takes priority on each designated poll; abort_every is positive.
__device__ __forceinline__ bool doorbell_spin(const uint32_t* flag, uint32_t want, const uint32_t* abort, int abort_every) {
    int until_abort = abort_every;
    for (;;) {
        if (abort && --until_abort == 0) {
            if (doorbell_load_relaxed(abort)) return false;
            until_abort = abort_every;
        }
        if (doorbell_load_relaxed(flag) == want) {
            fence_acquire_system();
            return true;
        }
        spin_pause();
    }
}
#endif

}  // namespace basalt::kernels
