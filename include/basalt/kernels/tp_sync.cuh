// include/basalt/kernels/tp_sync.cuh - device-side flag, store and load helpers the two-GPU TP=2 kernels share
// (src/kernels/cuda/tp_allreduce.cu, tp_allreduce_fp8.cu, tp_head.cu, and model-specific TP kernels).
#pragma once
#include "basalt/kernels/doorbell.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace basalt::kernels::tp_detail {

// a wait for the other card gives up after this long on the GPU's global timer (ns): the same wall time on any two cards,
// whatever their clocks
constexpr uint64_t kTimeoutNs = 1000000000ULL;

__device__ __forceinline__ uint64_t global_ns() {
    uint64_t t;
#if defined(__HIP_PLATFORM_AMD__)
    t = (uint64_t) wall_clock64() * 10ull;   // the 100 MHz constant clock, in ns
#else
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
#endif
    return t;
}

__device__ __forceinline__ void st_release_sys_u64(uint64_t* ptr, uint64_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_sys_u64(const uint64_t* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    uint64_t val;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#endif
}

__device__ __forceinline__ void st_release_gpu_u64(uint64_t* ptr, uint64_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(ptr, val, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.release.gpu.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#endif
}

__device__ __forceinline__ uint64_t ld_acquire_gpu_u64(const uint64_t* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(ptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    uint64_t val;
    asm volatile("ld.acquire.gpu.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#endif
}

// A wait that times out or sees the abort word: the timeout word marks the pair as failed (the host fails the window
// and resets the pair, tp_sync_recover) and the abort word ends every other wait of the pair on both cards at once.  The
// wait returns false: what it waited for is not there, and nothing made of it may be stored.
__device__ __forceinline__ void give_up(const uint32_t* abort_flag, uint32_t* timeout_flag) {
    doorbell_store_relaxed(timeout_flag, 1u);
    atomicExch_system(const_cast<uint32_t*>(abort_flag), 1u);
    __threadfence_system();
}

// The arrival publishes this block's stores and acquires prior arrivals. Wrap
// in the same operation. Only the winner needs a system release to the peer.
__device__ __forceinline__ bool last_arrival(uint32_t* count, uint32_t blocks) {
    uint32_t old;
#if defined(__HIP_PLATFORM_AMD__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    old = atomicInc(count, blocks - 1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#else
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                 : "=r"(old) : "l"(count), "r"(blocks - 1) : "memory");
#endif
    return old == blocks - 1;
}

__device__ __forceinline__ bool spin_wait_gpu_sig(const uint64_t* sig, uint64_t target,
                                                  const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = global_ns();
    uint32_t spins = 0;
    while (ld_acquire_gpu_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (doorbell_load_relaxed(abort_flag) != 0u ||
                (global_ns() - t0) > kTimeoutNs) {
                give_up(abort_flag, timeout_flag);
                return false;
            }
        }
    }
    return true;
}

__device__ __forceinline__ void st_wt_v4_f32(float4* ptr, float4 val) {
#if defined(__HIP_PLATFORM_AMD__)
    volatile float* d = reinterpret_cast<volatile float*>(ptr);
    d[0] = val.x, d[1] = val.y, d[2] = val.z, d[3] = val.w;
#else
    asm volatile("st.global.wt.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(val.x), "f"(val.y), "f"(val.z), "f"(val.w) : "memory");
#endif
}

__device__ __forceinline__ void st_wt_v4_u32(uint4* ptr, uint4 val) {
#if defined(__HIP_PLATFORM_AMD__)
    volatile uint32_t* d = reinterpret_cast<volatile uint32_t*>(ptr);
    d[0] = val.x, d[1] = val.y, d[2] = val.z, d[3] = val.w;
#else
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(val.x), "r"(val.y), "r"(val.z), "r"(val.w) : "memory");
#endif
}

__device__ __forceinline__ float4 ld_cg_v4_f32(const float4* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    const volatile float* d = reinterpret_cast<const volatile float*>(ptr);
    return make_float4(d[0], d[1], d[2], d[3]);
#else
    float4 val;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(val.x), "=f"(val.y), "=f"(val.z), "=f"(val.w) : "l"(ptr) : "memory");
    return val;
#endif
}

__device__ __forceinline__ uint4 ld_cg_v4_u32(const uint4* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    const volatile uint32_t* d = reinterpret_cast<const volatile uint32_t*>(ptr);
    return make_uint4(d[0], d[1], d[2], d[3]);
#else
    uint4 val;
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(val.x), "=r"(val.y), "=r"(val.z), "=r"(val.w) : "l"(ptr) : "memory");
    return val;
#endif
}

__device__ __forceinline__ void st_wt_u64(uint64_t* ptr, uint64_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    *reinterpret_cast<volatile uint64_t*>(ptr) = val;
#else
    asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#endif
}

__device__ __forceinline__ uint64_t ld_cg_u64(const uint64_t* ptr) {
#if defined(__HIP_PLATFORM_AMD__)
    return *reinterpret_cast<const volatile uint64_t*>(ptr);
#else
    uint64_t val;
    asm volatile("ld.global.cg.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
    return val;
#endif
}

// A 64-bit word that is its own arrival flag: the peer writes it once a turn, the reader spins on the word itself (one
// strong 64-bit access never tears) and empties it for the slot's next turn. The peer reaches that turn only after this
// rank's later exchanges, whose kernels start once this one's writes are done.
constexpr uint64_t kWordEmpty = ~0ull;

__device__ __forceinline__ void st_relaxed_sys_u64(uint64_t* ptr, uint64_t val) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("st.relaxed.sys.global.u64 [%0], %1;" :: "l"(ptr), "l"(val) : "memory");
#endif
}

__device__ __forceinline__ uint64_t ld_relaxed_sys_u64(const uint64_t* ptr) {
    uint64_t val;
#if defined(__HIP_PLATFORM_AMD__)
    val = __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#else
    asm volatile("ld.relaxed.sys.global.u64 %0, [%1];" : "=l"(val) : "l"(ptr) : "memory");
#endif
    return val;
}

// False: the word never came and v is kWordEmpty, which is no value of the peer's.
__device__ __forceinline__ bool take_word(uint64_t* ptr, uint64_t& v, const uint32_t* abort_flag, uint32_t* timeout_flag) {
    bool ok = true;
    v = ld_relaxed_sys_u64(ptr);
    if (v == kWordEmpty) {
        const uint64_t t0 = global_ns();
        uint32_t spins = 0;
        while ((v = ld_relaxed_sys_u64(ptr)) == kWordEmpty) {
            if ((++spins & 4095u) == 0u) {
                if (*reinterpret_cast<const volatile uint32_t*>(abort_flag) != 0u ||
                    (global_ns() - t0) > kTimeoutNs) {
                    give_up(abort_flag, timeout_flag);
                    ok = false;
                    break;
                }
            }
        }
    }
    st_relaxed_sys_u64(ptr, kWordEmpty);   // strong like the peer's store: a plain one would race with it
    return ok;
}

// Strict total order matching sampler.cu: larger finite value wins, lower token id wins ties, -inf/NaN -> 0.
__device__ __forceinline__ uint64_t tp_head_order_key(float v, int32_t id) {
    if (isnan(v) || v == -INFINITY) return 0ull;
    if (v == 0.0f) v = 0.0f;
    const uint32_t b = __float_as_uint(v);
    const uint32_t ord = (b & 0x80000000u) != 0u ? ~b : (b ^ 0x80000000u);
    return ((uint64_t) ord << 32) | (uint32_t) (0xffffffffu - (uint32_t) id);
}

__device__ __forceinline__ float tp_head_key_val(uint64_t key) {
    const uint32_t o = (uint32_t) (key >> 32);
    return __uint_as_float((o & 0x80000000u) != 0u ? (o ^ 0x80000000u) : ~o);
}

__device__ __forceinline__ int32_t tp_head_key_id(uint64_t key) {
    return (int32_t) (0xffffffffu - (uint32_t) key);
}

struct TpHeadKeyDesc {
    __device__ __forceinline__ bool operator()(uint64_t a, uint64_t b) const { return a > b; }
};

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const uint64_t other = __shfl_xor_sync(0xffffffffu, v, o);
        if (other > v) v = other;
    }
    return v;
}

__device__ __forceinline__ bool spin_wait_sig(const uint64_t* sig, uint64_t target,
                                              const uint32_t* abort_flag, uint32_t* timeout_flag) {
    const uint64_t t0 = global_ns();
    uint32_t spins = 0;
    while (ld_acquire_sys_u64(sig) < target) {
        if ((++spins & 4095u) == 0u) {
            if (doorbell_load_relaxed(abort_flag) != 0u ||
                (global_ns() - t0) > kTimeoutNs) {
                give_up(abort_flag, timeout_flag);
                return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::kernels::tp_detail
