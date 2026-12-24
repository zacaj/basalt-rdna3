// include/basalt/kernels/ptx_compat.cuh - one-call helpers for the PTX that kernels write inline, each with the NVIDIA asm and
// an AMD body.  A call site names what it wants (a prefetch, an acquire load, an async copy), not the instruction.  The AMD
// bodies are for RDNA3/RDNA4 (wave32): async copies are synchronous there, so their commit/wait calls do nothing and the
// barrier the caller already puts between the copy and its reader is what orders them.
#pragma once
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include "basalt/kernels/hip_wmma.cuh"
#endif

// An instruction with no AMD form (named barriers, ...), in an expression position: the NVIDIA text as written, a trap on AMD
// (no AMD path reaches it; if one ever does, it fails loudly rather than computing wrongly).
#if defined(__HIP_PLATFORM_AMD__)
#define BASALT_PTX_ONLY(...) BASALT_HIP_BODY_UNPORTED()
#else
#define BASALT_PTX_ONLY(...) __VA_ARGS__
#endif

// A hint with no AMD form (a bulk prefetch): the NVIDIA text as written, nothing on AMD.
#if defined(__HIP_PLATFORM_AMD__)
#define BASALT_PTX_HINT(...) ((void) 0)
#else
#define BASALT_PTX_HINT(...) __VA_ARGS__
#endif

namespace basalt::kernels {

#if defined(__HIP_PLATFORM_AMD__)
/// A shared-memory (LDS) offset as the 32-bit value PTX takes, and back to a generic pointer.
__device__ __forceinline__ uint32_t shared_offset(const void* p) {
    return (uint32_t) (uintptr_t) (const __attribute__((address_space(3))) char*) p;
}
__device__ __forceinline__ void* shared_ptr(uint32_t a) { return (void*) (__attribute__((address_space(3))) char*) (uintptr_t) a; }
#endif

/// PTX prmt.b32 in its default mode: selector nibble i picks byte (0..3 of a, 4..7 of b) of output byte i; a nibble's bit 3 replicates
/// the picked byte's sign bit across the output byte (unlike __byte_perm, whose HIP form drops it).
__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t s) {
#if defined(__HIP_PLATFORM_AMD__)
    uint32_t r = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t n = (s >> (4 * i)) & 15u, k = n & 7u;
        uint32_t byte = ((k < 4 ? a >> (8 * k) : b >> (8 * (k - 4)))) & 0xffu;
        if (n & 8u) byte = (byte & 0x80u) ? 0xffu : 0u;
        r |= byte << (8 * i);
    }
    return r;
#else
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s));
    return r;
#endif
}

/// Asks for the line at `p` to be fetched into L2 (a hint; nothing waits on it).
__device__ __forceinline__ void prefetch_l2(const void* p) {
#if defined(__HIP_PLATFORM_AMD__)
    // gfx11 has no global prefetch instruction (the builtin emits nothing there); gfx12 lowers it to a real one
    __builtin_prefetch(p);
#else
    asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p));
#endif
}

/// The global timer in nanoseconds (AMD: the 100 MHz wall clock).
__device__ __forceinline__ unsigned long long globaltimer() {
#if defined(__HIP_PLATFORM_AMD__)
    return (unsigned long long) wall_clock64() * 10ull;
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}

// ----------------------------------------------------------------------------------------------------------- float ops
__device__ __forceinline__ float div_approx_ftz(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    return __fdividef(a, b);
#else
    float r;
    asm("div.approx.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
__device__ __forceinline__ float div_rn(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    return __fdiv_rn(a, b);   // the shim's correctly rounded divide (a plain / is approximate in a fast-math TU)
#else
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#endif
}
__device__ __forceinline__ float fma_rn_ftz(float a, float b, float c) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_fmaf(a, b, c);
#else
    float d;
    asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(d) : "f"(a), "f"(b), "f"(c));
    return d;
#endif
}
__device__ __forceinline__ float ex2_approx_ftz(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_exp2f(x);
#else
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
#endif
}
__device__ __forceinline__ float add_ftz(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    return a + b;
#else
    float d;
    asm("add.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
#endif
}
__device__ __forceinline__ float sub_ftz(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    return a - b;
#else
    float d;
    asm("sub.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
#endif
}
__device__ __forceinline__ float mul_ftz(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    return a * b;
#else
    float d;
    asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
#endif
}
__device__ __forceinline__ float max_ieee(float a, float b) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_fmaxf(a, b);
#else
    float y;
    asm("max.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
#endif
}
__device__ __forceinline__ float abs_ieee(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_fabsf(x);
#else
    float y;
    asm("abs.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#endif
}
__device__ __forceinline__ float rcp_approx_ftz(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return __builtin_amdgcn_rcpf(x);
#else
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#endif
}
__device__ __forceinline__ float tanh_approx(float x) {
#if defined(__HIP_PLATFORM_AMD__)
    return ::tanhf(x);
#else
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#endif
}
/// Two floats to a bf16 pair, round to nearest even: `hi` in the high half, `lo` in the low half.
__device__ __forceinline__ unsigned cvt_bf16x2(float hi, float lo) {
#if defined(__HIP_PLATFORM_AMD__)
    auto one = [](float f) -> unsigned {
        const unsigned u = __float_as_uint(f);
        if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;   // NaN
        return (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    };
    return (one(hi) << 16) | one(lo);
#else
    unsigned h;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(h) : "f"(hi), "f"(lo));
    return h;
#endif
}

/// Two E4M3 bytes (the low 16 bits of `codes`) to an f16 pair; exact.
__device__ __forceinline__ unsigned cvt_f16x2_e4m3x2(unsigned codes) {
#if defined(__HIP_PLATFORM_AMD__)
    auto one = [](unsigned b) -> unsigned {
        const unsigned sign = (b & 0x80u) << 8, e = (b >> 3) & 0xFu, m = b & 7u;
        if (e == 0xFu && m == 7u) return sign | 0x7E00u;                       // NaN
        const float v = e == 0u ? (float) m * (1.0f / 512.0f)                  // subnormal: m * 2^-9
                                : __builtin_ldexpf(1.0f + (float) m * 0.125f, (int) e - 7);
        return sign | __half_as_ushort(__float2half_rn(v));                    // exact: every E4M3 value is an f16
    };
    return one(codes & 0xFFu) | (one((codes >> 8) & 0xFFu) << 16);
#else
    unsigned f;
    asm("{ .reg .b16 v; cvt.u16.u32 v, %1; cvt.rn.f16x2.e4m3x2 %0, v; }" : "=r"(f) : "r"(codes));
    return f;
#endif
}
/// Two bf16 products, each rounded to nearest even.
__device__ __forceinline__ unsigned mul_rn_bf16x2(unsigned a, unsigned b) {
#if defined(__HIP_PLATFORM_AMD__)
    auto f = [](unsigned h) { return __uint_as_float(h << 16); };
    return cvt_bf16x2(f(a >> 16) * f(b >> 16), f(a & 0xFFFFu) * f(b & 0xFFFFu));
#else
    unsigned d;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
    return d;
#endif
}

// -------------------------------------------------------------------------------------- device-scope loads and stores
template <class P>
__device__ __forceinline__ unsigned ld_acquire_u32(const P* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
#else
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}
template <class P>
__device__ __forceinline__ unsigned long long ld_relaxed_u64(const P* p) {
#if defined(__HIP_PLATFORM_AMD__)
    return __hip_atomic_load(reinterpret_cast<const unsigned long long*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    unsigned long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
#endif
}
template <class P>
__device__ __forceinline__ void st_release_u32(P* p, unsigned v) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(reinterpret_cast<unsigned*>(p), v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
template <class P>
__device__ __forceinline__ void st_relaxed_u64(P* p, unsigned long long v) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_store(reinterpret_cast<unsigned long long*>(p), v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" ::"l"(p), "l"(v) : "memory");
#endif
}
template <class P>
__device__ __forceinline__ void red_release_add_u32(P* p, unsigned v) {
#if defined(__HIP_PLATFORM_AMD__)
    __hip_atomic_fetch_add(reinterpret_cast<unsigned*>(p), v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}
/// A 16-byte read-only global load into four registers.
template <class P>
__device__ __forceinline__ void ld_nc_v4(unsigned& x, unsigned& y, unsigned& z, unsigned& w, const P* p) {
#if defined(__HIP_PLATFORM_AMD__)
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    x = v.x; y = v.y; z = v.z; w = v.w;
#else
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(x), "=r"(y), "=r"(z), "=r"(w) : "l"(p));
#endif
}

// ------------------------------------------------------------------------------------------------------ async copies
/// `N` bytes (4, 8 or 16) from global `g` to the shared-memory offset `sa` (a __cvta_generic_to_shared value); `src_bytes` < N
/// copies that many and zero-fills the rest (0: only zeros, `g` not read).  `Cg`: the L2-only form (16 bytes).
template <int N, bool Cg>
__device__ __forceinline__ void cp_async(uint32_t sa, const void* g, int src_bytes = N) {
#if defined(__HIP_PLATFORM_AMD__)
    char* d = static_cast<char*>(shared_ptr(sa));
    if (src_bytes >= N) {
        if constexpr (N == 16) *reinterpret_cast<uint4*>(d) = *reinterpret_cast<const uint4*>(g);
        else if constexpr (N == 8) *reinterpret_cast<uint2*>(d) = *reinterpret_cast<const uint2*>(g);
        else *reinterpret_cast<unsigned*>(d) = *reinterpret_cast<const unsigned*>(g);
    } else {
        const char* s = static_cast<const char*>(g);
#pragma unroll
        for (int i = 0; i < N; ++i) d[i] = i < src_bytes ? s[i] : 0;
    }
#else
    if constexpr (N == 16 && Cg) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(src_bytes));
    } else if constexpr (Cg) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(sa), "l"(g), "n"(N), "r"(src_bytes));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n" ::"r"(sa), "l"(g), "n"(N), "r"(src_bytes));
    }
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
__device__ __forceinline__ void cp_async_wait_all() {
#if !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(__HIP_PLATFORM_AMD__)
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
#endif
}

// ---------------------------------------------------------------------------------------------------- tensor-core MMA
// D += A . B in place (the PTX forms whose C operand is the D registers).  AMD: through hip_wmma's m16n8 emulation.
__device__ __forceinline__ void mma_m16n8k32_u8s8_acc(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                                       unsigned a3, unsigned b0, unsigned b1) {
#if defined(__HIP_PLATFORM_AMD__)
    int d[4] = {c0, c1, c2, c3};
    hip_wmma::mma_m16n8k32_u8s8(d, a0, a1, a2, a3, b0, b1);
    c0 = d[0]; c1 = d[1]; c2 = d[2]; c3 = d[3];
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_m16n8k16_s8_acc(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned b0) {
#if defined(__HIP_PLATFORM_AMD__)
    int d[4] = {c0, c1, c2, c3};
    hip_wmma::mma_m16n8k16_s8(d, (int) a0, (int) a1, (int) b0);
    c0 = d[0]; c1 = d[1]; c2 = d[2]; c3 = d[3];
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
#endif
}
__device__ __forceinline__ void mma_m16n8k32_s8_acc(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1, unsigned a2,
                                                     unsigned a3, unsigned b0, unsigned b1) {
#if defined(__HIP_PLATFORM_AMD__)
    int d[4] = {c0, c1, c2, c3};
    hip_wmma::mma_m16n8k32_s8(d, (int) a0, (int) a1, (int) a2, (int) a3, (int) b0, (int) b1);
    c0 = d[0]; c1 = d[1]; c2 = d[2]; c3 = d[3];
#else
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_m16n8k16_f16_acc(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2,
                                                      unsigned a3, unsigned b0, unsigned b1) {
#if defined(__HIP_PLATFORM_AMD__)
    float d[4] = {c0, c1, c2, c3};
    hip_wmma::mma_m16n8k16_f16(d, a0, a1, a2, a3, b0, b1);
    c0 = d[0]; c1 = d[1]; c2 = d[2]; c3 = d[3];
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma_m16n8k16_bf16_acc(float& c0, float& c1, float& c2, float& c3, unsigned a0, unsigned a1, unsigned a2,
                                                       unsigned a3, unsigned b0, unsigned b1) {
#if defined(__HIP_PLATFORM_AMD__)
    float d[4] = {c0, c1, c2, c3};
    hip_wmma::mma_m16n8k16_bf16(d, a0, a1, a2, a3, b0, b1);
    c0 = d[0]; c1 = d[1]; c2 = d[2]; c3 = d[3];
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// ------------------------------------------------------------------------------------------------------------ ldmatrix
// 8x8 b16 tiles from the shared-memory offset `sa` (one row address per lane, as ldmatrix takes them).  AMD: hip_wmma's shuffles.
template <class T>
__device__ __forceinline__ void ldsm_x2(T& r0, T& r1, uint32_t sa) {
#if defined(__HIP_PLATFORM_AMD__)
    unsigned a, b; hip_wmma::ldsm_x2(a, b, shared_ptr(sa)); r0 = (T) a; r1 = (T) b;
#else
    unsigned a, b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(sa));
    r0 = (T) a; r1 = (T) b;
#endif
}
template <class T>
__device__ __forceinline__ void ldsm_x2_t(T& r0, T& r1, uint32_t sa) {
#if defined(__HIP_PLATFORM_AMD__)
    unsigned a, b; hip_wmma::ldsm_x2_t(a, b, shared_ptr(sa)); r0 = (T) a; r1 = (T) b;
#else
    unsigned a, b;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(sa));
    r0 = (T) a; r1 = (T) b;
#endif
}
template <class T>
__device__ __forceinline__ void ldsm_x4(T& r0, T& r1, T& r2, T& r3, uint32_t sa) {
#if defined(__HIP_PLATFORM_AMD__)
    unsigned a, b, c, d; hip_wmma::ldsm_x4(a, b, c, d, shared_ptr(sa)); r0 = (T) a; r1 = (T) b; r2 = (T) c; r3 = (T) d;
#else
    unsigned a, b, c, d;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(sa));
    r0 = (T) a; r1 = (T) b; r2 = (T) c; r3 = (T) d;
#endif
}
template <class T>
__device__ __forceinline__ void ldsm_x4_t(T& r0, T& r1, T& r2, T& r3, uint32_t sa) {
#if defined(__HIP_PLATFORM_AMD__)
    unsigned a, b, c, d; hip_wmma::ldsm_x4_t(a, b, c, d, shared_ptr(sa)); r0 = (T) a; r1 = (T) b; r2 = (T) c; r3 = (T) d;
#else
    unsigned a, b, c, d;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(sa));
    r0 = (T) a; r1 = (T) b; r2 = (T) c; r3 = (T) d;
#endif
}

}  // namespace basalt::kernels
