// src/kernels/cuda/native_mmvq_hip_q256_decode.cuh - what native_mmvq_hip_q256.cu's kernel unpacks: one 256-weight block
// of every GGUF type but Q4_K's family, into int8 WMMA fragments.  HIP (gfx11) only.
//
// Adapted from Strata engine/src/glimmer/hip (glimmer_hip_wmma.cuh, glimmer_hip_compat.hpp), under the MIT licence
// of Gufo, which it comes with:
//
// MIT License
//
// Copyright (c) 2026 Francesco Moca
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#pragma once

#include "basalt/kernels/ptx_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <cstddef>
#include <cstdint>

#define GLIMMER_HIP_IS_GFX12 0
#define GLIMMER_HIP_IS_GFX11 1
#define GLIMMER_HIP_HAS_WMMA 1

namespace basalt::kernels::hip_q256 {
namespace hip_dev {

// Native signed 4x8-bit dot product (v_dot4_i32_iu8 on RDNA3/3.5/4, v_dot4_i32_i8 on RDNA2).
__device__ __forceinline__ int dp4a(int a, int b, int c) {
#if (GLIMMER_HIP_IS_GFX11 || GLIMMER_HIP_IS_GFX12) && __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif GLIMMER_HIP_IS_GFX103 && __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const int sa = static_cast<int8_t>((ua >> (lane * 8)) & 0xffu);
        const int sb = static_cast<int8_t>((ub >> (lane * 8)) & 0xffu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
#endif
}

constexpr uint32_t kHigh = 0x80808080u;
__device__ __forceinline__ int vsub4(int a, int b) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    return static_cast<int>(((ua | kHigh) - (ub & ~kHigh)) ^ ((ua ^ ~ub) & kHigh));
}

// 6-instruction v_perm_b32 16-entry LUT lookup for 8 packed nibbles in q4 (even -> .x, odd -> .y).
__device__ __forceinline__ int2 vperm_lut16(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t q_even = q4;
    const uint32_t q_odd  = q4 >> 4;
    const uint32_t sel_e  = q_even & 0x07070707u;
    const uint32_t sel_o  = q_odd  & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, sel_e);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, sel_o);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, sel_e);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, sel_o);
    const uint32_t vx = __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1));
    const uint32_t vy = __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd  & 0x08080808u) >> 1));
    return make_int2(static_cast<int>(vx), static_cast<int>(vy));
}

// IQ4_NL / IQ4_XS codebook: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
__device__ __forceinline__ int2 iq4_lut16(uint32_t q4) {
    return vperm_lut16(q4, 0xBFAD9881u, 0xF6EADDCFu, 0x26190D01u, 0x71594535u);
}

// Lossless repacked IQ3_XXS halved codebook: {+2,+6,+10,+14, +18,+22,+26,+31, -2,-6,-10,-14, -18,-22,-26,-31}
__device__ __forceinline__ int2 iq3xxs_lut16(uint32_t q4) {
    return vperm_lut16(q4, 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu);
}

// Lossless repacked RP_Q2 (IQ1_S / IQ1_M): 1-instruction v_perm_b32 unpack of 4 x 2-bit codes -> int8x4
// neg=false (+1): {-7, +1, +9, 0} = 0x000901F9; neg=true (-1): {-9, -1, +7, 0} = 0x0007FFF7.
__device__ __forceinline__ int rp_q2_unpack4(uint8_t b, bool neg) {
    const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
    const uint32_t sel = (static_cast<uint32_t>(b) & 3u) |
                         ((static_cast<uint32_t>(b >> 2) & 3u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 3u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 3u) << 24);
    return static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, sel));
}

// Lossless repacked RP_Q3 (IQ2_XXS / IQ2_XS / IQ2_S): 1-instruction v_perm_b32 unpack of 4 x 3-bit codes -> int8x4
// {0:+8, 1:+25, 2:+43, 3:0, 4:-8, 5:-25, 6:-43, 7:0}.
__device__ __forceinline__ int rp_q3_unpack4(uint32_t sel) {
    return static_cast<int>(__builtin_amdgcn_perm(0x00D5E7F8u, 0x002B1908u, sel));
}

// 3-instruction sign expansion & bytewise two's complement for IQ3_XXS / IQ3_S / IQ2_S.
__device__ __forceinline__ int iq_sign_negate(uint32_t grid, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((grid ^ (t * 0xFFu)) + t);
}

// 2-instruction bytewise (x - 32) for Q6_K codes in [0..63].
__device__ __forceinline__ int sub32_bytes(uint32_t x) {
    return static_cast<int>((x + 0x60606060u) ^ 0x80808080u);
}

// WGP-safe LDS-only barrier: avoids global_inv scope:SCOPE_SE on gfx12 and prevents LLVM from
// sinking LDS stores past s_barrier in WGP mode on gfx11/gfx12.
__device__ __forceinline__ void lds_barrier() {
#if GLIMMER_HIP_IS_GFX12
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif GLIMMER_HIP_IS_GFX11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

}  // namespace hip_dev

using i32x8_t = int __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

struct alignas(4) Q81Block {
    __half2 ds;      // x = d (scale), y = s (exact fp16 sum of original 32 f32 elems)
    int8_t  qs[32];
};

// 2-byte-aligned uint32 load: compiles to a single coalesced global_load_b32 on AMDGCN.
typedef uint32_t __attribute__((aligned(2))) u32_a2_t;

__device__ __forceinline__ uint32_t ld_g_u32_a2(const uint8_t* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

__device__ __forceinline__ uint16_t ld_g_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

// Fast LDS readers (from wave-private s_w in LDS, 4-byte aligned where possible).
__device__ __forceinline__ uint16_t lds_u16(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ float lds_f16(const uint8_t* p) {
    return __half2float(__ushort_as_half(lds_u16(p)));
}

__device__ __forceinline__ uint32_t lds_u32_a4(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

__device__ __forceinline__ uint32_t lds_u32_a2(const uint8_t* p) {
    return *reinterpret_cast<const u32_a2_t*>(p);
}

// Fast 3-op AMDGCN IQ1_S grid unpack (replaces slow scalar host fallback in nc_iq_tables.hpp!).
__device__ __forceinline__ uint2 hip_iq1s_u2(uint32_t idx) {
    const uint32_t g = __ldg(&iq1s_grid_gpu[idx]);
    const uint32_t lo = static_cast<uint32_t>(hip_dev::vsub4(static_cast<int>(g & 0x0F0F0F0Fu), 0x01010101));
    const uint32_t hi = static_cast<uint32_t>(hip_dev::vsub4(static_cast<int>((g >> 4) & 0x0F0F0F0Fu), 0x01010101));
    return make_uint2(lo, hi);
}

__device__ __forceinline__ int wmma_d_row(int i, int hi) {
#if GLIMMER_HIP_IS_GFX12
    return (hi << 3) + i;
#else
    return (i << 1) + hi;
#endif
}

__device__ __forceinline__ int wmma_k_offset(int hi) {
#if GLIMMER_HIP_IS_GFX12
    return hi << 3;
#else
    (void)hi;
    return 0;
#endif
}

template <typename ElemT>
struct WmmaWave32;

template <>
struct WmmaWave32<int8_t> {
#if GLIMMER_HIP_IS_GFX12
    using frag_t = int __attribute__((ext_vector_type(2)));
    __device__ static __forceinline__ frag_t pack(int w0, int w1, int w2, int w3, int hi) {
        return hi ? frag_t{w2, w3} : frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t pack2(int w0, int w1) {
        return frag_t{w0, w1};
    }
    __device__ static __forceinline__ frag_t load_lds(const int8_t* p, int hi) {
        const uint2 v = *reinterpret_cast<const uint2*>(p + (hi ? 8 : 0));
        return frag_t{static_cast<int>(v.x), static_cast<int>(v.y)};
    }
    __device__ static __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
    }
#elif GLIMMER_HIP_IS_GFX11
    using frag_t = int __attribute__((ext_vector_type(4)));
    __device__ static __forceinline__ frag_t pack(int w0, int w1, int w2, int w3, int) {
        return frag_t{w0, w1, w2, w3};
    }
    __device__ static __forceinline__ frag_t load_lds(const int8_t* p, int) {
        const uint2 v0 = *reinterpret_cast<const uint2*>(p);
        const uint2 v1 = *reinterpret_cast<const uint2*>(p + 8);
        return frag_t{static_cast<int>(v0.x), static_cast<int>(v0.y), static_cast<int>(v1.x), static_cast<int>(v1.y)};
    }
    __device__ static __forceinline__ i32x8_t mma(frag_t a, frag_t b, i32x8_t c) {
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
    }
#else
    using frag_t = int __attribute__((ext_vector_type(2)));
    __device__ static __forceinline__ frag_t pack(int, int, int, int, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ frag_t load_lds(const int8_t*, int) { return frag_t{0, 0}; }
    __device__ static __forceinline__ i32x8_t mma(frag_t, frag_t, i32x8_t c) { return c; }
#endif
};

using WmmaS8 = WmmaWave32<int8_t>;
using s8_frag_t = typename WmmaS8::frag_t;



__device__ __forceinline__ uint8_t ksigns_iq2xs_dev(uint32_t k) {
    return static_cast<uint8_t>(k | ((static_cast<uint32_t>(__popc(k)) & 1u) << 7));
}

__device__ __forceinline__ float nvfp4_ue4m3_half_dev(uint8_t x) {
    if (x == 0x7Fu) return 0.0f;
    const uint32_t e = (static_cast<uint32_t>(x) >> 3) & 0xFu;
    const uint32_t m = static_cast<uint32_t>(x) & 0x7u;
    if (e == 0u) return static_cast<float>(m) * 0x1p-10f;
    return __uint_as_float(((119u + e) << 23) | (m << 20));
}

__device__ __forceinline__ int unpack_q2_0_4(uint8_t b) {
    const uint32_t sel = (static_cast<uint32_t>(b) & 0x03u) |
                         ((static_cast<uint32_t>(b >> 2) & 0x03u) << 8) |
                         ((static_cast<uint32_t>(b >> 4) & 0x03u) << 16) |
                         ((static_cast<uint32_t>(b >> 6) & 0x03u) << 24);
    return static_cast<int>(__builtin_amdgcn_perm(0x020100FFu, 0x020100FFu, sel));
}

__device__ __forceinline__ void iq_grid64_signed(uint64_t gval, uint8_t sgn, int& w0, int& w1) {
    w0 = hip_dev::iq_sign_negate(static_cast<uint32_t>(gval), static_cast<uint32_t>(sgn) & 0xFu);
    w1 = hip_dev::iq_sign_negate(static_cast<uint32_t>(gval >> 32), static_cast<uint32_t>(sgn >> 4) & 0xFu);
}

// ============================================================================
// 1. Unified Zero-Bank-Conflict Zero-Barrier Zero-Spill Wave32 INT8 WMMA

//    for ALL 13 256-elem Superblock Quants (with optional Split-K!)
// ============================================================================

template <int QT> struct Quant256Traits;
template <> struct Quant256Traits<10> { static constexpr int kBlockBytes = 84;  static constexpr bool kNeedsXs16 = true;  static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // Q2_K
template <> struct Quant256Traits<11> { static constexpr int kBlockBytes = 110; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // Q3_K
template <> struct Quant256Traits<12> { static constexpr int kBlockBytes = 144; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = true;  }; // Q4_K
template <> struct Quant256Traits<13> { static constexpr int kBlockBytes = 176; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = true;  }; // Q5_K
template <> struct Quant256Traits<14> { static constexpr int kBlockBytes = 210; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // Q6_K (NT=4 spills VGPRs -> use 2xNT=2!)
template <> struct Quant256Traits<16> { static constexpr int kBlockBytes = 66;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ2_XXS
template <> struct Quant256Traits<17> { static constexpr int kBlockBytes = 74;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ2_XS
template <> struct Quant256Traits<18> { static constexpr int kBlockBytes = 98;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ3_XXS
template <> struct Quant256Traits<19> { static constexpr int kBlockBytes = 50;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = true;  static constexpr bool kAllowNt4 = false; }; // IQ1_S
template <> struct Quant256Traits<21> { static constexpr int kBlockBytes = 110; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ3_S
template <> struct Quant256Traits<22> { static constexpr int kBlockBytes = 82;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ2_S
template <> struct Quant256Traits<23> { static constexpr int kBlockBytes = 136; static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = true;  }; // IQ4_XS
template <> struct Quant256Traits<29> { static constexpr int kBlockBytes = 56;  static constexpr bool kNeedsXs16 = false; static constexpr bool kNeedsXs32 = false; static constexpr bool kAllowNt4 = false; }; // IQ1_M

// Padding for s_xq: 256 + 16 = 272 B? Wait: 264 B = 66 uint32s -> 8-byte aligned (gfx12 uint2) AND
// gcd(66, 32) = 2 -> max 2-way (0 conflict for 8-byte loads since bank = (r*66 + c) % 32 -> 16 distinct bank pairs!).
// Even better: 272 B = 68 uint32s -> 16-byte aligned (uint4 stores & gfx11 uint4 loads!), AND
// for l16 = 0..15: (l16 * 68) % 32 = (l16 * 4) % 32 -> 8 distinct banks (4x better than 16-way),
// OR 256 + 16 = 272? Wait: on gfx12, 264 B is NOT 16-byte aligned for uint4 store;
// let's use **s_xq[T_TILE][272]**? Wait: what stride IS 16-byte aligned AND 0 bank conflicts?!
// 16 bytes = 4 banks. 32 banks / 4 = 8 unique 16-byte bank groups!
// With 8-byte (uint2) stores and loads: stride = 256 + 8 = 264 B = 33 x 8-byte chunks!
// gcd(33, 16) = 1 -> **100% ZERO BANK CONFLICTS FOR ALL 16 LANES!!**
// And on gfx11, 2 x uint2 loads also have 100% ZERO bank conflicts!
static constexpr int kXqRowBytes = 264;

template <int NT, bool HasBias, int XS32_R>
__device__ __forceinline__ void accum_sub32(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, s8_frag_t bw1,
    float scale, float bias) {
    auto step_nt = [&](int nt) __attribute__((always_inline)) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax0, bw0, dot);
        dot = WmmaS8::mma(ax1, bw1, dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            if constexpr (HasBias) {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), fmaf(bias, s_xs32[sb32][tm], acc[nt][i]));
            } else {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), acc[nt][i]);
            }
        }
    };
    if constexpr (NT >= 4) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    }
}

// Paired 2x16-elem accumulator (shares s_dx[sb32][tm] load across both 16-elem halves!).
template <int NT, bool HasBias, int XS16_R>
__device__ __forceinline__ void accum_pair16(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int sb32, int l16, int hi,
    s8_frag_t bw0, float sc0, float b0,
    s8_frag_t bw1, float sc1, float b1) {
    auto step_nt = [&](int nt) __attribute__((always_inline)) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax0 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 0], hi);
        const s8_frag_t ax1 = WmmaS8::load_lds(&s_xq[tok_row][sb32 * 32 + 16], hi);
        i32x8_t d0 = {0, 0, 0, 0, 0, 0, 0, 0};
        i32x8_t d1 = {0, 0, 0, 0, 0, 0, 0, 0};
        d0 = WmmaS8::mma(ax0, bw0, d0);
        d1 = WmmaS8::mma(ax1, bw1, d1);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            const float v = fmaf(sc0, static_cast<float>(d0[i]), sc1 * static_cast<float>(d1[i]));
            if constexpr (HasBias) {
                const float bv = fmaf(b0, s_xs16[sb32 * 2 + 0][tm], b1 * s_xs16[sb32 * 2 + 1][tm]);
                acc[nt][i] = fmaf(dx, v, acc[nt][i] + bv);
            } else {
                acc[nt][i] = fmaf(dx, v, acc[nt][i]);
            }
        }
    };
    if constexpr (NT >= 4) {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    } else {
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) step_nt(nt);
    }
}

template <int NT, bool HasBias, int XS16_R>
__device__ __forceinline__ void accum_sub16(
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int sb16, int l16, int hi,
    s8_frag_t bw,
    float scale, float bias) {
    const int sb32 = sb16 >> 1;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int tok_row = nt * 16 + l16;
        const s8_frag_t ax = WmmaS8::load_lds(&s_xq[tok_row][sb16 * 16], hi);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = WmmaS8::mma(ax, bw, dot);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tm = nt * 16 + wmma_d_row(i, hi);
            const float dx = s_dx[sb32][tm];
            if constexpr (HasBias) {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), fmaf(bias, s_xs16[sb16][tm], acc[nt][i]));
            } else {
                acc[nt][i] = fmaf(scale * dx, static_cast<float>(dot[i]), acc[nt][i]);
            }
        }
    }
}

// Software-pipelined full-MLP coalesced wave-private weight loader (global -> regs -> LDS).
// Split into prefetch_wave_weights() and commit_wave_weights() so chunk (ch+1) streams from
// GDDR6 into registers WHILE eval_sb256_lds() executes WMMA on chunk (ch)!
template <int BBYTES>
struct WaveWeightBuf {
    static constexpr int kFullPasses = BBYTES / 64;
    static constexpr int kRemBytes   = BBYTES - kFullPasses * 64;
    static constexpr int kRemWords   = (kRemBytes + 3) / 4;
    static constexpr int kTotalP     = kFullPasses + (kRemWords > 0 ? 1 : 0);
    uint32_t v[8][kTotalP];
};

template <int BBYTES>
__device__ __forceinline__ void prefetch_wave_weights(
    WaveWeightBuf<BBYTES>& buf,
    const uint8_t* const (&w_ptrs)[8],
    size_t blk_off, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = WaveWeightBuf<BBYTES>::kRemWords;
    const int w_col = lane & 15;
#pragma unroll
    for (int fp = 0; fp < FULL_PASSES; ++fp) {
        const size_t off = blk_off + static_cast<size_t>(fp * 64 + w_col * 4);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            buf.v[p][fp] = ld_g_u32_a2(w_ptrs[p] + off);
        }
    }
    if constexpr (REM_WORDS > 0) {
        const int tail_off = FULL_PASSES * 64 + w_col * 4;
        if (tail_off + 4 <= BBYTES) {
            const size_t off = blk_off + static_cast<size_t>(tail_off);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                buf.v[p][FULL_PASSES] = ld_g_u32_a2(w_ptrs[p] + off);
            }
        } else if (tail_off + 2 <= BBYTES) {
            const size_t off = blk_off + static_cast<size_t>(tail_off);
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                buf.v[p][FULL_PASSES] = static_cast<uint32_t>(ld_g_u16(w_ptrs[p] + off));
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void commit_wave_weights(
    uint32_t (&s_w)[16][W_STRIDE],
    const WaveWeightBuf<BBYTES>& buf, int lane) {
    constexpr int FULL_PASSES = WaveWeightBuf<BBYTES>::kFullPasses;
    constexpr int REM_WORDS   = WaveWeightBuf<BBYTES>::kRemWords;
    const int r_sub = lane >> 4;
    const int w_col = lane & 15;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int r_loc = p * 2 + r_sub;
#pragma unroll
        for (int fp = 0; fp < FULL_PASSES; ++fp) {
            s_w[r_loc][fp * 16 + w_col] = buf.v[p][fp];
        }
        if constexpr (REM_WORDS > 0) {
            if (w_col < REM_WORDS) {
                s_w[r_loc][FULL_PASSES * 16 + w_col] = buf.v[p][FULL_PASSES];
            }
        }
    }
}

template <int BBYTES, int W_STRIDE>
__device__ __forceinline__ void stage_wave_weights_ptrs(
    uint32_t (&s_w)[16][W_STRIDE],
    const uint8_t* const (&w_ptrs)[8],
    size_t blk_off, int lane) {
    WaveWeightBuf<BBYTES> buf;
    prefetch_wave_weights<BBYTES>(buf, w_ptrs, blk_off, lane);
    commit_wave_weights<BBYTES, W_STRIDE>(s_w, buf, lane);
}

template <int QT, int NT, int XS32_R, int XS16_R>
__device__ __forceinline__ void eval_sb256_lds(
    const uint8_t* __restrict__ blk,
    f32x8_t (&acc)[NT],
    const int8_t (&s_xq)[NT * 16][kXqRowBytes],
    const float (&s_dx)[8][NT * 16],
    const float (&s_xs32)[XS32_R][NT * 16],
    const float (&s_xs16)[XS16_R][NT * 16],
    int l16, int hi) {

    if constexpr (QT == 12) {
        // Q4_K (144 B): 4-byte aligned in LDS!
        const uint32_t h0 = lds_u32_a4(blk + 0);
        const uint32_t h1 = lds_u32_a4(blk + 4);
        const uint32_t h2 = lds_u32_a4(blk + 8);
        const uint32_t h3 = lds_u32_a4(blk + 12);
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        const uint8_t* qs = blk + 16;
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = h1 >> sh;
            const uint32_t a1 = h2 >> sh;
            uint32_t sc0, sc1, m0, m1;
            if (g < 2) {
                sc0 = a0 & 0x3Fu; sc1 = (a0 >> 8) & 0x3Fu;
                m0  = a1 & 0x3Fu; m1  = (a1 >> 8) & 0x3Fu;
            } else {
                const uint32_t a2 = h3 >> sh;
                sc0 = (a2 & 0x0Fu) | (((a0 >> 6) & 3u) << 4);
                sc1 = ((a2 >> 8) & 0x0Fu) | (((a0 >> 14) & 3u) << 4);
                m0  = ((a2 >> 4) & 0x0Fu) | (((a1 >> 6) & 3u) << 4);
                m1  = ((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 3u) << 4);
            }
            const uint8_t* qg = qs + g * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qg + h_off + 0),      q01 = lds_u32_a4(qg + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qg + 16 + h_off + 0), q11 = lds_u32_a4(qg + 16 + h_off + 4);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2(static_cast<int>(q00 & 0x0F0F0F0Fu), static_cast<int>(q01 & 0x0F0F0F0Fu)),
                WmmaS8::pack2(static_cast<int>(q10 & 0x0F0F0F0Fu), static_cast<int>(q11 & 0x0F0F0F0Fu)),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2(static_cast<int>((q00 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q01 >> 4) & 0x0F0F0F0Fu)),
                WmmaS8::pack2(static_cast<int>((q10 >> 4) & 0x0F0F0F0Fu), static_cast<int>((q11 >> 4) & 0x0F0F0F0Fu)),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#else
            const uint32_t q00 = lds_u32_a4(qg + 0),  q01 = lds_u32_a4(qg + 4),  q02 = lds_u32_a4(qg + 8),  q03 = lds_u32_a4(qg + 12);
            const uint32_t q10 = lds_u32_a4(qg + 16), q11 = lds_u32_a4(qg + 20), q12 = lds_u32_a4(qg + 24), q13 = lds_u32_a4(qg + 28);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack(q00 & 0x0F0F0F0Fu, q01 & 0x0F0F0F0Fu, q02 & 0x0F0F0F0Fu, q03 & 0x0F0F0F0Fu, hi),
                WmmaS8::pack(q10 & 0x0F0F0F0Fu, q11 & 0x0F0F0F0Fu, q12 & 0x0F0F0F0Fu, q13 & 0x0F0F0F0Fu, hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack((q00 >> 4) & 0x0F0F0F0Fu, (q01 >> 4) & 0x0F0F0F0Fu, (q02 >> 4) & 0x0F0F0F0Fu, (q03 >> 4) & 0x0F0F0F0Fu, hi),
                WmmaS8::pack((q10 >> 4) & 0x0F0F0F0Fu, (q11 >> 4) & 0x0F0F0F0Fu, (q12 >> 4) & 0x0F0F0F0Fu, (q13 >> 4) & 0x0F0F0F0Fu, hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#endif
        }
    } else if constexpr (QT == 13) {
        // Q5_K (176 B): 4-byte aligned in LDS!
        const uint32_t h0 = lds_u32_a4(blk + 0);
        const uint32_t h1 = lds_u32_a4(blk + 4);
        const uint32_t h2 = lds_u32_a4(blk + 8);
        const uint32_t h3 = lds_u32_a4(blk + 12);
        const float d     = __half2float(__ushort_as_half(static_cast<uint16_t>(h0 & 0xFFFFu)));
        const float ndmin = -__half2float(__ushort_as_half(static_cast<uint16_t>(h0 >> 16)));
        const uint8_t* qh = blk + 16;
        const uint8_t* qs = blk + 48;
        auto hbit = [](uint32_t qhw, int bit) -> uint32_t {
            return ((qhw >> bit) & 0x01010101u) << 4;
        };
#pragma nounroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t sh = static_cast<uint32_t>(g & 1) * 16u;
            const uint32_t a0 = h1 >> sh;
            const uint32_t a1 = h2 >> sh;
            uint32_t sc0, sc1, m0, m1;
            if (g < 2) {
                sc0 = a0 & 0x3Fu; sc1 = (a0 >> 8) & 0x3Fu;
                m0  = a1 & 0x3Fu; m1  = (a1 >> 8) & 0x3Fu;
            } else {
                const uint32_t a2 = h3 >> sh;
                sc0 = (a2 & 0x0Fu) | (((a0 >> 6) & 3u) << 4);
                sc1 = ((a2 >> 8) & 0x0Fu) | (((a0 >> 14) & 3u) << 4);
                m0  = ((a2 >> 4) & 0x0Fu) | (((a1 >> 6) & 3u) << 4);
                m1  = ((a2 >> 12) & 0x0Fu) | (((a1 >> 14) & 3u) << 4);
            }
            const int b0s = 2 * g, b1s = 2 * g + 1;
            const uint8_t* qg = qs + g * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qg + h_off + 0),      q01 = lds_u32_a4(qg + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qg + 16 + h_off + 0), q11 = lds_u32_a4(qg + 16 + h_off + 4);
            const uint32_t m00 = lds_u32_a4(qh + h_off + 0),      m01 = lds_u32_a4(qh + h_off + 4);
            const uint32_t m10 = lds_u32_a4(qh + 16 + h_off + 0), m11 = lds_u32_a4(qh + 16 + h_off + 4);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack2(static_cast<int>((q00 & 0x0F0F0F0Fu) | hbit(m00, b0s)), static_cast<int>((q01 & 0x0F0F0F0Fu) | hbit(m01, b0s))),
                WmmaS8::pack2(static_cast<int>((q10 & 0x0F0F0F0Fu) | hbit(m10, b0s)), static_cast<int>((q11 & 0x0F0F0F0Fu) | hbit(m11, b0s))),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack2(static_cast<int>(((q00 >> 4) & 0x0F0F0F0Fu) | hbit(m00, b1s)), static_cast<int>(((q01 >> 4) & 0x0F0F0F0Fu) | hbit(m01, b1s))),
                WmmaS8::pack2(static_cast<int>(((q10 >> 4) & 0x0F0F0F0Fu) | hbit(m10, b1s)), static_cast<int>(((q11 >> 4) & 0x0F0F0F0Fu) | hbit(m11, b1s))),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#else
            const uint32_t q00 = lds_u32_a4(qg + 0),  q01 = lds_u32_a4(qg + 4),  q02 = lds_u32_a4(qg + 8),  q03 = lds_u32_a4(qg + 12);
            const uint32_t q10 = lds_u32_a4(qg + 16), q11 = lds_u32_a4(qg + 20), q12 = lds_u32_a4(qg + 24), q13 = lds_u32_a4(qg + 28);
            const uint32_t m00 = lds_u32_a4(qh + 0),  m01 = lds_u32_a4(qh + 4),  m02 = lds_u32_a4(qh + 8),  m03 = lds_u32_a4(qh + 12);
            const uint32_t m10 = lds_u32_a4(qh + 16), m11 = lds_u32_a4(qh + 20), m12 = lds_u32_a4(qh + 24), m13 = lds_u32_a4(qh + 28);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 0, l16, hi,
                WmmaS8::pack((q00 & 0x0F0F0F0Fu) | hbit(m00, b0s), (q01 & 0x0F0F0F0Fu) | hbit(m01, b0s),
                             (q02 & 0x0F0F0F0Fu) | hbit(m02, b0s), (q03 & 0x0F0F0F0Fu) | hbit(m03, b0s), hi),
                WmmaS8::pack((q10 & 0x0F0F0F0Fu) | hbit(m10, b0s), (q11 & 0x0F0F0F0Fu) | hbit(m11, b0s),
                             (q12 & 0x0F0F0F0Fu) | hbit(m12, b0s), (q13 & 0x0F0F0F0Fu) | hbit(m13, b0s), hi),
                d * static_cast<float>(sc0), ndmin * static_cast<float>(m0));
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, 2 * g + 1, l16, hi,
                WmmaS8::pack(((q00 >> 4) & 0x0F0F0F0Fu) | hbit(m00, b1s), ((q01 >> 4) & 0x0F0F0F0Fu) | hbit(m01, b1s),
                             ((q02 >> 4) & 0x0F0F0F0Fu) | hbit(m02, b1s), ((q03 >> 4) & 0x0F0F0F0Fu) | hbit(m03, b1s), hi),
                WmmaS8::pack(((q10 >> 4) & 0x0F0F0F0Fu) | hbit(m10, b1s), ((q11 >> 4) & 0x0F0F0F0Fu) | hbit(m11, b1s),
                             ((q12 >> 4) & 0x0F0F0F0Fu) | hbit(m12, b1s), ((q13 >> 4) & 0x0F0F0F0Fu) | hbit(m13, b1s), hi),
                d * static_cast<float>(sc1), ndmin * static_cast<float>(m1));
#endif
        }
    } else if constexpr (QT == 10) {
        // Q2_K (84 B): 4-byte aligned in LDS! Uses accum_pair16 (1x s_dx load per 32 elems!).
        const float d     = lds_f16(blk + 80);
        const float ndmin = -lds_f16(blk + 82);
        const uint8_t* sc = blk;
        const uint8_t* qs = blk + 16;
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qh = qs + half * 32;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q00 = lds_u32_a4(qh + h_off + 0),      q01 = lds_u32_a4(qh + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qh + 16 + h_off + 0), q11 = lds_u32_a4(qh + 16 + h_off + 4);
#else
            const uint32_t q00 = lds_u32_a4(qh + 0),  q01 = lds_u32_a4(qh + 4),  q02 = lds_u32_a4(qh + 8),  q03 = lds_u32_a4(qh + 12);
            const uint32_t q10 = lds_u32_a4(qh + 16), q11 = lds_u32_a4(qh + 20), q12 = lds_u32_a4(qh + 24), q13 = lds_u32_a4(qh + 28);
#endif
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2;
                const int sb32 = half * 4 + k;
                const uint8_t s0 = sc[sb32 * 2 + 0];
                const uint8_t s1 = sc[sb32 * 2 + 1];
#if GLIMMER_HIP_IS_GFX12
                accum_pair16<NT, true>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2(static_cast<int>((q00 >> sh) & 0x03030303u), static_cast<int>((q01 >> sh) & 0x03030303u)),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack2(static_cast<int>((q10 >> sh) & 0x03030303u), static_cast<int>((q11 >> sh) & 0x03030303u)),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
#else
                accum_pair16<NT, true>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack((q00 >> sh) & 0x03030303u, (q01 >> sh) & 0x03030303u,
                                 (q02 >> sh) & 0x03030303u, (q03 >> sh) & 0x03030303u, hi),
                    d * static_cast<float>(s0 & 0x0Fu), ndmin * static_cast<float>(s0 >> 4),
                    WmmaS8::pack((q10 >> sh) & 0x03030303u, (q11 >> sh) & 0x03030303u,
                                 (q12 >> sh) & 0x03030303u, (q13 >> sh) & 0x03030303u, hi),
                    d * static_cast<float>(s1 & 0x0Fu), ndmin * static_cast<float>(s1 >> 4));
#endif
            }
        }
    } else if constexpr (QT == 11) {
        // Q3_K (110 B): zero-extra-VGPR accum_pair16_direct!
        const float d_all = lds_f16(blk + 108);
        const uint32_t scw0 = lds_u32_a4(blk + 96);
        const uint32_t scw1 = lds_u32_a4(blk + 100);
        const uint32_t scwh = lds_u32_a4(blk + 104);
        const uint32_t sc_words[4] = {
            (scw0 & 0x0F0F0F0Fu) | (((scwh >> 0) & 0x03030303u) << 4),
            (scw1 & 0x0F0F0F0Fu) | (((scwh >> 2) & 0x03030303u) << 4),
            ((scw0 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 4) & 0x03030303u) << 4),
            ((scw1 >> 4) & 0x0F0F0F0Fu) | (((scwh >> 6) & 0x03030303u) << 4)
        };
        auto q3_sub = [](uint32_t qw, int sh, uint32_t hmw, int bit) -> int {
            const uint32_t q2 = (qw >> sh) & 0x03030303u;
            const uint32_t miss = ((~hmw) >> bit) & 0x01010101u;
            return hip_dev::vsub4(static_cast<int>(q2), static_cast<int>(miss << 2));
        };
#if GLIMMER_HIP_IS_GFX12
        const int h_off = hi ? 8 : 0;
        const uint32_t hm00 = lds_u32_a4(blk + h_off + 0),      hm01 = lds_u32_a4(blk + h_off + 4);
        const uint32_t hm10 = lds_u32_a4(blk + 16 + h_off + 0), hm11 = lds_u32_a4(blk + 16 + h_off + 4);
#else
        const uint32_t hm00 = lds_u32_a4(blk + 0),  hm01 = lds_u32_a4(blk + 4),  hm02 = lds_u32_a4(blk + 8),  hm03 = lds_u32_a4(blk + 12);
        const uint32_t hm10 = lds_u32_a4(blk + 16), hm11 = lds_u32_a4(blk + 20), hm12 = lds_u32_a4(blk + 24), hm13 = lds_u32_a4(blk + 28);
#endif
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* qs = blk + 32 + half * 32;
#if GLIMMER_HIP_IS_GFX12
            const uint32_t q00 = lds_u32_a4(qs + h_off + 0),      q01 = lds_u32_a4(qs + h_off + 4);
            const uint32_t q10 = lds_u32_a4(qs + 16 + h_off + 0), q11 = lds_u32_a4(qs + 16 + h_off + 4);
#else
            const uint32_t q00 = lds_u32_a4(qs + 0),  q01 = lds_u32_a4(qs + 4),  q02 = lds_u32_a4(qs + 8),  q03 = lds_u32_a4(qs + 12);
            const uint32_t q10 = lds_u32_a4(qs + 16), q11 = lds_u32_a4(qs + 20), q12 = lds_u32_a4(qs + 24), q13 = lds_u32_a4(qs + 28);
#endif
#pragma nounroll
            for (int k = 0; k < 4; ++k) {
                const int sh = k * 2;
                const int bit = half * 4 + k;
                const int sb32 = half * 4 + k;
                const int is = sb32 * 2;
                const int s0 = static_cast<int>((sc_words[is >> 2] >> (8 * (is & 3))) & 0xFFu) - 32;
                const int s1 = static_cast<int>((sc_words[(is + 1) >> 2] >> (8 * ((is + 1) & 3))) & 0xFFu) - 32;
#if GLIMMER_HIP_IS_GFX12
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack2(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit)), d_all * static_cast<float>(s0), 0.0f,
                    WmmaS8::pack2(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit)), d_all * static_cast<float>(s1), 0.0f);
#else
                accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, sb32, l16, hi,
                    WmmaS8::pack(q3_sub(q00, sh, hm00, bit), q3_sub(q01, sh, hm01, bit),
                                 q3_sub(q02, sh, hm02, bit), q3_sub(q03, sh, hm03, bit), hi), d_all * static_cast<float>(s0), 0.0f,
                    WmmaS8::pack(q3_sub(q10, sh, hm10, bit), q3_sub(q11, sh, hm11, bit),
                                 q3_sub(q12, sh, hm12, bit), q3_sub(q13, sh, hm13, bit), hi), d_all * static_cast<float>(s1), 0.0f);
#endif
            }
        }
    } else if constexpr (QT == 14) {
        // Q6_K (210 B): ql (0..127), qh (128..191) ALL 4-byte aligned in LDS!
        const float d = lds_f16(blk + 208);
        auto mk6 = [](uint32_t l, int lsh, uint32_t h, int hsh) -> int {
            const uint32_t u = ((l >> lsh) & 0x0F0F0F0Fu) | (((h >> hsh) & 0x03030303u) << 4);
            return hip_dev::sub32_bytes(u);
        };
#pragma nounroll
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql = blk + half * 64;
            const uint8_t* qh = blk + 128 + half * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192 + half * 8);
#pragma nounroll
            for (int is = 0; is < 2; ++is) {
                const int loff = is * 16;
                const int base16 = half * 8 + is;
#if GLIMMER_HIP_IS_GFX12
                const int h_off = hi ? 8 : 0;
                const uint32_t ql00 = lds_u32_a4(ql + loff + h_off + 0),      ql01 = lds_u32_a4(ql + loff + h_off + 4);
                const uint32_t ql10 = lds_u32_a4(ql + 32 + loff + h_off + 0), ql11 = lds_u32_a4(ql + 32 + loff + h_off + 4);
                const uint32_t qh0  = lds_u32_a4(qh + loff + h_off + 0),      qh1  = lds_u32_a4(qh + loff + h_off + 4);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 0, l16, hi,
                    WmmaS8::pack2(mk6(ql00,0,qh0,0), mk6(ql01,0,qh1,0)), d * static_cast<float>(sc[is + 0]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 2, l16, hi,
                    WmmaS8::pack2(mk6(ql10,0,qh0,2), mk6(ql11,0,qh1,2)), d * static_cast<float>(sc[is + 2]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 4, l16, hi,
                    WmmaS8::pack2(mk6(ql00,4,qh0,4), mk6(ql01,4,qh1,4)), d * static_cast<float>(sc[is + 4]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 6, l16, hi,
                    WmmaS8::pack2(mk6(ql10,4,qh0,6), mk6(ql11,4,qh1,6)), d * static_cast<float>(sc[is + 6]), 0.0f);
#else
                const uint32_t ql00 = lds_u32_a4(ql + loff + 0),  ql01 = lds_u32_a4(ql + loff + 4),
                               ql02 = lds_u32_a4(ql + loff + 8),  ql03 = lds_u32_a4(ql + loff + 12);
                const uint32_t ql10 = lds_u32_a4(ql + 32 + loff + 0),  ql11 = lds_u32_a4(ql + 32 + loff + 4),
                               ql12 = lds_u32_a4(ql + 32 + loff + 8),  ql13 = lds_u32_a4(ql + 32 + loff + 12);
                const uint32_t qh0  = lds_u32_a4(qh + loff + 0),  qh1  = lds_u32_a4(qh + loff + 4),
                               qh2  = lds_u32_a4(qh + loff + 8),  qh3  = lds_u32_a4(qh + loff + 12);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 0, l16, hi,
                    WmmaS8::pack(mk6(ql00,0,qh0,0), mk6(ql01,0,qh1,0), mk6(ql02,0,qh2,0), mk6(ql03,0,qh3,0), hi),
                    d * static_cast<float>(sc[is + 0]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 2, l16, hi,
                    WmmaS8::pack(mk6(ql10,0,qh0,2), mk6(ql11,0,qh1,2), mk6(ql12,0,qh2,2), mk6(ql13,0,qh3,2), hi),
                    d * static_cast<float>(sc[is + 2]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 4, l16, hi,
                    WmmaS8::pack(mk6(ql00,4,qh0,4), mk6(ql01,4,qh1,4), mk6(ql02,4,qh2,4), mk6(ql03,4,qh3,4), hi),
                    d * static_cast<float>(sc[is + 4]), 0.0f);
                accum_sub16<NT, false>(acc, s_xq, s_dx, s_xs16, base16 + 6, l16, hi,
                    WmmaS8::pack(mk6(ql10,4,qh0,6), mk6(ql11,4,qh1,6), mk6(ql12,4,qh2,6), mk6(ql13,4,qh3,6), hi),
                    d * static_cast<float>(sc[is + 6]), 0.0f);
#endif
            }
        }
    } else if constexpr (QT == 23) {
        // IQ4_XS (136 B): register-lean accum_sub32!
        const float d = lds_f16(blk);
        const uint16_t sc_h = lds_u16(blk + 2);
        const uint32_t sc_l = lds_u32_a4(blk + 4);
        const uint8_t* qs = blk + 8;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((sc_l >> (4 * ib)) & 0x0Fu) | (((sc_h >> (2 * ib)) & 3u) << 4)) - 32;
            const float dl = d * static_cast<float>(ls);
            const uint8_t* qb = qs + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const int2 v0 = hip_dev::iq4_lut16(lds_u32_a4(qb + h_off + 0));
            const int2 v1 = hip_dev::iq4_lut16(lds_u32_a4(qb + h_off + 4));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2(v0.x, v1.x), WmmaS8::pack2(v0.y, v1.y), dl, 0.0f);
#else
            const int2 v0 = hip_dev::iq4_lut16(lds_u32_a4(qb + 0));
            const int2 v1 = hip_dev::iq4_lut16(lds_u32_a4(qb + 4));
            const int2 v2 = hip_dev::iq4_lut16(lds_u32_a4(qb + 8));
            const int2 v3 = hip_dev::iq4_lut16(lds_u32_a4(qb + 12));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(v0.x, v1.x, v2.x, v3.x, hi),
                                   WmmaS8::pack(v0.y, v1.y, v2.y, v3.y, hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 18) {
        // IQ3_XXS (98 B): L0-cached __ldg grid + pure FP32 accum_sub32!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* ss = blk + 66;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint32_t aux = lds_u32_a2(ss + ib * 4);
            const float dl = d * (0.25f + 0.5f * static_cast<float>(aux >> 28));
            const uint8_t* qb = qs + ib * 8;
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint8_t s0 = ksigns_iq2xs_dev((aux >> (7 * l0)) & 127u);
            const uint8_t s1 = ksigns_iq2xs_dev((aux >> (7 * l1)) & 127u);
            const int w00 = hip_dev::iq_sign_negate(__ldg(&iq3xxs_grid[qb[2 * l0 + 0]]), static_cast<uint32_t>(s0) & 0xFu);
            const int w01 = hip_dev::iq_sign_negate(__ldg(&iq3xxs_grid[qb[2 * l0 + 1]]), static_cast<uint32_t>(s0 >> 4) & 0xFu);
            const int w10 = hip_dev::iq_sign_negate(__ldg(&iq3xxs_grid[qb[2 * l1 + 0]]), static_cast<uint32_t>(s1) & 0xFu);
            const int w11 = hip_dev::iq_sign_negate(__ldg(&iq3xxs_grid[qb[2 * l1 + 1]]), static_cast<uint32_t>(s1 >> 4) & 0xFu);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2(w00, w01), WmmaS8::pack2(w10, w11), dl, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint8_t sgn = ksigns_iq2xs_dev((aux >> (7 * l)) & 127u);
                w[2 * l + 0] = hip_dev::iq_sign_negate(__ldg(&iq3xxs_grid[qb[2 * l + 0]]), static_cast<uint32_t>(sgn) & 0xFu);
                w[2 * l + 1] = hip_dev::iq_sign_negate(__ldg(&iq3xxs_grid[qb[2 * l + 1]]), static_cast<uint32_t>(sgn >> 4) & 0xFu);
            }
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 21) {
        // IQ3_S (110 B): L0-cached __ldg grid + pure FP32 accum_sub32!
        const float d = lds_f16(blk);
        const uint8_t* qs  = blk + 2;
        const uint8_t* qh  = blk + 66;
        const uint8_t* sgn = blk + 74;
        const uint32_t scw = lds_u32_a2(blk + 106);
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((scw >> (4 * ib)) & 0x0Fu));
            const uint8_t hb = qh[ib];
            const uint8_t* qb = qs + ib * 8;
            const uint8_t* sb = sgn + ib * 4;
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i00 = static_cast<uint32_t>(qb[2 * l0 + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l0 + 0)) & 1u) << 8);
            const uint32_t i01 = static_cast<uint32_t>(qb[2 * l0 + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l0 + 1)) & 1u) << 8);
            const uint32_t i10 = static_cast<uint32_t>(qb[2 * l1 + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l1 + 0)) & 1u) << 8);
            const uint32_t i11 = static_cast<uint32_t>(qb[2 * l1 + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l1 + 1)) & 1u) << 8);
            const uint8_t s0 = sb[l0], s1 = sb[l1];
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(hip_dev::iq_sign_negate(__ldg(&iq3s_grid[i00]), static_cast<uint32_t>(s0) & 0xFu),
                              hip_dev::iq_sign_negate(__ldg(&iq3s_grid[i01]), static_cast<uint32_t>(s0 >> 4) & 0xFu)),
                WmmaS8::pack2(hip_dev::iq_sign_negate(__ldg(&iq3s_grid[i10]), static_cast<uint32_t>(s1) & 0xFu),
                              hip_dev::iq_sign_negate(__ldg(&iq3s_grid[i11]), static_cast<uint32_t>(s1 >> 4) & 0xFu)),
                dl, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t i0 = static_cast<uint32_t>(qb[2 * l + 0]) | (((static_cast<uint32_t>(hb) >> (2 * l + 0)) & 1u) << 8);
                const uint32_t i1 = static_cast<uint32_t>(qb[2 * l + 1]) | (((static_cast<uint32_t>(hb) >> (2 * l + 1)) & 1u) << 8);
                const uint8_t s = sb[l];
                w[2 * l + 0] = hip_dev::iq_sign_negate(__ldg(&iq3s_grid[i0]), static_cast<uint32_t>(s) & 0xFu);
                w[2 * l + 1] = hip_dev::iq_sign_negate(__ldg(&iq3s_grid[i1]), static_cast<uint32_t>(s >> 4) & 0xFu);
            }
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 16) {
        // IQ2_XXS (66 B): L0-cached __ldg grid + pure FP32 accum_sub32!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t* gidx = qs + ib * 8;
            const uint32_t aux = lds_u32_a2(gidx + 4);
            const float dl = d * (0.125f + 0.25f * static_cast<float>(aux >> 28));
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            int w00, w01, w10, w11;
            iq_grid64_signed(__ldg(&iq2xxs_grid[gidx[l0]]), ksigns_iq2xs_dev((aux >> (7 * l0)) & 127u), w00, w01);
            iq_grid64_signed(__ldg(&iq2xxs_grid[gidx[l1]]), ksigns_iq2xs_dev((aux >> (7 * l1)) & 127u), w10, w11);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack2(w00, w01), WmmaS8::pack2(w10, w11), dl, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                iq_grid64_signed(__ldg(&iq2xxs_grid[gidx[l]]), ksigns_iq2xs_dev((aux >> (7 * l)) & 127u),
                                 w[2 * l + 0], w[2 * l + 1]);
            }
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                   WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                   WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 17) {
        // IQ2_XS (74 B): L0-cached __ldg grid + pure FP32 accum_pair16!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* sc = blk + 66;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t scb = sc[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(scb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(scb >> 4));
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint16_t qw0 = lds_u16(qs + (ib * 4 + l0) * 2);
            const uint16_t qw1 = lds_u16(qs + (ib * 4 + l1) * 2);
            int w00, w01, w10, w11;
            iq_grid64_signed(__ldg(&iq2xs_grid[qw0 & 511u]), ksigns_iq2xs_dev(qw0 >> 9), w00, w01);
            iq_grid64_signed(__ldg(&iq2xs_grid[qw1 & 511u]), ksigns_iq2xs_dev(qw1 >> 9), w10, w11);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2(w00, w01), dl0, 0.0f, WmmaS8::pack2(w10, w11), dl1, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint16_t qw = lds_u16(qs + (ib * 4 + l) * 2);
                iq_grid64_signed(__ldg(&iq2xs_grid[qw & 511u]), ksigns_iq2xs_dev(qw >> 9),
                                 w[2 * l + 0], w[2 * l + 1]);
            }
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w[0], w[1], w[2], w[3], hi), dl0, 0.0f,
                                    WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 22) {
        // IQ2_S (82 B): L0-cached __ldg grid + pure FP32 accum_pair16!
        const float d = lds_f16(blk);
        const uint8_t* qs  = blk + 2;
        const uint8_t* sgn = blk + 34;
        const uint8_t* qh  = blk + 66;
        const uint8_t* sc  = blk + 74;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t scb = sc[ib];
            const uint8_t hb  = qh[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(scb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(scb >> 4));
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + l0]) | (((static_cast<uint32_t>(hb) >> (2 * l0)) & 3u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + l1]) | (((static_cast<uint32_t>(hb) >> (2 * l1)) & 3u) << 8);
            int w00, w01, w10, w11;
            iq_grid64_signed(__ldg(&iq2s_grid[i0]), sgn[ib * 4 + l0], w00, w01);
            iq_grid64_signed(__ldg(&iq2s_grid[i1]), sgn[ib * 4 + l1], w10, w11);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2(w00, w01), dl0, 0.0f, WmmaS8::pack2(w10, w11), dl1, 0.0f);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((static_cast<uint32_t>(hb) >> (2 * l)) & 3u) << 8);
                iq_grid64_signed(__ldg(&iq2s_grid[idx]), sgn[ib * 4 + l], w[2 * l + 0], w[2 * l + 1]);
            }
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w[0], w[1], w[2], w[3], hi), dl0, 0.0f,
                                    WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 19) {
        // IQ1_S (50 B) -> uses fast 3-op hip_iq1s_u2!
        const float d = lds_f16(blk);
        const uint8_t* qs = blk + 2;
        const uint8_t* qh = blk + 34;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = lds_u16(qh + ib * 2);
            const float dl = d * static_cast<float>(2 * ((hw >> 12) & 7u) + 1);
            const float bias = dl * ((hw & 0x8000u) ? -0.125f : 0.125f);
#if GLIMMER_HIP_IS_GFX12
            const int l0 = hi, l1 = hi + 2;
            const uint32_t i0 = static_cast<uint32_t>(qs[ib * 4 + l0]) | (((hw >> (3 * l0)) & 7u) << 8);
            const uint32_t i1 = static_cast<uint32_t>(qs[ib * 4 + l1]) | (((hw >> (3 * l1)) & 7u) << 8);
            const uint2 g0 = hip_iq1s_u2(i0);
            const uint2 g1 = hip_iq1s_u2(i1);
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(static_cast<int>(g0.x), static_cast<int>(g0.y)),
                WmmaS8::pack2(static_cast<int>(g1.x), static_cast<int>(g1.y)),
                dl, bias);
#else
            int w[8];
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(qs[ib * 4 + l]) | (((hw >> (3 * l)) & 7u) << 8);
                const uint2 g = hip_iq1s_u2(idx);
                w[2 * l + 0] = static_cast<int>(g.x);
                w[2 * l + 1] = static_cast<int>(g.y);
            }
            accum_sub32<NT, true>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                                  WmmaS8::pack(w[0], w[1], w[2], w[3], hi),
                                  WmmaS8::pack(w[4], w[5], w[6], w[7], hi), dl, bias);
#endif
        }
    } else if constexpr (QT == 29) {
        // IQ1_M (56 B) -> uses fast hip_iq1s_u2 + accum_pair16!
        const uint16_t s0 = lds_u16(blk + 48), s1 = lds_u16(blk + 50);
        const uint16_t s2 = lds_u16(blk + 52), s3 = lds_u16(blk + 54);
        const uint16_t scw[4] = {s0, s1, s2, s3};
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) |
                                                      ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = __half2float(__ushort_as_half(d_bits)) * 0.125f;
        const uint8_t* qs = blk;
        const uint8_t* qh = blk + 32;
        auto mk_iq1m_8x = [](uint2 g, bool neg_delta, int& out0, int& out1) {
            const uint32_t a8 = (g.x << 3) & 0xF8F8F8F8u;
            const uint32_t b8 = (g.y << 3) & 0xF8F8F8F8u;
            if (neg_delta) {
                out0 = hip_dev::vsub4(static_cast<int>(a8), 0x01010101);
                out1 = hip_dev::vsub4(static_cast<int>(b8), 0x01010101);
            } else {
                out0 = static_cast<int>(a8 | 0x01010101u);
                out1 = static_cast<int>(b8 | 0x01010101u);
            }
        };
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t sw = scw[ib >> 1];
            const int sh = 6 * (ib & 1);
            const float dl0 = d * static_cast<float>(2 * ((sw >> sh) & 7u) + 1);
            const float dl1 = d * static_cast<float>(2 * ((sw >> (sh + 3)) & 7u) + 1);
            const uint8_t h0 = qh[ib * 2 + 0], h1 = qh[ib * 2 + 1];
#if GLIMMER_HIP_IS_GFX12
            const uint32_t idx0 = static_cast<uint32_t>(qs[ib * 4 + hi])     | ((static_cast<uint32_t>(h0) << (hi ? 4 : 8)) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 4 + 2 + hi]) | ((static_cast<uint32_t>(h1) << (hi ? 4 : 8)) & 0x700u);
            int w00, w01, w10, w11;
            mk_iq1m_8x(hip_iq1s_u2(idx0), (h0 & (hi ? 0x80u : 0x08u)) != 0u, w00, w01);
            mk_iq1m_8x(hip_iq1s_u2(idx1), (h1 & (hi ? 0x80u : 0x08u)) != 0u, w10, w11);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack2(w00, w01), dl0, 0.0f, WmmaS8::pack2(w10, w11), dl1, 0.0f);
#else
            const uint32_t idx0 = static_cast<uint32_t>(qs[ib * 4 + 0]) | ((static_cast<uint32_t>(h0) << 8) & 0x700u);
            const uint32_t idx1 = static_cast<uint32_t>(qs[ib * 4 + 1]) | ((static_cast<uint32_t>(h0) << 4) & 0x700u);
            const uint32_t idx2 = static_cast<uint32_t>(qs[ib * 4 + 2]) | ((static_cast<uint32_t>(h1) << 8) & 0x700u);
            const uint32_t idx3 = static_cast<uint32_t>(qs[ib * 4 + 3]) | ((static_cast<uint32_t>(h1) << 4) & 0x700u);
            int w0, w1, w2, w3, w4, w5, w6, w7;
            mk_iq1m_8x(hip_iq1s_u2(idx0), (h0 & 0x08u) != 0u, w0, w1);
            mk_iq1m_8x(hip_iq1s_u2(idx1), (h0 & 0x80u) != 0u, w2, w3);
            mk_iq1m_8x(hip_iq1s_u2(idx2), (h1 & 0x08u) != 0u, w4, w5);
            mk_iq1m_8x(hip_iq1s_u2(idx3), (h1 & 0x80u) != 0u, w6, w7);
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                                    WmmaS8::pack(w0, w1, w2, w3, hi), dl0, 0.0f,
                                    WmmaS8::pack(w4, w5, w6, w7, hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 50) {
        // RP_Q2 (80 B): 100% lossless zero-LUT repack of IQ1_S & IQ1_M (1 v_perm_b32 / 4 weights!).
        const float d = lds_f16(blk + 76) * 0.125f;
        const uint32_t dmask = lds_u32_a4(blk + 64);
        const uint8_t* sc = blk + 68;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = sc[ib];
            const float dl0 = d * static_cast<float>(2 * static_cast<int>(sb & 0x0Fu) + 1);
            const float dl1 = d * static_cast<float>(2 * static_cast<int>(sb >> 4) + 1);
            const uint32_t qw0 = lds_u32_a4(blk + ib * 8 + 0);
            const uint32_t qw1 = lds_u32_a4(blk + ib * 8 + 4);
#if GLIMMER_HIP_IS_GFX12
            const bool n0 = ((dmask >> (ib * 4 + hi)) & 1u) != 0u;
            const bool n1 = ((dmask >> (ib * 4 + 2 + hi)) & 1u) != 0u;
            const uint32_t h0 = hi ? (qw0 >> 16) : qw0;
            const uint32_t h1 = hi ? (qw1 >> 16) : qw1;
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack2(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(h0 & 0xFFu), n0),
                              hip_dev::rp_q2_unpack4(static_cast<uint8_t>((h0 >> 8) & 0xFFu), n0)), dl0, 0.0f,
                WmmaS8::pack2(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(h1 & 0xFFu), n1),
                              hip_dev::rp_q2_unpack4(static_cast<uint8_t>((h1 >> 8) & 0xFFu), n1)), dl1, 0.0f);
#else
            const bool n0a = ((dmask >> (ib * 4 + 0)) & 1u) != 0u;
            const bool n0b = ((dmask >> (ib * 4 + 1)) & 1u) != 0u;
            const bool n1a = ((dmask >> (ib * 4 + 2)) & 1u) != 0u;
            const bool n1b = ((dmask >> (ib * 4 + 3)) & 1u) != 0u;
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 & 0xFFu), n0a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 8) & 0xFFu), n0a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw0 >> 16) & 0xFFu), n0b),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw0 >> 24), n0b), hi), dl0, 0.0f,
                WmmaS8::pack(hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 & 0xFFu), n1a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 8) & 0xFFu), n1a),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>((qw1 >> 16) & 0xFFu), n1b),
                             hip_dev::rp_q2_unpack4(static_cast<uint8_t>(qw1 >> 24), n1b), hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 51) {
        // RP_Q3 (108 B): 100% lossless zero-LUT repack of IQ2_XXS / IQ2_XS / IQ2_S (1 v_perm_b32 / 4 weights!).
        const float d = lds_f16(blk + 104);
        const uint8_t* sc = blk + 96;
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const uint8_t sb = sc[ib];
            const float dl0 = d * (0.125f + 0.25f * static_cast<float>(sb & 0x0Fu));
            const float dl1 = d * (0.125f + 0.25f * static_cast<float>(sb >> 4));
            const uint32_t u0 = lds_u32_a4(blk + ib * 12 + 0);
            const uint32_t u1 = lds_u32_a4(blk + ib * 12 + 4);
            const uint32_t u2 = lds_u32_a4(blk + ib * 12 + 8);
#if GLIMMER_HIP_IS_GFX12
            uint32_t c0, c1, c2, c3;
            if (hi == 0) {
                c0 = u0 & 0x07070707u;
                c1 = (u0 >> 3) & 0x07070707u;
                c2 = u2 & 0x07070707u;
                c3 = (u2 >> 3) & 0x07070707u;
            } else {
                c0 = u1 & 0x07070707u;
                c1 = (u1 >> 3) & 0x07070707u;
                c2 = ((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u);
                c3 = ((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u);
            }
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack2(hip_dev::rp_q3_unpack4(c0), hip_dev::rp_q3_unpack4(c1)), dl0, 0.0f,
                WmmaS8::pack2(hip_dev::rp_q3_unpack4(c2), hip_dev::rp_q3_unpack4(c3)), dl1, 0.0f);
#else
            accum_pair16<NT, false>(acc, s_xq, s_dx, s_xs16, ib, l16, hi,
                WmmaS8::pack(hip_dev::rp_q3_unpack4(u0 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u0 >> 3) & 0x07070707u),
                             hip_dev::rp_q3_unpack4(u1 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u1 >> 3) & 0x07070707u), hi), dl0, 0.0f,
                WmmaS8::pack(hip_dev::rp_q3_unpack4(u2 & 0x07070707u),
                             hip_dev::rp_q3_unpack4((u2 >> 3) & 0x07070707u),
                             hip_dev::rp_q3_unpack4(((u0 >> 6) & 0x03030303u) | ((u1 >> 4) & 0x04040404u)),
                             hip_dev::rp_q3_unpack4(((u2 >> 6) & 0x03030303u) | ((u1 >> 5) & 0x04040404u)), hi), dl1, 0.0f);
#endif
        }
    } else if constexpr (QT == 52) {
        // RP_Q4_IQ3S (136 B): 100% lossless zero-LUT repack of IQ3_S (exact signed int8 2*q-15, zero FP16 xs32 bias!).
        const float d = lds_f16(blk + 132);
        const uint32_t sc8 = lds_u32_a4(blk + 128);
        auto q4_to_s8 = [](uint32_t u) -> int {
            return hip_dev::vsub4(static_cast<int>((u & 0x0F0F0F0Fu) << 1), 0x0F0F0F0F);
        };
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * static_cast<float>(1 + 2 * static_cast<int>((sc8 >> (4 * ib)) & 0x0Fu));
            const uint8_t* qb = blk + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const uint32_t q0 = lds_u32_a4(qb + h_off + 0), q1 = lds_u32_a4(qb + h_off + 4);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(q4_to_s8(q0), q4_to_s8(q1)),
                WmmaS8::pack2(q4_to_s8(q0 >> 4), q4_to_s8(q1 >> 4)),
                dl, 0.0f);
#else
            const uint32_t q0 = lds_u32_a4(qb + 0), q1 = lds_u32_a4(qb + 4),
                           q2 = lds_u32_a4(qb + 8), q3 = lds_u32_a4(qb + 12);
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack(q4_to_s8(q0), q4_to_s8(q1), q4_to_s8(q2), q4_to_s8(q3), hi),
                WmmaS8::pack(q4_to_s8(q0 >> 4), q4_to_s8(q1 >> 4), q4_to_s8(q2 >> 4), q4_to_s8(q3 >> 4), hi),
                dl, 0.0f);
#endif
        }
    } else if constexpr (QT == 53) {
        // RP_Q4_IQ3XXS (136 B): 100% lossless zero-LUT repack of IQ3_XXS (iq3xxs_lut16 v_perm_b32!).
        const float d = lds_f16(blk + 132);
        const uint32_t sc8 = lds_u32_a4(blk + 128);
#pragma nounroll
        for (int ib = 0; ib < 8; ++ib) {
            const float dl = d * (0.5f + static_cast<float>((sc8 >> (4 * ib)) & 0x0Fu));
            const uint8_t* qb = blk + ib * 16;
#if GLIMMER_HIP_IS_GFX12
            const int h_off = hi ? 8 : 0;
            const int2 v0 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + h_off + 0));
            const int2 v1 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + h_off + 4));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack2(v0.x, v1.x), WmmaS8::pack2(v0.y, v1.y), dl, 0.0f);
#else
            const int2 v0 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 0));
            const int2 v1 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 4));
            const int2 v2 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 8));
            const int2 v3 = hip_dev::iq3xxs_lut16(lds_u32_a4(qb + 12));
            accum_sub32<NT, false>(acc, s_xq, s_dx, s_xs32, ib, l16, hi,
                WmmaS8::pack(v0.x, v1.x, v2.x, v3.x, hi),
                WmmaS8::pack(v0.y, v1.y, v2.y, v3.y, hi), dl, 0.0f);
#endif
        }
    }
}

}  // namespace basalt::kernels::hip_q256
