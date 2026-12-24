// src/models/mistral5/kernels/sdsa_attend_wmma.cuh - gfx11 form of attend_tiles_body (sdsa_attend.cuh): the same
// 32-key stages, running-softmax and outputs, with the products on native 16x16x16 WMMA.  FP16 (int8 and E4M3 codes are
// exact in it); a BF16 cache takes the BF16 WMMA.  Q is staged as a value and its rounding residual (two products), as
// the SM120 kernel does: one FP16 Q is ~1% off in a weight on outlier keys (test_attend_stress).  Included from sdsa_attend.cuh inside its namespace.
#pragma once

#if defined(__GFX11__)

using AwF16 = _Float16 __attribute__((ext_vector_type(16)));
using AwBf16 = short __attribute__((ext_vector_type(16)));
using AwF32 = float __attribute__((ext_vector_type(8)));

constexpr int kAwRow = kSdsaHeadDim + 8;   // halves a staged Q or K row (off the 32-bank stride)
constexpr int kAwVLd = 40;                 // halves a row of the transposed V
constexpr float kAwPScale = 256.0f;        // P vs staged up by this: small ones would be FP16 subnormals
static_assert(kAttnKeys == 32 && kSdsaHeadDim == 256);

template <int MAX_H>
struct AttnSmemW {
    uint16_t q[2][MAX_H][kAwRow];          // Q and Q - fp16(Q)
    union {
        uint16_t k[kAttnKeys][kAwRow];      // [key][dim], for QK^T
        uint16_t v[kSdsaHeadDim][kAwVLd];   // [dim][key], for PV
    };
    union {
        float s[4][MAX_H][kAttnKeys];       // QK^T partials: 64 dims each, times their group's K scale
        uint16_t p[2][MAX_H][kPLd];
    };
    float ks[2][kAttnKeys], vs[2][kAttnKeys];
    float m[MAX_H], l[MAX_H], alpha[MAX_H];
};

// 16 halves of a WMMA operand, from 16-byte aligned LDS; zero when the row is out of range.
__device__ __forceinline__ void aw_load(uint4 (&x)[2], const uint16_t* p, bool live) {
    x[0] = live ? *reinterpret_cast<const uint4*>(p) : make_uint4(0, 0, 0, 0);
    x[1] = live ? *reinterpret_cast<const uint4*>(p + 8) : make_uint4(0, 0, 0, 0);
}
template <bool BF>
__device__ __forceinline__ AwF32 aw_mma(const uint4 (&a)[2], const uint4 (&b)[2], AwF32 c) {
    if constexpr (BF) {
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(AwBf16, a), __builtin_bit_cast(AwBf16, b), c);
    } else {
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(AwF16, a), __builtin_bit_cast(AwF16, b), c);
    }
}
template <bool BF>
__device__ __forceinline__ uint16_t aw_half(float x) {
    if constexpr (BF) return __bfloat16_as_ushort(__float2bfloat16_rn(x));
    else return __half_as_ushort(__float2half_rn(x));
}

// 16 codes of a cache row as 16 halves (FP16, or the BF16 cache's own bits).
template <KvFmt F>
__device__ __forceinline__ void aw_unpack(uint4 raw, uint4 raw_hi, uint4 (&out)[2]) {
    if constexpr (F == KvFmt::Bf16) {
        out[0] = raw;
        out[1] = raw_hi;
    } else {
        uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w}, h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (F == KvFmt::Fp8) {
                ::basalt::kernels::e4m3x4_f16x2(w[i], h[2 * i], h[2 * i + 1]);
            } else {
                const uint32_t u = w[i] ^ 0x80808080u;   // code + 128 under FP16 1024's exponent, less 1152
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t b = __byte_perm(u, 0x64646464u, j ? 0x4342 : 0x4140);
                    const uint32_t bias = 0x64806480u;
                    const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                              *reinterpret_cast<const __half2*>(&bias));
                    h[2 * i + j] = *reinterpret_cast<const uint32_t*>(&v);
                }
            }
        }
        out[0] = make_uint4(h[0], h[1], h[2], h[3]);
        out[1] = make_uint4(h[4], h[5], h[6], h[7]);
    }
}

template <KvFmt F, bool WHOLE_ROW, int MAX_H = kSdsaMaxHeads>
__device__ void attend_wmma_body(const float* __restrict__ q, int64_t ld_q, const int32_t* __restrict__ pos,
                                 const int32_t* __restrict__ sel, int heads, int top_k, float scale,
                                 const uint8_t* __restrict__ cache, size_t rb, int chunks, Part* __restrict__ parts,
                                 float* __restrict__ outs, float* __restrict__ out, int r0, AttnSmemW<MAX_H>& sm) {
    static_assert(MAX_H == 8 || MAX_H == kSdsaMaxHeads, "MAX_H must be 8 or kSdsaMaxHeads");
    constexpr bool BF = F == KvFmt::Bf16;
    const int rs = WHOLE_ROW ? (int) blockIdx.x : (int) blockIdx.y;
    const int r = r0 + rs;
    const int c = WHOLE_ROW ? 0 : (int) blockIdx.x;
    const int32_t n = pos[r] + 1;
    const int32_t nk = n > top_k ? top_k : n;
    const int32_t k0 = WHOLE_ROW ? 0 : c * kAttnChunk;
    if (k0 >= nk) return;
    const int32_t k1 = WHOLE_ROW ? nk : min(nk, k0 + kAttnChunk);
    const bool aligned16 = ((((uintptr_t) cache) | rb) & 15u) == 0u;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, hl = lane & 15, hi = lane >> 4;
    const int grp = warp >> 2;
    const int kk0 = tid >> 4, kk1 = kk0 + 16;
    const int e_off = (tid & 15) * 16;
    const bool use_sel = n > top_k;
    const int32_t* sel_r = sel + (size_t) r * top_k;

    auto key_at = [&](int32_t t_base, int kk) -> int32_t {
        return use_sel ? __ldg(sel_r + t_base + kk) : t_base + kk;
    };
    auto load_scales = [&](int32_t t_base, int nt_cur) -> float4 {
        if (tid >= kAttnKeys || tid >= nt_cur) return make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (BF) return make_float4(1.f, 1.f, 1.f, 1.f);
        const int32_t key = key_at(t_base, tid);
        return load_f4_checked(cache + (size_t) key * rb + 2 * kSdsaHeadDim, aligned16);
    };

    // Q as halves, [head][dim]
    for (int i = tid; i < MAX_H * (kSdsaHeadDim / 8); i += kAttnThreads) {
        const int h = i / (kSdsaHeadDim / 8), d = (i % (kSdsaHeadDim / 8)) * 8;
        uint16_t x[8] = {}, lo[8] = {};
        if (h < heads) {
            const float* src = q + (size_t) r * ld_q + (size_t) h * kSdsaHeadDim + d;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float v = __ldg(src + j);
                x[j] = aw_half<BF>(v);
                lo[j] = aw_half<BF>(v - (BF ? __bfloat162float(__ushort_as_bfloat16(x[j])) : __half2float(__ushort_as_half(x[j]))));
            }
        }
        *reinterpret_cast<uint4*>(&sm.q[0][h][d]) = *reinterpret_cast<const uint4*>(x);
        *reinterpret_cast<uint4*>(&sm.q[1][h][d]) = *reinterpret_cast<const uint4*>(lo);
    }
    if (tid < MAX_H) {
        sm.m[tid] = -INFINITY;
        sm.l[tid] = 0.f;
    }

    int nt = min(kAttnKeys, k1 - k0);
    int32_t k_idx0 = kk0 < nt ? key_at(k0, kk0) : -1;
    int32_t k_idx1 = kk1 < nt ? key_at(k0, kk1) : -1;
    RawTile<F> rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
    float4 sc_reg = load_scales(k0, nt);

    // Output: two 16x16 (head, dim) tiles a warp, dims grp * 128 + (warp & 3) * 32 + [0, 32).
    const int o_dim = grp * 128 + (warp & 3) * 32;
    AwF32 o[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
    for (int32_t t0 = k0; t0 < k1; t0 += kAttnKeys) {
        auto store_k = [&](uint4 lo, uint4 hi_, int kk) {
            uint4 h[2];
            aw_unpack<F>(lo, hi_, h);
            *reinterpret_cast<uint4*>(&sm.k[kk][e_off]) = h[0];
            *reinterpret_cast<uint4*>(&sm.k[kk][e_off + 8]) = h[1];
        };
        if constexpr (BF) {
            store_k(rk.a0, rk.a0b, kk0);
            store_k(rk.a1, rk.a1b, kk1);
        } else {
            store_k(rk.a0, rk.a0, kk0);
            store_k(rk.a1, rk.a1, kk1);
        }
        if (tid < kAttnKeys) {
            sm.ks[0][tid] = sc_reg.x;
            sm.ks[1][tid] = sc_reg.y;
            sm.vs[0][tid] = sc_reg.z;
            sm.vs[1][tid] = sc_reg.w;
        }
        __syncthreads();

        // Issue V global loads into registers so memory latency overlaps with QK^T.
        const RawTile<F> rv = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 1, e_off);

        {   // QK^T: a warp a (dim group, 16 keys, 64 dims); C = Q[heads x dims] K^T[dims x keys]
            const int kt = (warp >> 1) & 1, dh = warp & 1;
            AwF32 cc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = grp * 128 + dh * 64 + j * 16;
                uint4 a[2], b[2];
                aw_load(b, &sm.k[kt * 16 + hl][d], true);
#pragma unroll
                for (int part = 0; part < 2; ++part) {
                    aw_load(a, &sm.q[part][MAX_H == 8 ? (hl & 7) : hl][d], MAX_H == kSdsaMaxHeads || hl < MAX_H);
                    cc = aw_mma<BF>(a, b, cc);
                }
            }
            const int key = kt * 16 + hl;
            const float ks = sm.ks[grp][key];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = 2 * i + hi;
                if (h < MAX_H) sm.s[grp * 2 + dh][h][key] = cc[i] * ks;
            }
        }
        __syncthreads();

        {
            const int h = tid >> 4, kp = (tid & 15) * 2;
            float sv[2] = {-INFINITY, -INFINITY}, mx = -INFINITY;
            if (h < MAX_H) {
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    sv[e] = h < heads && kp + e < nt
                                ? (sm.s[0][h][kp + e] + sm.s[1][h][kp + e] + sm.s[2][h][kp + e] + sm.s[3][h][kp + e]) * scale
                                : -INFINITY;
                    mx = fmaxf(mx, sv[e]);
                }
            }
            __syncthreads();   // sm.s is read by all threads before sm.p reuses its union storage
            if (h < MAX_H) {   // warp-uniform for both MAX_H == 8 (warps 0..3) and MAX_H == 16 (all warps)
#pragma unroll
                for (int o2 = 8; o2; o2 >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o2));
                const float mo = sm.m[h], mn = fmaxf(mo, mx);
                float ps = 0.f;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const float pv = sv[e] == -INFINITY ? 0.f : expf(sv[e] - mn);
                    ps += pv;
                    sm.p[0][h][kp + e] = aw_half<BF>(pv * kAwPScale * sm.vs[0][kp + e]);
                    sm.p[1][h][kp + e] = aw_half<BF>(pv * kAwPScale * sm.vs[1][kp + e]);
                }
#pragma unroll
                for (int o2 = 8; o2; o2 >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o2);
                __syncwarp();
                if ((tid & 15) == 0) {
                    const float a = mo == -INFINITY ? 0.f : expf(mo - mn);
                    sm.alpha[h] = a;
                    sm.l[h] = sm.l[h] * a + ps;
                    sm.m[h] = mn;
                }
            }
        }
        {   // V transposed into [dim][key] (QK^T is done with sm.k)
            auto store_v = [&](uint4 lo, uint4 hi_, int kk) {
                uint4 h[2];
                aw_unpack<F>(lo, hi_, h);
                const uint16_t* x = reinterpret_cast<const uint16_t*>(h);
#pragma unroll
                for (int j = 0; j < 16; ++j) sm.v[e_off + j][kk] = x[j];
            };
            if constexpr (BF) {
                store_v(rv.a0, rv.a0b, kk0);
                store_v(rv.a1, rv.a1b, kk1);
            } else {
                store_v(rv.a0, rv.a0, kk0);
                store_v(rv.a1, rv.a1, kk1);
            }
        }
        __syncthreads();

        const int32_t t_next = t0 + kAttnKeys;
        const bool has_next = t_next < k1;
        if (has_next) {
            nt = min(kAttnKeys, k1 - t_next);
            k_idx0 = kk0 < nt ? key_at(t_next, kk0) : -1;
            k_idx1 = kk1 < nt ? key_at(t_next, kk1) : -1;
            rk = load_raw_part<F>(cache, rb, aligned16, k_idx0, k_idx1, 0, e_off);
            sc_reg = load_scales(t_next, nt);
        }

        {   // O = alpha O + P[heads x keys] V[keys x dims]
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = 2 * i + hi;
                const float a = h < MAX_H ? sm.alpha[h] : 0.f;
                o[0][i] *= a;
                o[1][i] *= a;
            }
#pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                uint4 a[2];
                aw_load(a, &sm.p[grp][MAX_H == 8 ? (hl & 7) : hl][kt * 16], MAX_H == kSdsaMaxHeads || hl < MAX_H);
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    uint4 b[2];
                    aw_load(b, &sm.v[o_dim + dt * 16 + hl][kt * 16], true);
                    o[dt] = aw_mma<BF>(a, b, o[dt]);
                }
            }
        }
        if (has_next) __syncthreads();
    }

    const size_t pi = ((size_t) rs * chunks + c) * kSdsaMaxHeads;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = 2 * i + hi;
        if (h >= heads) continue;
        const float l = (WHOLE_ROW ? sm.l[h] : 1.f) * kAwPScale;
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int d = o_dim + dt * 16 + hl;
            if constexpr (WHOLE_ROW)
                out[((size_t) r * heads + h) * kSdsaHeadDim + d] = o[dt][i] / l;
            else
                outs[(pi + h) * kSdsaHeadDim + d] = o[dt][i] / kAwPScale;
        }
    }
    if constexpr (!WHOLE_ROW) {
        if (tid < heads) parts[pi + tid] = {sm.m[tid], sm.l[tid]};
    }
}

#endif
