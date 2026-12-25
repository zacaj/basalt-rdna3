// src/kernels/cuda/gqa_prompt_wmma.cuh - gfx11 form of prompt_i8_kernel (gqa_prompt_i8.cuh), which there runs on emulated
// m16n8k32 int8 MMAs and ldmatrix: the same int8 queries (per 64 dims, amax / 127) and int8 cache, on native 16x16x16
// WMMA.  QK^T: int8 cores, each 64-dim group's integer sum times the query's and the cell's scales in fp32 (exact, as
// there).  PV: fp16 cores, the stored V codes times their cell's group scale.  Included inside gqa_prompt_i8.cuh.
#pragma once

#if defined(BASALT_HIP)

constexpr int kWpKeys = 64;               // keys a stage
constexpr int kWpRows = 64;               // query rows a block: 4 warps of 16
constexpr int kWpLd = HD + 16;            // bytes a staged Q or K row (off the bank stride)
constexpr int kWpVLd = kWpKeys + 16;      // bytes a row of the transposed V
constexpr int kWpPLd = kWpKeys + 8;       // halves a row of P and of the V scales
constexpr float kWpPScale = 256.0f;       // P staged up by this: small ones would be fp16 subnormals

struct alignas(16) WpSmem {
    int8_t q[kWpRows][kWpLd];
    union {
        int8_t k[kWpKeys][kWpLd];         // [key][dim], for QK^T
        int8_t vt[HD][kWpVLd];            // [dim][key], for PV
    };
    uint16_t p[kWpRows / 16][16][kWpPLd]; // [warp][row][key]
    uint16_t vs[4][kWpPLd];               // [group][key]
    float ks[kWpKeys][4], qs[kWpRows][4];
};

#if defined(__GFX11__)
using WpI8 = int __attribute__((ext_vector_type(4)));
using WpI32 = int __attribute__((ext_vector_type(8)));
using WpF16 = _Float16 __attribute__((ext_vector_type(16)));
using WpF32 = float __attribute__((ext_vector_type(8)));

// 16 int8 codes as 16 halves (code + 128 under fp16 1024's exponent, less 1152), then each times its scale
__device__ __forceinline__ WpF16 wp_scaled(const int8_t* codes, const uint4& sa, const uint4& sb) {
    const uint4 raw = *reinterpret_cast<const uint4*>(codes);
    const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w}, s[8] = {sa.x, sa.y, sa.z, sa.w, sb.x, sb.y, sb.z, sb.w};
    uint32_t h[8];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t u = w[i] ^ 0x80808080u;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t b = __byte_perm(u, 0x64646464u, j ? 0x4342 : 0x4140);
            const uint32_t bias = 0x64806480u;
            const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias));
            const __half2 x = __hmul2(v, *reinterpret_cast<const __half2*>(&s[2 * i + j]));
            h[2 * i + j] = *reinterpret_cast<const uint32_t*>(&x);
        }
    }
    struct Bytes { uint32_t w[8]; } out;
#pragma unroll
    for (int i = 0; i < 8; ++i) out.w[i] = h[i];
    return __builtin_bit_cast(WpF16, out);
}
__device__ __forceinline__ float wp_row_max(float v) {
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
#endif

// Block (query tile, query head), longest tiles first.  Warp w owns the tile's positions 16 w .. 16 w + 15.  WMMA layout:
// lane L holds row L & 15 of A, column L & 15 of B, and element i of C is row 2 i + (L >> 4), column L & 15; so a lane's
// softmax state and output accumulators are its rows 2 i + (L >> 4).
template <class IO>
__global__ void __launch_bounds__(kWpRows / 16 * 32, 1) prompt_wmma_kernel(const IO* __restrict__ q, int n_head, int n_kv, int pos0,
                                                                          int T, IO* __restrict__ out, KvInt8 q8,
                                                                          KvFar far_kv) {
#if defined(__GFX11__)
    constexpr int Threads = kWpRows / 16 * 32, G4 = HD / 64;
    static_assert(HD == 256 && kWpKeys * (HD / 16) % Threads == 0, "wmma prompt attention: head width");
    __shared__ WpSmem sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hl = lane & 15, hi = lane >> 4;
    const int linear = blockIdx.x + blockIdx.y * gridDim.x;   // the first n_head blocks take every head's last tile
    const int head = linear % n_head;
    const int q0 = ((int) gridDim.x - 1 - linear / n_head) * kWpRows;
    const int kvh = head / (n_head / n_kv);
    const int rows = min(kWpRows, T - q0);
    const int cells = pos0 + q0 + rows;                       // cells the block's last row sees
    const int tiles = (cells + kWpKeys - 1) / kWpKeys;
    const bool active = warp * 16 < rows;

    // each warp rounds its own 16 rows to int8 per 64 dims (amax / 127)
    for (int r = 0; r < 16; ++r) {
        const int row = warp * 16 + r;
        const IO* src = q + ((int64_t) (q0 + row) * n_head + head) * HD;
        float x[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) x[k] = row < rows ? io_ld(src + lane + 32 * k) : 0.0f;
#pragma unroll
        for (int g = 0; g < G4; ++g) {
            const float amax = warp_max(fmaxf(fabsf(x[2 * g]), fabsf(x[2 * g + 1])));
            const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) sm.q[row][g * 64 + h * 32 + lane] = (int8_t) max(-127, min(127, __float2int_rn(x[2 * g + h] * inv)));
            if (lane == 0) sm.qs[row][g] = amax / 127.0f;
        }
    }

    WpF32 o[HD / 16];
#pragma unroll
    for (int d = 0; d < HD / 16; ++d) o[d] = WpF32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = -INFINITY, l[i] = 0.0f;

    for (int ti = 0; ti < tiles; ++ti) {
        const int c0 = ti * kWpKeys;
        const int valid = min(kWpKeys, cells - c0);
        __syncthreads();   // the previous stage's V and scales are consumed, and the queries are staged
        for (int i = tid; i < kWpKeys * (HD / 16); i += Threads) {
            const int key = i >> 4, c = i & 15;
            const bool ok = key < valid;
            int64_t cell = c0 + (ok ? key : 0);
            const KvInt8& c8 = kv_far(far_kv, cell) ? far_kv.q8 : q8;
            *reinterpret_cast<uint4*>(&sm.k[key][c * 16]) =
                ok ? *reinterpret_cast<const uint4*>(kv_head((const int8_t*) c8.k, c8.cs, cell, n_kv, kvh, HD) + c * 16)
                   : make_uint4(0, 0, 0, 0);
        }
        if (tid < 2 * kWpKeys) {
            const int key = tid & (kWpKeys - 1);
            const bool ok = key < valid;
            int64_t cell = c0 + (ok ? key : 0);
            const KvInt8& c8 = kv_far(far_kv, cell) ? far_kv.q8 : q8;
            const uint16_t* sc = kv_head((const uint16_t*) (tid < kWpKeys ? c8.ks : c8.vs), c8.cs, cell, n_kv, kvh, G4);
#pragma unroll
            for (int g = 0; g < G4; ++g) {
                const uint16_t v = ok ? sc[g] : (uint16_t) 0;
                if (tid < kWpKeys) sm.ks[key][g] = __half2float(__ushort_as_half(v));
                else sm.vs[g][key] = v;
            }
        }
        __syncthreads();

        float al[8];
        if (active) {   // QK^T: 16 rows x 64 keys, a 64-dim group at a time
            float s[kWpKeys / 16][8];
#pragma unroll
            for (int kg = 0; kg < kWpKeys / 16; ++kg)
#pragma unroll
                for (int i = 0; i < 8; ++i) s[kg][i] = 0.0f;
#pragma unroll 1
            for (int g = 0; g < G4; ++g) {
                WpI8 a[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) a[j] = *reinterpret_cast<const WpI8*>(&sm.q[warp * 16 + hl][g * 64 + j * 16]);
                float qs[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) qs[i] = sm.qs[warp * 16 + 2 * i + hi][g];
#pragma unroll
                for (int kg = 0; kg < kWpKeys / 16; ++kg) {
                    WpI32 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                            true, a[j], true, *reinterpret_cast<const WpI8*>(&sm.k[kg * 16 + hl][g * 64 + j * 16]), c, false);
                    const float ks = sm.ks[kg * 16 + hl][g] * kScaleLog2;
#pragma unroll
                    for (int i = 0; i < 8; ++i) s[kg][i] = fmaf((float) c[i] * qs[i], ks, s[kg][i]);
                }
            }
            // the causal mask and the online softmax (base 2); l is lane-partial, its columns summed at the end
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = warp * 16 + 2 * i + hi;
                const int last = row < rows ? pos0 + q0 + row : -1;
                float mx = -INFINITY;
#pragma unroll
                for (int kg = 0; kg < kWpKeys / 16; ++kg) {
                    if (c0 + kg * 16 + hl > last) s[kg][i] = -INFINITY;
                    mx = fmaxf(mx, s[kg][i]);
                }
                const float mn = fmaxf(m[i], wp_row_max(mx));
                al[i] = m[i] == -INFINITY ? 0.0f : exp2f(m[i] - mn);
                m[i] = mn;
                float ps = 0.0f;
#pragma unroll
                for (int kg = 0; kg < kWpKeys / 16; ++kg) {
                    const float p = mn == -INFINITY ? 0.0f : exp2f(s[kg][i] - mn);
                    ps += p;
                    sm.p[warp][2 * i + hi][kg * 16 + hl] = __half_as_ushort(__float2half_rn(p * kWpPScale));
                }
                l[i] = fmaf(l[i], al[i], ps);
            }
        }
        __syncthreads();   // every warp is done with K: its region now takes V transposed
        // The byte stores are kWpVLd apart in the dim, 16 dims of which are a multiple of the LDS bank period: a wave's
        // lanes take different keys (two a word), or all 32 would queue on one bank.
        for (int i = tid; i < kWpKeys * (HD / 16); i += Threads) {
            const int a = i & 15, row = i >> 4, key = a * 4 + (row & 3), c = ((row >> 2) + a) & 15;
            static_assert(kWpKeys == 64 && HD == 256);
            const bool ok = key < valid;
            int64_t cell = c0 + (ok ? key : 0);
            const KvInt8& c8 = kv_far(far_kv, cell) ? far_kv.q8 : q8;
            const uint4 v = ok ? *reinterpret_cast<const uint4*>(kv_head((const int8_t*) c8.v, c8.cs, cell, n_kv, kvh, HD) + c * 16)
                               : make_uint4(0, 0, 0, 0);
            const int8_t* b = reinterpret_cast<const int8_t*>(&v);
#pragma unroll
            for (int j = 0; j < 16; ++j) sm.vt[c * 16 + j][key] = b[j];
        }
        __syncthreads();

        // A row's O comes from WMMA only for the 16-key groups it sees whole, and from the VALU for the group it ends in:
        // the fp16 WMMA is 1 ulp off where a zero P meets a nonzero V, and which keys past a row are staged depends on the
        // chunk, so a row would otherwise differ with it (as decode_wmma_kernel).
        if (active) {   // O = alpha O + P V
#pragma unroll
            for (int d = 0; d < HD / 16; ++d)
#pragma unroll
                for (int i = 0; i < 8; ++i) o[d][i] *= al[i];
#pragma unroll 1
            for (int kg = 0; kg < kWpKeys / 16; ++kg) {
                const int g0 = c0 + kg * 16;
                int rh[8];   // one past the last key each of the lane's rows sees
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = warp * 16 + 2 * i + hi;
                    rh[i] = row < rows ? pos0 + q0 + row + 1 : 0;
                }
                const WpF16 a = *reinterpret_cast<const WpF16*>(&sm.p[warp][hl][kg * 16]);
#pragma unroll
                for (int g = 0; g < G4; ++g) {
                    const uint4 sa = *reinterpret_cast<const uint4*>(&sm.vs[g][kg * 16]);
                    const uint4 sb = *reinterpret_cast<const uint4*>(&sm.vs[g][kg * 16 + 8]);
#pragma unroll
                    for (int d = 4 * g; d < 4 * g + 4; ++d) {
                        const WpF32 r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, wp_scaled(&sm.vt[d * 16 + hl][kg * 16], sa, sb), o[d]);
#pragma unroll
                        for (int i = 0; i < 8; ++i) o[d][i] = rh[i] >= g0 + 16 ? r[i] : o[d][i];
                    }
                }
                int part = 0;   // cells of this group in the rows that end inside it
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (rh[i] > g0 && rh[i] < g0 + 16) part = max(part, rh[i] - g0);
                for (int x = 0; x < part; ++x) {   // element i of o[d]: row 2 i + hi, dim 16 d + hl
                    const int key = kg * 16 + x;
                    float v[HD / 16];
#pragma unroll
                    for (int d = 0; d < HD / 16; ++d)   // V as wp_scaled rounds it: code x scale in fp16
                        v[d] = __half2float(__hmul(__float2half((float) sm.vt[d * 16 + hl][key]), __ushort_as_half(sm.vs[d / 4][key])));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (x >= rh[i] - g0 || rh[i] >= g0 + 16) continue;
                        const float pc = __half2float(__ushort_as_half(sm.p[warp][2 * i + hi][key]));
#pragma unroll
                        for (int d = 0; d < HD / 16; ++d) o[d][i] = fmaf(pc, v[d], o[d][i]);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int row = warp * 16 + 2 * i + hi;
        float sum = l[i];
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
        if (row >= rows) continue;
        const float inv = sum > 0.0f ? 1.0f / (sum * kWpPScale) : 0.0f;
        IO* dst = out + ((int64_t) (q0 + row) * n_head + head) * HD;
#pragma unroll
        for (int d = 0; d < HD / 16; ++d) io_st1(dst + d * 16 + hl, o[d][i] * inv);
    }
#else
    BASALT_HIP_BODY_UNPORTED();
#endif
}

#endif
