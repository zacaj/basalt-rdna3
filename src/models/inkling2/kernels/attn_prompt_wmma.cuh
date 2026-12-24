// src/models/inkling2/kernels/attn_prompt_wmma.cuh - gfx11 form of attn_prompt_kernel, which there runs on emulated
// m16n8k16 MMAs (16 shuffles an MMA, half of each 16x16 tile unused), on native 16x16x16 F16 WMMA with fp32 accumulation.
// Same work: S = Q K^T, the relative bias as R x (band of the table), the online softmax (base 2), O += P V, the sink.
// Included inside attn_prompt.cu.
//
// WMMA layout: lane L holds row L & 15 of A and column L & 15 of B, and element i of C is row 2 i + (L >> 4), column
// L & 15.  A warp is 16 consecutive positions of one query head; A = its query (or relative state, or P) rows, B = the
// keys (or the band's distances, or V transposed), so a lane's softmax state and output accumulators are its rows
// 2 i + (L >> 4) and no result is transposed.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)

constexpr int kWmPos = 64;                   // positions a block
constexpr int kWmWarps = 3 * kWmPos / 16;    // 4 warps a query head
constexpr int kWmThreads = kWmWarps * 32;
constexpr int kWmKeys = 32;                  // keys a tile
constexpr int kWmKLd = kHeadDim + 8;         // halves a staged K row
constexpr int kWmVLd = kWmKeys + 8;          // halves a row of V transposed
constexpr int kWmPLd = kWmKeys + 8;          // halves a row of P
constexpr int kWmBand = kWmPos + kWmKeys;    // distances a tile spans for the block (and one spare)
constexpr int kWmGLd = 49;                   // floats a row of the bias product (48 distances)
static_assert(kRel == 16 && kWmKeys == 32 && kHeadDim % 16 == 0, "wmma prompt attention: shapes");

struct alignas(16) WmSmem {
    uint16_t k[kWmKeys][kWmKLd];             // [key][dim] fp16
    uint16_t vt[kHeadDim][kWmVLd];           // [dim][key] fp16
    uint16_t band[kWmBand][kRel];            // [distance][rel]
    union {                                  // a warp's own: the bias product, then P
        float g[16][kWmGLd];
        uint16_t p[16][kWmPLd];
    } w[kWmWarps];
};
static_assert(sizeof(WmSmem) <= 65536, "wmma prompt attention: shared memory");

#if defined(__GFX11__)
using WmF16 = _Float16 __attribute__((ext_vector_type(16)));
using WmF32 = float __attribute__((ext_vector_type(8)));
struct WmH8 { uint32_t w[8]; };              // 16 halves

__device__ __forceinline__ WmF16 wm_load_shared(const uint16_t* p) {
    WmH8 h;
    const uint4 a = *reinterpret_cast<const uint4*>(p), b = *reinterpret_cast<const uint4*>(p + 8);
    h.w[0] = a.x; h.w[1] = a.y; h.w[2] = a.z; h.w[3] = a.w;
    h.w[4] = b.x; h.w[5] = b.y; h.w[6] = b.z; h.w[7] = b.w;
    return __builtin_bit_cast(WmF16, h);
}
// 16 floats of one row, rounded to fp16
__device__ __forceinline__ WmF16 wm_load_floats(const float* p, bool ok) {
    WmH8 h;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 x = ok ? *reinterpret_cast<const float4*>(p + 4 * i) : make_float4(0.f, 0.f, 0.f, 0.f);
        h.w[2 * i] = pack_h2(x.x, x.y);
        h.w[2 * i + 1] = pack_h2(x.z, x.w);
    }
    return __builtin_bit_cast(WmF16, h);
}
__device__ __forceinline__ float wm_row_max(float v) {
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float wm_row_sum(float v) {
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// dims 16 c .. 16 c + 15 of a cached row, as 8 pairs of halves (the decodes are unpack_raw_tile's)
template <KvKind K>
__device__ __forceinline__ void wm_decode(const uint8_t* row, int c, uint32_t (&h)[8]) {
    if constexpr (K == KvKind::F16) {
        const uint4 a = *reinterpret_cast<const uint4*>(row + 32 * c), b = *reinterpret_cast<const uint4*>(row + 32 * c + 16);
        h[0] = a.x; h[1] = a.y; h[2] = a.z; h[3] = a.w;
        h[4] = b.x; h[5] = b.y; h[6] = b.z; h[7] = b.w;
    } else if constexpr (K == KvKind::Nvfp4) {
        const uint2 u = *reinterpret_cast<const uint2*>(row + 8 * c);
        const __half2_raw sh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) row[kHeadDim / 2 + c], __NV_E4M3);
        const unsigned sc_u = __byte_perm(*reinterpret_cast<const unsigned*>(&sh), *reinterpret_cast<const unsigned*>(&sh), 0x1010u);
        const __half2 k16384 = __half2half2(__ushort_as_half(0x7400u)), sc = *reinterpret_cast<const __half2*>(&sc_u);
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t b = ((e < 4 ? u.x : u.y) >> (8 * (e & 3))) & 0xffu;
            const uint32_t h14 = ((b & 0x08u) << 12) | ((b & 0x07u) << 9) | ((b & 0x80u) << 24) | ((b & 0x70u) << 21);
            const __half2 v = __hmul2(__hmul2(*reinterpret_cast<const __half2*>(&h14), k16384), sc);
            h[e] = *reinterpret_cast<const uint32_t*>(&v);
        }
    } else {
        const uint4 u = *reinterpret_cast<const uint4*>(row + 16 * c);
        if constexpr (K == KvKind::Fp8) {
            const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                h[2 * i] = e4m3x2_to_h2((uint16_t) (w[i] & 0xFFFFu));
                h[2 * i + 1] = e4m3x2_to_h2((uint16_t) (w[i] >> 16));
            }
        } else {
            const __half sc = reinterpret_cast<const __half*>(row + kHeadDim)[c / 4];
            const uint32_t w[4] = {u.x ^ 0x80808080u, u.y ^ 0x80808080u, u.z ^ 0x80808080u, u.w ^ 0x80808080u};
            const __half2 bias = __half2half2(__ushort_as_half(0x6480u)), s2 = __half2half2(sc);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t b = __byte_perm(w[i], 0x64646464u, j ? 0x7362u : 0x5140u);
                    const __half2 v = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&b), bias), s2);
                    h[2 * i + j] = *reinterpret_cast<const uint32_t*>(&v);
                }
        }
    }
}
#endif

// Block (position tile, key/value head), the tiles with the most keys first.
template <KvKind K>
__global__ void __launch_bounds__(kWmThreads, 1) attn_prompt_wmma_kernel(const AttnPromptArgs a, const int rows,
                                                                        float* __restrict__ out) {
#if defined(__GFX11__)
    constexpr int kRowB = K == KvKind::F16 ? 2 * kHeadDim : RawKvTile<K>::kRowB;
    constexpr int kDk = kHeadDim / 16;        // 16-dim blocks of a head
    constexpr float kPUp = 256.0f;            // P staged up by this: small ones would be fp16 subnormals
    __shared__ WmSmem sm;
    const int tid = threadIdx.x, lane = tid & 31, hl = lane & 15, hi16 = lane >> 4, w = tid >> 5;
    const int linear = (int) blockIdx.x, n_pos_blk = (int) gridDim.x / kKvHeads;
    const int kvh = linear % kKvHeads;
    const int i0 = (n_pos_blk - 1 - linear / kKvHeads) * kWmPos;
    const int64_t q0 = a.pos0 + i0;
    const int head = kvh * 3 + w / (kWmPos / 16);
    const int jw = (w % (kWmPos / 16)) * 16;
    const int64_t pw = q0 + jw;
    const bool live = i0 + jw < rows;         // the warp has at least one row
    const int64_t hi = a.pos0 + min(rows, i0 + kWmPos) - 1;
    const int64_t lo = a.window > 0 ? max((int64_t) 0, q0 - a.window + 1) : 0;
    const float scale2 = a.scale * kLog2e;
    const bool cap_pow2 = a.cap > 0 && (a.cap & (a.cap - 1)) == 0;
    const bool chunk_pow2 = a.chunk_cap > 0 && (a.chunk_cap & (a.chunk_cap - 1)) == 0;

    WmF16 aq[kDk];
    WmF16 ar;
    {
        const bool ok = i0 + jw + hl < rows;
        const size_t at = (size_t) (ok ? i0 + jw + hl : 0) * kHeads + head;
#pragma unroll
        for (int d = 0; d < kDk; ++d) aq[d] = wm_load_floats(a.q + at * kHeadDim + 16 * d, ok);
        ar = wm_load_floats(a.r + at * kRel, ok);
    }
    WmF32 o[kDk];
#pragma unroll
    for (int d = 0; d < kDk; ++d) o[d] = WmF32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) m[i] = -INFINITY, l[i] = 0.0f;

    for (int64_t k0 = (lo / kWmKeys) * kWmKeys; k0 <= hi; k0 += kWmKeys) {
        __syncthreads();   // the previous tile is consumed
        // the tile's keys and values as fp16, V transposed
        for (int it = tid; it < 2 * kWmKeys * kDk; it += kWmThreads) {
            const bool isv = it >= kWmKeys * kDk;
            const int rem = isv ? it - kWmKeys * kDk : it;
            const int j = rem / kDk, c = rem % kDk;
            const int64_t key = k0 + j;
            uint32_t h[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (key >= lo && key <= hi) {
                const bool fresh = key >= a.pos0;
                const int64_t slot = wrap_key(key, fresh ? a.chunk_cap : a.cap, fresh ? chunk_pow2 : cap_pow2);
                const uint8_t* base = static_cast<const uint8_t*>(fresh ? (isv ? a.v_chunk : a.k_chunk) : (isv ? a.v_cache : a.k_cache));
                wm_decode<K>(base + ((size_t) slot * kKvHeads + kvh) * kRowB, c, h);
            }
            if (isv) {
#pragma unroll
                for (int e = 0; e < 16; ++e) sm.vt[16 * c + e][j] = (uint16_t) (h[e >> 1] >> (16 * (e & 1)));
            } else {
                *reinterpret_cast<uint4*>(&sm.k[j][16 * c]) = make_uint4(h[0], h[1], h[2], h[3]);
                *reinterpret_cast<uint4*>(&sm.k[j][16 * c + 8]) = make_uint4(h[4], h[5], h[6], h[7]);
            }
        }
        const bool near = q0 - k0 - (kWmKeys - 1) < kExtent;   // some row of the block sees a distance with a bias
        if (near) {
            const int64_t d0 = q0 - k0 - (kWmKeys - 1);
            for (int it = tid; it < kWmBand * kRel; it += kWmThreads) {
                const int u = it / kRel, r = it % kRel;
                const int64_t d = d0 + u;
                sm.band[u][r] = __half_as_ushort(__float2half_rn(d >= 0 && d < kExtent ? a.rel_table[(size_t) r * kExtent + d] : 0.f));
            }
        }
        __syncthreads();

        if (!live || k0 > pw + 15 || (a.window > 0 && k0 + kWmKeys - 1 <= pw - a.window)) continue;
        float s[2][8];                        // [16 keys][row]: key 16 kg + hl
#pragma unroll
        for (int kg = 0; kg < 2; ++kg) {
            WmF32 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int d = 0; d < kDk; ++d)
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq[d], wm_load_shared(&sm.k[kg * 16 + hl][16 * d]), c);
#pragma unroll
            for (int i = 0; i < 8; ++i) s[kg][i] = c[i] * scale2;
        }
        if (pw - (k0 + kWmKeys - 1) < kExtent) {   // g[row][x]: the bias at distance d0 + jw + x
            float (*g)[kWmGLd] = sm.w[w].g;
#pragma unroll
            for (int nt = 0; nt < 3; ++nt) {
                const WmF32 c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ar, wm_load_shared(&sm.band[jw + nt * 16 + hl][0]),
                                                                          WmF32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f});
#pragma unroll
                for (int i = 0; i < 8; ++i) g[2 * i + hi16][nt * 16 + hl] = c[i];
            }
            __syncwarp();
#pragma unroll
            for (int kg = 0; kg < 2; ++kg)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = 2 * i + hi16, j = kg * 16 + hl;
                    s[kg][i] = fmaf(g[row][row + (kWmKeys - 1) - j], kLog2e, s[kg][i]);
                }
            __syncwarp();   // P takes the bias's place
        }
        const bool whole = k0 + kWmKeys - 1 <= pw && (a.window <= 0 || k0 > pw + 15 - a.window);
        float al[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + hi16;
            const int64_t p = pw + row;
            float mx = -INFINITY;
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) {
                const int64_t key = k0 + kg * 16 + hl;
                if (!whole && (key > p || (a.window > 0 && key <= p - a.window))) s[kg][i] = -INFINITY;
                mx = fmaxf(mx, s[kg][i]);
            }
            const float mn = fmaxf(m[i], wm_row_max(mx));
            al[i] = m[i] == -INFINITY ? 0.0f : exp2f(m[i] - mn);
            m[i] = mn;
            float ps = 0.0f;
#pragma unroll
            for (int kg = 0; kg < 2; ++kg) {
                const float v = s[kg][i] == -INFINITY ? 0.0f : exp2f(s[kg][i] - mn);
                ps += v;
                sm.w[w].p[row][kg * 16 + hl] = __half_as_ushort(__float2half_rn(v * kPUp));
            }
            l[i] = fmaf(l[i], al[i], ps);
        }
        __syncwarp();
#pragma unroll
        for (int d = 0; d < kDk; ++d)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[d][i] *= al[i];
        const WmF16 p0 = wm_load_shared(&sm.w[w].p[hl][0]), p1 = wm_load_shared(&sm.w[w].p[hl][16]);
#pragma unroll
        for (int d = 0; d < kDk; ++d) {
            o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p0, wm_load_shared(&sm.vt[16 * d + hl][0]), o[d]);
            o[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(p1, wm_load_shared(&sm.vt[16 * d + hl][16]), o[d]);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float sum = wm_row_sum(l[i]);   // the lanes' parts of the row's denominator
        const int row = i0 + jw + 2 * i + hi16;
        if (row >= rows) continue;
        const float sink = a.sink[(size_t) row * kHeads + head] * kLog2e;
        const float mm = fmaxf(m[i], sink), f = exp2f(m[i] - mm);
        const float inv = f / ((sum * f + exp2f(sink - mm)) * kPUp);
        float* dst = out + ((size_t) row * kHeads + head) * kHeadDim + hl;
#pragma unroll
        for (int d = 0; d < kDk; ++d) dst[16 * d] = o[d][i] * inv;
    }
#endif
}

#endif
