// src/models/qwen4exp/kernels/qsa_prompt_union_tile.cuh - the attention over a tile's union: one CTA per (tile,
// KV head), a warp per query (adapted from NInfer, Apache-2.0: see qsa_prompt_union.cu's head and
// THIRD_PARTY_LICENSES).
#pragma once

#include "qsa_prompt_union_common.cuh"
#include "basalt/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---- the attention over a tile's union: one CTA per (tile, KV head), a warp per query ----
template <bool Q8>
struct UnionSmem {
    static constexpr int N = Q8 ? 64 : 32;   // keys a stage
    union {
        struct {
            // Q8: dec holds the decoded FP16 tile (K, then V); the packed slot behind it the next codes and scales.
            // FP16: K in dec[0, N*256), V in dec[N*256, 2*N*256).
            alignas(16) uint16_t dec[Q8 ? N * 256 : 2 * N * 256];
            alignas(16) uint8_t codes[Q8 ? N * 256 : 16];
            alignas(16) uint16_t scales[Q8 ? N * 4 : 8];
        } c;
        alignas(16) uint16_t queries[8 * UHEADS * 256];
    };
    int rows[N];
    unsigned mask[N / 4];
};

template <bool Q8, bool GATE, bool BF>
__global__ void __launch_bounds__(256, 1)
    union_attn_kernel(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                      int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                      uint16_t* __restrict__ o16, RowQ rq) {
    using S = UnionSmem<Q8>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    // split-D, launched after this grid, may start on the SMs these CTAs leave free: it reads only the tiles (written
    // by the union kernel, complete before this grid began) and writes only the other tiles' rows
    pdl_launch_dependents();
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    // queries: FP16 rows (query, head) swizzled, then B fragments in registers
    for (int i = t; i < UQ * UHEADS * 32; i += 256) {
        const int row = i / 32, d = (i % 32) * 8, qq = group * UQ + row / UHEADS, h = row % UHEADS;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) {
            const size_t at = ((size_t) qq * n_head + head * UHEADS + h) * 256 + d;
            if constexpr (BF) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
                v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                               pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
            } else {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
        }
        *reinterpret_cast<uint4*>(s.queries + row * 256 + swz(row, d)) = v;
    }
    __syncthreads();
    unsigned qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * 8 + (lane & 7), d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k][0], qf[k][1], saddr(s.queries + r * 256 + swz(r, d)));
    }
    __syncthreads();

    const int8_t* kq = p.k_q;
    const int8_t* vq = p.v_q;
    const uint16_t* ksc = p.k_scale;
    const uint16_t* vsc = p.v_scale;
    const uint16_t* kh = p.k_pool;
    const uint16_t* vh = p.v_pool;

    // rows and membership of the stage starting at union key `start`: fetched a stage ahead into registers (the
    // union's entry, then the page table: dependent loads), published at the stage's turn
    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    f.row[r] = (page * n_kv_heads + head) * page_size + (cell % page_size);
                }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    // Q8: codes and scales into the packed slot; FP16: rows into dec (K first half, V second)
    auto stage = [&](bool key) {
        if constexpr (Q8) {
            const int8_t* codes = key ? kq : vq;
            const uint16_t* sc = key ? ksc : vsc;
            for (int i = t; i < N * 16; i += 256) {
                const int row = i / 16, c = i % 16;
                const long long r = s.rows[row];
                uint8_t* dst = s.c.codes + row * 256 + c * 16;
                if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
            if (t < N) {
                const long long r = s.rows[t];
                if (r >= 0) cp8(s.c.scales + t * 4, sc + (size_t) r * 4);
                else *reinterpret_cast<uint2*>(s.c.scales + t * 4) = make_uint2(0, 0);
            }
        } else {
            const uint16_t* pool = key ? kh : vh;
            uint16_t* base = s.c.dec + (key ? 0 : N * 256);
            for (int i = t; i < N * 32; i += 256) {
                const int row = i / 32, d = (i % 32) * 8;
                const long long r = s.rows[row];
                uint16_t* dst = base + row * 256 + swz(row, d);
                if (r >= 0) cp16(dst, pool + (size_t) r * 256 + d);
                else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };
    // Q8: the packed codes times their per-64 scale, as FP16, into dec (exact codes 1024 + (c + 128) - 1152)
    auto expand = [&]() {
        if constexpr (Q8) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i / 32, d = (i % 32) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.codes + row * 256 + d);
                // a group saved before the write clamp holds inf: inf * 0 is a NaN, so the scale reads as 0
                const __half sc0 = __ushort_as_half(s.c.scales[row * 4 + d / 64]);
                const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
                const __half2 sc2 = __halves2half2(sc, sc);
                unsigned out[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
                    const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                    const unsigned bias = 0x64806480u;
                    const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b),
                                                  *reinterpret_cast<const __half2*>(&bias));
                    const __half2 v = __hmul2(codes, sc2);
                    out[j] = *reinterpret_cast<const unsigned*>(&v);
                }
                *reinterpret_cast<uint4*>(s.c.dec + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            }
            __syncthreads();
        }
    };

    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand();   // K decoded (Q8)
        if constexpr (Q8) stage(false);   // V's codes into the packed slot
        else stage(false);
        cp_commit();
        // a stage none of this warp's query's cells reach leaves its state as it is (alpha 1, p 0): skip its MMAs
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
            if (!mine) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                unsigned kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, saddr(s.c.dec + r * 256 + swz(r, d)));
                mma(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j / 2) * 8;
                if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + warp)))) score[n][j] = -INFINITY;
            }
        }
        cp_wait0();
        __syncthreads();   // every warp's QK is done with K; V has arrived
        expand();          // V decoded (Q8)
        const uint16_t* vs = s.c.dec + (Q8 ? 0 : N * 256);
        if (start + N < end) {
            publish(ahead);   // FP16: the K half is free, QK is done in every warp (the sync above)
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;
        // online softmax (log2 domain) over the stage; the columns are heads 2 lid, 2 lid + 1
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[n][j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            const unsigned packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + gid / 2;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned lo = __shfl_sync(0xffffffffu, packed[j], src);
                const unsigned hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, (gid & 1) ? 0x7632 : 0x5410);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j % 2];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                unsigned vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, saddr(vs + r * 256 + swz(r, d)));
                mma(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_wait0();
    float pmax = 0.0f;   // this lane's largest |stored value| (GATE: as FP16)
    if (live) {
        float inv[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv[h] = l > 0.0f ? 1.0f / l : 0.0f;
        }
        // acc[n][j]: dim 16 n + gid + 8 (j / 2), head 2 lid + j % 2; lanes of even gid write the pair (dim, dim + 1)
#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float x = acc[n][j] * inv[j % 2];
                const float y = __shfl_xor_sync(0xffffffffu, x, 4);
                if (!(gid & 1)) {
                    const int h = head * UHEADS + lid * 2 + j % 2, d = n * 16 + gid + (j / 2) * 8;
                    const size_t at = ((size_t) qi * n_head + h) * 256 + d;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + d;
                        float2 g;
                        if constexpr (BF) {
                            const unsigned w = *reinterpret_cast<const unsigned*>(static_cast<const uint16_t*>(qfull) + gat);
                            g = make_float2(bf_lo(w), bf_hi(w));
                        } else {
                            g = *reinterpret_cast<const float2*>(static_cast<const float*>(qfull) + gat);
                        }
                        const auto gate = [](float a, float b) {
                            return __float2half_rn(a * (1.0f / (1.0f + expf(-b))));
                        };
                        const __half gx = gate(x, g.x), gy = gate(y, g.y);
                        pmax = fmaxf(pmax, fmaxf(fabsf(__half2float(gx)), fabsf(__half2float(gy))));
                        *reinterpret_cast<ushort2*>(o16 + at) = make_ushort2(__half_as_ushort(gx), __half_as_ushort(gy));
                    } else {
                        *reinterpret_cast<float2*>(attn + at) = make_float2(x, y);
                    }
                }
            }
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = basalt::prefill::i8::warp_amax(pmax);
        if (lane == 0 && qi < n_q) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
    }
}


#if defined(__HIP_PLATFORM_AMD__)
// ---- RDNA3's form for the int8 pool: the same walk of the union, the products on native 16 x 16 x 16 F16 WMMA ----
// One warp is still one query with its UHEADS = 8 heads.  QK^T is D[key][head] = K . Q^T (A = 16 keys' 16 dims straight from the decoded
// tile, B = a head's 16 dims from a resident copy of the queries; heads 8..15 repeat 0..7 and are ignored), PV is D[dim][head] = V^T . P
// (A = a dim's 16 keys from the V tile decoded TRANSPOSED, B = a head's 16 probabilities).  A D lane holds column l & 15 (the head) and
// register i the row 2 i + (l >> 4); the scores are moved into the m16n8 layout the softmax below was written in (16 shuffles a 16-key
// tile), the probabilities back into B operands (16 more).  Stages are 32 keys: the queries (8 warps x 8 heads x 256) sit in shared
// memory for good, which leaves room for a 32-key stage only.
using uw_v16 = _Float16 __attribute__((ext_vector_type(16)));
using uw_f8 = float __attribute__((ext_vector_type(8)));
struct UnionSmemW {
    static constexpr int N = 32, VT = N + 8, QL = 264;
    alignas(16) uint16_t queries[UQ * UHEADS * QL];
    alignas(16) uint16_t kv[256 * VT];   // K [N][256] swizzled, then V^T [256][VT]
    alignas(16) uint8_t codes[N * 256];
    alignas(16) uint16_t scales[N * 4];
    int rows[N];
    unsigned mask[N / 4];
};
static_assert(sizeof(UnionSmemW) <= 65536, "union attention shared memory");

template <bool GATE, bool BF>
__global__ void __launch_bounds__(256, 1)
    union_attn_kernel_wmma(const void* __restrict__ q, QsaAttnPools p, const UnionTile* __restrict__ tiles, int n_q,
                           int n_kv_heads, int page_size, float* __restrict__ attn, const void* __restrict__ qfull,
                           uint16_t* __restrict__ o16, RowQ rq) {
#if !defined(__GFX11__)
    __builtin_trap();
#else
    using S = UnionSmemW;
    constexpr int N = S::N, VT = S::VT, QL = S::QL;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);
    const int group = (int) gridDim.x - 1 - (int) blockIdx.x, head = blockIdx.y;
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int hi = lane >> 4, hh = lane & 15, hq = lane & 7;
    const int qi = group * UQ + warp;
    const bool live = qi < n_q && ((tile.live >> warp) & 1u);
    const int n_head = n_kv_heads * UHEADS;
    const int end = count * 4;

    for (int i = t; i < UQ * UHEADS * 32; i += 256) {
        const int row = i / 32, d = (i % 32) * 8, qq = group * UQ + row / UHEADS, h = row % UHEADS;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (qq < n_q) {
            const size_t at = ((size_t) qq * n_head + head * UHEADS + h) * 256 + d;
            if constexpr (BF) {
                const uint4 r = __ldg(reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(q) + at));
                v = make_uint4(pack_h2(bf_lo(r.x), bf_hi(r.x)), pack_h2(bf_lo(r.y), bf_hi(r.y)),
                               pack_h2(bf_lo(r.z), bf_hi(r.z)), pack_h2(bf_lo(r.w), bf_hi(r.w)));
            } else {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(q) + at);
                const float4 x = __ldg(src), y = __ldg(src + 1);
                v = make_uint4(pack_h2(x.x, x.y), pack_h2(x.z, x.w), pack_h2(y.x, y.y), pack_h2(y.z, y.w));
            }
        }
        *reinterpret_cast<uint4*>(s.queries + row * QL + d) = v;
    }
    __syncthreads();

    const int8_t* kq = p.k_q;
    const int8_t* vq = p.v_q;
    const uint16_t* ksc = p.k_scale;
    const uint16_t* vsc = p.v_scale;

    struct Rows {
        unsigned m;
        int row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1, -1, -1, -1}};
        if (t < N / 4) {
            const int e = start / 4 + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r)
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    const int page = __ldg(p.page_table + cell / page_size);
                    f.row[r] = (page * n_kv_heads + head) * page_size + (cell % page_size);
                }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };
    auto stage = [&](bool key) {
        const int8_t* codes = key ? kq : vq;
        const uint16_t* sc = key ? ksc : vsc;
        for (int i = t; i < N * 16; i += 256) {
            const int row = i / 16, c = i % 16;
            const long long r = s.rows[row];
            uint8_t* dst = s.codes + row * 256 + c * 16;
            if (r >= 0) cp16(dst, codes + (size_t) r * 256 + c * 16);
            else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
        }
        if (t < N) {
            const long long r = s.rows[t];
            if (r >= 0) cp8(s.scales + t * 4, sc + (size_t) r * 4);
            else *reinterpret_cast<uint2*>(s.scales + t * 4) = make_uint2(0, 0);
        }
    };
    // the packed codes times their per-64 scale as FP16: K into kv[row][swizzled d], V transposed into kv[d][row]
    auto expand = [&](bool key) {
        for (int i = t; i < N * 32; i += 256) {
            const int row = i / 32, d = (i % 32) * 8;
            const uint2 packed = *reinterpret_cast<const uint2*>(s.codes + row * 256 + d);
            const __half sc0 = __ushort_as_half(s.scales[row * 4 + d / 64]);
            const __half sc = (__hisinf(sc0) || __hisnan(sc0)) ? __ushort_as_half(0) : sc0;
            const __half2 sc2 = __halves2half2(sc, sc);
            unsigned out[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned word = (j < 2 ? packed.x : packed.y) ^ 0x80808080u;
                const unsigned b = __byte_perm(word, 0x64646464u, (j & 1) ? 0x4342 : 0x4140);
                const unsigned bias = 0x64806480u;
                const __half2 codes = __hsub2(*reinterpret_cast<const __half2*>(&b), *reinterpret_cast<const __half2*>(&bias));
                const __half2 v = __hmul2(codes, sc2);
                out[j] = *reinterpret_cast<const unsigned*>(&v);
            }
            if (key) {
                *reinterpret_cast<uint4*>(s.kv + row * 256 + swz(row, d)) = make_uint4(out[0], out[1], out[2], out[3]);
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s.kv[(d + 2 * j) * VT + row] = (uint16_t) (out[j] & 0xffffu);
                    s.kv[(d + 2 * j + 1) * VT + row] = (uint16_t) (out[j] >> 16);
                }
            }
        }
        __syncthreads();
    };

    uw_f8 acc[16];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n] = uw_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mx[2] = {-INFINITY, -INFINITY}, smx[2] = {0.0f, 0.0f}, sum[2] = {0.0f, 0.0f};
    constexpr float scale = 1.4426950408889634f / 16.0f;   // log2(e) / sqrt(256)

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_commit();
        ahead = fetch(N);
    }
    for (int start = 0; start < end; start += N) {
        cp_wait0();
        __syncthreads();
        expand(true);   // K decoded
        stage(false);   // V's codes
        cp_commit();
        const bool mine = __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) score[n][0] = score[n][1] = score[n][2] = score[n][3] = -INFINITY;
        if (mine) {
            uw_f8 sd[N / 16];
#pragma unroll
            for (int n = 0; n < N / 16; ++n) sd[n] = uw_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                const int4 qb[2] = {*reinterpret_cast<const int4*>(s.queries + (warp * UHEADS + hq) * QL + k * 16),
                                    *reinterpret_cast<const int4*>(s.queries + (warp * UHEADS + hq) * QL + k * 16 + 8)};
#pragma unroll
                for (int n = 0; n < N / 16; ++n) {
                    const int r = n * 16 + (lane & 15);
                    const int4 ka[2] = {*reinterpret_cast<const int4*>(s.kv + r * 256 + swz(r, k * 16)),
                                        *reinterpret_cast<const int4*>(s.kv + r * 256 + swz(r, k * 16 + 8))};
                    sd[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(uw_v16, ka), __builtin_bit_cast(uw_v16, qb), sd[n]);
                }
            }
            // D[key][head] (lane = head + 16 (key & 1), register key >> 1) -> score[n][j]: key gid + 8 (j >> 1), head 2 lid + (j & 1)
#pragma unroll
            for (int n = 0; n < N / 16; ++n) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int src = 2 * lid + (j & 1) + 16 * (gid & 1);
                    float v[4];
#pragma unroll
                    for (int qq = 0; qq < 4; ++qq) v[qq] = __shfl(sd[n][qq + 4 * (j >> 1)], src, 32);
                    score[n][j] = v[gid >> 1];
                }
            }
#pragma unroll
            for (int n = 0; n < N / 16; ++n)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int r = n * 16 + gid + (j / 2) * 8;
                    if (!(s.mask[r / 4] & (1u << (8 * (r % 4) + warp)))) score[n][j] = -INFINITY;
                }
        }
        cp_wait0();
        __syncthreads();   // every warp's QK is done with K; V has arrived
        expand(false);     // V decoded, transposed
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_commit();
            ahead = fetch(start + 2 * N);
        }
        if (!mine) continue;
        float m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int n = 0; n < N / 16; ++n)
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j % 2] = fmaxf(m[j % 2], score[n][j]);
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = mx[h] == -INFINITY ? 0.0f : mx[h] * scale;
            alpha[h] = ex2(__fmaf_rn(prev, scale, -smx[h]));
        }
        unsigned pk[N / 16][2];   // key gid / gid + 8 of the tile, heads 2 lid and 2 lid + 1 as FP16 pairs
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = ex2(__fmaf_rn(score[n][j], scale, -smx[j % 2]));
                ts[j % 2] += pr[j];
            }
            pk[n][0] = pack_h2(pr[0], pr[1]);
            pk[n][1] = pack_h2(pr[2], pr[3]);
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);
        // P as B operands: lane h's 16 keys of a tile, key r from the lane (r % 8, h / 2) pair word (r / 8), half h & 1
        int4 pb[N / 16][2];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            unsigned w[8];
#pragma unroll
            for (int r2 = 0; r2 < 8; ++r2) {
                unsigned lo = 0, hi_ = 0;
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int r = 2 * r2 + e;
                    const unsigned x = __shfl(pk[n][r >> 3], (r & 7) * 4 + (hq >> 1), 32);
                    const unsigned half_v = (hq & 1) ? (x >> 16) : (x & 0xffffu);
                    if (e == 0) lo = half_v; else hi_ = half_v;
                }
                w[r2] = lo | (hi_ << 16);
            }
            pb[n][0] = make_int4((int) w[0], (int) w[1], (int) w[2], (int) w[3]);
            pb[n][1] = make_int4((int) w[4], (int) w[5], (int) w[6], (int) w[7]);
        }
        // alpha of this lane's head (lane l & 7 of the D layout)
        const float a0 = __shfl(alpha[0], hq >> 1, 32), a1 = __shfl(alpha[1], hq >> 1, 32);
        const float al = (hq & 1) ? a1 : a0;
#pragma unroll
        for (int d = 0; d < 16; ++d) {
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[d][i] *= al;
#pragma unroll
            for (int n = 0; n < N / 16; ++n) {
                const int4 va[2] = {*reinterpret_cast<const int4*>(s.kv + (d * 16 + (lane & 15)) * VT + n * 16),
                                    *reinterpret_cast<const int4*>(s.kv + (d * 16 + (lane & 15)) * VT + n * 16 + 8)};
                acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(uw_v16, va), __builtin_bit_cast(uw_v16, pb[n]), acc[d]);
            }
        }
    }
    cp_wait0();
    float pmax = 0.0f;
    if (live) {
        float inv2[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv2[h] = l > 0.0f ? 1.0f / l : 0.0f;
        }
        const float i0 = __shfl(inv2[0], hq >> 1, 32), i1 = __shfl(inv2[1], hq >> 1, 32);
        const float inv = (hq & 1) ? i1 : i0;
        if (hh < UHEADS) {
            const int h = head * UHEADS + hh;
#pragma unroll
            for (int d = 0; d < 16; ++d)
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int dim = d * 16 + 2 * i + hi;
                    const float x = acc[d][i] * inv;
                    const size_t at = ((size_t) qi * n_head + h) * 256 + dim;
                    if constexpr (GATE) {
                        const size_t gat = ((size_t) qi * n_head + h) * 512 + 256 + dim;
                        float g;
                        if constexpr (BF) g = bf_lo((unsigned) static_cast<const uint16_t*>(qfull)[gat]);
                        else g = static_cast<const float*>(qfull)[gat];
                        const __half gx = __float2half_rn(x * (1.0f / (1.0f + expf(-g))));
                        pmax = fmaxf(pmax, fabsf(__half2float(gx)));
                        o16[at] = __half_as_ushort(gx);
                    } else {
                        attn[at] = x;
                    }
                }
        }
    }
    if constexpr (GATE) {
        if (rq.codes == nullptr) return;
        pmax = basalt::prefill::i8::warp_amax(pmax);
        if (lane == 0 && qi < n_q) rq.pamax[(size_t) qi * n_kv_heads + head] = pmax;
        if (!rowq_last(rq, group * UQ, n_kv_heads)) return;
        if (qi < n_q) rowq_emit(rq, o16, qi, n_kv_heads, lane, 32);
    }
#endif
}
#endif
}  // namespace
}  // namespace basalt::kernels
