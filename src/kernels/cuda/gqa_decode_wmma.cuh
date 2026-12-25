// src/kernels/cuda/gqa_decode_wmma.cuh - gfx11 form of decode_mma_kernel (gqa_decode_mma.cuh), which there runs on emulated
// m16n8k16 MMAs and ldmatrix: the same grid, chunks and splits, and the same partials {max, sum, O} for the merge, on
// native 16x16x16 fp16 WMMA.  An int8 cache's codes are exact in fp16 and each 64-dim group's QK^T sum is scaled after
// it; the other caches decode to fp16 values as there.  Included inside gqa_decode_mma.cuh.
#pragma once

#if defined(BASALT_HIP)

constexpr int kWdRows = 16;              // query rows a block
constexpr int kWdLd = 256 + 8;           // halves a staged Q or K row (off the bank stride)
constexpr int kWdVLd = CHUNK + 8;        // halves a row of the transposed V
constexpr float kWdPScale = 256.0f;      // P staged up by this: small ones would be fp16 subnormals

struct alignas(16) WdSmem {
    __half q[kWdRows][kWdLd];
    __half k[CHUNK][kWdLd];              // [cell][dim], for QK^T
    __half vt[256][kWdVLd];              // [dim][cell], for PV
    float s[4][kWdRows][CHUNK];          // QK^T partials: 64 dims each, times their group's K scale
    __half p[4][kWdRows][CHUNK + 8];     // [warp][row][cell]
    float ks[CHUNK][4];
    int64_t rlo[kWdRows], rhi[kWdRows];
};
static_assert(sizeof(WdSmem) <= 65536, "wmma decode attention: shared memory");

// Block (split b, KV head, tile of 16 query rows), warp w the dims 64 w .. 64 w + 63.  WMMA layout: lane L holds row
// L & 15 of A, column L & 15 of B, and element i of C is row 2 i + (L >> 4), column L & 15.
template <class SegView>
__global__ void __launch_bounds__(128) decode_wmma_kernel(const float* q_all, int n_head, int n_kv, const SegView segs,
                                                          int n_chunks, float scale, float* part_all) {
#if defined(__GFX11__)
    constexpr int HD = 256, R = kWdRows;
    using F16 = _Float16 __attribute__((ext_vector_type(16)));
    using F32 = float __attribute__((ext_vector_type(8)));
    __shared__ WdSmem sm;
    pdl_launch_dependents();
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hl = lane & 15, hi = lane >> 4;
    const int kvh = blockIdx.y, gx = gridDim.x, G = n_head / n_kv;
    const int* tile0 = seg_tile0(segs);
    const int* rows0 = seg_row0(segs);
    const int sk = seg_of(tile0, seg_n(segs), (int) blockIdx.z), row0 = rows0[sk], T = rows0[sk + 1] - row0;
    const Range r = seg_range(segs, sk);
    const __half* kc = seg_kc(segs, sk);
    const __half* vc = seg_vc(segs, sk);
    const KvInt8 q8 = seg_q8(segs, sk);
    const KvFar fr = seg_far(segs, sk);
    const float* q = q_all + (int64_t) row0 * n_head * HD;
    float* part = part_all + (int64_t) row0 * n_head * gx * (HD + 2);
    const int M = T * G, m0 = ((int) blockIdx.z - tile0[sk]) * R;

    if (tid < R) {
        const int m = m0 + tid;
        sm.rlo[tid] = m < M ? row_lo(r, m / G) : 0;
        sm.rhi[tid] = m < M ? row_hi(r, m / G) : 0;
    }
    __syncthreads();
    int64_t hi_max = 0;
#pragma unroll
    for (int i = 0; i < R; ++i) hi_max = max(hi_max, sm.rhi[i]);
    const int64_t own = row_pos0(r);
    const int64_t base = row_base_from(r, own);
    if ((base + blockIdx.x) * CHUNK >= hi_max) return;   // a split past every row's cells: the merge reads none of its rows
    pdl_wait();
    for (int idx = tid; idx < R * HD / 4; idx += 128) {
        const int i = idx / (HD / 4), d = (idx - i * (HD / 4)) * 4, m = m0 + i;
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (m < M) {
            const float* src = q + ((int64_t) (m / G) * n_head + kvh * G + m % G) * HD + d;
#pragma unroll
            for (int e = 0; e < 4; ++e) v[e] = src[e] * scale;
        }
        *reinterpret_cast<__half2*>(&sm.q[i][d]) = __floats2half2_rn(v[0], v[1]);
        *reinterpret_cast<__half2*>(&sm.q[i][d + 2]) = __floats2half2_rn(v[2], v[3]);
    }

    F32 o[4];
#pragma unroll
    for (int d = 0; d < 4; ++d) o[d] = F32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float mr[8], lr[8];   // rows 2 i + hi: the running max and the sum (lane-partial)
#pragma unroll
    for (int i = 0; i < 8; ++i) mr[i] = kNeg, lr[i] = 0.0f;
    const int64_t cap_cell0 = r.cap;

    for (int chunk = blockIdx.x; chunk < n_chunks; chunk += gx) {
        const int64_t c0 = (base + chunk) * CHUNK;
        if (c0 >= hi_max) break;
        const int64_t cell0 = c0 % cap_cell0;
        for (int idx = tid; idx < CHUNK * HD / 8; idx += 128) {   // K and V as fp16 (int8: the codes, K unscaled)
            // a wave's lanes take different cells: vt's rows are a multiple of the LDS bank period apart in d, so lanes
            // that differed in d would all queue on one bank
            const int cell = idx % CHUNK, d8 = idx / CHUNK * 8;
            __half kh[8], vh[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) kh[e] = vh[e] = __float2half(0.0f);
            float kscale = 1.0f;
            if (c0 + cell < hi_max) {
                int64_t ce = cell0 + cell;
                if (ce >= r.cap) ce -= r.cap;
                const bool far_kv = kv_far(fr, ce);
                const KvInt8& c8 = far_kv ? fr.q8 : q8;
                if (q8.k8v5) {
                    const auto* kb = kv_head(reinterpret_cast<const block_q8_0_kv*>(c8.k), c8.cs, ce, n_kv, kvh,
                                             (int64_t) (kv8_key_bytes(HD) / sizeof(block_q8_0_kv))) + d8 / 32;
                    const auto* vb = kv_head(reinterpret_cast<const block_q5_1_kv*>(c8.v), c8.cs, ce, n_kv, kvh,
                                             (int64_t) (kv8_value_bytes(HD) / sizeof(block_q5_1_kv))) + d8 / 32;
                    const int at = d8 % K8V5_BLOCK;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        kh[e] = __float2half_rn(kv8_q8_value(*kb, at + e));
                        vh[e] = __float2half_rn(kv8_q5_value(*vb, at + e));
                    }
                } else if (q8.fp4) {
                    const uint8_t* kb = kv_head(reinterpret_cast<const uint8_t*>(c8.k), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2;
                    const uint8_t* vb = kv_head(reinterpret_cast<const uint8_t*>(c8.v), c8.cs, ce, n_kv, kvh, HD / 2) + d8 / 2;
                    *reinterpret_cast<uint4*>(kh) = kv4_decode8(*reinterpret_cast<const uint32_t*>(kb),
                        kv_head(reinterpret_cast<const uint8_t*>(c8.ks), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16]);
                    *reinterpret_cast<uint4*>(vh) = kv4_decode8(*reinterpret_cast<const uint32_t*>(vb),
                        kv_head(reinterpret_cast<const uint8_t*>(c8.vs), c8.cs, ce, n_kv, kvh, HD / 16)[d8 / 16]);
                } else if (q8.k) {
                    kscale = __half2float(__ushort_as_half(kv_head((const uint16_t*) c8.ks, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64]));
                    const float sv = __half2float(__ushort_as_half(kv_head((const uint16_t*) c8.vs, c8.cs, ce, n_kv, kvh, HD / 64)[d8 / 64]));
                    int8_t kb[8], vb[8];
                    *reinterpret_cast<int2*>(kb) = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.k, c8.cs, ce, n_kv, kvh, HD) + d8);
                    *reinterpret_cast<int2*>(vb) = *reinterpret_cast<const int2*>(kv_head((const int8_t*) c8.v, c8.cs, ce, n_kv, kvh, HD) + d8);
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        kh[e] = __float2half((float) kb[e]);
                        vh[e] = __float2half_rn((float) vb[e] * sv);
                    }
                } else {
                    *reinterpret_cast<uint4*>(kh) = *reinterpret_cast<const uint4*>(
                        kv_head(far_kv ? (const __half*) fr.k : kc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                    *reinterpret_cast<uint4*>(vh) = *reinterpret_cast<const uint4*>(
                        kv_head(far_kv ? (const __half*) fr.v : vc, far_kv ? 0 : q8.cs, ce, n_kv, kvh, HD) + d8);
                }
            }
            *reinterpret_cast<uint4*>(&sm.k[cell][d8]) = *reinterpret_cast<const uint4*>(kh);
#pragma unroll
            for (int e = 0; e < 8; ++e) sm.vt[d8 + e][cell] = vh[e];
            if (d8 % 64 == 0) sm.ks[cell][d8 / 64] = kscale;
        }
        __syncthreads();

        for (int kg = 0; kg < CHUNK / 16; ++kg) {   // QK^T: this warp's 64 dims
            F32 c = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int d = warp * 64 + j * 16;
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*reinterpret_cast<const F16*>(&sm.q[hl][d]),
                                                               *reinterpret_cast<const F16*>(&sm.k[kg * 16 + hl][d]), c);
            }
            const float ks = sm.ks[kg * 16 + hl][warp];
#pragma unroll
            for (int i = 0; i < 8; ++i) sm.s[warp][2 * i + hi][kg * 16 + hl] = c[i] * ks;
        }
        __syncthreads();

        float al[8];   // the mask and online softmax (base 2), every warp alike for its own copy of P
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + hi, m = m0 + row;
            const int t = m < M ? m / G : 0;
            float s[CHUNK / 16], mx = kNeg;
#pragma unroll
            for (int kg = 0; kg < CHUNK / 16; ++kg) {
                const int cell = kg * 16 + hl;
                const bool vis = m < M && row_vis(r, t, c0 + cell, sm.rlo[row], sm.rhi[row], own);
                s[kg] = vis ? sm.s[0][row][cell] + sm.s[1][row][cell] + sm.s[2][row][cell] + sm.s[3][row][cell] : kNeg;
                mx = fmaxf(mx, s[kg]);
            }
#pragma unroll
            for (int x = 1; x < 16; x <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, x));
            const float mn = fmaxf(mr[i], mx);
            al[i] = exp2f(mr[i] - mn);
            mr[i] = mn;
            float ps = 0.0f;
#pragma unroll
            for (int kg = 0; kg < CHUNK / 16; ++kg) {
                const float p = s[kg] == kNeg ? 0.0f : exp2f(s[kg] - mn);
                ps += p;
                sm.p[warp][row][kg * 16 + hl] = __float2half_rn(p * kWdPScale);
            }
            lr[i] = fmaf(lr[i], al[i], ps);
        }
        __syncwarp();
#pragma unroll
        for (int d = 0; d < 4; ++d)
#pragma unroll
            for (int i = 0; i < 8; ++i) o[d][i] *= al[i];
        // A row's O comes from WMMA only for the 16-cell groups it sees whole, and from the VALU for the group its
        // visible cells end in: the fp16 WMMA is 1 ulp off where a zero P meets a nonzero V, and which cells past a
        // row are loaded at all depends on the window's width, so a row would otherwise differ with it.
        int64_t rh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) rh[i] = sm.rhi[2 * i + hi];
#pragma unroll
        for (int kg = 0; kg < CHUNK / 16; ++kg) {   // O = alpha O + P V
            const int64_t g0 = c0 + kg * 16;
            const F16 a = *reinterpret_cast<const F16*>(&sm.p[warp][hl][kg * 16]);
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const F32 r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    a, *reinterpret_cast<const F16*>(&sm.vt[(4 * warp + d) * 16 + hl][kg * 16]), o[d]);
#pragma unroll
                for (int i = 0; i < 8; ++i) o[d][i] = rh[i] >= g0 + 16 ? r[i] : o[d][i];
            }
            int cells = 0;   // of this group, in the rows that end inside it
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (rh[i] > g0 && rh[i] < g0 + 16) cells = max(cells, (int) (rh[i] - g0));
            for (int x = 0; x < cells; ++x) {   // element i of o[d]: row 2 i + hi, dim (4 warp + d) 16 + hl
                const int cell = kg * 16 + x;
                float v[4];
#pragma unroll
                for (int d = 0; d < 4; ++d) v[d] = __half2float(sm.vt[(4 * warp + d) * 16 + hl][cell]);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (x >= rh[i] - g0 || rh[i] >= g0 + 16) continue;
                    const float pc = __half2float(sm.p[warp][2 * i + hi][cell]);
#pragma unroll
                    for (int d = 0; d < 4; ++d) o[d][i] = fmaf(pc, v[d], o[d][i]);
                }
            }
        }
        __syncthreads();   // the shared tiles are free for the next chunk
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int m = m0 + 2 * i + hi;
        float l = lr[i];
#pragma unroll
        for (int x = 1; x < 16; x <<= 1) l += __shfl_xor_sync(0xffffffffu, l, x);
        if (m >= M) continue;
        float* out = part + (((int64_t) (m / G) * n_head + (int64_t) kvh * G + m % G) * gx + blockIdx.x) * (HD + 2);
        if (warp == 0 && hl == 0) {
            out[0] = mr[i];
            out[1] = l;
        }
#pragma unroll
        for (int d = 0; d < 4; ++d) out[2 + (4 * warp + d) * 16 + hl] = o[d][i] * (1.0f / kWdPScale);
    }
#else
    BASALT_HIP_BODY_UNPORTED();
#endif
}

#endif
