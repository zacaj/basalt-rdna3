// src/kernels/cuda/window_gemm_gfx11.cuh - the window products against Q8 planes and BF16 matrices on gfx11's native
// 16x16x16 bf16 WMMA.  wgemm_kernel runs there through hip_wmma's m16n8k16 emulation (some 30 lane shuffles an MMA);
// this one has the same grid, K slices, partial sums and tickets, so the host plans and launches it alike.  A block is
// 64 weight rows by 128 K values a chunk (4 warps of 16 rows); a Q8 row's codes go into the WMMA as they are (exact in
// bf16) and each 32-value block's sum is scaled after it.  Included by window_gemm_f8.cu.
#pragma once

#if defined(BASALT_HIP)

namespace basalt::kernels::wgemm::detail {

constexpr int kW11Rows = 64, kW11Chunk = 128;
constexpr int kW11Ld = kW11Chunk + 8;   // halves a staged weight or activation row (off the bank stride)

// NCT: 16-column tiles (activation rows) a group may have
template <int NM, int NCT>
struct alignas(16) W11Smem {
    short w[NM][kW11Rows][kW11Ld];   // bf16 [matrix][row][k]; a Q8 matrix's codes unscaled
    short x[NCT * 16][kW11Ld];       // bf16 [column (activation row)][k]
    float ws[NM][kW11Rows][4];       // Q8: a row's scale per 32-value block of the chunk
};
static_assert(sizeof(W11Smem<2, kRows / 16>) <= 65536, "gfx11 window gemm: shared memory");

// two signed code bytes of w (j, j + 1) as two bf16 values: the upper halves of their fp32 forms
__device__ __forceinline__ unsigned w11_bf16x2(unsigned w, int j) {
    const float a = (float) (int8_t) (w >> (8 * j)), b = (float) (int8_t) (w >> (8 * j + 8));
    return __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x7632);
}

// F: Format::Q8 or Format::Bf16.  NM 2: a gate / up pair into its SwiGLU.
template <int F, int NM, int NCT>
__global__ void __launch_bounds__(128) wgemm_gfx11_kernel(const Args a) {
#if defined(__GFX11__)
    constexpr bool kQ8 = F == (int) Format::Q8;
    constexpr int CB = kQ8 ? kW11Chunk : 2 * kW11Chunk;   // a row's weight bytes a chunk
    constexpr int WP = NM * kW11Rows * (CB / 16) / 128;    // 16-byte weight pieces a thread stages a chunk
    constexpr int XP = NCT * 16 * (kW11Chunk / 8) / 128;    // and activation pieces
    using B16 = short __attribute__((ext_vector_type(16)));
    using F32 = float __attribute__((ext_vector_type(8)));
    extern __shared__ __align__(16) uint8_t smem_raw[];
    W11Smem<NM, NCT>& sm = *reinterpret_cast<W11Smem<NM, NCT>*>(smem_raw);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, hl = lane & 15, hi = lane >> 4;
    const int ks = a.ks, groups = a.groups, items = a.tiles * ks * groups, G = gridDim.x;
    const int64_t row_bytes = kQ8 ? a.K : 2 * a.K;

    auto matrix_of = [&](int tile) {
        int mi = 0;
        if constexpr (NM == 1)
            while (mi + 1 < a.n && tile >= a.tile0[mi + 1]) ++mi;
        return mi;
    };
    pdl_wait();
    pdl_launch_dependents();
    for (int item = blockIdx.x; item < items; item += G) {
        const int grp = item % groups, wi = item / groups;
        const int tile = wi / ks, slice = wi % ks, mi = matrix_of(tile);
        const int T = min(kRows, a.T - grp * kRows), c0 = grp * kRows;   // the group's columns and its first
        const int64_t row0 = (int64_t) (tile - a.tile0[mi]) * kW11Rows;
        const int n = min(a.cps, a.nchunks - slice * a.cps);
        const int64_t chunk0 = (int64_t) slice * a.cps;
        const int mat0 = NM == 1 ? mi : 0;

        // a thread's weight pieces of a chunk, as loaded and as staged (a row past the matrix reads its last, unwritten)
        uint4 wv[WP];
        auto load_w = [&](int i) {
            const int64_t kc = chunk0 + i;
#pragma unroll
            for (int q = 0; q < WP; ++q) {
                const int p = tid + q * 128, m = p / (kW11Rows * (CB / 16)), p1 = p - m * kW11Rows * (CB / 16);
                const int r = p1 / (CB / 16), piece = p1 - r * (CB / 16), mat = NM == 1 ? mat0 : m;
                const int64_t row = min(row0 + r, a.rows[mat] - 1);
                wv[q] = *(const uint4*) (a.w[mat] + row * row_bytes + kc * CB + piece * 16);
            }
        };
        auto stage_w = [&]() {
#pragma unroll
            for (int q = 0; q < WP; ++q) {
                const int p = tid + q * 128, m = p / (kW11Rows * (CB / 16)), p1 = p - m * kW11Rows * (CB / 16);
                const int r = p1 / (CB / 16), piece = p1 - r * (CB / 16);
                if constexpr (kQ8) {   // 16 codes -> 16 bf16
                    const unsigned c[4] = {wv[q].x, wv[q].y, wv[q].z, wv[q].w};
                    uint4 lo, up;
                    lo.x = w11_bf16x2(c[0], 0); lo.y = w11_bf16x2(c[0], 2); lo.z = w11_bf16x2(c[1], 0); lo.w = w11_bf16x2(c[1], 2);
                    up.x = w11_bf16x2(c[2], 0); up.y = w11_bf16x2(c[2], 2); up.z = w11_bf16x2(c[3], 0); up.w = w11_bf16x2(c[3], 2);
                    *reinterpret_cast<uint4*>(&sm.w[m][r][piece * 16]) = lo;
                    *reinterpret_cast<uint4*>(&sm.w[m][r][piece * 16 + 8]) = up;
                } else {
                    *reinterpret_cast<uint4*>(&sm.w[m][r][piece * 8]) = wv[q];
                }
            }
        };
        // the activations' chunk: columns past T are zero
        uint4 xv[XP];
        auto load_x = [&](int i) {
            const int64_t k0 = (chunk0 + i) * kW11Chunk;
#pragma unroll
            for (int q = 0; q < XP; ++q) {
                const int p = tid + q * 128, t = p / (kW11Chunk / 8), piece = p - t * (kW11Chunk / 8);
                xv[q] = t < T ? *(const uint4*) (a.act + (int64_t) (c0 + t) * a.K + k0 + piece * 8) : make_uint4(0, 0, 0, 0);
            }
        };
        auto stage_x = [&]() {
#pragma unroll
            for (int q = 0; q < XP; ++q) {
                const int p = tid + q * 128, t = p / (kW11Chunk / 8), piece = p - t * (kW11Chunk / 8);
                *reinterpret_cast<uint4*>(&sm.x[t][piece * 8]) = xv[q];
            }
        };
        float scv[2 * NM];
        auto load_scales = [&](int i) {
            if constexpr (kQ8) {
                const int64_t kc = chunk0 + i;
#pragma unroll
                for (int q = 0; q < 2 * NM; ++q) {
                    const int p = tid + q * 128, m = p / (kW11Rows * 4), r = (p - m * kW11Rows * 4) / 4, b = p & 3;
                    const int mat = NM == 1 ? mat0 : m;
                    const int64_t row = min(row0 + r, a.rows[mat] - 1);
                    scv[q] = __half2float(*(const __half*) (a.sp[mat] + row * (a.K / 16) + kc * 8 + b * 2));
                }
            }
        };
        auto stage_scales = [&]() {
            if constexpr (kQ8) {
#pragma unroll
                for (int q = 0; q < 2 * NM; ++q) {
                    const int p = tid + q * 128, m = p / (kW11Rows * 4), r = (p - m * kW11Rows * 4) / 4, b = p & 3;
                    sm.ws[m][r][b] = scv[q];
                }
            }
        };

        F32 acc[NM][NCT];
#pragma unroll
        for (int m = 0; m < NM; ++m)
#pragma unroll
            for (int ct = 0; ct < NCT; ++ct) acc[m][ct] = F32{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        load_w(0);
        load_scales(0);
        load_x(0);
        for (int i = 0; i < n; ++i) {
            __syncthreads();   // the stages are free
            stage_w();
            stage_scales();
            stage_x();
            if (i + 1 < n) {   // the next chunk in flight while this one is computed
                load_w(i + 1);
                load_scales(i + 1);
                load_x(i + 1);
            }
            __syncthreads();
            const int wr = warp * 16 + hl;   // the warp's weight row this lane feeds
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                if constexpr (kQ8) {
#pragma unroll
                    for (int b = 0; b < 4; ++b) {
                        const B16 a0 = *reinterpret_cast<const B16*>(&sm.w[m][wr][b * 32]);
                        const B16 a1 = *reinterpret_cast<const B16*>(&sm.w[m][wr][b * 32 + 16]);
                        float s[8];
#pragma unroll
                        for (int e = 0; e < 8; ++e) s[e] = sm.ws[m][warp * 16 + 2 * e + hi][b];
#pragma unroll
                        for (int ct = 0; ct < NCT; ++ct) {
                            F32 p = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a0, *reinterpret_cast<const B16*>(&sm.x[ct * 16 + hl][b * 32]), p);
                            p = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a1, *reinterpret_cast<const B16*>(&sm.x[ct * 16 + hl][b * 32 + 16]), p);
#pragma unroll
                            for (int e = 0; e < 8; ++e) acc[m][ct][e] = fmaf(p[e], s[e], acc[m][ct][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < kW11Chunk / 16; ++h) {
                        const B16 a0 = *reinterpret_cast<const B16*>(&sm.w[m][wr][h * 16]);
#pragma unroll
                        for (int ct = 0; ct < NCT; ++ct)
                            acc[m][ct] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
                                a0, *reinterpret_cast<const B16*>(&sm.x[ct * 16 + hl][h * 16]), acc[m][ct]);
                    }
                }
            }
        }

        // the item's epilogue: element e of a lane is row 16 warp + 2 e + hi, column 16 ct + hl
        const int64_t r0 = row0 + warp * 16 + hi;
        const int64_t rows0 = a.rows[mat0];
        if (ks > 1) {
            float* const gpart = a.partial + (int64_t) grp * ks * kRows * a.part_rows;
            int32_t* const gtick = a.tickets + (int64_t) grp * a.tiles;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const int mat = NM == 1 ? mi : m;
                float* part = gpart + (int64_t) slice * kRows * a.part_rows + a.row_off[mat];
                for (int ct = 0; ct < NCT; ++ct) {
                    const int col = ct * 16 + hl;
                    if (col >= T) continue;
#pragma unroll
                    for (int e = 0; e < 8; ++e)
                        if (r0 + 2 * e < rows0) part[(int64_t) col * a.part_rows + r0 + 2 * e] = acc[m][ct][e];
                }
            }
            // the first barrier hands the slice to the ticket writer; device-scope release publishes it, and the last
            // ticket acquires every earlier slice before the second barrier
            __syncthreads();
            __shared__ int last;
            if (tid == 0)
                last = __hip_atomic_fetch_add(gtick + tile, 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == ks - 1;
            __syncthreads();
            if (!last) continue;
#pragma unroll
            for (int m = 0; m < NM; ++m) {
                const int mat = NM == 1 ? mi : m;
                const float* base = gpart + a.row_off[mat];
#pragma unroll
                for (int ct = 0; ct < NCT; ++ct) {
                    const int col = ct * 16 + hl;
                    F32 s = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (col < T)
                        for (int k = 0; k < ks; ++k) {   // the slices in order
                            const float* bk = base + (int64_t) k * kRows * a.part_rows + (int64_t) col * a.part_rows;
#pragma unroll
                            for (int e = 0; e < 8; ++e)
                                if (r0 + 2 * e < rows0) s[e] += __ldcg(bk + r0 + 2 * e);
                        }
                    acc[m][ct] = s;
                }
            }
            if (tid == 0) gtick[tile] = 0;
            __syncthreads();   // the next item's ticket writer comes after this reset
        }
#pragma unroll
        for (int ct = 0; ct < NCT; ++ct) {
            const int col = ct * 16 + hl;
            if (col >= T) continue;
            const int64_t cg = c0 + col;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int64_t r = r0 + 2 * e;
                if (r >= rows0) continue;
                if constexpr (NM == 2) {
                    const float su = a.scale[1] ? *a.scale[1] : 1.0f, sg = a.scale[0] ? *a.scale[0] : 1.0f;
                    const float gv = acc[0][ct][e] * sg, uv = acc[1][ct][e] * su;
                    const float hv = gv / (1.0f + expf(-gv)) * uv;
                    if (a.y[0]) a.y[0][cg * a.ld_y[0] + r] = hv;
                    if (a.act_out) a.act_out[cg * rows0 + r] = __bfloat16_as_ushort(__float2bfloat16_rn(hv));
                } else {
                    const float sc = a.scale[mi] ? *a.scale[mi] : 1.0f;
                    const float v = acc[0][ct][e];
                    if (a.epi == (int) Epilogue::AddBf16) {   // the product rounded as Store leaves it, then one add
                        uint16_t* d16 = a.y16[mi] + cg * a.ld_y[mi] + r;
                        *d16 = __bfloat16_as_ushort(__float2bfloat16_rn(
                            __fadd_rn(__bfloat162float(__ushort_as_bfloat16(*d16)), __fmul_rn(v, sc))));
                    } else {
                        float* dst = a.y[mi] + cg * a.ld_y[mi] + r;
                        *dst = a.epi == (int) Epilogue::Add ? __fmaf_rn(v, sc, *dst) : v * sc;
                    }
                }
            }
        }
        if constexpr (NM == 2) __syncthreads();
    }
#else
    BASALT_HIP_BODY_UNPORTED();
#endif
}

template <int F, int NM, int NCT> Kernel make_gfx11() {
    Kernel k;
    k.fn = wgemm_gfx11_kernel<F, NM, NCT>;
    k.threads = 128;
    k.smem = (int) sizeof(W11Smem<NM, NCT>);
    k.rs = kW11Rows;
    k.ch = kW11Chunk;
    k.nm = NM;
    return k;
}

}  // namespace basalt::kernels::wgemm::detail

#endif
