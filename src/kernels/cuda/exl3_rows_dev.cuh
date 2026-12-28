// src/kernels/cuda/exl3_rows_dev.cuh - the device side of the EXL3 and STQ-PAIR1 band products: the mma fragment,
// the tile decode, the per-entry band rows and the PAIR1 dynamic-rate variants.  Device code only, shared between
// exl3_kernels.cu and the decode MoE peer's persistent kernel.
// The trellis layout, the mul1 codebook and the tile order are ExLlamaV3's (exllamav3_ext/quant, commit
// bd1f519172406a9560bd5c90e61000691bb69a07; MIT, Copyright (c) 2025 Turboderp, see THIRD_PARTY_LICENSES).  The
// kernels are Basalt's own.
#pragma once

#include "exl3_act.cuh"

#include "basalt/kernels/exl3_kernels.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/ptx_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ void rows_cp_async_ca_4(void* smem_ptr, const void* glob_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned smem_addr = (unsigned) __cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(glob_ptr));
#else
    *(uint32_t*) smem_ptr = __ldg((const uint32_t*) glob_ptr);
#endif
}

__device__ __forceinline__ void rows_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template<int N_WAIT>
__device__ __forceinline__ void rows_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

// Stage 4 consecutive single-band PAIR1 tiles (width W <= 32 uint32s, tile stride `stride` uint32s) into dst[4][32].
__device__ __forceinline__ void rows_issue_half_ca4(uint32_t (*dst)[32], const uint32_t* th, int W, int stride,
                                                    int lane) {
    if (lane < W) {
#pragma unroll
        for (int i = 0; i < 4; ++i) rows_cp_async_ca_4(&dst[i][lane], th + (size_t) i * (size_t) stride + lane);
    }
    rows_cp_async_commit();
}

// d += A B on the tensor cores: A 16 x 16 fp16 (four registers of the A fragment), B 16 x 8 fp16, d 16 x 8 fp32.
__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    ::basalt::kernels::mma_m16n8k16_f16_acc(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
}


// One tile's A fragment from lane l's eight states.  mul1: lane l's eight steps are outputs l / 4 (steps 0..3) and
// l / 4 + 8 (steps 4..7) against inputs 2 (l % 4) + {0, 1, 8, 9}, the fragment's rows g, g + 8 and columns 2 t,
// 2 t + 1, 2 t + 8, 2 t + 9.  A weight is the mul1 codebook's fp16 value, two to an hfma2.  PAIR1: lane l's pairs
// 4 l .. 4 l + 3 are its odd steps 8 l + 1, + 3, + 5, + 7; pair 4 l + i decodes to inputs 2 (l % 4) + 8 (i % 2) and
// + 1 at output l / 4 + 8 (i / 2), so register r holds the pair's two weights at the same fragment slot.
template<int K2, int N = 0>
__device__ __forceinline__ void tile_frag(const uint32_t (&st)[8], uint32_t (&a)[4]) {
    if constexpr (N) {
        constexpr PairRow p = pair_row(N);
        constexpr uint32_t m1 = pair_mask1_rot3(p);
        constexpr int kPair[4] = {0, 2, 1, 3};   // the pair of A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) a[r] = pair_bits_rot3(st[2 * kPair[r] + 1], p.mult, p.mask0, m1);
    } else {
        uint32_t s[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) s[j] = __dp4a(st[j] * cpu::kExl3Mul1, 0x01010101u, 0x6400u);
        const __half2 k_inv = __halves2half2(__ushort_as_half((unsigned short) 0x1eee), __ushort_as_half((unsigned short) 0x1eee));
        const __half2 k_bias = __halves2half2(__ushort_as_half((unsigned short) 0xc931), __ushort_as_half((unsigned short) 0xc931));
        constexpr int kStep[4] = {0, 4, 2, 6};   // the first of the two steps in A register r
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t p = __byte_perm(s[kStep[r]], s[kStep[r] + 1], 0x5410);
            const __half2 w = __hfma2(*(const __half2*) &p, k_inv, k_bias);
            a[r] = *(const uint32_t*) &w;
        }
    }
}

// One tile's product of its A fragment (`a`, tile_frag's) with the entries' activations into the lane's accumulators,
// for the rows kernels below.
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
// gfx11 takes no tensor cores here: a 16 x 16 x 16 WMMA has 16 columns and an entry fills two (hi and lo), so for the
// few entries an expert has in a window it idles most of the unit; the kernel was bound by exactly that.  Each lane sums
// its two output rows (gid and gid + 8, against its four inputs 2 tig + {0, 1, 8, 9}) over COLS (1, 2 or 4) entries
// with v_dot2, and thin_part adds the four lanes of a row after the last block.  d[c] is row gid of entry c's hi part,
// d[COLS + c] row gid + 8, d[2 COLS + c] and d[3 COLS + c] the same of its lo part: hi and lo stay apart to the end, as
// with the mma, so that the block sums stay exact and do not depend on how the blocks are split over warps.  An entry's
// sums are the same sequence whatever COLS and the other entries: its result does not depend on the window's width.
template<bool NARROW, int COLS>
struct RowsOp {
    static constexpr int kAcc = 4 * COLS;
    struct Tile { int index; };
    const uint2* __restrict__ xh[COLS];
    const uint2* __restrict__ xl[COLS];
    __device__ __forceinline__ RowsOp(const ActRef& x, size_t row0, int nc, int n_in, int lane) {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {   // a column past the entries reads the last entry's row and is never written
            const size_t xrow = (row0 + min(c, nc - 1)) * (size_t) n_in;
            xh[c] = (const uint2*) (x.hi + xrow) + (lane & 3);
            xl[c] = (const uint2*) (x.lo + xrow) + (lane & 3);
        }
    }
    // the activations are read in add(), a tile at a time: eight tiles of eight columns would not fit the registers
    __device__ __forceinline__ void load(int tile, Tile& t) const { t.index = tile; }
    static __device__ __forceinline__ float dot2(float acc, uint32_t a, uint32_t b) {
        using half2 = _Float16 __attribute__((ext_vector_type(2)));
        return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2, a), __builtin_bit_cast(half2, b), acc, false);
    }
    __device__ __forceinline__ void add(float (&dh)[kAcc], float (&)[kAcc], const uint32_t (&a)[4], const Tile& t) const {
#pragma unroll
        for (int c = 0; c < COLS; ++c) {   // a[0], a[2]: row gid's inputs; a[1], a[3]: row gid + 8's
            const uint2 h = __ldg(xh[c] + 4 * t.index), l = __ldg(xl[c] + 4 * t.index);
            dh[c] = dot2(dot2(dh[c], a[0], h.x), a[2], h.y);
            dh[COLS + c] = dot2(dot2(dh[COLS + c], a[1], h.x), a[3], h.y);
            dh[2 * COLS + c] = dot2(dot2(dh[2 * COLS + c], a[0], l.x), a[2], l.y);
            dh[3 * COLS + c] = dot2(dot2(dh[3 * COLS + c], a[1], l.x), a[3], l.y);
        }
    }
    static __device__ __forceinline__ int scale_entry(int j, int) { return j % COLS; }
};

// The bands' sums (RowsOp's accumulators, scaled) into part[entry][output]: the four lanes of a row added, then the
// hi and lo parts.
template<int COLS>
__device__ __forceinline__ void thin_part(float (&rh)[4 * COLS], int nc, float (*part)[16], int lane) {
    const int gid = lane >> 2;
#pragma unroll
    for (int j = 0; j < 4 * COLS; ++j) {
        rh[j] += __shfl_xor_sync(0xffffffffu, rh[j], 1);
        rh[j] += __shfl_xor_sync(0xffffffffu, rh[j], 2);
    }
    if ((lane & 3) != 0) return;
#pragma unroll
    for (int c = 0; c < COLS; ++c)
        if (c < nc) part[c][gid] = rh[c] + rh[2 * COLS + c], part[c][gid + 8] = rh[COLS + c] + rh[3 * COLS + c];
}
#else
// The m16n8 mma, one for the hi and lo parts of up to four entries (NARROW) or one each for five to eight.
template<bool NARROW, int COLS>
struct RowsOp {
    static constexpr int kAcc = 4;
    struct Tile { uint2 h, l; };
    const uint2* __restrict__ xh;
    const uint2* __restrict__ xl;
    __device__ __forceinline__ RowsOp(const ActRef& x, size_t row0, int nc, int n_in, int lane) {
        const int gid = lane >> 2, tig = lane & 3;
        const size_t xrow = (row0 + min(NARROW ? (gid & 3) : gid, nc - 1)) * (size_t) n_in;
        xh = (const uint2*) ((NARROW && gid >= 4 ? x.lo : x.hi) + xrow) + tig;
        xl = (const uint2*) (x.lo + xrow) + tig;
    }
    __device__ __forceinline__ void load(int tile, Tile& t) const {
        t.h = __ldg(xh + 4 * tile);
        if constexpr (!NARROW) t.l = __ldg(xl + 4 * tile);
    }
    __device__ __forceinline__ void add(float (&dh)[4], float (&dl)[4], const uint32_t (&a)[4], const Tile& t) const {
        mma16816(dh, a, t.h.x, t.h.y);
        if constexpr (!NARROW) mma16816(dl, a, t.l.x, t.l.y);
    }
    // the entry of accumulator j: mma16816's C columns 2 (lane % 4) (+ 1), four entries repeating in NARROW
    static __device__ __forceinline__ int scale_entry(int j, int lane) {
        const int tig = lane & 3, ec0 = NARROW ? (2 * tig) & 3 : 2 * tig;
        return j & 1 ? ec0 + 1 : ec0;
    }
};
#endif

// One warp, blocks [b0, b1) of 128 inputs of one band of 16 outputs, entries row0 .. row0 + nc - 1 (nc <= 8) of
// one expert: a block's tile words and activations are loaded first, then the tensor cores sum its hi and lo parts,
// and each block's hi and lo sums are scaled into running sums, added at the end.  Up to four entries (NARROW) share
// one mma, columns 0..3 their hi parts and 4..7 their lo parts; five to eight take an mma for the hi parts and one
// for the lo parts, with the same sums in the same order, so an entry's result does not depend on the others.  A
// column past the entries reads the last entry's row and is never written.  The warp's sums go to
// part[entry][output].  (On gfx11: RowsOp's dot products instead, whatever the count.)
template<int K2, int N, bool NARROW, int W, int COLS>
__device__ __forceinline__ void band_rows_cols(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16],
                                          uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
    constexpr int TW = tile_words<K2, N>();
    using LW = LaneWin<K2, N, W>;
    const LW lw(lane);
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    // the entry of B column gid, and of C columns 2 tig, 2 tig + 1
    const int ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    using Op = RowsOp<NARROW, COLS>;
    constexpr int kAcc = Op::kAcc;
    const Op op(x, row0, nc, n_in, lane);
    // the entry's inverse scales for accumulator j
    const float* __restrict__ inv[kAcc];
#pragma unroll
    for (int j = 0; j < kAcc; ++j) inv[j] = x.inv + (row0 + min(Op::scale_entry(j, lane), nc - 1)) * (size_t) nb;
    float rh[kAcc] = {}, rl[kAcc] = {};
    if constexpr (N > 0) {
        float* p_rl = &part[0][0];
        if (b0 < b1) {
            if constexpr (!NARROW) {
#pragma unroll
                for (int j = 0; j < 4; ++j) p_rl[j * 32 + lane] = 0.f;
            }
            auto issue_half = [&](int stage, int hidx) {
                const uint32_t* th = tiles + (size_t) (4 * hidx) * tile_stride<K2, N>();
                rows_issue_half_ca4(wsmem[stage], th, TW, (int) tile_stride<K2, N>(), lane);
            };
            if (!preloaded) issue_half(0, 2 * b0);
#pragma unroll 1
            for (int b = b0; b < b1; ++b) {
                float dh[kAcc] = {}, dl[kAcc] = {};
                auto do_half = [&](int half) {
                    const bool has_next = (half == 0) || (b + 1 < b1);
                    if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                    typename Op::Tile xt[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) op.load(8 * b + 4 * half + i, xt[i]);
                    if (has_next) rows_cp_async_wait<1>();
                    else rows_cp_async_wait<0>();
                    __syncwarp();
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t* cur = wsmem[half][i];
                        uint32_t w0[LW::NW], st[8], a[4];
                        lw.load(cur, w0);
                        lw.states(w0, st);
                        tile_frag<K2, N>(st, a);
                        op.add(dh, dl, a, xt[i]);
                    }
                    __syncwarp();
                };
                if constexpr (NARROW) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) do_half(half);
                } else {
#pragma unroll 1
                    for (int half = 0; half < 2; ++half) do_half(half);
                }
#pragma unroll
                for (int j = 0; j < kAcc; ++j) {
                    const float sc = __ldg(inv[j] + b);
                    rh[j] = fmaf(dh[j], sc, rh[j]);
                    if constexpr (!NARROW) p_rl[j * 32 + lane] = fmaf(dl[j], sc, p_rl[j * 32 + lane]);
                }
            }
        }
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
        thin_part<COLS>(rh, nc, part, lane);
#else
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (NARROW) run[j] = rh[j] + __shfl_xor_sync(0xffffffffu, rh[j], 2);
            else run[j] = rh[j] + (b0 < b1 ? p_rl[j * 32 + lane] : 0.f);
        }
        if constexpr (!NARROW) __syncwarp();
        if (NARROW && tig >= 2) return;
        if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
        if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
#endif
    } else {
        (void) wsmem;
        (void) preloaded;
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            const uint32_t* __restrict__ tb = tiles + (size_t) (8 * b) * tile_stride<K2, N>();
            float sc[kAcc];
#pragma unroll
            for (int j = 0; j < kAcc; ++j) sc[j] = __ldg(inv[j] + b);
            float dh[kAcc] = {}, dl[kAcc] = {};
            uint32_t w[8][LW::NW];
            typename Op::Tile xt[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) lw.load_global(tb + i * tile_stride<K2, N>(), w[i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) op.load(8 * b + i, xt[i]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint32_t st[8], a[4];
                lw.states(w[i], st);
                tile_frag<K2, N>(st, a);
                op.add(dh, dl, a, xt[i]);
            }
#pragma unroll
            for (int j = 0; j < kAcc; ++j) {
                rh[j] = fmaf(dh[j], sc[j], rh[j]);
                if constexpr (!NARROW) rl[j] = fmaf(dl[j], sc[j], rl[j]);
            }
        }
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
        thin_part<COLS>(rh, nc, part, lane);
#else
        float run[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)   // NARROW: columns 4..7 (lanes with tig 2, 3) are the lo parts of columns 0..3
            run[j] = rh[j] + (NARROW ? __shfl_xor_sync(0xffffffffu, rh[j], 2) : rl[j]);
        if (NARROW && tig >= 2) return;
        if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
        if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
#endif
    }
}

// The entries of one expert a band block takes a pass.  gfx11 takes four: eight columns of dot products do not fit the
// registers (the kernels spilled).
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
constexpr int kRowsEntries = 4;
#else
constexpr int kRowsEntries = 8;
#endif

// Calls f with band_rows' width for nc (1 .. kRowsEntries) entries as (NARROW, COLS) constants: gfx11 sums 1, 2 or 4
// entries with dot products (COLS, NARROW unused), elsewhere one mma for up to four entries, two above.
template<typename F>
__device__ __forceinline__ void rows_by_width(int nc, F& f) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
    constexpr std::true_type yes{};
    if (nc == 1) f(yes, std::integral_constant<int, 1>{});
    else if (nc == 2) f(yes, std::integral_constant<int, 2>{});
    else f(yes, std::integral_constant<int, 4>{});
#else
    if (nc <= 4) f(std::true_type{}, std::integral_constant<int, 0>{});
    else f(std::false_type{}, std::integral_constant<int, 0>{});
#endif
}

// band_rows_cols for a caller that does not pick a width (the decode peer's kernel), nc <= 8: on gfx11 four entries a pass.
template<int K2, int N, bool NARROW, int W = 16>
__device__ __forceinline__ void band_rows(const uint32_t* __restrict__ tiles, int b0, int b1, const ActRef& x,
                                          size_t row0, int nc, int n_in, float (*part)[16],
                                          uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
    for (int r = 0; r < nc; r += kRowsEntries) {
        const int n = min(kRowsEntries, nc - r);
        auto f = [&](auto narrow, auto cols) {
            band_rows_cols<K2, N, decltype(narrow)::value, W, decltype(cols)::value>(tiles, b0, b1, x, row0 + r, n, n_in,
                                                                                    part + r, wsmem, lane, preloaded && r == 0);
        };
        rows_by_width(n, f);
    }
#else
    band_rows_cols<K2, N, NARROW, W, 0>(tiles, b0, b1, x, row0, nc, n_in, part, wsmem, lane, preloaded);
#endif
}

// Up to 8 entries of one expert on one band: each of the block's NWARP warps takes a run of the band's 128-input
// blocks, and their sums are added in warp order.
template<int K2, int N, int NWARP, int W = 16>
__device__ __forceinline__ void band_entries(const uint32_t* __restrict__ tiles, const ActRef& x, size_t row0, int nc,
                                             int n_in, float* __restrict__ out, int n_out, int band,
                                             float (*part)[8][16], uint32_t (*wsmem)[2][4][32], bool preloaded,
                                             bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    auto rows = [&](auto narrow, auto cols) {
        band_rows_cols<K2, N, decltype(narrow)::value, W, decltype(cols)::value>(
            tiles, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp],
            N > 0 ? wsmem[warp] : nullptr, lane, preloaded);
    };
    rows_by_width(nc, rows);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

// The tile words of output band `band` of a matrix of kt_n input tiles: mul1 stores [OT][IT][tile]; PAIR1 stores
// [OT/2][IT][2][tile], so a band is half of an output tile pair.
template<int K2, int N>
__host__ __device__ constexpr size_t band_words(int band, int kt_n) {
    constexpr int W = tile_words<K2, N>();
    return N ? (size_t) ((band / 2) * kt_n * 2 * W + (band % 2) * W) : (size_t) band * kt_n * W;
}

__device__ __forceinline__ uint32_t bfe16(uint32_t v, uint32_t pos) { return (v >> pos) & 0xffffu; }

template<int KIND, int W = 16>
struct PairLaneWin;

template<int W>
struct PairLaneWin<1, W> {
    static constexpr int NW = 2;
    static constexpr uint32_t kMask = (1u << W) - 1u;
    int idx[NW];
    int sh[1];
    uint32_t d[3];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int TW = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        const int e = e0 + e7;
        const int hi = (e - 1) >> 5;
        idx[0] = hi;
        idx[1] = hi == 0 ? TW - 1 : hi - 1;
        sh[0] = ((hi + 1) << 5) - e;
        d[0] = (uint32_t) (e7 - e1);
        d[1] = (uint32_t) (e7 - e3);
        d[2] = (uint32_t) (e7 - e5);
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        w[0] = tile[idx[0]];
        w[1] = tile[idx[1]];
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        const uint32_t v = __funnelshift_r(w[0], w[1], sh[0]);
        a[0] = pair_bits_rot3((v >> d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v >> d[2]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3((v >> d[1]) & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v & kMask, mult, mask0, mask1);
    }
};

template<int W>
struct PairLaneWin<2, W> {
    // W16 keeps the original four-word load / two-funnel extraction (bit-identical, zero extra register state).
    static constexpr int NW = 4;
    static constexpr uint32_t kMask = (1u << W) - 1u;
    int idx[NW];
    int sh[2];
    uint32_t d[2];
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int TW = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        const int ea = e0 + e3, eb = e0 + e7;
        const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
        idx[0] = hi0;
        idx[1] = hi0 == 0 ? TW - 1 : hi0 - 1;
        idx[2] = hi1;
        idx[3] = hi1 == 0 ? TW - 1 : hi1 - 1;
        sh[0] = ((hi0 + 1) << 5) - ea;
        sh[1] = ((hi1 + 1) << 5) - eb;
        d[0] = (uint32_t) (e3 - e1);
        d[1] = (uint32_t) (e7 - e5);
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
#pragma unroll
        for (int j = 0; j < NW; ++j) w[j] = tile[idx[j]];
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
        const uint32_t v1 = __funnelshift_r(w[2], w[3], sh[1]);
        a[0] = pair_bits_rot3((v0 >> d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v1 >> d[1]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3(v0 & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v1 & kMask, mult, mask0, mask1);
    }
};

template<>
struct PairLaneWin<2, 18> {
    // W18: hi1 - hi0 in {0, 1}, so at most 3 words; N=64 shares one hi word and reads 2 words via one shuffle.
    static constexpr int NW = 3;
    static constexpr uint32_t kMask = (1u << 18) - 1u;
    int idx[NW];
    int sh[2];
    uint32_t d[2];
    bool same;
    bool n64;
    __device__ __forceinline__ PairLaneWin(int lane, int n) {
        const int TW = n >> 1;
        const int e0 = pair_step_end(n, 8 * lane - 1);
        const int e1 = pair_step_end(n, 1), e3 = pair_step_end(n, 3);
        const int e5 = pair_step_end(n, 5), e7 = pair_step_end(n, 7);
        const int ea = e0 + e3, eb = e0 + e7;
        const int hi0 = (ea - 1) >> 5, hi1 = (eb - 1) >> 5;
        idx[0] = hi0;
        idx[1] = hi0 == 0 ? TW - 1 : hi0 - 1;
        idx[2] = hi1;
        sh[0] = ((hi0 + 1) << 5) - ea;
        sh[1] = ((hi1 + 1) << 5) - eb;
        d[0] = (uint32_t) (e3 - e1);
        d[1] = (uint32_t) (e7 - e5);
        same = hi1 == hi0;
        n64 = n == 64;
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[NW]) const {
        if (n64) {
            w[0] = tile[idx[0]];
            w[1] = __shfl_sync(0xffffffffu, w[0], idx[1]);
            w[2] = w[0];
        } else {
            w[0] = tile[idx[0]];
            w[1] = tile[idx[1]];
            w[2] = tile[idx[2]];
        }
    }
    __device__ __forceinline__ void frag(const uint32_t (&w)[NW], uint32_t mult, uint32_t mask0, uint32_t mask1,
                                         uint32_t (&a)[4]) const {
        const uint32_t v0 = __funnelshift_r(w[0], w[1], sh[0]);
        const uint32_t v1 = n64 ? w[0] : __funnelshift_r(w[2], same ? w[1] : w[0], sh[1]);
        a[0] = pair_bits_rot3((v0 >> d[0]) & kMask, mult, mask0, mask1);
        a[1] = pair_bits_rot3((v1 >> d[1]) & kMask, mult, mask0, mask1);
        a[2] = pair_bits_rot3(v0 & kMask, mult, mask0, mask1);
        a[3] = pair_bits_rot3(v1 & kMask, mult, mask0, mask1);
    }
};

template<int KIND, bool NARROW, int W, int COLS>
__device__ __forceinline__ void band_rows_pair_dyn_cols(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16],
                                                   uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
    using LW = PairLaneWin<KIND, W>;
    const LW lw(lane, n);
    const int TW = n >> 1;
    const int gid = lane >> 2, tig = lane & 3, nb = n_in / kHad;
    const int ec0 = NARROW ? (2 * tig) & 3 : 2 * tig, ec1 = ec0 + 1;
    using Op = RowsOp<NARROW, COLS>;
    constexpr int kAcc = Op::kAcc;
    const Op op(x, row0, nc, n_in, lane);
    // the entry's inverse scales for accumulator j (as band_rows)
    const float* __restrict__ inv[kAcc];
#pragma unroll
    for (int j = 0; j < kAcc; ++j) inv[j] = x.inv + (row0 + min(Op::scale_entry(j, lane), nc - 1)) * (size_t) nb;
    float rh[kAcc] = {};
    float* p_rl = &part[0][0];
    if (b0 < b1) {
        if constexpr (!NARROW) {
#pragma unroll
            for (int j = 0; j < 4; ++j) p_rl[j * 32 + lane] = 0.f;
        }
        auto issue_half = [&](int stage, int hidx) {
            const uint32_t* th = tiles + (size_t) (4 * hidx) * (size_t) n;
            rows_issue_half_ca4(wsmem[stage], th, TW, n, lane);
        };
        if (!preloaded) issue_half(0, 2 * b0);
#pragma unroll 1
        for (int b = b0; b < b1; ++b) {
            float dh[kAcc] = {}, dl[kAcc] = {};
            auto do_half = [&](int half) {
                const bool has_next = (half == 0) || (b + 1 < b1);
                if (has_next) issue_half(half ^ 1, 2 * b + half + 1);
                typename Op::Tile xt[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) op.load(8 * b + 4 * half + i, xt[i]);
                if (has_next) rows_cp_async_wait<1>();
                else rows_cp_async_wait<0>();
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t* cur = wsmem[half][i];
                    uint32_t w0[LW::NW], a[4];
                    lw.load(cur, w0);
                    lw.frag(w0, mult, mask0, mask1, a);
                    op.add(dh, dl, a, xt[i]);
                }
                __syncwarp();
            };
            if constexpr (NARROW) {
#pragma unroll
                for (int half = 0; half < 2; ++half) do_half(half);
            } else {
#pragma unroll 1
                for (int half = 0; half < 2; ++half) do_half(half);
            }
#pragma unroll
            for (int j = 0; j < kAcc; ++j) {
                const float sc = __ldg(inv[j] + b);
                rh[j] = fmaf(dh[j], sc, rh[j]);
                if constexpr (!NARROW) p_rl[j * 32 + lane] = fmaf(dl[j], sc, p_rl[j * 32 + lane]);
            }
        }
    }
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
    thin_part<COLS>(rh, nc, part, lane);
#else
    float run[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (NARROW) run[j] = rh[j] + __shfl_xor_sync(0xffffffffu, rh[j], 2);
        else run[j] = rh[j] + (b0 < b1 ? p_rl[j * 32 + lane] : 0.f);
    }
    if constexpr (!NARROW) __syncwarp();
    if (NARROW && tig >= 2) return;
    if (ec0 < nc) { part[ec0][gid] = run[0]; part[ec0][gid + 8] = run[2]; }
    if (ec1 < nc) { part[ec1][gid] = run[1]; part[ec1][gid + 8] = run[3]; }
#endif
}

// band_rows_pair_dyn_cols as band_rows.
template<int KIND, bool NARROW, int W = 16>
__device__ __forceinline__ void band_rows_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                   uint32_t mask0, uint32_t mask1, int b0, int b1, const ActRef& x,
                                                   size_t row0, int nc, int n_in, float (*part)[16],
                                                   uint32_t (*wsmem)[4][32], int lane, bool preloaded) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__GFX11__)
    for (int r = 0; r < nc; r += kRowsEntries) {
        const int c = min(kRowsEntries, nc - r);
        auto f = [&](auto narrow, auto cols) {
            band_rows_pair_dyn_cols<KIND, decltype(narrow)::value, W, decltype(cols)::value>(
                tiles, n, mult, mask0, mask1, b0, b1, x, row0 + r, c, n_in, part + r, wsmem, lane, preloaded && r == 0);
        };
        rows_by_width(c, f);
    }
#else
    band_rows_pair_dyn_cols<KIND, NARROW, W, 0>(tiles, n, mult, mask0, mask1, b0, b1, x, row0, nc, n_in, part, wsmem, lane,
                                                preloaded);
#endif
}

template<int KIND, int NWARP, int W = 16>
__device__ __forceinline__ void band_entries_pair_dyn(const uint32_t* __restrict__ tiles, int n, uint32_t mult,
                                                      uint32_t mask0, uint32_t mask1, const ActRef& x, size_t row0,
                                                      int nc, int n_in, float* __restrict__ out, int n_out, int band,
                                                      float (*part)[8][16], uint32_t (*wsmem)[2][4][32], bool preloaded,
                                                      bool more) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = n_in / kHad;
    auto rows = [&](auto narrow, auto cols) {
        band_rows_pair_dyn_cols<KIND, decltype(narrow)::value, W, decltype(cols)::value>(
            tiles, n, mult, mask0, mask1, warp * nb / NWARP, (warp + 1) * nb / NWARP, x, row0, nc, n_in, part[warp],
            wsmem[warp], lane, preloaded);
    };
    rows_by_width(nc, rows);
    __syncthreads();
    if (threadIdx.x < 16 * nc) {
        const int c = threadIdx.x >> 4, o = threadIdx.x & 15;
        float v = part[0][c][o];
#pragma unroll
        for (int w = 1; w < NWARP; ++w) v += part[w][c][o];
        out[(size_t) c * n_out + 16 * band + o] = v;
    }
    if (more) __syncthreads();
}

// Static W18 dispatch for rows-v8 / v8_dev: every admitted W18 rate uses the compile-time LaneWin extractor; the
// dynamic PairLaneWin loop remains only as an unexpected-rate fallback.
template<int NWARP>
__device__ __forceinline__ void band_entries_w18_static_dispatch(
    int n, uint32_t mult, uint32_t mask0, uint32_t mask1, const uint32_t* __restrict__ tiles, const ActRef& x,
    int e0, int e1, int n_in, float* __restrict__ om, int n_out, int band, float (*part)[8][16],
    uint32_t (*wsmem)[2][4][32], bool preloaded_first, bool more_groups) {
#define BASALT_W18R_CASE(N)                                                                                         \
    case N:                                                                                                         \
        for (int e = e0; e < e1; e += kRowsEntries)                                                                            \
            band_entries<0, N, NWARP, 18>(tiles, x, (size_t) e, min(kRowsEntries, e1 - e), n_in, om + (size_t) e * n_out, n_out, \
                                          band, part, wsmem, preloaded_first && (e == e0), e + kRowsEntries < e1 || more_groups); \
        break;
    switch (n) {
        BASALT_W18R_CASE(44) BASALT_W18R_CASE(46) BASALT_W18R_CASE(48) BASALT_W18R_CASE(50) BASALT_W18R_CASE(52)
        BASALT_W18R_CASE(54) BASALT_W18R_CASE(56) BASALT_W18R_CASE(58) BASALT_W18R_CASE(60) BASALT_W18R_CASE(62)
        BASALT_W18R_CASE(64)
        default:
            for (int e = e0; e < e1; e += kRowsEntries)
                band_entries_pair_dyn<2, NWARP, 18>(tiles, n, mult, mask0, mask1, x, (size_t) e, min(kRowsEntries, e1 - e), n_in,
                                                    om + (size_t) e * n_out, n_out, band, part, wsmem,
                                                    preloaded_first && (e == e0), e + kRowsEntries < e1 || more_groups);
            break;
    }
#undef BASALT_W18R_CASE
}


}  // namespace
}  // namespace basalt::kernels
