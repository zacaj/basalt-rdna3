// Exact wide-column (ncols > 8) Q6_K, Q5_K, and Q4_K MMVQ on int8 tensor cores (mma.sync.aligned.m16n8k32.s8).
//
// Q6_K: each 256-element block splits into 4 byte-disjoint quarters hs = 0..3 (iqs = 8 * hs + q, q = 0..7),
// each touching 2 Q8_1 blocks (bq8_offset and bq8_offset + 2). Centered 6-bit weights [-32..31] fit signed int8,
// and k-masking mma.m16n8k32.s8 to a single q yields exact DP4A(vi, u, 0) for 16 rows x 8 columns at once.
// Four warps (hs = 0..3) cover 16 output rows x 16 columns (NTILES = 2), accumulate reference warps
// yy = 0..3 in ascending kbx and fold yy in ascending order into s_part[8 * hs + q][slot], then replay
// native_q6_k_mmvq_kernel's exact XOR butterfly (16, 8, 4, 2, 1).
//
// Q5_K / Q4_K: each 256-element block splits into 4 sub-block pairs j = 0..3 (bq8_offset = 2 * j), each with
// 4 lanes q = 0..3 computing DP4A(v0, u0, DP4A(v1, u1, 0)). Unsigned 4/5-bit weights [0..15]/[0..31] fit signed
// int8, so masking mma.m16n8k32.s8 to t == q yields exact dot1 for 16 rows x 8 columns in 1 MMA; dot2 depends
// only on x and is computed once per column and broadcast via warp shuffle. Eight warps (h = wp >> 2, j = wp & 3)
// accumulate reference warps yy = 0..3 (kbx = 2 * yy + h, +8, ...) and fold into s_part[4 * wp + q][slot], then
// replay native_q5_k_mmvq_kernel / native_q4_k_mmvq_kernel's exact XOR butterfly (16, 8, 4, 2, 1).
//
// Every output column is bitwise identical to a single-column native_mmvq call on the same Q8_1 bytes.
#include "basalt/kernels/dp4a.hpp"
#include "native_mmvq_wide.hpp"
#include "native_mmvq_wide_common.cuh"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <type_traits>

namespace basalt::kernels {
namespace {

using detail::WideQ4KBlock;
using detail::WideQ5KBlock;
using detail::WideQ6KBlock;
using detail::WideQ81Block;
using detail::wide_device_sms;
using detail::wide_launch_check;
using detail::wide_load_int_b2;
using detail::wide_part_smem_bytes;
using detail::wide_reduce_epilogue;

// ---- Q6_K (16 rows x 16 cols/CTA, 4 warps, 32 KiB SMEM) ----------------------------------------

__global__ void __launch_bounds__(128, 2)
native_q6k_mma_wide_kernel(const WideQ6KBlock* __restrict__ w, const WideQ81Block* __restrict__ x,
                           float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NTILES = 2;
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]

    pdl_launch_dependents();
    pdl_wait();

    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int hs = wp;                  // 0..3
    const int half = hs >> 1;
    const int sub = hs & 1;
    const int bq8_0 = 4 * half + sub;
    const int ql_w0 = 8 * hs + t, ql_w1 = 8 * hs + 4 + t;
    const int qh_w0 = 8 * half + t, qh_w1 = 8 * half + 4 + t;
    const int vh_shift = 2 * sub;
    const int sc_base = 8 * half + 2 * sub;

    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / detail::kWideQK;
    const int x_stride = n_in / detail::kWideQ8K;
    const WideQ6KBlock* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const WideQ6KBlock* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;

#pragma unroll
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][8][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[nt][q][f] = 0.0f;

        for (int kbx = yy; kbx < nb; kbx += 4) {
            const WideQ6KBlock* ba = wa + kbx;
            const WideQ6KBlock* bb = wb + kbx;
            const int vl_a0 = wide_load_int_b2(ba->ql, ql_w0);
            const int vl_a1 = wide_load_int_b2(ba->ql, ql_w1);
            const int vh_a0 = wide_load_int_b2(ba->qh, qh_w0) >> vh_shift;
            const int vh_a1 = wide_load_int_b2(ba->qh, qh_w1) >> vh_shift;
            const int vl_b0 = wide_load_int_b2(bb->ql, ql_w0);
            const int vl_b1 = wide_load_int_b2(bb->ql, ql_w1);
            const int vh_b0 = wide_load_int_b2(bb->qh, qh_w0) >> vh_shift;
            const int vh_b1 = wide_load_int_b2(bb->qh, qh_w1) >> vh_shift;

            const uint32_t a0_0 = uint32_t(vsub4_nosat((vl_a0 & 0x0f0f0f0f) | int((uint32_t(vh_a0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a2_0 = uint32_t(vsub4_nosat((vl_a1 & 0x0f0f0f0f) | int((uint32_t(vh_a1) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a1_0 = uint32_t(vsub4_nosat((vl_b0 & 0x0f0f0f0f) | int((uint32_t(vh_b0) << 4) & 0x30303030u), 0x20202020));
            const uint32_t a3_0 = uint32_t(vsub4_nosat((vl_b1 & 0x0f0f0f0f) | int((uint32_t(vh_b1) << 4) & 0x30303030u), 0x20202020));

            const uint32_t a0_1 = uint32_t(vsub4_nosat(((vl_a0 >> 4) & 0x0f0f0f0f) | (vh_a0 & 0x30303030), 0x20202020));
            const uint32_t a2_1 = uint32_t(vsub4_nosat(((vl_a1 >> 4) & 0x0f0f0f0f) | (vh_a1 & 0x30303030), 0x20202020));
            const uint32_t a1_1 = uint32_t(vsub4_nosat(((vl_b0 >> 4) & 0x0f0f0f0f) | (vh_b0 & 0x30303030), 0x20202020));
            const uint32_t a3_1 = uint32_t(vsub4_nosat(((vl_b1 >> 4) & 0x0f0f0f0f) | (vh_b1 & 0x30303030), 0x20202020));

            const float da = __half2float(ba->d);
            const float db = __half2float(bb->d);
            const int sc0_a_lo = ba->scales[sc_base + 0], sc0_a_hi = ba->scales[sc_base + 1];
            const int sc1_a_lo = ba->scales[sc_base + 4], sc1_a_hi = ba->scales[sc_base + 5];
            const int sc0_b_lo = bb->scales[sc_base + 0], sc0_b_hi = bb->scales[sc_base + 1];
            const int sc1_b_lo = bb->scales[sc_base + 4], sc1_b_hi = bb->scales[sc_base + 5];

            const int x_blk0 = kbx * 8 + bq8_0;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = c0 + 8 * nt;
                if (cb >= ncols) continue;
                const int cg = cb + g;
                const WideQ81Block* xg0 = cg < ncols ? x + std::size_t(cg) * x_stride + x_blk0 : nullptr;
                const WideQ81Block* xg1 = xg0 ? xg0 + 2 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                const WideQ81Block* xc0 = x + std::size_t(min(cb + 2 * t, ncols - 1)) * x_stride + x_blk0;
                const WideQ81Block* xc1 = x + std::size_t(min(cb + 2 * t + 1, ncols - 1)) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[2].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[2].ds);

#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    const bool mine = (t == (q & 3));
                    const bool hi = (q >= 4);
                    int d0[4], d1[4];
                    detail::wide_mma_s8(d0, mine && !hi ? a0_0 : 0u, mine && !hi ? a1_0 : 0u,
                                        mine && hi ? a2_0 : 0u, mine && hi ? a3_0 : 0u, b0_0, b1_0);
                    detail::wide_mma_s8(d1, mine && !hi ? a0_1 : 0u, mine && !hi ? a1_1 : 0u,
                                        mine && hi ? a2_1 : 0u, mine && hi ? a3_1 : 0u, b0_1, b1_1);
                    const int sc0_a = hi ? sc0_a_hi : sc0_a_lo;
                    const int sc1_a = hi ? sc1_a_hi : sc1_a_lo;
                    const int sc0_b = hi ? sc0_b_hi : sc0_b_lo;
                    const int sc1_b = hi ? sc1_b_hi : sc1_b_lo;
                    float s0 = 0.0f; s0 += d8_0_c0 * (d0[0] * sc0_a); s0 += d8_1_c0 * (d1[0] * sc1_a);
                    acc[nt][q][0] += da * s0;
                    float s1 = 0.0f; s1 += d8_0_c1 * (d0[1] * sc0_a); s1 += d8_1_c1 * (d1[1] * sc1_a);
                    acc[nt][q][1] += da * s1;
                    float s2 = 0.0f; s2 += d8_0_c0 * (d0[2] * sc0_b); s2 += d8_1_c0 * (d1[2] * sc1_b);
                    acc[nt][q][2] += db * s2;
                    float s3 = 0.0f; s3 += d8_0_c1 * (d0[3] * sc0_b); s3 += d8_1_c1 * (d1[3] * sc1_b);
                    acc[nt][q][3] += db * s3;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const int L = 8 * hs + q;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][q][f] : s_part[idx] + acc[nt][q][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 128>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#elif defined(__HIP_DEVICE_COMPILE__)
    BASALT_HIP_BODY_UNPORTED();   // no AMD port of this body: trap rather than be an empty kernel
#endif
}

// ---- Q5_K & Q4_K -------------------------------------------------------------------------------

__device__ __forceinline__ void decode_q45_scales(const uint8_t* __restrict__ scales_bytes, int j,
                                                  int& sc0, int& sc1, int& m0, int& m1) {
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(scales_bytes);
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    const uint16_t a0 = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    const uint16_t a1 = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    sc0 = int(a0 & 0xffu);
    sc1 = int((a0 >> 8) & 0xffu);
    m0 = int(a1 & 0xffu);
    m1 = int((a1 >> 8) & 0xffu);
}

template <bool IsQ5K, int NTILES>
__global__ void __launch_bounds__(256, NTILES <= 2 ? 2 : 1)
native_q45k_mma_wide_kernel(const std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>* __restrict__ w,
                            const WideQ81Block* __restrict__ x, float* __restrict__ y,
                            int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    constexpr int SLOTS = 128 * NTILES;
    extern __shared__ float s_part[];   // [32][SLOTS]

    pdl_launch_dependents();
    pdl_wait();

    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), g = lane >> 2, t = lane & 3;
    const int h = wp >> 2;              // 0..1 (half-warp of reference)
    const int j = wp & 3;               // 0..3 (sub-block pair)
    const int bq8_offset = 2 * j;
    const int qs_off = 16 * bq8_offset + 4 * t;

    const int row0 = int(blockIdx.x) * 16;
    const int c0 = int(blockIdx.y) * (8 * NTILES);
    const int nc = min(8 * NTILES, ncols - c0);
    const int nb = n_in / detail::kWideQK;
    const int x_stride = n_in / detail::kWideQ8K;
    const Block* wa = w + std::size_t(min(row0 + g, n_out - 1)) * nb;
    const Block* wb = w + std::size_t(min(row0 + g + 8, n_out - 1)) * nb;

#pragma unroll
    for (int yy = 0; yy < 4; ++yy) {
        float acc[NTILES][4][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int f = 0; f < 4; ++f) acc[nt][q][f] = 0.0f;

        for (int kbx = 2 * yy + h; kbx < nb; kbx += 8) {
            const Block* ba = wa + kbx;
            const Block* bb = wb + kbx;
            const int* qla = reinterpret_cast<const int*>(ba->qs + qs_off);
            const int* qlb = reinterpret_cast<const int*>(bb->qs + qs_off);
            const int vla0 = qla[0], vla1 = qla[4];
            const int vlb0 = qlb[0], vlb1 = qlb[4];

            uint32_t v00_a, v10_a, v01_a, v11_a;
            uint32_t v00_b, v10_b, v01_b, v11_b;
            if constexpr (IsQ5K) {
                const int* qha = reinterpret_cast<const int*>(ba->qh + 4 * t);
                const int* qhb = reinterpret_cast<const int*>(bb->qh + 4 * t);
                const int vha0 = qha[0] >> bq8_offset, vha1 = qha[4] >> bq8_offset;
                const int vhb0 = qhb[0] >> bq8_offset, vhb1 = qhb[4] >> bq8_offset;
                v00_a = uint32_t(vla0 & 0x0f0f0f0f) | ((uint32_t(vha0) << 4) & 0x10101010u);
                v10_a = uint32_t(vla1 & 0x0f0f0f0f) | ((uint32_t(vha1) << 4) & 0x10101010u);
                v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha0 >> 1) << 4) & 0x10101010u);
                v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vha1 >> 1) << 4) & 0x10101010u);
                v00_b = uint32_t(vlb0 & 0x0f0f0f0f) | ((uint32_t(vhb0) << 4) & 0x10101010u);
                v10_b = uint32_t(vlb1 & 0x0f0f0f0f) | ((uint32_t(vhb1) << 4) & 0x10101010u);
                v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb0 >> 1) << 4) & 0x10101010u);
                v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f) | ((uint32_t(vhb1 >> 1) << 4) & 0x10101010u);
            } else {
                v00_a = uint32_t(vla0 & 0x0f0f0f0f);
                v10_a = uint32_t(vla1 & 0x0f0f0f0f);
                v01_a = uint32_t((vla0 >> 4) & 0x0f0f0f0f);
                v11_a = uint32_t((vla1 >> 4) & 0x0f0f0f0f);
                v00_b = uint32_t(vlb0 & 0x0f0f0f0f);
                v10_b = uint32_t(vlb1 & 0x0f0f0f0f);
                v01_b = uint32_t((vlb0 >> 4) & 0x0f0f0f0f);
                v11_b = uint32_t((vlb1 >> 4) & 0x0f0f0f0f);
            }

            int sc0_a, sc1_a, m0_a, m1_a;
            int sc0_b, sc1_b, m0_b, m1_b;
            decode_q45_scales(ba->scales, j, sc0_a, sc1_a, m0_a, m1_a);
            decode_q45_scales(bb->scales, j, sc0_b, sc1_b, m0_b, m1_b);
            const float2 dmf_a = __half22float2(ba->dm);
            const float2 dmf_b = __half22float2(bb->dm);

            const int x_blk0 = kbx * 8 + bq8_offset;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int cb = c0 + 8 * nt;
                if (cb >= ncols) continue;
                const int cg = cb + g;
                const WideQ81Block* xg0 = cg < ncols ? x + std::size_t(cg) * x_stride + x_blk0 : nullptr;
                const WideQ81Block* xg1 = xg0 ? xg0 + 1 : nullptr;
                const uint32_t b0_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[t]) : 0u;
                const uint32_t b1_0 = xg0 ? uint32_t(reinterpret_cast<const int*>(xg0->qs)[4 + t]) : 0u;
                const uint32_t b0_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[t]) : 0u;
                const uint32_t b1_1 = xg1 ? uint32_t(reinterpret_cast<const int*>(xg1->qs)[4 + t]) : 0u;

                const int d2_0_my = DP4A(0x01010101, int(b0_0), DP4A(0x01010101, int(b1_0), 0));
                const int d2_1_my = DP4A(0x01010101, int(b0_1), DP4A(0x01010101, int(b1_1), 0));

                const WideQ81Block* xc0 = x + std::size_t(min(cb + 2 * t, ncols - 1)) * x_stride + x_blk0;
                const WideQ81Block* xc1 = x + std::size_t(min(cb + 2 * t + 1, ncols - 1)) * x_stride + x_blk0;
                const float d8_0_c0 = __low2float(xc0[0].ds), d8_1_c0 = __low2float(xc0[1].ds);
                const float d8_0_c1 = __low2float(xc1[0].ds), d8_1_c1 = __low2float(xc1[1].ds);

#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const bool mine = (t == q);
                    int d0[4], d1[4];
                    detail::wide_mma_s8(d0, mine ? v00_a : 0u, mine ? v00_b : 0u,
                                        mine ? v10_a : 0u, mine ? v10_b : 0u, b0_0, b1_0);
                    detail::wide_mma_s8(d1, mine ? v01_a : 0u, mine ? v01_b : 0u,
                                        mine ? v11_a : 0u, mine ? v11_b : 0u, b0_1, b1_1);
                    const int d2_0_c0 = __shfl_sync(0xffffffff, d2_0_my, 4 * (2 * t) + q);
                    const int d2_0_c1 = __shfl_sync(0xffffffff, d2_0_my, 4 * (2 * t + 1) + q);
                    const int d2_1_c0 = __shfl_sync(0xffffffff, d2_1_my, 4 * (2 * t) + q);
                    const int d2_1_c1 = __shfl_sync(0xffffffff, d2_1_my, 4 * (2 * t + 1) + q);

                    float sd0 = 0.0f, sm0 = 0.0f;
                    sd0 += d8_0_c0 * (d0[0] * sc0_a); sm0 += d8_0_c0 * (d2_0_c0 * m0_a);
                    sd0 += d8_1_c0 * (d1[0] * sc1_a); sm0 += d8_1_c0 * (d2_1_c0 * m1_a);
                    acc[nt][q][0] += dmf_a.x * sd0 - dmf_a.y * sm0;

                    float sd1 = 0.0f, sm1 = 0.0f;
                    sd1 += d8_0_c1 * (d0[1] * sc0_a); sm1 += d8_0_c1 * (d2_0_c1 * m0_a);
                    sd1 += d8_1_c1 * (d1[1] * sc1_a); sm1 += d8_1_c1 * (d2_1_c1 * m1_a);
                    acc[nt][q][1] += dmf_a.x * sd1 - dmf_a.y * sm1;

                    float sd2 = 0.0f, sm2 = 0.0f;
                    sd2 += d8_0_c0 * (d0[2] * sc0_b); sm2 += d8_0_c0 * (d2_0_c0 * m0_b);
                    sd2 += d8_1_c0 * (d1[2] * sc1_b); sm2 += d8_1_c0 * (d2_1_c0 * m1_b);
                    acc[nt][q][2] += dmf_b.x * sd2 - dmf_b.y * sm2;

                    float sd3 = 0.0f, sm3 = 0.0f;
                    sd3 += d8_0_c1 * (d0[3] * sc0_b); sm3 += d8_0_c1 * (d2_0_c1 * m0_b);
                    sd3 += d8_1_c1 * (d1[3] * sc1_b); sm3 += d8_1_c1 * (d2_1_c1 * m1_b);
                    acc[nt][q][3] += dmf_b.x * sd3 - dmf_b.y * sm3;
                }
            }
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            if (c0 + 8 * nt >= ncols) continue;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int L = 4 * wp + q;
#pragma unroll
                for (int f = 0; f < 4; ++f) {
                    const int slot = (nt * 4 + f) * 32 + lane;
                    const int idx = L * SLOTS + slot;
                    s_part[idx] = yy == 0 ? acc[nt][q][f] : s_part[idx] + acc[nt][q][f];
                }
            }
        }
    }
    __syncthreads();
    wide_reduce_epilogue<NTILES, 256>(s_part, y, row0, c0, nc, n_out, std::size_t(n_out));
#elif defined(__CUDA_ARCH__)
    __trap();
#elif defined(__HIP_DEVICE_COMPILE__)
    BASALT_HIP_BODY_UNPORTED();   // no AMD port of this body: trap rather than be an empty kernel
#endif
}


#if defined(__HIP_PLATFORM_AMD__)
// ---- RDNA3 Q4_K, up to 16 columns per CTA column-tile, on wmma_i32_16x16x16_iu8 ----------------------------------------
// One CTA = 32 weight rows x up to 16 columns, 4 waves: wave wp takes row half rt = wp & 1 and the K blocks of one parity
// ph = wp >> 1. The activation fragment is the builtin's A operand (row m = column, 16 k bytes per lane) and the unsigned
// nibbles are B (column n = weight row), so the accumulator is transposed: lane l holds weight row l % 16 and columns
// 2i + l / 16 (i = 0..7), which makes every per-row scale lane-local. One 16-byte load of qs feeds two sub-blocks (low /
// high nibbles). The min term uses Q8_1's ds.y (d * sum), as upstream's vec_dot does: equal to the one-column kernel to
// float rounding, not bitwise.
// The activations of a K block (the 16 columns' 8 Q8_1 blocks, 4.5 KB) are staged once in LDS by the two waves of a
// parity, with each (column, sub-block)'s d8 and byte sum: read per wave from global memory and summed per wave, as they
// were until 2026-12-24, they cost a third of the call (gate/up of Muse Glimmer at 13 columns: 208 -> 161 us).
typedef int WmmaV4 __attribute__((ext_vector_type(4)));
typedef int WmmaV8 __attribute__((ext_vector_type(8)));

// One block of this lane's row, loaded whole (8 x 16 B of qs, the 12 scale bytes, dm) before any of it is used, so the row's
// lines are fetched in one burst instead of being re-fetched between the sub-blocks. (A second block loaded one iteration ahead
// measured no faster and cost 36 VGPRs; column tiles sharing one unpacked block per CTA spilled and were no faster.)
struct Q4kRowBlock {
    int4 q[8];
    uint32_t sc[3];
    half2 dm;
};
__device__ __forceinline__ void q4k_row_load(Q4kRowBlock& r, const WideQ4KBlock* __restrict__ b) {
    const int4* q = reinterpret_cast<const int4*>(b->qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) r.q[i] = q[i];
    const uint32_t* sc = reinterpret_cast<const uint32_t*>(b->scales);
#pragma unroll
    for (int i = 0; i < 3; ++i) r.sc[i] = sc[i];
    r.dm = b->dm;
}

constexpr int kMmqXs = 73;   // dwords of one activation column in LDS: 8 Q8_1 blocks of 9 dwords + 1
__global__ void __launch_bounds__(128)
native_q4k_wmma_kernel(const WideQ4KBlock* __restrict__ w, const WideQ81Block* __restrict__ x, float* __restrict__ y,
                       int n_in, int n_out, int ncols) {
    __shared__ float part[2][8][32];
    const int wp = int(threadIdx.x >> 5), lane = int(threadIdx.x & 31), n = lane & 15, hk = lane >> 4;
    const int rt = wp & 1, ph = wp >> 1, row0 = int(blockIdx.x) * 32 + 16 * rt, c0 = int(blockIdx.y) * 16;
    const int nb = n_in / detail::kWideQK, x_stride = n_in / detail::kWideQ8K;
    const WideQ4KBlock* wr = w + std::size_t(min(row0 + n, n_out - 1)) * nb;
    const bool have = c0 + n < ncols;
    // per parity: a block's activations of the 16 columns (a column's 8 Q8_1 blocks and a pad dword: an odd stride, so the
    // 16 lanes of a fragment read hit distinct banks), then each (column, sub)'s word
    __shared__ __attribute__((aligned(16))) uint32_t sx[2][16 * kMmqXs];
    __shared__ uint32_t sxs[2][128];
    const int ncb = min(16, ncols - c0);
    const uint4* xs = reinterpret_cast<const uint4*>(x + std::size_t(c0) * x_stride);
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    pdl_wait();
    Q4kRowBlock cur;
    // both parities run the same number of steps (the barriers are the CTA's): an odd nb's last step of parity 1 reads a
    // block again and adds nothing
    for (int it = 0; it < (nb + 1) / 2; ++it) {
        const int kb = min(2 * it + ph, nb - 1);
        const float live = 2 * it + ph < nb ? 1.0f : 0.0f;
        {
            uint4 t[5];
#pragma unroll
            for (int q = 0; q < 5; ++q) {   // 18 uint4 a column; the parity's two waves take half each
                const int id = lane + 32 * rt + 64 * q, col = id / 18;
                t[q] = id < 288 && col < ncb ? xs[std::size_t(col) * (x_stride * 36 / 16) + kb * 18 + id % 18] : uint4{0, 0, 0, 0};
            }
            __syncthreads();   // the parity's other wave has read the last step's copy
#pragma unroll
            for (int q = 0; q < 5; ++q) {
                const int id = lane + 32 * rt + 64 * q, d = (id / 18) * kMmqXs + (id % 18) * 4;
                if (id < 288) sx[ph][d] = t[q].x, sx[ph][d + 1] = t[q].y, sx[ph][d + 2] = t[q].z, sx[ph][d + 3] = t[q].w;
            }
            __syncthreads();
            // each (column, sub)'s d8 (half, low) and exact byte sum (int16, high)
#pragma unroll
            for (int p = lane + 32 * rt; p < 128; p += 64) {
                const uint32_t* bq = &sx[ph][(p >> 3) * kMmqXs + (p & 7) * 9];
                int isum = 0;
#pragma unroll
                for (int e = 1; e < 9; ++e) isum = DP4A(0x01010101, int(bq[e]), isum);
                sxs[ph][p] = (bq[0] & 0xffffu) | (uint32_t(isum) << 16);
            }
            __syncthreads();
        }
        q4k_row_load(cur, wr + kb);
        const float2 dm = __half22float2(cur.dm);
        const uint8_t* scb = reinterpret_cast<const uint8_t*>(cur.sc);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int sc0, sc1, m0, m1;
            decode_q45_scales(scb, j, sc0, sc1, m0, m1);
#pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                WmmaV8 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    WmmaV4 a = {0, 0, 0, 0};
                    if (have) {
                        const uint32_t* qa = &sx[ph][n * kMmqXs + (2 * j + sb) * 9 + 1 + 4 * s];
#pragma unroll
                        for (int e = 0; e < 4; ++e) a[e] = int(qa[e]);
                    }
                    const int4 v = cur.q[2 * j + s];
                    WmmaV4 bw;
                    bw[0] = sb ? (v.x >> 4) & 0x0f0f0f0f : v.x & 0x0f0f0f0f;
                    bw[1] = sb ? (v.y >> 4) & 0x0f0f0f0f : v.y & 0x0f0f0f0f;
                    bw[2] = sb ? (v.z >> 4) & 0x0f0f0f0f : v.z & 0x0f0f0f0f;
                    bw[3] = sb ? (v.w >> 4) & 0x0f0f0f0f : v.w & 0x0f0f0f0f;
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, false, bw, c, false);
                }
                const float fs = live * dm.x * float(sb ? sc1 : sc0), fm = live * dm.y * float(sb ? m1 : m0);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t dsb = sxs[ph][(2 * i + hk) * 8 + 2 * j + sb];
                    const float d8 = __half2float(__ushort_as_half(uint16_t(dsb)));
                    acc[i] += d8 * (fs * float(c[i]) - fm * float(int(dsb) >> 16));
                }
            }
        }
    }
    if (ph > 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) part[rt][i][lane] = acc[i];
    }
    __syncthreads();
    if (ph > 0) return;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int col = c0 + 2 * i + hk;
        if (col < ncols && row0 + n < n_out) y[std::size_t(col) * n_out + row0 + n] = acc[i] + part[rt][i][lane];
    }
}

// ---- RDNA3 Q4_K prompt GEMM: 64 rows x 64 columns a CTA, LDS-staged (the MMQ shape) -----------------------------------
// 4 waves, each owning 32 rows x 32 columns (2x2 wmma tiles of the kernel above), all of K. Per 256-wide K step the CTA
// holds its 64 rows' Q4_K blocks (9 KB) and its 64 columns' 8 Q8_1 blocks (18 KB) in LDS, raw as they lie in memory (a
// column's row stride 73 dwords, odd, so a 16-lane fragment read of one dword a lane hits 16 distinct banks); every wave
// reads its fragments from there, so one global load serves 2 wmma tiles of either operand. A step issues all its
// 16-byte global loads, waits for the readers of the last step, then writes LDS (two barriers a step; other CTAs on the
// SIMD cover the load latency: staging registers and the math's are never live together). Double-buffering the
// staging through registers spilled (256 VGPRs, 336 B scratch, 2 waves a SIMD) and was no faster.
// Needs 16-byte aligned weights and activations (the launcher checks). Scales are applied as in native_q4k_wmma_kernel.
__global__ void __launch_bounds__(128)
native_q4k_mmq_kernel(const WideQ4KBlock* __restrict__ w, const WideQ81Block* __restrict__ x, float* __restrict__ y,
                      int n_in, int n_out, int ncols) {
    __shared__ __attribute__((aligned(16))) uint32_t sw[64 * 36];       // [row][144 bytes]
    __shared__ uint32_t sx[64 * kMmqXs];
    __shared__ uint32_t sxs[4][256];                                    // [wave][column of its 32][sub]: d8 and the byte sum                                // [col][8 blocks of (ds, 8 qs dwords)]
    const int tid = int(threadIdx.x), wp = tid >> 5, lane = tid & 31, n = lane & 15, hk = lane >> 4;
    const int row0 = int(blockIdx.x) * 64, c0 = int(blockIdx.y) * 64;
    const int nb = n_in / detail::kWideQK, x_stride = n_in / detail::kWideQ8K;
    const int wr0 = (wp & 1) * 32, wc0 = (wp >> 1) * 32;
    // this thread's share of a step's global-to-LDS copy: weights 576 chunks of 16 B, activations 1152 (addresses are
    // recomputed from the chunk number: holding them in registers across the math cost 40 VGPRs and spilled)
    uint4 rw[5], rx[9];
    const WideQ4KBlock* wb = w + std::size_t(row0) * nb;
    const WideQ81Block* xb0 = x + std::size_t(c0) * x_stride;
    auto load = [&](int kb) {
#pragma unroll
        for (int q = 0; q < 5; ++q) {
            const int id = tid + 128 * q, row = id / 9, cc = id - row * 9;
            if (q < 4 || tid < 64) rw[q] = reinterpret_cast<const uint4*>(wb + std::size_t(row) * nb + kb)[cc];
        }
#pragma unroll
        for (int q = 0; q < 9; ++q) {
            const int id = tid + 128 * q, col = id / 18, cc = id - col * 18;
            rx[q] = c0 + col < ncols ? reinterpret_cast<const uint4*>(xb0 + std::size_t(col) * x_stride + kb * 8)[cc] : uint4{0, 0, 0, 0};
        }
    };
    auto store = [&]() {
#pragma unroll
        for (int q = 0; q < 5; ++q) {
            const int id = tid + 128 * q, row = id / 9, cc = id - row * 9;
            if (q < 4 || tid < 64) *reinterpret_cast<uint4*>(&sw[row * 36 + cc * 4]) = rw[q];
        }
#pragma unroll
        for (int q = 0; q < 9; ++q) {
            const int id = tid + 128 * q, col = id / 18, cc = id - col * 18, d = col * kMmqXs + cc * 4;
            sx[d] = rx[q].x, sx[d + 1] = rx[q].y, sx[d + 2] = rx[q].z, sx[d + 3] = rx[q].w;
        }
    };
    float acc[2][2][8];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[a][b][i] = 0.0f;
    pdl_wait();
    for (int kb = 0; kb < nb; ++kb) {
        load(kb);              // the loads are in flight while the previous step's readers finish
        __syncthreads();
        store();
        __syncthreads();
        const uint32_t* cw = sw;
        const uint32_t* cx = sx;
        // this wave's 32 columns x 8 sub-blocks: d8 (half, low) and the exact byte sum of the 32 qs (int16, high) in one word
        // (a wave's own LDS accesses stay in order: no barrier)
        for (int p = lane; p < 256; p += 32) {
            const uint32_t* bq = &cx[(wc0 + (p >> 3)) * kMmqXs + (p & 7) * 9];
            int isum = 0;
#pragma unroll
            for (int e = 1; e < 9; ++e) isum = DP4A(0x01010101, int(bq[e]), isum);
            sxs[wp][p] = (bq[0] & 0xffffu) | (uint32_t(isum) << 16);
        }
        asm volatile("" ::: "memory");
        float2 dm[2];
#pragma unroll
        for (int rt = 0; rt < 2; ++rt) dm[rt] = __half22float2(*reinterpret_cast<const half2*>(&cw[(wr0 + 16 * rt + n) * 36]));
#pragma unroll 1
        for (int j = 0; j < 4; ++j) {
            int sc0[2], sc1[2], m0[2], m1[2];
#pragma unroll
            for (int rt = 0; rt < 2; ++rt)
                decode_q45_scales(reinterpret_cast<const uint8_t*>(&cw[(wr0 + 16 * rt + n) * 36 + 1]), j, sc0[rt], sc1[rt], m0[rt], m1[rt]);
#pragma unroll 1
            for (int sb = 0; sb < 2; ++sb) {
                const int sub = 2 * j + sb;
                WmmaV4 bw[2][2];   // [rt][s]
#pragma unroll
                for (int rt = 0; rt < 2; ++rt)
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const int4 v = *reinterpret_cast<const int4*>(&cw[(wr0 + 16 * rt + n) * 36 + 4 + 8 * j + 4 * s]);
                        bw[rt][s][0] = (v.x >> (4 * sb)) & 0x0f0f0f0f;
                        bw[rt][s][1] = (v.y >> (4 * sb)) & 0x0f0f0f0f;
                        bw[rt][s][2] = (v.z >> (4 * sb)) & 0x0f0f0f0f;
                        bw[rt][s][3] = (v.w >> (4 * sb)) & 0x0f0f0f0f;
                    }
#pragma unroll
                for (int ct = 0; ct < 2; ++ct) {
                    WmmaV4 a[2];
                    const uint32_t* xb = &cx[(wc0 + 16 * ct + n) * kMmqXs + sub * 9 + 1];
#pragma unroll
                    for (int s = 0; s < 2; ++s) a[s] = WmmaV4{int(xb[4 * s]), int(xb[4 * s + 1]), int(xb[4 * s + 2]), int(xb[4 * s + 3])};
                    uint32_t dsw[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) dsw[i] = sxs[wp][(16 * ct + 2 * i + hk) * 8 + sub];
#pragma unroll
                    for (int rt = 0; rt < 2; ++rt) {
                        WmmaV8 c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
                        for (int s = 0; s < 2; ++s)
                            c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a[s], false, bw[rt][s], c, false);
                        const float fs = dm[rt].x * float(sb ? sc1[rt] : sc0[rt]), fm = dm[rt].y * float(sb ? m1[rt] : m0[rt]);
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float d8 = __half2float(__ushort_as_half(uint16_t(dsw[i])));
                            acc[rt][ct][i] += d8 * (fs * float(c[i]) - fm * float(int(dsw[i]) >> 16));
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int ct = 0; ct < 2; ++ct)
#pragma unroll
        for (int rt = 0; rt < 2; ++rt)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int col = c0 + wc0 + 16 * ct + 2 * i + hk;
                if (col < ncols) y[std::size_t(col) * n_out + row0 + wr0 + 16 * rt + n] = acc[rt][ct][i];
            }
}
#endif

// ---- Capability cache & dispatch ---------------------------------------------------------------

std::mutex& kquant_wide_mutex() {
    static std::mutex m;
    return m;
}

int kquant_wide_mma_ready() {
    static std::atomic<int> state[64];   // 0 unknown, -1 unsupported, 1 <=32 KiB smem, 2 <=64 KiB dynamic smem
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int v = state[dev].load(std::memory_order_acquire);
    if (v == 0) {
        std::lock_guard<std::mutex> lk(kquant_wide_mutex());
        v = state[dev].load(std::memory_order_relaxed);
        if (v == 0) {
            int major = 0, sms = 0;
            cudaFuncAttributes fa[7]{};
            const bool ok =
                cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[0], native_q6k_mma_wide_kernel) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[1], native_q45k_mma_wide_kernel<true, 1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[2], native_q45k_mma_wide_kernel<true, 2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[3], native_q45k_mma_wide_kernel<true, 4>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[4], native_q45k_mma_wide_kernel<false, 1>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[5], native_q45k_mma_wide_kernel<false, 2>) == cudaSuccess &&
                cudaFuncGetAttributes(&fa[6], native_q45k_mma_wide_kernel<false, 4>) == cudaSuccess &&
                major >= 8 && sms > 0 &&
                fa[0].ptxVersion >= 80 && fa[1].ptxVersion >= 80 && fa[2].ptxVersion >= 80 &&
                fa[3].ptxVersion >= 80 && fa[4].ptxVersion >= 80 && fa[5].ptxVersion >= 80 &&
                fa[6].ptxVersion >= 80;
            if (!ok) {
                (void) cudaGetLastError();
                v = -1;
            } else {
                const int smem64 = int(wide_part_smem_bytes<4>());
                const bool s64 =
                    cudaFuncSetAttribute(native_q45k_mma_wide_kernel<true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         smem64) == cudaSuccess &&
                    cudaFuncSetAttribute(native_q45k_mma_wide_kernel<false, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                         smem64) == cudaSuccess;
                if (!s64) (void) cudaGetLastError();
                v = s64 ? 2 : 1;
            }
            state[dev].store(v, std::memory_order_release);
        }
    }
    return v > 0 ? v : 0;
}

template <bool IsQ5K>
bool launch_q45k(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                 int sms, int cap, cudaStream_t s) {
    using Block = std::conditional_t<IsQ5K, WideQ5KBlock, WideQ4KBlock>;
    const auto* w = static_cast<const Block*>(weights);
    const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
    const unsigned gx = unsigned((n_out + 15) / 16);
    const unsigned gy32 = unsigned((ncols + 31) / 32);
    const unsigned gy16 = unsigned((ncols + 15) / 16);
    const unsigned gy8 = unsigned((ncols + 7) / 8);
    if (cap >= 2 && ncols > 16 && gy32 <= 65535u && std::size_t(gx) * gy32 >= std::size_t(sms)) {
        launch_pdl(native_q45k_mma_wide_kernel<IsQ5K, 4>, dim3(gx, gy32), dim3(256), wide_part_smem_bytes<4>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(sms)) {
        launch_pdl(native_q45k_mma_wide_kernel<IsQ5K, 2>, dim3(gx, gy16), dim3(256), wide_part_smem_bytes<2>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    if (gy8 <= 65535u) {
        launch_pdl(native_q45k_mma_wide_kernel<IsQ5K, 1>, dim3(gx, gy8), dim3(256), wide_part_smem_bytes<1>(), s,
                   w, x, y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    return false;
}

}  // namespace

namespace detail {

bool launch_kquant_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, void* stream) {
#if defined(__HIP_PLATFORM_AMD__)
    // the masked-MMA kernels have no AMD body (they trap): the caller's tiled launches run instead
    (void) ggml_type, (void) weights, (void) x_q8_1, (void) y, (void) n_in, (void) n_out, (void) ncols, (void) stream;
    return false;
#endif
    const int sms = wide_device_sms();
    const int cap = sms > 0 ? kquant_wide_mma_ready() : 0;
    if (cap == 0) return false;
    const auto s = static_cast<cudaStream_t>(stream);
    if (ggml_type == 14) {
        // Fall back to the 2-row tiled kernel when 16-row W16 tiles would not occupy every SM.
        const auto* w = static_cast<const WideQ6KBlock*>(weights);
        const auto* x = static_cast<const WideQ81Block*>(x_q8_1);
        const unsigned gx = unsigned((n_out + 15) / 16);
        const unsigned gy16 = unsigned((ncols + 15) / 16);
        if (gy16 <= 65535u && std::size_t(gx) * gy16 >= std::size_t(sms)) {
            launch_pdl(native_q6k_mma_wide_kernel, dim3(gx, gy16), dim3(128), wide_part_smem_bytes<2>(), s,
                       w, x, y, n_in, n_out, ncols);
            wide_launch_check();
            return true;
        }
        return false;
    }
    if (ggml_type == 13) return launch_q45k<true>(weights, x_q8_1, y, n_in, n_out, ncols, sms, cap, s);
    if (ggml_type == 12) return launch_q45k<false>(weights, x_q8_1, y, n_in, n_out, ncols, sms, cap, s);
    return false;
}


#if defined(__HIP_PLATFORM_AMD__)
bool launch_q4k_wmma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    static const bool off = [] { const char* e = std::getenv("BASALT_Q4K_WMMA"); return e && e[0] == '0'; }();
    // a few hundred output rows (an attention's key and value projections) are too few workgroups: the one-column
    // kernels are 2-3x faster there up to 16 columns
    if (off || ncols < 3 || n_out % 16 != 0 || n_in % 256 != 0 || (n_out <= 512 && ncols <= 16) ||
        reinterpret_cast<std::uintptr_t>(x_q8_1) % 16 != 0) return false;
    static const int mmq_min = [] { const char* e = std::getenv("BASALT_Q4K_MMQ_MIN"); return e ? std::atoi(e) : 64; }();
    if (ncols >= mmq_min && n_out % 64 == 0 && reinterpret_cast<std::uintptr_t>(weights) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(x_q8_1) % 16 == 0) {
        launch_pdl(native_q4k_mmq_kernel, dim3(unsigned(n_out / 64), unsigned((ncols + 63) / 64)), dim3(128), 0,
                   static_cast<cudaStream_t>(stream), static_cast<const WideQ4KBlock*>(weights),
                   static_cast<const WideQ81Block*>(x_q8_1), y, n_in, n_out, ncols);
        wide_launch_check();
        return true;
    }
    launch_pdl(native_q4k_wmma_kernel, dim3(unsigned((n_out + 31) / 32), unsigned((ncols + 15) / 16)), dim3(128), 0,
               static_cast<cudaStream_t>(stream), static_cast<const WideQ4KBlock*>(weights),
               static_cast<const WideQ81Block*>(x_q8_1), y, n_in, n_out, ncols);
    wide_launch_check();
    return true;
}
#endif

}  // namespace detail
}  // namespace basalt::kernels
