// src/kernels/cuda/iq_kernels_tq_ops.cuh - the Hadamard transform of folded trellis experts (kernels/cpu/hadamard.hpp)
// on the card, and the trellis types' fp16 dequantizer.  A rotation block is 128 values, one trellis block.  Included by
// iq_kernels.cu after iq_kernels_quant.cuh (q8_1_store).
#pragma once

#include "iq_kernels_quant.cuh"
#include "basalt/kernels/cpu/hadamard.hpp"

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int kTqSignWords = 160;          // 5120 inputs, cpu::kTqMaxN
struct TqSigns { uint32_t neg[kTqSignWords]; };   // bit i set: input i's sign is -1 (a kernel argument: no upload)

// the sign bits of the sign vector of `width` (none: identity)
TqSigns tq_signs(int width) {
    TqSigns s = {};
    if (const float* v = cpu::hadamard_signs(width))
        for (int i = 0; i < width && i < 32 * kTqSignWords; ++i)
            if (v[i] < 0.0f) s.neg[i / 32] |= 1u << (i % 32);
    return s;
}
__device__ __forceinline__ float tq_signed(float v, const TqSigns& s, int i) {
    return (s.neg[i >> 5] >> (i & 31)) & 1u ? -v : v;
}

// H_128 (s x) / sqrt(128) of one rotation block in one warp, lane L holding values 4 L .. 4 L + 3 (natural Sylvester
// order, as cpu::hadamard_rotate): two steps inside the lane, five across the warp.  `pre`: the signs go on before the
// transform (an activation), else after it (a weight, w = s * (H w')).  `col`: the lane's first input index.
__device__ __forceinline__ void tq_had4(float (&w)[4], const TqSigns& s, int col, bool pre) {
    const int lane = threadIdx.x & 31;
    if (pre) {
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = tq_signed(w[i], s, col + i);
    }
    const float a = w[0] + w[1], c = w[0] - w[1], e = w[2] + w[3], f = w[2] - w[3];
    w[0] = a + e, w[1] = c + f, w[2] = a - e, w[3] = c - f;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, w[i], o);
            w[i] = (lane & o) ? p - w[i] : w[i] + p;
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w[i] *= 0.08838834764831845f;
        if (!pre) w[i] = tq_signed(w[i], s, col + i);
    }
}

// q8_1_store for that layout: a q8_1 block is eight lanes' values.  i: the global index of the lane's w[0].
__device__ __forceinline__ void tq_q8_1_store4(const float (&w)[4], block_q8_1* __restrict__ y, long long i) {
    float amax = fmaxf(fmaxf(fabsf(w[0]), fabsf(w[1])), fmaxf(fabsf(w[2]), fabsf(w[3])));
    float sum = (w[0] + w[1]) + (w[2] + w[3]);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = q8_1_finite(amax / 127.0f);
    const long long ib = i / 32;
    const int at = (int) (i % 32);
#pragma unroll
    for (int k = 0; k < 4; ++k) y[ib].qs[at + k] = q8_1_quant(w[k], d, amax);
    if (at == 0) y[ib].ds = q8_1_ds(d, sum);
}

// rows of floats -> their rotated q8_1 blocks: a warp a rotation block, `bpr` of them a row, `n_blocks` in all
__global__ void __launch_bounds__(256) tq_had_q8_1_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y,
                                                          long long n_blocks, int bpr, TqSigns signs) {
    const long long b = (long long) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const long long i = b * 128 + 4 * lane;
    float w[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = x[i + k];
    tq_had4(w, signs, (int) (b % bpr) * 128 + 4 * lane, true);
    tq_q8_1_store4(w, y, i);
}

// swiglu_q8_1_entries_kernel with the rotation between the product and the q8_1 blocks (folded down rows read H (s h))
__global__ void __launch_bounds__(256) tq_swiglu_had_q8_1_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups, int n_ff,
                                                                 TqSigns signs, block_q8_1* __restrict__ hq) {
    const int bpr = n_ff / 128, lane = threadIdx.x & 31;
    const long long hi = (long long) grp_start[*n_groups] * bpr;
    for (long long b = (long long) grp_start[0] * bpr + (long long) blockIdx.x * 8 + (threadIdx.x >> 5); b < hi;
         b += (long long) gridDim.x * 8) {
        const long long i = b * 128 + 4 * lane;
        float w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float g = gate[i + k];
            w[k] = __fmul_rn(g / (1.0f + __expf(-g)), up[i + k]);
        }
        tq_had4(w, signs, (int) (b % bpr) * 128 + 4 * lane, true);
        tq_q8_1_store4(w, hq, i);
    }
}

// trellis blocks -> fp16 weights, a warp a block, lane L holding values 4 L .. 4 L + 3.  `rotated`: the weights of a
// folded expert, turned back into the activations' basis (w = s * (H w')), so the products take the inputs as they are.
// Row r of the source (bpr blocks) goes to row r * dst_stride + dst_off of dst.
template<int TY>
__global__ void __launch_bounds__(256) tq_dequant_kernel(const uint8_t* __restrict__ src, int64_t n_blocks, int bpr,
                                                         bool rotated, TqSigns signs, int dst_stride, int dst_off,
                                                         __half* __restrict__ dst) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t b = (int64_t) blockIdx.x * 8 + warp;
    if (b >= n_blocks) return;
    const uint8_t* blk = src + (size_t) b * TqGeom<TY>::bytes;
    const uint8_t* qs = blk + 2;
    const float d = __half2float(__ushort_as_half(*(const uint16_t*) blk));
    const uint32_t* lut = (const uint32_t*) tq_lut_f16;   // a codebook point: two fp16
    float w[4];
    if constexpr (TqGeom<TY>::pair) {   // lane L: steps 2 L and 2 L + 1, the first point of each state
        constexpr int K = TqGeom<TY>::K, NB = 8 * K;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t off = (uint32_t) (63 - (2 * lane + j)) * (uint32_t) K;
            const uint32_t i0 = off >> 3, i1 = i0 + 1 < (uint32_t) NB ? i0 + 1 : 0, i2 = i1 + 1 < (uint32_t) NB ? i1 + 1 : 0;
            const uint32_t bits = (uint32_t) qs[i0] | ((uint32_t) qs[i1] << 8) | ((uint32_t) qs[i2] << 16);
            const uint32_t p = lut[((((bits >> (off & 7)) & TQ_STATE_MASK) * 0x9e3779b1u) >> 21)];
            w[2 * j + 0] = d * __half2float(__ushort_as_half((unsigned short) (p & 0xFFFFu)));
            w[2 * j + 1] = d * __half2float(__ushort_as_half((unsigned short) (p >> 16)));
        }
    } else {   // lane L: step L, two points
        uint32_t s[4];
        tq_states4<TY>(qs, lane / 4, s);
        const uint32_t x = (s[lane % 4] & TQ_STATE_MASK) * 0x9e3779b1u;
        const uint32_t pa = lut[x >> 21], pb = lut[(x >> 10) & 2047u];
        w[0] = d * __half2float(__ushort_as_half((unsigned short) (pa & 0xFFFFu)));
        w[1] = d * __half2float(__ushort_as_half((unsigned short) (pa >> 16)));
        w[2] = d * __half2float(__ushort_as_half((unsigned short) (pb & 0xFFFFu)));
        w[3] = d * __half2float(__ushort_as_half((unsigned short) (pb >> 16)));
    }
    const int64_t row = b / bpr;
    const int col = (int) (b % bpr) * 128 + 4 * lane;
    if (rotated) tq_had4(w, signs, col, false);
    __half* out = dst + (size_t) (row * dst_stride + dst_off) * ((size_t) bpr * 128) + col;
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = __float2half(w[i]);
}

// `rows` trellis rows of `width` values at src into fp16 rows of dst (row r at r * stride + off)
void tq_dequant_rows(int type, const void* src, int64_t rows, int64_t width, __half* dst, int stride, int off,
                     cudaStream_t s) {
    const int bpr = (int) (width / 128);
    const int64_t nb = rows * bpr;
    const bool rotated = cpu::hadamard_spec().any();
    const TqSigns signs = tq_signs((int) width);
    const dim3 grid((unsigned) ((nb + 7) / 8));
    switch (type) {
#define TQ_DQ(T) case T: tq_dequant_kernel<T><<<grid, 256, 0, s>>>((const uint8_t*) src, nb, bpr, rotated, signs, stride, off, dst); break;
        BASALT_TQ_FMTS(TQ_DQ)
#undef TQ_DQ
        default: basalt::log::error("basalt", "tq_dequant_rows: type %d", type); std::exit(1);
    }
}

}  // namespace
}  // namespace basalt::kernels
