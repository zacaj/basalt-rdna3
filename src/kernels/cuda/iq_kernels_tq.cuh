// src/kernels/cuda/iq_kernels_tq.cuh - the APR trellis expert formats (ggml 144 TQ2_T, 145 TQK6, 146 TQK7, 147-149
// TQP5/6/7; basalt/ggml/ggml_common_tq.h) in iq_kernels.cu, from Strata (there: the agention llama.cpp fork's
// ggml-cuda/tq.cuh).  A 128-value block is 8 lanes of 16 values: the dot of lane l (iqs = 4 l) reads q8_1 block l / 2,
// ints 4 (l & 1) .. 4 (l & 1) + 3.  The decode kernels take the int8 copy of the codebook (tq_lut_i8); the prompt
// path's dequantizer (iq_kernels_tq_ops.cuh) the fp16 one.  Included by iq_kernels_formats.cuh.
#pragma once

#include "basalt/ggml/ggml_common_tq.h"
#include "tq_lut_i8.cuh"

namespace basalt::kernels {
namespace {

template<int TY> struct TqGeom;   // K bits a step, bytes a block, pair layout (64 steps of 2 weights, else 32 of 4)
template<> struct TqGeom<144> { static constexpr int K = 8, bytes = 34; static constexpr bool pair = false; };
template<> struct TqGeom<145> { static constexpr int K = 6, bytes = 26; static constexpr bool pair = false; };
template<> struct TqGeom<146> { static constexpr int K = 7, bytes = 30; static constexpr bool pair = false; };
template<> struct TqGeom<147> { static constexpr int K = 5, bytes = 42; static constexpr bool pair = true; };
template<> struct TqGeom<148> { static constexpr int K = 6, bytes = 50; static constexpr bool pair = true; };
template<> struct TqGeom<149> { static constexpr int K = 7, bytes = 58; static constexpr bool pair = true; };

// the states of steps 4l..4l+3 of one block (qs is 2-byte aligned: every block has an even size)
template<int TY>
__device__ __forceinline__ void tq_states4(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*) qs;
    if constexpr (TY == 144) {   // s_t = qs[(t + 31) % 32] << 8 | qs[t]
        const uint32_t w01 = qs16[2 * l + 0], w23 = qs16[2 * l + 1];
        const uint32_t prev = qs[(4 * l + 31) & 31];
        const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
        s[0] = (prev << 8) | b0;
        s[1] = (b0 << 8) | b1;
        s[2] = (b1 << 8) | b2;
        s[3] = (b2 << 8) | b3;
    } else {
        // step t's state: the 16 stream bits from bit (31 - t)*K, circular over 2K u16 words; steps 4l..4l+3 all lie in
        // the four words from (28 - 4l)*K >> 4
        constexpr int K = TqGeom<TY>::K, nwords = 2 * K;
        const int off3 = (28 - 4 * l) * K, wb = off3 >> 4, r = off3 & 15;
        const int wi1 = wb + 1 >= nwords ? wb + 1 - nwords : wb + 1;
        const int wi2 = wb + 2 >= nwords ? wb + 2 - nwords : wb + 2;
        const int wi3 = wb + 3 >= nwords ? wb + 3 - nwords : wb + 3;
        const uint64_t v = (uint64_t) qs16[wb] | ((uint64_t) qs16[wi1] << 16) | ((uint64_t) qs16[wi2] << 32) |
                           ((uint64_t) qs16[wi3] << 48);
#pragma unroll
        for (int i = 0; i < 4; ++i) s[i] = (uint32_t) (v >> (r + (3 - i) * K)) & 0xFFFFu;
    }
}

// TQP: the 8 states of steps 8l..8l+7.  State of step t: the 16 stream bits from bit (63 - t)*K, circular over 64 K
// bits.  A lane's 8 states lie in K + 2 bytes: a byte-built 64-bit window, plus one byte for K = 7's first state.
template<int TY>
__device__ __forceinline__ void tqp_states8(const uint8_t* __restrict__ qs, int lane, uint32_t s[8]) {
    constexpr int K = TqGeom<TY>::K, NB = 8 * K, NW = K + 2 < 8 ? K + 2 : 8;
    const int pidx = (7 - lane) * K;          // the lane's first byte, always < NB
    uint64_t w = 0;                           // bits pidx*8 .. pidx*8+63
#pragma unroll
    for (int j = 0; j < NW; ++j) {
        const int idx0 = pidx + j;
        w |= (uint64_t) qs[idx0 < NB ? idx0 : idx0 - NB] << (8 * j);
    }
    const int i8 = pidx + 8;
    const uint32_t hi = K == 7 ? (uint32_t) qs[i8 < NB ? i8 : i8 - NB] : 0u;   // the 65th bit
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int sh = (7 - i) * K;                               // 0 .. 7K (<= 49)
        const uint32_t lo = (uint32_t) (w >> sh);
        const uint32_t top = sh > 48 ? (uint32_t) (hi << (64 - sh)) : 0u;
        s[i] = (lo | top) & 0xFFFFu;
    }
}

template<int TY>
struct SplitTq {
    struct W { int q[4]; float d; };   // the lane's 16 codebook values as packed int8, and the block scale
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        const uint8_t* b = (const uint8_t*) vbq + (size_t) kbx * TqGeom<TY>::bytes;
        const uint16_t* lut = tq_lut_i8;
        if constexpr (STAGE_GRID) lut = (const uint16_t*) s_grid;
        W r;
        if constexpr (TqGeom<TY>::pair) {
            uint32_t s[8];
            tqp_states8<TY>(b + 2, iqs / 4, s);
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // two steps (2 + 2 weights) per int
                const uint32_t x0 = (s[2 * i] & TQ_STATE_MASK) * 0x9e3779b1u;
                const uint32_t x1 = (s[2 * i + 1] & TQ_STATE_MASK) * 0x9e3779b1u;
                r.q[i] = (int) ((uint32_t) lut[x0 >> 21] | ((uint32_t) lut[x1 >> 21] << 16));
            }
        } else {
            uint32_t s[4];
            tq_states4<TY>(b + 2, iqs / 4, s);
#pragma unroll
            for (int i = 0; i < 4; ++i) {   // one step (4 weights) per int
                const uint32_t x = (s[i] & TQ_STATE_MASK) * 0x9e3779b1u;
                r.q[i] = (int) ((uint32_t) lut[x >> 21] | ((uint32_t) lut[(x >> 10) & 2047u] << 16));
            }
        }
        r.d = __half2float(__ushort_as_half(*(const uint16_t*) b));
        return r;
    }
    __device__ static void apply_df(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs, float& d, float& f) {
        const int l = iqs / 4;
        const block_q8_1* b8 = bq8_1 + l / 2;
        const int* q8 = (const int*) b8->qs + 4 * (l & 1);
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) sumi = ggml_cuda_dp4a(r.q[i], q8[i], sumi);
        d = r.d * (__low2float(b8->ds) * TQ_LUT_I8_SCALE);
        f = (float) sumi;
    }
    BASALT_SPLIT_APPLY_FROM_DF
};

#define BASALT_TQ_FMT(T)                                                                                           \
    template<> struct Split<T> : SplitTq<T> {};                                                                    \
    template<> inline constexpr bool kSplit<T> = true;                                                             \
    template<> struct Fmt<T> { static constexpr int qk = 128, ipb = 8, step = 4;                                   \
        __device__ static float dot(const void* v, const block_q8_1* y, int kbx, int iqs) {                        \
            return SplitTq<T>::apply(SplitTq<T>::load(v, kbx, iqs), y, iqs); } };
BASALT_TQ_FMT(144)
BASALT_TQ_FMT(145)
BASALT_TQ_FMT(146)
BASALT_TQ_FMT(147)
BASALT_TQ_FMT(148)
BASALT_TQ_FMT(149)
#undef BASALT_TQ_FMT

}  // namespace
}  // namespace basalt::kernels
