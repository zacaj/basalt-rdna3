// src/models/qwen4exp/kernels/qsa_select_common.cuh - what the kernels of qsa_select.cu share: the indexer
// geometry, the block and top-k widths and the float-to-key order.
#pragma once

#include "basalt/models/qwen4exp/kernels/qsa.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int SCORE_WARPS = 8;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}


// k.x*q.x + k.y*q.y + k.z*q.z + k.w*q.w with the fusion written out: nvcc contracts the left-to-right sum into this chain, but clang's choice
// differs between kernels (unrolled head loop vs segment loop), and the reference, tail, segment and decode scorers must agree bitwise.
__device__ __forceinline__ float idx_dot4(float4 k, float4 q) {
    return __fmaf_rn(k.w, q.w, __fmaf_rn(k.z, q.z, __fmaf_rn(k.y, q.y, __fmul_rn(k.x, q.x))));
}

}  // namespace
}  // namespace basalt::kernels
