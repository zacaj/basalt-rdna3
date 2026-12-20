// src/models/mistral5/kernels/q8_1_put.cuh - a q8_1 code written from a warp of 32 consecutive values, the bits of
// basalt::kernels::native_quantize_q8_1: the glue kernels that feed a product leave its codes beside their output.
#pragma once

#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>

#include <cstdint>

namespace basalt::models::mistral5 {

struct Q81 {   // a q8_1 block, as native_quantize_q8_1 writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

/// Value i of a q8_1 row set from the warp's lanes, lane l holding value i - i % 32 + l (every lane calls it).
__device__ __forceinline__ void q8_1_put(float xi, Q81* y, int64_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
#if defined(__HIP_PLATFORM_AMD__)
    // native_quantize_q8_1 is built with the approximate divide (BASALT_FAST_MATH_FLAG: x * rcp(d)); this TU is not,
    // and a value near a rounding tie goes the other way with the exact quotient, so the product is written out
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    const float q = roundf(xi * __builtin_amdgcn_rcpf(d));
    y[i / 32].qs[i % 32] = amax == 0.0f ? (int8_t) 0 : (int8_t) (q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
#else
    const float d = basalt::kernels::q8_1_finite(amax / 127.0f);
    y[i / 32].qs[i % 32] = basalt::kernels::q8_1_quant(xi, d, amax);
#endif
    if (i % 32 == 0) y[i / 32].ds = basalt::kernels::q8_1_ds(d, sum);
}

}  // namespace basalt::models::mistral5
