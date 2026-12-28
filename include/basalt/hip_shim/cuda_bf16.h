// include/basalt/hip_shim/cuda_bf16.h - CUDA bfloat16 compatibility shim for ROCm/HIP builds.
#pragma once

#if !defined(__HIP_PLATFORM_AMD__)
#define __HIP_PLATFORM_AMD__ 1
#endif

#include <hip/hip_bf16.h>

using __nv_bfloat16 = __hip_bfloat16;
using __nv_bfloat162 = __hip_bfloat162;
using nv_bfloat16 = __hip_bfloat16;
using nv_bfloat162 = __hip_bfloat162;

__BF16_HOST_DEVICE_STATIC__ __hip_bfloat16 __float2bfloat16_rn(float f) {
    return __float2bfloat16(f);
}

__BF16_HOST_DEVICE_STATIC__ __hip_bfloat162 __floats2bfloat162_rn(float lo, float hi) {
    return __hip_bfloat162{__float2bfloat16(lo), __float2bfloat16(hi)};
}

using __nv_bfloat162_raw = __hip_bfloat162_raw;

// the one rounding toward +inf that HIP lacks
__BF16_HOST_DEVICE_STATIC__ __hip_bfloat16 __float2bfloat16_ru(float f) {
    uint32_t u = __builtin_bit_cast(uint32_t, f);
    if (!(u >> 31) && (u & 0xffffu)) u += 0x10000u;   // positive and inexact: the next value up
    return __ushort_as_bfloat16((unsigned short) (u >> 16));
}
