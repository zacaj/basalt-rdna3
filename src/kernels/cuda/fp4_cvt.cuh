#pragma once

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// src/kernels/cuda/fp4_cvt.cuh - the E2M1 / E4M3 -> FP16 conversions, shared by the tile experts (expert_tile.cuh) and
// the v3 prompt attention (qsa_prompt_attn.cu) and the decode verify attention (qsa_dec_attn.cu). cvt.rn.f16x2.e2m1x2 / cvt.rn.f16x2.e4m3x2 exist only on the arch- and
// family-specific targets, so only translation units built for BASALT_CUDA_ARCH_A include this header.

namespace basalt::kernels {

// the four bytes of a word as four f16 pairs of E2M1 codes, exactly: byte j (first code in its low nibble) as d[j] (the
// conversions read the bytes in place, no shifts)
#if defined(__HIP_PLATFORM_AMD__)
// gfx11 has no FP8/FP4 conversion instructions: the same exact conversions in integer ops.
__device__ __forceinline__ uint32_t e4m3_to_f16_bits(uint32_t b) {
    const uint32_t sg = (b & 0x80u) << 8, e = (b >> 3) & 15u, m = b & 7u;
    uint32_t v = ((e + 8u) << 10) | (m << 7);
    if (e == 0u) v = (uint32_t) __half_as_ushort(__float2half((float) m * (1.0f / 512.0f)));   // subnormal: m * 2^-9
    return sg | v;
}
// E2M1 nibble (sign, 2 exponent bits, 1 mantissa bit) as fp16 bits: {0, .5, 1, 1.5, 2, 3, 4, 6}
__device__ __forceinline__ uint32_t e2m1_to_f16_bits(uint32_t n) {
    const uint32_t mag = n & 7u;
    const uint32_t v = mag < 2u ? (mag ? 0x3800u : 0u) : ((((mag >> 1) + 14u) << 10) | ((mag & 1u) << 9));
    return ((n >> 3) << 15) | v;
}
#endif
__device__ __forceinline__ void e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t byte = (w >> (8 * j)) & 0xFFu;
        d[j] = e2m1_to_f16_bits(byte & 15u) | (e2m1_to_f16_bits(byte >> 4) << 16);
    }
#else
    asm("{ .reg .b8 b0, b1, b2, b3; mov.b32 {b0, b1, b2, b3}, %4;\n"
        " cvt.rn.f16x2.e2m1x2 %0, b0; cvt.rn.f16x2.e2m1x2 %1, b1; cvt.rn.f16x2.e2m1x2 %2, b2; cvt.rn.f16x2.e2m1x2 %3, b3; }"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(w));
#endif
}
// the two halves of a word as two f16 pairs of E4M3 codes, exactly (read in place)
__device__ __forceinline__ void e4m3x4_f16x2(uint32_t w, uint32_t& lo, uint32_t& hi) {
#if defined(__HIP_PLATFORM_AMD__)
    lo = e4m3_to_f16_bits(w & 0xFFu) | (e4m3_to_f16_bits((w >> 8) & 0xFFu) << 16);
    hi = e4m3_to_f16_bits((w >> 16) & 0xFFu) | (e4m3_to_f16_bits(w >> 24) << 16);
#else
    asm("{ .reg .b16 h0, h1; mov.b32 {h0, h1}, %2; cvt.rn.f16x2.e4m3x2 %0, h0; cvt.rn.f16x2.e4m3x2 %1, h1; }"
        : "=r"(lo), "=r"(hi) : "r"(w));
#endif
}

// The two E4M3 scale bytes of one raw NVFP4 block (db = the 16-bit pair, low byte = group 2b) as the FP16 pair
// {s_2b, s_2b + 1}. E4M3 -> FP16 is exact, subnormals included.
__device__ __forceinline__ __half2 nv4_scale_pair(uint32_t db) {
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) db, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);   // the codes convert to their true E2M1 values: the scale stays raw
}

}  // namespace basalt::kernels
