// src/kernels/cuda/gqa_mma.cuh - the tensor-core helpers of gqa_attn.cu: shared-memory addresses, ldmatrix and the
// mma wrappers.
#pragma once

#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt: shared helpers
__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    ::basalt::kernels::ldsm_x2(r0, r1, smem_u32(p));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    ::basalt::kernels::ldsm_x4(r0, r1, r2, r3, smem_u32(p));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    ::basalt::kernels::ldsm_x4_t(r0, r1, r2, r3, smem_u32(p));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    ::basalt::kernels::mma_m16n8k16_f16_acc(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
}
__device__ __forceinline__ void mma16816_h(unsigned (&c)[2], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                           unsigned b1) {
#if defined(__HIP_PLATFORM_AMD__)
    // gfx11 has no fp16 accumulator: the fp32-accumulate product from the two fp16 halves, rounded back once
    float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&c[0]));
    float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&c[1]));
    ::basalt::kernels::mma_m16n8k16_f16_acc(lo.x, lo.y, hi.x, hi.y, a0, a1, a2, a3, b0, b1);
    *reinterpret_cast<__half2*>(&c[0]) = __floats2half2_rn(lo.x, lo.y);
    *reinterpret_cast<__half2*>(&c[1]) = __floats2half2_rn(hi.x, hi.y);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16832_s8(int (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                            unsigned b1) {
    ::basalt::kernels::mma_m16n8k32_s8_acc(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void ldsm_x2_t(unsigned& r0, unsigned& r1, const void* p) {
    ::basalt::kernels::ldsm_x2_t(r0, r1, smem_u32(p));
}

}  // namespace
}  // namespace basalt::kernels
