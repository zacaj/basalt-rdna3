#pragma once

#include "basalt/kernels/ptx_compat.cuh"
#include <cuda_runtime.h>

namespace basalt::models::inkling2::attn_mma {

__device__ __forceinline__ unsigned smem_u32(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, const void* p) {
    basalt::kernels::ldsm_x2(r0, r1, smem_u32(p));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::kernels::ldsm_x4(r0, r1, r2, r3, smem_u32(p));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, const void* p) {
    basalt::kernels::ldsm_x4_t(r0, r1, r2, r3, smem_u32(p));
}
__device__ __forceinline__ void mma16816(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    basalt::kernels::mma_m16n8k16_f16_acc(c[0], c[1], c[2], c[3], a0, a1, a2, a3, b0, b1);
}
}  // namespace basalt::models::inkling2::attn_mma
