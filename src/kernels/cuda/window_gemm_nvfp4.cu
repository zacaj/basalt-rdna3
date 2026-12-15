// src/kernels/cuda/window_gemm_nvfp4.cu - the decode window products against NVFP4 matrices in planes, alone and as a
// SwiGLU pair (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/ptx_compat.cuh"
#include "window_gemm_kernels.hpp"

namespace basalt::kernels::wgemm::detail {
#if defined(__HIP_PLATFORM_AMD__)
template <int RS, int NM, int NT, int ACT_MODE = 0, bool SPLIT_K = false, bool FUSE_NORM = false>
Kernel make_nvfp4_hip_kernel() {
    Kernel k;
    k.fn = nullptr;   // the NVFP4 window GEMM is not built for AMD (its fork kernel did not carry over)
    k.threads = 128;
    k.smem = 0;
    k.rs = RS;
    k.ch = 64;
    k.nm = NM;
    return k;
}

const Kernel& nvfp4(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 0>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 0>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 0>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 2, 1, 0>(),
                        k2 = make_nvfp4_hip_kernel<16, 2, 2, 0>(),
                        k4 = make_nvfp4_hip_kernel<16, 2, 4, 0>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f16(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 1>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 1>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 1>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu_f16(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 2, 1, 1>(),
                        k2 = make_nvfp4_hip_kernel<16, 2, 2, 1>(),
                        k4 = make_nvfp4_hip_kernel<16, 2, 4, 1>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f32(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 2>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 2>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 2>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f16_splitk(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 1, true, false>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 1, true, false>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 1, true, false>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f32_splitk(int nt) {
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 2, true, false>(),
                        k2 = make_nvfp4_hip_kernel<16, 1, 2, 2, true, false>(),
                        k4 = make_nvfp4_hip_kernel<16, 1, 4, 2, true, false>();
    return nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_f16_splitk_norm(int nt) {
    (void) nt;
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 1, true, true>();
    return k1;
}

const Kernel& nvfp4_f32_splitk_norm(int nt) {
    (void) nt;
    static const Kernel k1 = make_nvfp4_hip_kernel<16, 1, 1, 2, true, true>();
    return k1;
}
#else
namespace {
constexpr int F = (int) Format::Nvfp4, CH = 256, ST = 4, MW = 1;
}

// the planning kernels: their rows and residency set a call's slices; every window runs the wide kernels below
const Kernel& nvfp4() {
    static const Kernel k = make_kernel<F, 64, 1, CH, ST, 1, MW>();
    return k;
}

const Kernel& nvfp4_swiglu() {
    static const Kernel k = make_kernel<F, 32, 2, CH, ST, 1, MW>();
    return k;
}

// Each warp loads activations for two row tiles and uses the same weight fragments across up to
// 32 columns. Wider windows use two warps per row tile. Each sum keeps its original K order.
constexpr int RS_W = 128, MW_W = 2, RS_WG = 64;
const Kernel& nvfp4_wide(int nt) {
    static const Kernel k1 = make_kernel<F, RS_W, 1, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 1, CH, ST, 2, MW_W, 1, true>(),
                        k4 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 1, true>(),
                        k8 = make_kernel<F, RS_W, 1, CH, ST, 4, MW_W, 2, true>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& nvfp4_swiglu_wide(int nt, int64_t rows, int64_t K) {
    // On this wide projection, give each warp one tile through 16 columns. Four gate and four up
    // warps share a 64-row block. The planning kernel still sets the K slices for every width.
    if (nt <= 2 && rows == 19968 && K == 6656) {
        static const Kernel short1 = make_kernel<F, RS_WG, 2, CH, ST, 1, 1, 1, true>(),
                            short2 = make_kernel<F, RS_WG, 2, CH, ST, 2, 1, 1, true>();
        return nt == 1 ? short1 : short2;
    }
    // A 128-row block pairs gate and up tiles in each warp. At 17..32 columns one pair per warp
    // keeps eight warps working on the line. The other paired widths use two pairs per warp.
    constexpr int pair_tiles = 4, pair_stages = 2;
    static const Kernel k1 = make_kernel<F, RS_WG, 2, CH, ST, 1, MW_W, 1, true>(),
                        k2 = make_kernel<F, RS_W, 2, CH, pair_stages, 2, pair_tiles, 1, true>(),
                        k4 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, 2, 1, true>(),
                        k8 = make_kernel<F, RS_W, 2, CH, pair_stages, 4, pair_tiles, 2, true>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}
#endif

}  // namespace basalt::kernels::wgemm::detail
