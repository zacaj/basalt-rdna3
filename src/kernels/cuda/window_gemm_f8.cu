// src/kernels/cuda/window_gemm_f8.cu - the decode window products against FP8 E4M3 (window_gemm_sliced.cuh), BF16 and Q8
// matrices (window_gemm.cuh).
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/ptx_compat.cuh"
#include "window_gemm_kernels.hpp"
#include "window_gemm_sliced.cuh"
#include "window_gemm_gfx11.cuh"

namespace basalt::kernels::wgemm::detail {
namespace {
constexpr int RS = 64, CH = 128, ST = 4, MW = 1;
#if defined(__HIP_PLATFORM_AMD__)
// BF16's four stages are exactly 64 KiB of dynamic shared memory; with the kernel's static shared variables that is past gfx1100's 64 KiB LDS and the
// launch fails ("invalid argument").  Three stages change only the copy / compute overlap, not the sums.
constexpr int ST_BF16 = 3;
#else
constexpr int ST_BF16 = ST;
#endif
}

template <int KW, int NT> Kernel make_sliced() {
    // the stages change only the overlap, never the sums: two where few wide blocks stream short slices
    constexpr int KB = 1, SST = KW == 8 && NT <= 2 ? 2 : 1;
    using SC = SlicedCfg<KW, KB, NT, SST>;
    Kernel k;
    k.fn = wgemm_sliced_kernel<KW, KB, NT, SST>;
    k.threads = SC::kThreads;
    k.smem = SC::kSmem;
    k.rs = 16;
    k.ch = SC::kGroupK;
    return k;
}

const Kernel& f8(int kw, int nt) {
    static const Kernel k[3][4] = {{make_sliced<2, 1>(), make_sliced<2, 2>(), make_sliced<2, 4>(), make_sliced<2, 8>()},
                                   {make_sliced<4, 1>(), make_sliced<4, 2>(), make_sliced<4, 4>(), make_sliced<4, 8>()},
                                   {make_sliced<8, 1>(), make_sliced<8, 2>(), make_sliced<8, 4>(), make_sliced<8, 8>()}};
    return k[kw > 4 ? 2 : kw > 2 ? 1 : 0][nt > 4 ? 3 : nt > 2 ? 2 : nt > 1 ? 1 : 0];
}

const Kernel& bf16(int nt) {
    constexpr int B = (int) Format::Bf16;
    static const Kernel k1 = make_kernel<B, RS, 1, CH, ST_BF16, 1, MW>(), k2 = make_kernel<B, RS, 1, CH, ST_BF16, 2, MW>(),
                        k4 = make_kernel<B, RS, 1, CH, ST_BF16, 2, MW, 2>(), k8 = make_kernel<B, RS, 1, CH, ST_BF16, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

const Kernel& q8(int nt) {
    constexpr int Q = (int) Format::Q8;
    static const Kernel k1 = make_kernel<Q, RS, 1, CH, ST, 1, MW>(), k2 = make_kernel<Q, RS, 1, CH, ST, 2, MW>(),
                        k4 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 2>(), k8 = make_kernel<Q, RS, 1, CH, ST, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

// gate and up in one block: two matrices a stage, so two stages (four would pass gfx1100's 64 KiB LDS)
const Kernel& q8_swiglu(int nt) {
    constexpr int Q = (int) Format::Q8, ST2 = 2;
    static const Kernel k1 = make_kernel<Q, RS, 2, CH, ST2, 1, MW>(), k2 = make_kernel<Q, RS, 2, CH, ST2, 2, MW>(),
                        k4 = make_kernel<Q, RS, 2, CH, ST2, 2, MW, 2>(), k8 = make_kernel<Q, RS, 2, CH, ST2, 2, MW, 4>();
    return nt > 4 ? k8 : nt > 2 ? k4 : nt > 1 ? k2 : k1;
}

#if defined(BASALT_HIP)
const Kernel& gfx11(Format f, int nm, int nt) {
    constexpr int Q = (int) Format::Q8, B = (int) Format::Bf16;
    static const Kernel q[3] = {make_gfx11<Q, 1, 1>(), make_gfx11<Q, 1, 2>(), make_gfx11<Q, 1, 4>()};
    static const Kernel g[3] = {make_gfx11<Q, 2, 1>(), make_gfx11<Q, 2, 2>(), make_gfx11<Q, 2, 4>()};
    static const Kernel b[3] = {make_gfx11<B, 1, 1>(), make_gfx11<B, 1, 2>(), make_gfx11<B, 1, 4>()};
    const int i = nt > 4 ? 2 : nt > 2 ? 1 : 0;   // nt: 8-column tiles
    return f == Format::Bf16 ? b[i] : nm == 2 ? g[i] : q[i];
}
#endif

}  // namespace basalt::kernels::wgemm::detail
