#include "basalt/kernels/ptx_compat.cuh"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/prefill/gemm16.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>

namespace basalt::prefill {

#if defined(__HIP_PLATFORM_AMD__)
namespace {

using th_v16s = short __attribute__((ext_vector_type(16)));
using th_v16h = _Float16 __attribute__((ext_vector_type(16)));
using th_f8 = float __attribute__((ext_vector_type(8)));

// Y[T, N] (+)= X[T, K] . W[N, K]^T for any N, bf16 or f16 in, FP32 out, on RDNA3's 16 x 16 x 16 WMMA: a block is 128 tokens x 128 rows
// (8 waves of 32 x 64) over K in steps of 64, the next step's global loads in flight while this one's products run.  Each output is
// one FP32 chain over K in order (the accumulator goes through every product), so a token's bits depend on nothing but K - not on T,
// the tile it falls in, or the launch around it.  That includes the block ORDER: XFAST picks which tile index runs on the grid's
// fast axis, and the launcher sets it so the larger operand's tiles are shared by consecutive blocks (read once from DRAM) while the
// smaller one re-streams per wave - the two big FN shapes were DRAM-bound on W re-reads at ~90% of peak until this (2026-12-17).
constexpr int GM_BM = 128, GM_BN = 128, GM_BK = 64, GM_LD = GM_BK + 8;
// XFAST is a template parameter, not a runtime one: a runtime select on blockIdx cost more than the swap won
// (the non-swapped shapes - compiled from the same binary - regressed up to +52% on the longest-K shape,
// 2026-12-17 s1 A/B; a select on the block indices evidently perturbed codegen for every instantiation).
// BN=64 tiles were tried and reverted the same day: removing the N=320 shape's 20% edge waste lost to the
// per-wave ILP drop (4 fragments instead of 8 cost ~17% of the issue rate - the 2 waves/SIMD ceiling is
// intra-wave-ILP-bound; any 2-CTA/CU tile split has the same problem, see plan-gemm16-amd.md step 3).
template <bool F16, bool XFAST>
__global__ void __launch_bounds__(256) gemm16_amd_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                                                          int T, int N, int K, int64_t ldy, float beta) {
#if !defined(__GFX11__)
    BASALT_HIP_BODY_UNPORTED();
#else
    __shared__ __attribute__((aligned(16))) uint16_t As[GM_BM * GM_LD];
    __shared__ __attribute__((aligned(16))) uint16_t Bs[GM_BN * GM_LD];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave & 3, wn = wave >> 2;
    const int64_t t0 = (int64_t)(XFAST ? blockIdx.x : blockIdx.y) * GM_BM;
    const int n0 = (int)(XFAST ? blockIdx.y : blockIdx.x) * GM_BN, KT = K / GM_BK;
    int4 ra[4], rb[4];
    auto gload = [&](int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 256, row = id >> 3, ch = id & 7;
            ra[i] = t0 + row < T ? *reinterpret_cast<const int4*>(X + (t0 + row) * K + kt * GM_BK + ch * 8) : make_int4(0, 0, 0, 0);
            rb[i] = n0 + row < N ? *reinterpret_cast<const int4*>(W + (int64_t) (n0 + row) * K + kt * GM_BK + ch * 8) : make_int4(0, 0, 0, 0);
        }
    };
    th_f8 acc[2][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) acc[a][b] = th_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    gload(0);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 256, row = id >> 3, ch = id & 7;
            *reinterpret_cast<int4*>(&As[row * GM_LD + ch * 8]) = ra[i];
            *reinterpret_cast<int4*>(&Bs[row * GM_LD + ch * 8]) = rb[i];
        }
        __syncthreads();
        if (kt + 1 < KT) gload(kt + 1);
#pragma unroll
        for (int kk = 0; kk < GM_BK / 16; ++kk) {
            int4 fa[2][2], fb[4][2];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    fa[a][h] = *reinterpret_cast<const int4*>(&As[(wm * 32 + a * 16 + (lane & 15)) * GM_LD + kk * 16 + h * 8]);
#pragma unroll
            for (int b = 0; b < 4; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    fb[b][h] = *reinterpret_cast<const int4*>(&Bs[(wn * 64 + b * 16 + (lane & 15)) * GM_LD + kk * 16 + h * 8]);
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int4 av[2] = {fa[a][0], fa[a][1]}, bv[2] = {fb[b][0], fb[b][1]};
                    if constexpr (F16)
                        acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(th_v16h, av), __builtin_bit_cast(th_v16h, bv), acc[a][b]);
                    else
                        acc[a][b] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(th_v16s, av), __builtin_bit_cast(th_v16s, bv), acc[a][b]);
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const int n = n0 + wn * 64 + b * 16 + (lane & 15);
            if (n >= N) continue;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t t = t0 + wm * 32 + a * 16 + 2 * i + (lane >> 4);
                if (t >= T) continue;
                float* y = Y + t * ldy + n;
                *y = beta != 0.0f ? *y + acc[a][b][i] : acc[a][b][i];
            }
        }
#endif
}
}  // namespace

bool gemm16_fits(const uint16_t* X, const uint16_t* W, int64_t T, int64_t N, int64_t K, float beta) {
    static const bool off = std::getenv("BASALT_GEMM_BLAS") != nullptr;   // hipBLASLt, for a comparison
    return !off && T > 0 && N > 0 && K % GM_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}

bool gemm16(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
            float beta, void* stream) {
    // Fast axis = the larger operand (both are 2 bytes, K cancels: N > T), so consecutive blocks share its tiles and
    // it is read once while the smaller one re-streams per wave.  Pure scheduling - the per-output K chain is
    // untouched, so the bits do not move (see the kernel comment).
    const bool is_x_fast = N > T;
    const unsigned nbx = (unsigned) ((N + GM_BN - 1) / GM_BN), nby = (unsigned) ((T + GM_BM - 1) / GM_BM);
    const dim3 grid(is_x_fast ? nby : nbx, is_x_fast ? nbx : nby);
    const cudaStream_t s = (cudaStream_t) stream;
    if (is_x_fast) {
        if (f16) gemm16_amd_kernel<true, true><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
        else gemm16_amd_kernel<false, true><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    } else {
        if (f16) gemm16_amd_kernel<true, false><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
        else gemm16_amd_kernel<false, false><<<grid, 256, 0, s>>>(X, W, Y, (int) T, (int) N, (int) K, ldy, beta);
    }
    return cudaGetLastError() == cudaSuccess;
}

#else

bool gemm16_fits(const uint16_t*, const uint16_t*, int64_t, int64_t, int64_t, float) { return false; }
bool gemm16(bool, const uint16_t*, const uint16_t*, float*, int64_t, int64_t, int64_t, int64_t, float, void*) { return false; }

#endif

bool gemm16_blocks(int ggml_type, const void* blocks, const uint16_t* X, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy, uint16_t* scratch, int64_t scratch_elems, void* stream) {
    int64_t rows = std::min<int64_t>(N, scratch_elems / K);
    if (rows < N && rows >= 128) rows -= rows % 128;   // whole tiles of the kernel
    if (rows <= 0) return false;
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, N - r0);
        basalt::kernels::dequant_f16(ggml_type, blocks, r0, n, K, scratch, stream);
        if (!gemm16_fits(X, scratch, T, n, K, 0.0f) || !gemm16(true, X, scratch, Y + r0, T, n, K, ldy, 0.0f, stream))
            return false;
    }
    return true;
}

}  // namespace basalt::prefill
