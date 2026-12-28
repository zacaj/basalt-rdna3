#include "basalt/kernels/ptx_compat.cuh"
#include <vector>
// src/prefill/gemm.cu - see include/basalt/prefill/gemm.hpp.
#include "basalt/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/prefill/gemm16.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>


#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"


namespace basalt::prefill {
namespace {

void ck(cublasStatus_t s, const char* what) {
    if (s != CUBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: cuBLAS status %d", what, (int) s);
        std::exit(1);
    }
}




// ---------------------------------------------------------------- thin products
// Y[T, N] = X[T, K] . W[N, K]^T for N <= kThinMaxN (a GDN gate pair, a router, a one-row gate): one kernel of our own
// instead of cuBLAS, whose first launch of each shape's kernel costs milliseconds of host heuristics and a lazy module
// load inside the first prompt.  A block takes 64 tokens x 64 rows of W over the whole K in steps of 64 (cp.async, three
// stages), each warp 32 tokens x 32 rows on m16n8k16 (FP32 accumulate); W rows past N and tokens past T read zeros.
// The sum order depends on nothing but K, so every card gives the same bits.
constexpr int TH_BM = 64, TH_BN = 64, TH_BK = 64, TH_ST = 3;
constexpr int TH_SMEM = TH_ST * (TH_BM + TH_BN) * TH_BK * 2;
__device__ __forceinline__ int th_at(int row, int ch) { return row * TH_BK + ((ch ^ (row & 7)) << 3); }
__device__ __forceinline__ void th_cp16(void* smem, const void* gmem, bool valid) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    ::basalt::kernels::cp_async<16, true>(sa, gmem, valid ? 16 : 0);
}
__device__ __forceinline__ void th_ldsm4(uint32_t (&r)[4], const void* smem) {
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    ::basalt::kernels::ldsm_x4(r[0], r[1], r[2], r[3], sa);
}
template <bool F16>
__device__ __forceinline__ void th_mma(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    if constexpr (F16)
        ::basalt::kernels::mma_m16n8k16_f16_acc(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
    else
        ::basalt::kernels::mma_m16n8k16_bf16_acc(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b0, b1);
}
// up to three weight matrices over the same X in one launch: segment s covers x-tiles [tile0[s], tile0[s + 1])
struct ThinSegs {
    const uint16_t* W[3];
    float* Y[3];
    int N[3], tile0[4];
    int64_t ldy[3];
    int n;
};
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                   int T, int K, float beta) {
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    extern __shared__ __align__(16) uint16_t th_smem[];
    uint16_t* As = th_smem;
    uint16_t* Bs = th_smem + TH_ST * TH_BM * TH_BK;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    auto load = [&](int st, int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = t0 + row < T;
            th_cp16(As + st * TH_BM * TH_BK + th_at(row, ch), X + (ok ? (t0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            const bool ok = n0 + row < N;
            th_cp16(Bs + st * TH_BN * TH_BK + th_at(row, ch), W + (ok ? (int64_t) (n0 + row) * K : 0) + kt * TH_BK + ch * 8, ok);
        }
        ::basalt::kernels::cp_async_commit();
    };
    const int wm = warp >> 1, wn = warp & 1;   // the warp's 32 tokens and 32 rows of the block
    float acc[2][4][4] = {};
#pragma unroll
    for (int s = 0; s < TH_ST - 1; ++s) {
        if (s < KT) load(s, s);
        else ::basalt::kernels::cp_async_commit();
    }
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        ::basalt::kernels::cp_async_wait<TH_ST - 2>();
        __syncthreads();
        if (kt + TH_ST - 1 < KT) load((kt + TH_ST - 1) % TH_ST, kt + TH_ST - 1);
        else ::basalt::kernels::cp_async_commit();
        const uint16_t* a_s = As + (kt % TH_ST) * TH_BM * TH_BK;
        const uint16_t* b_s = Bs + (kt % TH_ST) * TH_BN * TH_BK;
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            uint32_t a[2][4], b[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) th_ldsm4(a[mt], a_s + th_at(wm * 32 + mt * 16 + (lane & 15), kk * 2 + (lane >> 4)));
#pragma unroll
            for (int nb = 0; nb < 2; ++nb)
                th_ldsm4(b[nb], b_s + th_at(wn * 32 + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk * 2 + ((lane >> 3) & 1)));
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
                    th_mma<F16>(acc[mt][nt], a[mt], b[nt >> 1][(nt & 1) * 2], b[nt >> 1][(nt & 1) * 2 + 1]);
        }
    }
    const int g = lane >> 2, q = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int rh = 0; rh < 2; ++rh) {
            const int64_t t = t0 + wm * 32 + mt * 16 + rh * 8 + g;
            if (t >= T) continue;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int e = 0; e < 2; ++e) {
                    const int n = n0 + wn * 32 + nt * 8 + 2 * q + e;
                    if (n >= N) continue;
                    float* y = Y + t * ldy + n;
                    *y = beta != 0.0f ? *y + acc[mt][nt][rh * 2 + e] : acc[mt][nt][rh * 2 + e];
                }
        }
}

#if defined(__HIP_PLATFORM_AMD__)
// RDNA3's form: the 64 x 64 block of 64-deep K steps on native 16 x 16 x 16 WMMA, a wave 32 tokens x 32 rows.  Operand A holds token
// l & 15's 16 values in lane l, B weight row l & 15's; the accumulator's lane l holds column l & 15 (the row of W) and register i the
// token 2 i + (l >> 4).  Each 16-deep product starts from zero and is added to the running sum (as the emulated m16n8k16 does), so
// the bits equal the emulation's.  The next step's global loads are in flight while this one's products run.
using th_v16s = short __attribute__((ext_vector_type(16)));
using th_v16h = _Float16 __attribute__((ext_vector_type(16)));
using th_f8 = float __attribute__((ext_vector_type(8)));
constexpr int TH_LD = TH_BK + 8;   // a row in shared memory, in 16-bit values (144 B: 16-byte aligned, off the 128-byte bank period)
template <bool F16>
__global__ void __launch_bounds__(128) thin_kernel_amd(const uint16_t* __restrict__ X, const __grid_constant__ ThinSegs sg,
                                                       int T, int K, float beta) {
#if !defined(__GFX11__)
    BASALT_HIP_BODY_UNPORTED();
#else
    int seg = 0;
    while (seg + 1 < sg.n && (int) blockIdx.x >= sg.tile0[seg + 1]) ++seg;
    const uint16_t* __restrict__ W = sg.W[seg];
    float* __restrict__ Y = sg.Y[seg];
    const int N = sg.N[seg];
    const int64_t ldy = sg.ldy[seg];
    __shared__ __attribute__((aligned(16))) uint16_t As[TH_BM * TH_LD];
    __shared__ __attribute__((aligned(16))) uint16_t Bs[TH_BN * TH_LD];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 1, wn = warp & 1;
    const int64_t t0 = (int64_t) blockIdx.y * TH_BM;
    const int n0 = ((int) blockIdx.x - sg.tile0[seg]) * TH_BN, KT = K / TH_BK;
    int4 ra[4], rb[4];
    auto gload = [&](int kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            ra[i] = t0 + row < T ? *reinterpret_cast<const int4*>(X + (t0 + row) * K + kt * TH_BK + ch * 8) : make_int4(0, 0, 0, 0);
            rb[i] = n0 + row < N ? *reinterpret_cast<const int4*>(W + (int64_t) (n0 + row) * K + kt * TH_BK + ch * 8) : make_int4(0, 0, 0, 0);
        }
    };
    float acc[2][2][8];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b)
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[a][b][i] = 0.0f;
    gload(0);
#pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int id = tid + i * 128, row = id >> 3, ch = id & 7;
            *reinterpret_cast<int4*>(&As[row * TH_LD + ch * 8]) = ra[i];
            *reinterpret_cast<int4*>(&Bs[row * TH_LD + ch * 8]) = rb[i];
        }
        __syncthreads();
        if (kt + 1 < KT) gload(kt + 1);
#pragma unroll
        for (int kk = 0; kk < TH_BK / 16; ++kk) {
            int4 fa[2][2], fb[2][2];
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    fa[a][h] = *reinterpret_cast<const int4*>(&As[(wm * 32 + a * 16 + (lane & 15)) * TH_LD + kk * 16 + h * 8]);
#pragma unroll
            for (int b = 0; b < 2; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h)
                    fb[b][h] = *reinterpret_cast<const int4*>(&Bs[(wn * 32 + b * 16 + (lane & 15)) * TH_LD + kk * 16 + h * 8]);
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    const int4 av[2] = {fa[a][0], fa[a][1]}, bv[2] = {fb[b][0], fb[b][1]};
                    th_f8 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if constexpr (F16)
                        z = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(th_v16h, av), __builtin_bit_cast(th_v16h, bv), z);
                    else
                        z = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(th_v16s, av), __builtin_bit_cast(th_v16s, bv), z);
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[a][b][i] += z[i];
                }
        }
        __syncthreads();
    }
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const int n = n0 + wn * 32 + b * 16 + (lane & 15);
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
#endif
constexpr int64_t kThinMaxN = 256;
// the thin kernel's operands: K a whole number of steps, 16-byte aligned rows
bool thin_fits(const uint16_t* X, const uint16_t* W, int64_t N, int64_t K, float beta) {
    return N <= kThinMaxN && K % TH_BK == 0 && ((uintptr_t) X & 15) == 0 && ((uintptr_t) W & 15) == 0 &&
           (beta == 0.0f || beta == 1.0f);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s);
void thin(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
          float beta, cudaStream_t s) {
    ThinSegs sg{};
    sg.n = 1; sg.W[0] = W; sg.Y[0] = Y; sg.N[0] = (int) N; sg.ldy[0] = ldy; sg.tile0[0] = 0;
    thin_launch(f16, X, sg, T, K, beta, s);
}
void thin_launch(bool f16, const uint16_t* X, ThinSegs& sg, int64_t T, int64_t K, float beta, cudaStream_t s) {
    int tiles = 0;
    for (int i = 0; i < sg.n; ++i) { sg.tile0[i] = tiles; tiles += (sg.N[i] + TH_BN - 1) / TH_BN; }
    sg.tile0[sg.n] = tiles;
    const dim3 grid((unsigned) tiles, (unsigned) ((T + TH_BM - 1) / TH_BM));
#if defined(__HIP_PLATFORM_AMD__)
    static const bool emulated = std::getenv("BASALT_THIN_EMU") != nullptr;   // the m16n8k16 emulation, for a bit-compare
    if (!emulated) {
        if (f16) thin_kernel_amd<true><<<grid, 128, 0, s>>>(X, sg, (int) T, (int) K, beta);
        else thin_kernel_amd<false><<<grid, 128, 0, s>>>(X, sg, (int) T, (int) K, beta);
    } else
#endif
    if (f16) thin_kernel<true><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    else thin_kernel<false><<<grid, 128, TH_SMEM, s>>>(X, sg, (int) T, (int) K, beta);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin product: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}


// One handle made ahead of time per device, taken by the first Gemm that starts there.
cublasHandle_t g_prepared[16] = {};

// A token's output must not depend on how many rows share its launch (#132).  cuBLAS picks the kernel, its tiles and
// its K split from the whole problem shape, T included, so the same token row got different bits from a 37-row chunk
// than from a 512-row one.  One algorithm is therefore chosen per weight shape (types, N, K, ldy) at the width a full
// window is read with, with split-K 1 so the K reduction stays one pass, and every width of that shape runs it through
// cublasLt.  Some split-K 1 kernels still give a row other bits at another width, so the pick is the heuristic's first
// candidate that gives a row the same bits at every probed width up to that window, tested once on random data; when
// none does, or the card has no room for the test, the heuristic's first runs and says so.  A shape with no candidate
// valid at every probed width takes cublasGemmEx at every width instead:
// never one width the pinned algorithm and another the heuristic.  A width the probe did not cover can still reject the
// algorithm at run time; that width alone falls back to cublasGemmEx and says so once per shape, because its bits can
// then differ from a pinned width's.  The plan is shared by every stage's Gemm, so a peer prompt stage that
// --diag-main-card-bits asks to match the main card runs it too, at every width.
constexpr int64_t PIN_T = 512;
const int64_t PIN_PROBE[] = {1, 7, 37, 64, 128, 300, 511, PIN_T, 700, 1024, 2048, 4096};

struct PinnedWidth {
    cublasLtMatrixLayout_t b = nullptr;
    cublasLtMatrixLayout_t c = nullptr;
    bool ok = false;
    size_t need_ws = 0;
};

struct Pinned {
    bool tried = false;
    bool ok = false;                  // an algorithm valid at every probed width, split-K 1
    size_t need_ws = 0;               // the workspace that algorithm asks for
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr;   // W: K x N
    cublasLtMatmulAlgo_t algo{};
    bool warned = false;              // a width rejected the pinned algorithm and took cublasGemmEx: said once
    std::map<std::pair<int, int64_t>, PinnedWidth> bc;   // (device, T) -> (X, Y, algo_check)
};

std::mutex g_pin_mu;
std::map<std::tuple<int, int64_t, int64_t, int64_t>, Pinned> g_pinned;
cublasLtHandle_t g_pin_lt = nullptr;   // made on the main card (CUDA 0): the heuristic runs there

// Values in [-1, 1) from a hash of the index, for the same-bits test.
__global__ void pin_fill_kernel(uint16_t* p, int64_t n, uint32_t seed, bool f16) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t) i * 0x9E3779B1u ^ seed;
        h ^= h >> 16;
        h *= 0x7FEB352Du;
        h ^= h >> 15;
        h *= 0x846CA68Bu;
        h ^= h >> 16;
        const float v = (float) (h >> 8) * (1.0f / 8388608.0f) - 1.0f;
        p[i] = f16 ? __half_as_ushort(__float2half_rn(v)) : __bfloat16_as_ushort(__float2bfloat16_rn(v));
    }
}

// Sets *differ when one of the rows x n floats (row stride ld) of a has other bits than b's.
__global__ void pin_differ_kernel(const float* a, const float* b, int64_t n, int64_t rows, int64_t ld, int* differ) {
    for (int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x; i < n * rows; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / n, c = i - r * n;
        if (__float_as_uint(a[r * ld + c]) != __float_as_uint(b[r * ld + c])) {
            atomicExch(differ, 1);
            return;
        }
    }
}

// The algorithm is valid at every probed width of the shape.
bool valid_at_probed_widths(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, const cublasLtMatmulAlgo_t& algo,
                            cudaDataType_t dt, int64_t N, int64_t K, int64_t ldy) {
    for (int64_t t : PIN_PROBE) {
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        cublasLtMatmulHeuristicResult_t chk{};
        const bool ok = cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmulAlgoCheck(g_pin_lt, op, a, bt, ct, ct, &algo, &chk) == CUBLAS_STATUS_SUCCESS;
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
        if (!ok) return false;
    }
    return true;
}

// Every row of a launch at each probed width below PIN_T has the bits it has in a PIN_T-row launch, its window shifted
// so a row's place in the launch moves too.
// Widths above PIN_T are checked for validity only, as the test's buffers are PIN_T rows.
bool same_bits(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a, const cublasLtMatmulAlgo_t& algo, cudaDataType_t dt,
               int64_t N, int64_t K, int64_t ldy, const uint16_t* W, const uint16_t* X, float* Y0, float* Y1, void* ws,
               size_t ws_bytes, int* differ, cudaStream_t s) {
    const float alpha = 1.0f, beta = 0.0f;
    auto run = [&](int64_t t, const uint16_t* x, float* y) {
        cublasLtMatrixLayout_t bt = nullptr, ct = nullptr;
        const bool ok = cublasLtMatrixLayoutCreate(&bt, dt, (uint64_t) K, (uint64_t) t, K) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatrixLayoutCreate(&ct, CUDA_R_32F, (uint64_t) N, (uint64_t) t, ldy) == CUBLAS_STATUS_SUCCESS &&
                        cublasLtMatmul(g_pin_lt, op, &alpha, W, a, x, bt, &beta, y, ct, y, ct, &algo, ws, ws_bytes, s) ==
                            CUBLAS_STATUS_SUCCESS;
        if (bt != nullptr) cublasLtMatrixLayoutDestroy(bt);
        if (ct != nullptr) cublasLtMatrixLayoutDestroy(ct);
        return ok;
    };
    if (!run(PIN_T, X, Y0) || cudaMemsetAsync(differ, 0, sizeof(int), s) != cudaSuccess) return false;
    for (int64_t t : PIN_PROBE) {
        if (t >= PIN_T) break;
        const int64_t r0 = PIN_T - t >= 8 ? 8 : 0;
        if (!run(t, X + r0 * K, Y1)) return false;
        pin_differ_kernel<<<256, 256, 0, s>>>(Y0 + r0 * ldy, Y1, N, t, ldy, differ);
    }
    int h = 1;
    return cudaMemcpyAsync(&h, differ, sizeof h, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
           cudaStreamSynchronize(s) == cudaSuccess && h == 0;
}

// The index of the first candidate that passes same_bits on random data, -1 when none does, -2 when the card has no
// room for the test.
int first_same_bits(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t a,
                    const cublasLtMatmulHeuristicResult_t* cands, int count, cudaDataType_t dt, int64_t N, int64_t K,
                    int64_t ldy) {
    auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    size_t ws = 0;
    for (int i = 0; i < count; ++i) ws = std::max(ws, cands[i].workspaceSize);
    const size_t wb = up((size_t) N * K * 2), xb = up((size_t) PIN_T * K * 2), yb = up((size_t) PIN_T * ldy * 4);
    uint8_t* mem = nullptr;
    cudaStream_t s = nullptr;
    if (cudaMalloc((void**) &mem, wb + xb + 2 * yb + 256 + up(ws)) != cudaSuccess) {
        (void) cudaGetLastError();
        return -2;
    }
    int found = -2;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess) {
        uint16_t* W = (uint16_t*) mem;
        uint16_t* X = (uint16_t*) (mem + wb);
        float* Y0 = (float*) (mem + wb + xb);
        float* Y1 = (float*) (mem + wb + xb + yb);
        int* differ = (int*) (mem + wb + xb + 2 * yb);
        void* wsp = ws > 0 ? mem + wb + xb + 2 * yb + 256 : nullptr;
        const bool f16 = dt == CUDA_R_16F;
        pin_fill_kernel<<<256, 256, 0, s>>>(W, N * K, 0x5EEDu, f16);
        pin_fill_kernel<<<256, 256, 0, s>>>(X, PIN_T * K, 0xC0FFEEu, f16);
        found = -1;
        for (int i = 0; i < count && found == -1; i++)
            if (same_bits(op, a, cands[i].algo, dt, N, K, ldy, W, X, Y0, Y1, wsp, ws, differ, s)) found = i;
        cudaStreamSynchronize(s);
        cudaStreamDestroy(s);
    }
    cudaFree(mem);
    (void) cudaGetLastError();
    return found;
}

Pinned& pinned(int type, int64_t N, int64_t K, int64_t ldy, size_t ws) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    Pinned& p = g_pinned[std::make_tuple(type, N, K, ldy)];
    if (p.tried) return p;
    p.tried = true;
    int cur = 0;
    cudaGetDevice(&cur);
    cudaSetDevice(0);                       // the heuristic of the card that must define the bits
    if (g_pin_lt == nullptr && cublasLtCreate(&g_pin_lt) != CUBLAS_STATUS_SUCCESS) g_pin_lt = nullptr;
    const cudaDataType_t dt = (cudaDataType_t) type;
    const cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    bool ok = g_pin_lt != nullptr &&
              cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb) == CUBLAS_STATUS_SUCCESS &&
              cublasLtMatrixLayoutCreate(&p.a, dt, (uint64_t) K, (uint64_t) N, K) == CUBLAS_STATUS_SUCCESS;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    ok = ok && cublasLtMatrixLayoutCreate(&b, dt, (uint64_t) K, (uint64_t) PIN_T, K) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) PIN_T, ldy) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS &&
         cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws) ==
             CUBLAS_STATUS_SUCCESS;
    cublasLtMatmulHeuristicResult_t rs[16]{};
    int got = 0;
    if (ok) ok = cublasLtMatmulAlgoGetHeuristic(g_pin_lt, p.op, p.a, b, c, c, pref, 16, rs, &got) == CUBLAS_STATUS_SUCCESS;
    // Compact valid candidates in heuristic order. NVCC 13.0 crashes compiling a vector of these results.
    int count = 0;
    for (int i = 0; ok && i < got; i++) {
        int sp = 0;
        size_t ret = 0;
        if (rs[i].state == CUBLAS_STATUS_SUCCESS && rs[i].workspaceSize <= ws &&
            cublasLtMatmulAlgoConfigGetAttribute(&rs[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof sp, &ret) ==
                CUBLAS_STATUS_SUCCESS &&
            sp == 1 && valid_at_probed_widths(p.op, p.a, rs[i].algo, dt, N, K, ldy))
            rs[count++] = rs[i];
    }
    if (pref != nullptr) cublasLtMatmulPreferenceDestroy(pref);
    if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
    if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
    ok = ok && count > 0;              // none: every width takes cublasGemmEx
    if (ok) {
        const int same = first_same_bits(p.op, p.a, rs, count, dt, N, K, ldy);
        if (same == -1)
            basalt::log::warn("basalt", "prefill gemm: no algorithm gives a %lld x %lld product's rows the same bits at "
                                        "every window width: the heuristic's first runs",
                              (long long) N, (long long) K);
        else if (same == -2)
            basalt::log::warn("basalt", "prefill gemm: no room to test a %lld x %lld product's algorithms for the same bits "
                                        "at every window width: the heuristic's first runs",
                              (long long) N, (long long) K);
        const cublasLtMatmulHeuristicResult_t& pick = rs[same > 0 ? same : 0];
        p.algo = pick.algo;
        p.need_ws = pick.workspaceSize;
    }
    p.ok = ok;
    if (!ok)
        basalt::log::warn("basalt", "prefill gemm: no one algorithm for a %lld x %lld product at every window width: "
                                    "cublasGemmEx runs every width (a chunk's bits may depend on its width)",
                           (long long) N, (long long) K);
    cudaSetDevice(cur);
    (void) cudaGetLastError();
    return p;
}

// (X, Y) layouts and algo check of one (device, width) of a shape, made once.
PinnedWidth pinned_layouts(Pinned& p, cublasLtHandle_t lt, int device, int type, int64_t N, int64_t K, int64_t T,
                           int64_t ldy) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    const auto key = std::make_pair(device, T);
    if (const auto it = p.bc.find(key); it != p.bc.end()) return it->second;
    cublasLtMatrixLayout_t b = nullptr, c = nullptr;
    if (cublasLtMatrixLayoutCreate(&b, (cudaDataType_t) type, (uint64_t) K, (uint64_t) T, K) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c, CUDA_R_32F, (uint64_t) N, (uint64_t) T, ldy) != CUBLAS_STATUS_SUCCESS) {
        if (b != nullptr) cublasLtMatrixLayoutDestroy(b);
        if (c != nullptr) cublasLtMatrixLayoutDestroy(c);
        return {};
    }
    cublasLtMatmulHeuristicResult_t chk{};
    const bool ok = cublasLtMatmulAlgoCheck(lt, p.op, p.a, b, c, c, &p.algo, &chk) == CUBLAS_STATUS_SUCCESS &&
                    chk.state == CUBLAS_STATUS_SUCCESS;
    return p.bc.emplace(key, PinnedWidth{b, c, ok, ok ? chk.workspaceSize : 0}).first->second;
}

// The pinned algorithm was valid at every probed width but not at this one: cublasGemmEx runs the chunk, so its bits can
// differ from a pinned width's.  Warn once per shape instead of leaving the mixed case silent.
void warn_width_fallback(Pinned& p, int64_t T, int64_t N, int64_t K) {
    std::lock_guard<std::mutex> lk(g_pin_mu);
    if (p.warned) return;
    p.warned = true;
    basalt::log::warn("basalt", "prefill gemm: the pinned algorithm is not valid at a %lld-row chunk of a %lld x %lld "
                                "product: that width takes cublasGemmEx, so its bits may differ from a pinned width's",
                     (long long) T, (long long) N, (long long) K);
}

}  // namespace

bool DenseGemm::prepare_device(std::string& err, void*& fresh) {
    fresh = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 16 || g_prepared[dev] != nullptr) return true;
    if (const cublasStatus_t s = cublasCreate(&g_prepared[dev]); s != CUBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    {
        cudaFuncAttributes fa;
        (void) cudaFuncGetAttributes(&fa, thin_kernel<false>);
        (void) cudaGetLastError();
    }
    fresh = g_prepared[dev];
    return true;
}

// A setup call whose failure the engine survives (the handle keeps its defaults), but says so.
void DenseGemm::note(int status, const char* what) {
    if (status != CUBLAS_STATUS_SUCCESS) basalt::log::warn("basalt", "prefill gemm: %s: cuBLAS status %d (continuing)", what, status);
}

DenseGemm::~DenseGemm() {
    const core::OnDevice od(device_);
    if (handle_) cublasDestroy((cublasHandle_t) handle_);
    if (lt_) cublasLtDestroy((cublasLtHandle_t) lt_);
    if (!external_) {
        if (scratch_) cudaFree(scratch_);
        if (workspace_) cudaFree(workspace_);
    }
}

bool DenseGemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    cublasHandle_t h = nullptr;
    int dev = 0;
    cudaGetDevice(&dev);
    device_ = dev;
    if (dev >= 0 && dev < 16 && g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    // the workspace after the stream: cublasSetStream resets a handle to the default pool, which this model's start
    // shrinks (ModelAdapter::blas_own_workspaces)
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    note(cublasSetWorkspace(h, workspace_, ws_bytes), "cublasSetWorkspace");
    // the main card's pinned algorithm runs through this handle; a peer takes it under --diag-main-card-bits
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    return true;
}

void DenseGemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    cublasSetWorkspace((cublasHandle_t) handle_, workspace_, ws_bytes);
}

bool DenseGemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    // every failure names the call and the real status, so "no VRAM" can be told from a broken install
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) device_ = dev;
    cublasHandle_t h = nullptr;
    if (const cublasStatus_t s = cublasCreate(&h); s != CUBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: cublasCreate: cuBLAS status " + std::to_string((int) s);
        return false;
    }
    handle_ = h;
    stream_ = stream;
    note(cublasSetStream(h, (cudaStream_t) stream), "cublasSetStream");
    // A fixed workspace so the handle never allocates on the way (and graphs could capture it later), set after the
    // stream (cublasSetStream resets a handle to the default pool, see init_external).
    const size_t ws = 32u << 20;
    if (const cudaError_t e = cudaMalloc(&workspace_, ws); e != cudaSuccess) {
        err = std::string("prefill gemm: workspace of 32 MiB: ") + cudaGetErrorString(e);
        return false;
    }
    note(cublasSetWorkspace(h, workspace_, ws), "cublasSetWorkspace");
    ws_bytes_ = ws;
    note(cublasLtCreate((cublasLtHandle_t*) &lt_), "cublasLtCreate");
    note(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH), "cublasSetMathMode");
    if (scratch_elems > 0) {
        if (const cudaError_t e = cudaMalloc((void**) &scratch_, (size_t) scratch_elems * 2); e != cudaSuccess) {
            err = "prefill gemm: dequant scratch of " + std::to_string(scratch_elems * 2 >> 20) + " MiB: " +
                  cudaGetErrorString(e);
            return false;
        }
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void DenseGemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16BF, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx");
}

void DenseGemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                   float beta, const char* what) {
    if ((type == CUDA_R_16BF || type == CUDA_R_16F) && thin_fits(X, W, N, K, beta)) {
        thin(type == CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, (cudaStream_t) stream_);
        return;
    }
    if (std::getenv("BASALT_GEMM_TRACE") != nullptr)
        std::fprintf(stderr, "GT type %d T %lld N %lld K %lld ldy %lld beta %g\n", type, (long long) T, (long long) N, (long long) K, (long long) ldy, (double) beta);
#if defined(__HIP_PLATFORM_AMD__)
    if ((type == CUDA_R_16BF || type == CUDA_R_16F) && gemm16_fits(X, W, T, N, K, beta)) {
        ck(gemm16(type == CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, stream_) ? CUBLAS_STATUS_SUCCESS : HIPBLAS_STATUS_EXECUTION_FAILED,
           "gemm16");
        return;
    }
#endif
    const float alpha = 1.0f;
    if (lt_ != nullptr && (device_ == 0 || basalt::core::diagnostics().main_card_bits)) {
        // The shape's one algorithm, whatever this launch's width (#132).  A peer stage keeps its own cuBLAS choice
        // unless the diagnostic asks it to read with the main card's bits, as before.
        Pinned& p = pinned(type, N, K, ldy, ws_bytes_);
        if (p.ok && p.need_ws <= ws_bytes_) {
            const PinnedWidth w = pinned_layouts(p, (cublasLtHandle_t) lt_, device_, type, N, K, T, ldy);
            if (w.b != nullptr && w.ok && w.need_ws <= ws_bytes_) {
                ck(cublasLtMatmul((cublasLtHandle_t) lt_, p.op, &alpha, W, p.a, X, w.b, &beta, Y, w.c, Y, w.c,
                                  &p.algo, workspace_, ws_bytes_, (cudaStream_t) stream_),
                   "cublasLtMatmul");
                return;
            }
            warn_width_fallback(p, T, N, K);
        }
    }
    // Column-major view: Y^T[N, T] = W[N, K] (stored K x N col-major, transposed) . X^T[K, T].
    ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                    (cudaDataType_t) type, (int) K, X, (cudaDataType_t) type, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
       what);
}

void DenseGemm::i8_multi(const uint16_t* X, int x_type, int64_t T, int64_t K, const I8Out* outs, int n, prefill::i8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    if (prefill::i8::plane_bytes(T, K) > i8_act_bytes_) {
        basalt::log::error("basalt", "prefill i8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    if (X != nullptr)
        prefill::i8::quantize(X, x_type == 1 ? prefill::i8::In::F16 : prefill::i8::In::BF16, T, K, K, i8_act_, stream_);
    prefill::i8::Segment seg[prefill::i8::kMaxSegments];
    for (int i = 0; i < n; ++i)
        seg[i] = {outs[i].codes, outs[i].N, outs[i].Y, outs[i].ldy > 0 ? outs[i].ldy : outs[i].N, (const float*) outs[i].scales};
    // the dequantization scratch is free between products: a split-K product's int32 sums
    prefill::i8::gemm_segmented(seg, n, K, i8_act_, T, epi, stream_, scratch_, (size_t) scratch_elems_ * sizeof(uint16_t));
}

void DenseGemm::bind_i8(void* plane, size_t bytes) {
    i8_act_ = plane;
    i8_act_bytes_ = bytes;
}

void DenseGemm::i8(const uint16_t* X, int x_type, const void* codes, const void* scales, float* Y, int64_t T, int64_t N, int64_t K,
              int64_t ldy, float beta) {
    const I8Out o{codes, scales, N, Y, ldy};
    i8_multi(X, x_type, T, K, &o, 1, beta != 0.0f ? prefill::i8::Epilogue::Add : prefill::i8::Epilogue::Store);
}

bool DenseGemm::thin_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K) {
    if (n < 1 || n > 3) return false;
    for (int i = 0; i < n; ++i)
        if (!thin_fits(X, segs[i].W, segs[i].N, K, 0.0f)) return false;
    ThinSegs sg{};
    sg.n = n;
    for (int i = 0; i < n; ++i) {
        sg.W[i] = segs[i].W; sg.Y[i] = segs[i].Y; sg.N[i] = (int) segs[i].N;
        sg.ldy[i] = segs[i].ldy > 0 ? segs[i].ldy : segs[i].N;
    }
    thin_launch(false, X, sg, T, K, 0.0f, (cudaStream_t) stream_);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill gemm: thin products: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool DenseGemm::block_type(int ggml_type) {
    switch (ggml_type) {
        case 2: case 6: case 7: case 8: case 10: case 11: case 12: case 13: case 14:   // Q4_0 .. Q6_K
        case 16: case 17: case 18: case 19: case 20: case 21: case 22: case 23: case 29: case 42: return true;
    }
    return false;
}

size_t DenseGemm::block_input_bytes(int64_t rows, int64_t cols, bool converting) {
    const size_t n = prefill::mmq::q8_bytes(rows, cols);
    return converting ? std::max(n, (size_t) rows * (size_t) cols * sizeof(uint16_t)) : n;
}

bool DenseGemm::converts(int ggml_type, int64_t K, int64_t T) const {
#if defined(__HIP_PLATFORM_AMD__)
    if (T < blocks_.from_rows) return false;
    return blocks_.admits ? blocks_.admits(ggml_type, K) : K % 256 == 0 && block_type(ggml_type);
#else
    (void) ggml_type, (void) K, (void) T;
    return false;
#endif
}

void DenseGemm::block_input(const float* x, int ggml_type, int64_t K, int64_t T, void* xq, void* stream) {
    if (converts(ggml_type, K, T))
        basalt::kernels::f32_to_f16_bulk(x, static_cast<uint16_t*>(xq), T * K, (cudaStream_t) stream);
    else
        prefill::mmq::quantize(x, nullptr, xq, ggml_type, K, K, T, (cudaStream_t) stream);
}

bool DenseGemm::block_product(int ggml_type, const void* W_blocks, const void* xq, float* y, int64_t T, int64_t N, int64_t K,
                              void* stream) {
    // gemm16 directly, not native(): that would send a matrix of at most 256 rows to the thin kernel, another sum order
    if (converts(ggml_type, K, T))
        return gemm16_blocks(ggml_type, W_blocks, static_cast<const uint16_t*>(xq), y, T, N, K, N, blocks_.w16,
                             blocks_.w16_elems, stream);
    prefill::mmq::Product p;
    p.w = static_cast<const uint8_t*>(W_blocks);
    p.type = ggml_type;
    p.w_rows = N;
    p.w_cols = K;
    p.expert_bytes = prefill::mmq::matrix_bytes(ggml_type, N, K);
    p.n = 1;
    p.xq = xq;
    p.bounds = blocks_.bounds;
    p.ids = blocks_.ids;
    p.total_rows = T;
    p.max_rows = T;
    p.dst = y;
    p.ld_dst = N;
    blocks_.mmq->run(p, (cudaStream_t) stream);
    return true;
}

void DenseGemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    product(CUDA_R_16F, X, W, Y, T, N, K, ldy, beta, "cublasGemmEx f16");
}

void DenseGemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (ldy <= 0) ldy = N;
    if (ggml_type == kQ8_0) {   // the int8 tensor cores (q8_multi)
        const Q8Out o{W_blocks, N, Y, ldy};
        q8_multi(X, T, K, &o, 1, beta != 0.0f ? prefill::q8::Epilogue::Add : prefill::q8::Epilogue::Store);
        return;
    }
    if (N * K > scratch_elems_) {
        // Too large for the scratch at once: in row slices.
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

void DenseGemm::q8_act(const uint16_t* X, int64_t T, int64_t K) {
    if (prefill::q8::act_bytes(T, K) > i8_act_bytes_) {
        basalt::log::error("basalt", "prefill q8: %lld x %lld activations past the bound plane", (long long) T, (long long) K);
        std::exit(1);
    }
    prefill::q8::quantize_h(X, false, T, K, K, i8_act_, stream_);
}

int64_t DenseGemm::q8_rows(int64_t N, int64_t K) const {
    // the most rows (all of them, or a multiple of 128) whose planes fit the scratch
    const auto fits = [&](int64_t n) {
        return (((size_t) n * (size_t) K + 15) & ~size_t(15)) + prefill::q8::scale_plane_bytes(n, K) <=
               (size_t) scratch_elems_ * sizeof(uint16_t);
    };
    if (fits(N)) return N;
    int64_t n = (N / 128) * 128;
    while (n > 0 && !fits(n)) n -= 128;
    if (n <= 0) {
        basalt::log::error("basalt", "prefill q8: no scratch for the planes of 128 rows of %lld", (long long) K);
        std::exit(1);
    }
    return n;
}

prefill::q8::Segment DenseGemm::q8_planes(const void* W_blocks, int64_t r0, int64_t n, int64_t K, float* Y, int64_t ldy) {
    int8_t* codes = reinterpret_cast<int8_t*>(scratch_);
    uint16_t* scales = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(scratch_) +
                                                   (((size_t) n * (size_t) K + 15) & ~size_t(15)));
    prefill::q8::from_q8_0(W_blocks, r0, n, K, codes, scales, stream_);
    return prefill::q8::Segment{codes, n, scales, Y, ldy};
}

void DenseGemm::q8_multi(const uint16_t* X, int64_t T, int64_t K, const Q8Out* outs, int n, prefill::q8::Epilogue epi) {
    if (T <= 0 || n <= 0) return;
    q8_act(X, T, K);   // once for every output
    const bool bf = epi == prefill::q8::Epilogue::StoreBF16;
    const auto out_ptr = [&](const Q8Out& o, int64_t r0) {
        return bf ? reinterpret_cast<float*>(static_cast<uint16_t*>(o.Y) + r0) : static_cast<float*>(o.Y) + r0;
    };
    const auto plane_bytes = [&](int64_t rows) {
        return (((size_t) rows * (size_t) K + 15) & ~size_t(15)) + ((prefill::q8::scale_plane_bytes(rows, K) + 15) & ~size_t(15));
    };
    // every output's planes side by side in the scratch when they fit: one launch for up to three outputs
    size_t all = 0;
    for (int i = 0; i < n; ++i) all += plane_bytes(outs[i].N);
    if (n <= 3 && all <= (size_t) scratch_elems_ * sizeof(uint16_t)) {
        prefill::q8::Segment sg[3];
        uint8_t* at = reinterpret_cast<uint8_t*>(scratch_);
        for (int i = 0; i < n; ++i) {
            const Q8Out& o = outs[i];
            int8_t* codes = reinterpret_cast<int8_t*>(at);
            uint16_t* scales = reinterpret_cast<uint16_t*>(at + (((size_t) o.N * (size_t) K + 15) & ~size_t(15)));
            prefill::q8::from_q8_0(o.W_blocks, 0, o.N, K, codes, scales, stream_);
            sg[i] = prefill::q8::Segment{codes, o.N, scales, out_ptr(o, 0), o.ldy > 0 ? o.ldy : o.N};
            at += plane_bytes(o.N);
        }
        prefill::q8::gemm_segmented(sg, n, K, i8_act_, T, epi, stream_);
        return;
    }
    for (int i = 0; i < n; ++i) {
        const Q8Out& o = outs[i];
        const int64_t ldy = o.ldy > 0 ? o.ldy : o.N;
        const int64_t rows = q8_rows(o.N, K);
        for (int64_t r0 = 0; r0 < o.N; r0 += rows) {
            const int64_t m = std::min(rows, o.N - r0);
            const prefill::q8::Segment sg = q8_planes(o.W_blocks, r0, m, K, out_ptr(o, r0), ldy);
            prefill::q8::gemm_segmented(&sg, 1, K, i8_act_, T, epi, stream_);
        }
    }
}

namespace {
template <int Pack>
__global__ void narrow_bf16_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t rows, int64_t width,
                                   int64_t ldy) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * Pack;
    if (i >= rows * width) return;
    const int64_t j = width == ldy ? i : i + (i / width) * (ldy - width);
    if constexpr (Pack == 4) {
        const float4 v = *reinterpret_cast<const float4*>(src + i);
        const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
        *reinterpret_cast<uint2*>(dst + j) =
            make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
    } else {
        dst[j] = __bfloat16_as_ushort(__float2bfloat16_rn(src[i]));
    }
}
unsigned blocks_of(int64_t n) { return (unsigned) ((n + 255) / 256); }
}  // namespace

void DenseGemm::native_bf16(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y, int64_t T, int64_t N, int64_t K,
                       int64_t ldy) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ggml_type == kQ8_0) {   // the int8 tensor cores (q8_multi), the BF16 rows written by the product itself
        const Q8Out o{W_blocks, N, Y, ldy};
        q8_multi(X, T, K, &o, 1, prefill::q8::Epilogue::StoreBF16);
        return;
    }
    // the weight's rows dequantized once (in row slices when the scratch cannot hold them all), then every token of the
    // chunk against them, as many at a time as the FP32 buffer holds
    const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
    if (rows <= 0 || scratch_ == nullptr || nat_ == nullptr || nat_elems_ < rows) {
        basalt::log::error("basalt", "prefill gemm: no buffer for a native product of %lld x %lld", (long long) N, (long long) K);
        std::exit(1);
    }
    for (int64_t r0 = 0; r0 < N; r0 += rows) {
        const int64_t n = std::min<int64_t>(rows, N - r0);
        basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
        const int64_t tb = nat_elems_ / n;
        for (int64_t t0 = 0; t0 < T; t0 += tb) {
            const int64_t m = std::min<int64_t>(tb, T - t0);
            f16(X + t0 * K, scratch_, nat_, m, n, K, n);
            uint16_t* dst = Y + t0 * ldy + r0;
            // A slice may start inside a row. All its rows must keep the vector alignment.
            if (n % 4 == 0 && ldy % 4 == 0 && ((uintptr_t) nat_ & 15) == 0 && ((uintptr_t) dst & 7) == 0)
                narrow_bf16_kernel<4><<<blocks_of(m * n / 4), 256, 0, (cudaStream_t) stream_>>>(nat_, dst, m, n, ldy);
            else
                narrow_bf16_kernel<1><<<blocks_of(m * n), 256, 0, (cudaStream_t) stream_>>>(nat_, dst, m, n, ldy);
        }
    }
}

}  // namespace basalt::prefill
