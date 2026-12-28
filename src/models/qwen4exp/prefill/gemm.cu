#include "basalt/kernels/ptx_compat.cuh"
// src/models/qwen4exp/prefill/gemm.cu - see include/basalt/models/qwen4exp/prefill/gemm.hpp.
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include "ple_warm.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <vector>

namespace basalt::prefill {
namespace {

detail::PleWarmGate& ple_warm_gate() {
    static detail::PleWarmGate gate;
    return gate;
}

__global__ void swiglu_pair_f16_kernel(const uint16_t* __restrict__ g, const uint16_t* __restrict__ u,
                                       uint16_t* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = __uint_as_float((uint32_t) g[i] << 16), b = __uint_as_float((uint32_t) u[i] << 16);
    const float h = a / (1.0f + __expf(-a)) * b;
    out[i] = __half_as_ushort(__float2half_rn(isnan(h) ? h : fminf(fmaxf(h, -65504.0f), 65504.0f)));
}
}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    void* fresh = nullptr;
    if (!prepare_device(err, fresh)) return false;
    if (fresh == nullptr) return true;   // the device's handle is already there, and was warmed with it
    // The prompt path's kernel files, and cuBLAS's products at the prompt's shapes, now, on zeroed memory of its own:
    // each loads its kernels on the first launch (milliseconds to tens of milliseconds each, cuBLAS's heuristics too),
    // which would otherwise stall the first prompt.  The thin products (N <= 256) are our own kernel; cuBLAS keeps the
    // FP16 native projections and the PLE block's key and value products (BF16, at the chunk sizes of the list below).
    warm_prompt_kernels();
    // The PLE products run over sub-batches of a long chunk (up to the whole chunk), and cuBLAS picks a different kernel
    // for a long M than for a short one: each distinct kernel loads on its first launch (about ten milliseconds the first
    // long one).  Warm a short and the long sizes a prompt chunk reaches; the long ones when the card has the room.
    const int64_t T16 = 256, N16 = 8192, K16 = 2048, E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    size_t free_b = 0, total_b = 0;
    const bool have_mem = basalt::core::gpu_mem_info(&free_b, &total_b) == cudaSuccess;
    if (!have_mem) (void) cudaGetLastError();
    auto warm_need = [&](int64_t t) -> size_t {
        return (size_t) t * std::max(HD, E) * 4 + (size_t) t * std::max(K16, E) * 2 +
               (size_t) std::max(N16 * K16, HD * E) * 2 + (96u << 20);
    };
    if (!have_mem || !detail::ple_warm_fits(free_b, warm_need(4096))) return true;
    std::vector<int64_t> warm_t = {4096};
    for (const int64_t t : {16384, 32768}) {
        if (detail::ple_warm_fits(free_b, warm_need(t), 4ull << 30)) warm_t.push_back(t);   // leave the card's other users their room
    }
    const int64_t kWarmMax = warm_t.back();
    const size_t wb = (size_t) std::max(N16 * K16, HD * E) * 2, xb = (size_t) kWarmMax * std::max(K16, E) * 2,
                 yb = (size_t) kWarmMax * std::max(N16, HD) * 4, wsb = 32u << 20;
    uint8_t* tmp = nullptr;
    if (cudaMalloc((void**) &tmp, wb + xb + yb + wsb) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;   // no room for the warm-up: the first prompt pays the loads
    }
    cublasHandle_t h = (cublasHandle_t) fresh;
    void *W = tmp, *X = tmp + wb, *ws = tmp + wb + xb + yb;
    float* Y = (float*) (tmp + wb + xb);
    const float alpha = 1.0f, beta = 0.0f;
    cudaMemset(tmp, 0, wb + xb);
    note(cublasSetWorkspace(h, ws, wsb), "cublasSetWorkspace");
    note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) N16, (int) T16, (int) K16, &alpha, W, CUDA_R_16F, (int) K16, X,
                      CUDA_R_16F, (int) K16, &beta, Y, CUDA_R_32F, (int) N16, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
         "cublasGemmEx f16 warm-up");
    for (const int64_t wt : warm_t)
        for (const int64_t n : {HD, E})
            note(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) wt, (int) E, &alpha, W, CUDA_R_16BF, (int) E, X,
                              CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
                 "cublasGemmEx bf16 warm-up");
    cudaDeviceSynchronize();
    note(cublasSetWorkspace(h, nullptr, 0), "cublasSetWorkspace");
    cudaFree(tmp);
    // the warm-up is best-effort, as its malloc path is: an error it left set would fail the first read's next drain
    (void) cudaGetLastError();
    return true;
}

void Gemm::warm_ple_products(int64_t rows) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const int64_t E = basalt::kernels::ple_n_embd(), HD = basalt::kernels::ple_hc_dim();
    auto query_free = [](size_t& free_b) -> bool {
        size_t total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    };
    ple_warm_gate().try_schedule(dev, rows, E, HD, query_free, [dev, rows, E, HD](const detail::PleWarmPlan& plan) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        size_t free_b = 0, total_b = 0;
        if (basalt::core::gpu_mem_info(&free_b, &total_b) != cudaSuccess ||
            !detail::ple_warm_fits(free_b, plan.need_bytes)) {
            (void) cudaGetLastError();
            return;
        }
        cublasHandle_t h = nullptr;
        cudaStream_t st = nullptr;
        uint8_t* tmp = nullptr;
        if (cublasCreate(&h) == CUBLAS_STATUS_SUCCESS &&
            cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
            cudaMalloc((void**) &tmp, plan.alloc_bytes) == cudaSuccess) {
            void *W = tmp, *X = tmp + plan.wb, *ws = tmp + plan.wb + plan.xb + plan.yb;
            float* Y = (float*) (tmp + plan.wb + plan.xb);
            const float alpha = 1.0f, beta = 0.0f;
            cudaMemsetAsync(tmp, 0, plan.wb + plan.xb, st);
            cublasSetStream(h, st);
            cublasSetWorkspace(h, ws, plan.wsb);
            for (const int64_t n : {HD, E})
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) rows, (int) E, &alpha, W, CUDA_R_16BF,
                             (int) E, X, CUDA_R_16BF, (int) E, &beta, Y, CUDA_R_32F, (int) n,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            cudaStreamSynchronize(st);
        }
        if (h != nullptr) cublasDestroy(h);
        if (st != nullptr) cudaStreamDestroy(st);
        if (tmp != nullptr) cudaFree(tmp);
        (void) cudaGetLastError();
    });
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::kernels::Hc8View v;
    if (basalt::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld", v.rows,
                         v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems() / K);
        if (rows <= 0 || scratch() == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::hc8_dequant_bf16(v, r0, n, scratch(), stream());
            bf16(X, scratch(), Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

void Gemm::bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K) {
    bool eight = false;   // an 8-bit copy among them: its rows are dequantized first, one product at a time
    for (int i = 0; n <= 3 && !eight && i < n; ++i) {
        basalt::kernels::Hc8View v;
        eight = basalt::kernels::hc8_view(segs[i].W, v) && v.owned;
    }
    if (!eight && thin_multi(X, segs, n, T, K)) return;
    for (int i = 0; i < n; ++i) bf16_w(X, segs[i].W, segs[i].Y, T, segs[i].N, K, segs[i].ldy);
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::kernels::Hc8View v;
    if (!basalt::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch() == nullptr || N * K > scratch_elems()) return nullptr;
    basalt::kernels::hc8_dequant_bf16(v, 0, N, scratch(), stream());
    return scratch();
}

void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream) {
    if (rows > 0) swiglu_pair_f16_kernel<<<(unsigned) ((rows * width + 255) / 256), 256, 0, (cudaStream_t) stream>>>(g, u, out, rows * width);
}

}  // namespace basalt::prefill
