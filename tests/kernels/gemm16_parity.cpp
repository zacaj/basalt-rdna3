// gemm16 / gemm16_blocks (prefill/gemm16.hpp): against an FP64 sum of the same FP16 operands, and the same bits however
// the rows and the weight are split.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/prefill/gemm16.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

static std::vector<uint8_t> random_blocks(ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = ggml_type_size(t), nb = (size_t) rows * (size_t) (cols / ggml_blck_size(t));
    std::vector<uint8_t> m(nb * bs);
    for (uint8_t& c : m) c = (uint8_t) rng();
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = m.data() + b * bs;
        auto put = [&](size_t at, float v) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(v);
            std::memcpy(p + at, &h, 2);
        };
        switch (t) {
            case GGML_TYPE_Q3_K: put(108, 0.0001f); break;
            case GGML_TYPE_Q6_K: put(208, 0.00002f); break;
            case GGML_TYPE_Q4_K: put(0, 0.0002f); put(2, 0.0015f); break;
            case GGML_TYPE_Q5_K: put(0, 0.0001f); put(2, 0.00155f); break;
            default: put(0, 0.002f); break;
        }
    }
    return m;
}

static int run(ggml_type t, int64_t N, int64_t K, int64_t T) {
    std::mt19937 rng(11);
    const std::vector<uint8_t> blocks = random_blocks(t, N, K, rng);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> x((size_t) T * K);
    std::vector<float> xf(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(nd(rng));
        std::memcpy(&x[i], &h, 2);
        xf[i] = ggml_fp16_to_fp32(h);
    }
    void *dw, *dx, *dy, *scr;
    ck(cudaMalloc(&dw, blocks.size()), "w");
    ck(cudaMalloc(&dx, x.size() * 2), "x");
    ck(cudaMalloc(&dy, (size_t) T * N * 4), "y");
    ck(cudaMalloc(&scr, (size_t) N * K * 2), "scratch");
    ck(cudaMemcpy(dw, blocks.data(), blocks.size(), cudaMemcpyHostToDevice), "w");
    ck(cudaMemcpy(dx, x.data(), x.size() * 2, cudaMemcpyHostToDevice), "x");
    auto product = [&](int64_t t0, int64_t rows, int64_t scratch_elems, std::vector<float>& out) {
        if (!basalt::prefill::gemm16_blocks((int) t, dw, (const uint16_t*) dx + t0 * K, (float*) dy + t0 * N, rows, N, K, N,
                                            (uint16_t*) scr, scratch_elems, nullptr)) {
            std::fprintf(stderr, "gemm16_blocks refused type %d N %lld K %lld\n", (int) t, (long long) N, (long long) K);
            std::exit(1);
        }
        out.resize((size_t) T * N);
        ck(cudaMemcpy(out.data(), dy, out.size() * 4, cudaMemcpyDeviceToHost), "y");
    };
    std::vector<float> whole, split;
    product(0, T, N * K, whole);
    // the reference: the weight the kernel read (dequantized whole), summed in FP64
    std::vector<uint16_t> w((size_t) N * K);
    basalt::kernels::dequant_f16((int) t, dw, 0, N, K, (uint16_t*) scr, nullptr);
    ck(cudaMemcpy(w.data(), scr, w.size() * 2, cudaMemcpyDeviceToHost), "w16");
    double err = 0, norm = 0;
    for (int64_t r = 0; r < T; ++r)
        for (int64_t o = 0; o < N; ++o) {
            double ref = 0;
            for (int64_t k = 0; k < K; ++k) {
                ggml_fp16_t h;
                std::memcpy(&h, &w[o * K + k], 2);
                ref += (double) xf[r * K + k] * ggml_fp16_to_fp32(h);
            }
            err += (whole[r * N + o] - ref) * (whole[r * N + o] - ref);
            norm += ref * ref;
        }
    const double rel = std::sqrt(err / norm);
    ck(cudaMemset(dy, 0, (size_t) T * N * 4), "clear");
    const int64_t cut = T / 3 + 1;
    product(0, cut, 130 * K, split);        // two chunks, the weight in row slices
    product(cut, T - cut, 130 * K, split);
    const bool same = std::memcmp(whole.data(), split.data(), whole.size() * 4) == 0;
    const bool ok = rel < 1e-5 && same;
    std::printf("%s type %2d N %4lld K %4lld T %4lld: rel rms %.2e, split %s\n", ok ? "ok  " : "FAIL", (int) t,
                (long long) N, (long long) K, (long long) T, rel, same ? "same bits" : "DIFFERS");
    ck(cudaFree(dw), "free"); ck(cudaFree(dx), "free"); ck(cudaFree(dy), "free"); ck(cudaFree(scr), "free");
    return ok ? 0 : 1;
}

int main() {
    int failed = 0;
    for (const ggml_type t : {GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K}) {
        failed += run(t, 131, 768, 7);
        failed += run(t, 640, 256, 300);
    }
    return failed ? 1 : 0;
}
