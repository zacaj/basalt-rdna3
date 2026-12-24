// Native prompt products rounded to BF16, including slices with padding and a partial final tile.
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
}

template <class T> T* device(const std::vector<T>& src) {
    T* dst;
    check(cudaMalloc((void**) &dst, src.size() * sizeof(T)));
    check(cudaMemcpy(dst, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice));
    return dst;
}

// RDNA3's fp16 WMMA rounds its FP32 accumulation a few ulp off the exact sum (hipBLASLt is exact on these inputs), so on HIP a
// sum on a BF16 rounding boundary (a tie, or an exact cancellation to zero) may land on its other side.  `got` must still be
// the BF16 rounding of a value within 2^-22 of the sum of the terms' magnitudes of the exact sum.
bool within_wmma_rounding(uint16_t got, double exact, double magnitude) {
#if defined(__HIP_PLATFORM_AMD__)
    using basalt::kernels::bf16_from_f32;
    using basalt::kernels::f32_from_bf16;
    const double eps = magnitude * 0x1p-22;
    const float v = f32_from_bf16(got);
    return v >= f32_from_bf16(bf16_from_f32((float) (exact - eps))) && v <= f32_from_bf16(bf16_from_f32((float) (exact + eps)));
#else
    (void) got, (void) exact, (void) magnitude;
    return false;
#endif
}
}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count) return 77;
    using namespace basalt::kernels;
    constexpr int K = 2048, N = 2048, T = 17;
    // Small binary fractions keep the products and all partial sums exact in FP32.
    std::mt19937 rng(31);
    std::vector<uint16_t> x(T * K);
    for (auto& v : x) v = f16_from_f32(((int) (rng() % 9) - 4) * 0.25f);
    std::vector<uint8_t> w(N * (K / 256) * 210);
    std::vector<float> row(K);
    std::vector<uint16_t> ref(T * N);
    std::vector<double> exact(T * N), magnitude(T * N);
    for (int r = 0; r < N; ++r) {
        for (int k = 0; k < K; k += 256) {
            uint8_t* block = w.data() + (r * K + k) / 256 * 210;
            for (int i = 0; i < 192; ++i) block[i] = (uint8_t) rng();
            for (int i = 192; i < 208; ++i) block[i] = (uint8_t) ((int) (rng() % 7) - 3);
            block[208] = 0;
            block[209] = 0x28;   // Q6_K block scale 1/32
            basalt::dequantize_q6_K(block, row.data() + k);
        }
        for (int t = 0; t < T; ++t) {
            double sum = 0, mag = 0;
            for (int k = 0; k < K; ++k) {
                const double term = (double) row[k] * f32_from_f16(x[t * K + k]);
                sum += term, mag += std::fabs(term);
            }
            exact[t * N + r] = sum, magnitude[t * N + r] = mag;
            ref[t * N + r] = bf16_from_f32((float) sum);
        }
    }
    auto* dx = device(x);
    auto* dw = device(w);
    auto* scratch = device(std::vector<float>(T * N + 1));
    basalt::prefill::Gemm gemm;
    std::string err;
    if (!gemm.init(nullptr, N * K, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    int bad = 0, rounded = 0;
    auto run = [&](int t0, int rows, int cols, int stride, int offset, int temp, int batch) {
        std::vector<uint16_t> out(1 + rows * stride + offset, 0xffff), expected = out;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) expected[offset + i * stride + j] = ref[(t0 + i) * N + j];
        auto* dy = device(out);
        gemm.bind_native(scratch + temp, batch * cols);
        gemm.native_bf16(dx + t0 * K, 14, dw, dy + offset, rows, cols, K, stride);
        check(cudaMemcpy(out.data(), dy, out.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < out.size(); ++i) {
            if (out[i] == expected[i]) continue;
            const size_t at = i - offset, r = at / stride, c = at % stride, j = (t0 + r) * N + c;
            const bool data = i >= (size_t) offset && r < (size_t) rows && c < (size_t) cols;   // not padding
            if (data && within_wmma_rounding(out[i], exact[j], magnitude[j])) ++rounded;
            else ++bad;
        }
        check(cudaFree(dy));
    };
    run(0, T, N, N, 0, 0, T);
    run(0, T, N, N + 4, 0, 0, 5);
    run(3, 1, N, N, 0, 0, 1);
    run(3, 5, N, N, 1, 0, 2);
    run(3, 5, N, N, 0, 1, 5);
    run(0, T, N - 1, N + 1, 0, 0, 4);
    check(cudaFree(dx));
    check(cudaFree(dw));
    check(cudaFree(scratch));
    std::printf("native BF16 vs CPU double, including padding: %d differences (%d within WMMA rounding)\n", bad, rounded);
    return bad != 0;
}
