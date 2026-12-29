// tests/kernels/gguf_wmma_test.cpp - native_wmma_window (RDNA3, the GGUF types other than Q4_K) against the one-column
// matrix-vector kernels: max error relative to the column's largest |y|, at the window widths that take each of its shapes,
// and time for a 13-column window against the matrix-vector kernels' two launches.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace K = basalt::kernels;

static void matvec(int type, const void* w, const void* x, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    if (K::native_mmvq_supported(type) && type != 23) K::native_mmvq(type, w, x, y, n_in, n_out, ncols, s);
    else K::iq_mmvq(type, w, x, y, n_in, n_out, ncols, s);
}

// rows of different magnitudes quantized by ggml; ggml does not write the i-quants, so those are random code bytes with a
// finite block scale (IQ1_M's scale is packed in with its codes)
static std::vector<uint8_t> weights(int type, int n_in, int n_out, std::mt19937& rng) {
    const std::size_t row = ggml_row_size((ggml_type) type, n_in);
    std::vector<uint8_t> w(row * n_out);
    if (ggml_get_type_traits((ggml_type) type)->from_float_ref != nullptr) {
        std::normal_distribution<float> nd(0.f, 1.f);
        std::vector<float> f(n_in);
        for (int r = 0; r < n_out; ++r) {
            const float scale = 0.02f * (0.5f + float(r % 7) / 7.0f);
            for (float& v : f) v = scale * nd(rng);
            ggml_quantize_chunk((ggml_type) type, f.data(), w.data() + std::size_t(r) * row, 0, 1, n_in);
        }
        return w;
    }
    for (auto& b : w) b = uint8_t(rng());
    const uint16_t scale = 0x1800;   // fp16 2^-9
    const std::size_t bs = ggml_type_size((ggml_type) type);
    if (type != 29)
        for (std::size_t o = 0; o + bs <= w.size(); o += bs) std::memcpy(&w[o], &scale, 2);
    return w;
}

// y = W . x for one q8_1 column, in double, the weights dequantized by ggml and each activation block as d * qs
static std::vector<double> exact(int type, const std::vector<uint8_t>& w, const uint8_t* xq, int n_in, int n_out) {
    std::vector<float> x(n_in);
    for (int b = 0; b < n_in / 32; ++b) {
        uint16_t h;
        std::memcpy(&h, xq + b * 36, 2);
        float d;
        d = ggml_fp16_to_fp32(h);
        for (int i = 0; i < 32; ++i) x[b * 32 + i] = d * float(reinterpret_cast<const int8_t*>(xq + b * 36 + 4)[i]);
    }
    const std::size_t row = ggml_row_size((ggml_type) type, n_in);
    std::vector<float> f(n_in);
    std::vector<double> y(n_out);
    for (int r = 0; r < n_out; ++r) {
        ggml_get_type_traits((ggml_type) type)->to_float(w.data() + std::size_t(r) * row, f.data(), n_in);
        double a = 0;
        for (int i = 0; i < n_in; ++i) a += double(f[i]) * double(x[i]);
        y[r] = a;
    }
    return y;
}

int main() {
    const int types[] = {10, 11, 13, 14, 16, 17, 18, 19, 21, 22, 23, 29};
    const int shapes[][2] = {{3840, 15360}, {15360, 3840}, {3840, 3840}, {3840, 512}, {768, 1552}};
    const int cols[] = {3, 13, 16, 17, 24, 33, 48, 64, 100};
    std::mt19937 rng(7);
    bool ok = true;
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    const int T = 100;
    for (const int type : types) {
        for (const auto& sh : shapes) {
            const int n_in = sh[0], n_out = sh[1];
            const std::vector<uint8_t> hw = weights(type, n_in, n_out, rng);
            std::normal_distribution<float> nd(0.f, 1.f);
            std::vector<float> hx(std::size_t(T) * n_in);
            for (float& v : hx) v = nd(rng);
            uint8_t *w, *xq;
            float *x, *y, *yr;
            cudaMalloc(&w, hw.size());
            cudaMalloc(&xq, K::native_q8_1_bytes(n_in, T));
            cudaMalloc(&x, hx.size() * 4);
            cudaMalloc(&y, std::size_t(T) * n_out * 4);
            cudaMalloc(&yr, std::size_t(T) * n_out * 4);
            cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice);
            cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
            K::native_quantize_q8_1(x, xq, n_in, T, s);
            const std::size_t qcol = K::native_q8_1_bytes(n_in, 1);
            for (int j = 0; j < T; ++j) matvec(type, w, xq + j * qcol, yr + std::size_t(j) * n_out, n_in, n_out, 1, s);
            std::vector<float> ref(std::size_t(T) * n_out), got(ref.size());
            cudaMemcpy(ref.data(), yr, ref.size() * 4, cudaMemcpyDeviceToHost);
            std::printf("type %-2d %5dx%-5d", type, n_in, n_out);
            std::vector<uint8_t> hq(qcol);
            cudaMemcpy(hq.data(), xq, qcol, cudaMemcpyDeviceToHost);
            const std::vector<double> cpu = exact(type, hw, hq.data(), n_in, n_out);
            double cmx = 0, cerr = 0;
            std::size_t bad = 0;
            for (int i = 0; i < n_out; ++i) std::isfinite(cpu[i]) ? void(cmx = std::max(cmx, std::fabs(cpu[i]))) : void(++bad);
            for (int i = 0; i < n_out; ++i)
                if (std::isfinite(cpu[i])) cerr = std::max(cerr, std::fabs(ref[i] - cpu[i]) / (cmx + 1e-30));
            std::printf("  matvec vs cpu %.1e (%zu rows non-finite on the cpu)", cerr, bad);
            double worst = 0, wcpu = 0;
            int ran = 0;
            for (const int n : cols) {
                cudaMemset(y, 0xff, std::size_t(T) * n_out * 4);
                if (!K::native_wmma_window(type, w, xq, y, n_in, n_out, n, s)) continue;   // left to the matrix-vector kernels
                ++ran;
                cudaStreamSynchronize(s);
                cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
                for (int i = 0; i < n_out; ++i)
                    if (std::isfinite(cpu[i])) wcpu = std::max(wcpu, std::fabs(got[i] - cpu[i]) / (cmx + 1e-30));
                for (int j = 0; j < n; ++j) {
                    double mx = 0;
                    for (int i = 0; i < n_out; ++i)
                        if (std::isfinite(cpu[i])) mx = std::max(mx, (double) std::fabs(ref[std::size_t(j) * n_out + i]));
                    for (int i = 0; i < n_out; ++i) {
                        const double g = got[std::size_t(j) * n_out + i], r = ref[std::size_t(j) * n_out + i];
                        if (!std::isfinite(cpu[i])) continue;
                        const double e = std::isfinite(g) ? std::fabs(g - r) / (mx + 1e-30) : 1e9;
                        if (e > worst) worst = e;
                    }
                }
                std::size_t stray = 0;   // nothing may be written past the window's columns
                for (std::size_t i = std::size_t(n) * n_out; i < got.size(); ++i) {
                    uint32_t bits;
                    std::memcpy(&bits, &got[i], 4);
                    stray += bits != 0xffffffffu;
                }
                if (stray) std::printf(" [T%d wrote %zu floats past its columns]", n, stray), ok = false;
            }
            if (worst > 2e-3) ok = false;
            std::printf(", wmma vs cpu %.1e; %d widths, vs matvec %.1e", wcpu, ran, worst);
            if (wcpu > 2e-3) ok = false;
            if (ran) {
                cudaEvent_t e0, e1;
                cudaEventCreate(&e0), cudaEventCreate(&e1);
                float ms[2] = {0, 0};
                for (int which = 0; which < 2; ++which) {
                    for (int it = 0; it < 35; ++it) {
                        if (it == 5) cudaEventRecord(e0, s);
                        if (which == 0) K::native_wmma_window(type, w, xq, y, n_in, n_out, 13, s);
                        else
                            for (int r = 0; r < 13; r += 8)
                                matvec(type, w, xq + r * qcol, y + std::size_t(r) * n_out, n_in, n_out, std::min(8, 13 - r), s);
                    }
                    cudaEventRecord(e1, s);
                    cudaEventSynchronize(e1);
                    cudaEventElapsedTime(&ms[which], e0, e1);
                }
                std::printf("  T13 %4.0f us (matrix-vector %4.0f us)", ms[0] * 1000 / 30, ms[1] * 1000 / 30);
            }
            std::printf("\n");
            std::fflush(stdout);
            cudaFree(w), cudaFree(xq), cudaFree(x), cudaFree(y), cudaFree(yr);
        }
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
