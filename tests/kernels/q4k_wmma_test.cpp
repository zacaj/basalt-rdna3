// tests/kernels/q4k_wmma_test.cpp - RDNA3 Q4_K wmma (2..N columns) against the one-column kernel: max error relative
// to the column's largest |y|, and time per call vs the BASALT_Q4K_WMMA=0 route (run the binary with it set to compare).
#include "basalt/kernels/native_mmvq.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main() {
    namespace K = basalt::kernels;
    // {256, 4112}: one K block and a row count that is not a multiple of the kernel's 32-row step; {768, 1552}: an odd block count
    const int shapes[][2] = {{6656, 4096}, {6656, 1024}, {4096, 6656}, {6656, 19968}, {19968, 6656}, {1536, 48}, {256, 4112}, {768, 1552}};
    const int cols[] = {3, 13, 16, 24, 64, 100, 128, 256};
    std::mt19937 rng(7);
    bool ok = true;
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    for (const auto& sh : shapes) {
        const int n_in = sh[0], n_out = sh[1];
        const std::size_t wb = K::native_mmvq_weight_bytes(12, n_in, n_out);
        std::vector<uint8_t> hw(wb);
        for (auto& b : hw) b = uint8_t(rng());
        for (std::size_t k = 0; k < wb / 144; ++k) {   // sane half d / dmin
            for (int at : {0, 2}) {
                const uint16_t h = uint16_t(((rng() & 1u) << 15) | ((8u + rng() % 4u) << 10) | (rng() & 0x3ffu));
                std::memcpy(&hw[k * 144 + at], &h, 2);
            }
        }
        std::normal_distribution<float> nd(0.f, 1.f);
        const int T = 256;
        std::vector<float> hx(std::size_t(T) * n_in);
        for (float& v : hx) v = nd(rng);
        uint8_t *w, *xq;
        float *x, *y, *yr;
        cudaMalloc(&w, wb);
        cudaMalloc(&xq, K::native_q8_1_bytes(n_in, T));
        cudaMalloc(&x, hx.size() * 4);
        cudaMalloc(&y, std::size_t(T) * n_out * 4);
        cudaMalloc(&yr, std::size_t(T) * n_out * 4);
        cudaMemcpy(w, hw.data(), wb, cudaMemcpyHostToDevice);
        // timing rotates over copies of the weights totalling > 600 MB so they stream from VRAM, not the L3 cache
        const int ncopy = int(std::max<std::size_t>(1, (600u << 20) / wb) + 1);
        uint8_t* wbig;
        cudaMalloc(&wbig, wb * ncopy);
        for (int c = 0; c < ncopy; ++c) cudaMemcpy(wbig + wb * c, hw.data(), wb, cudaMemcpyHostToDevice);
        cudaMemcpy(x, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice);
        K::native_quantize_q8_1(x, xq, n_in, T, s);
        const std::size_t qcol = K::native_q8_1_bytes(n_in, 1);
        for (int j = 0; j < T; ++j) K::native_mmvq(12, w, xq + j * qcol, yr + std::size_t(j) * n_out, n_in, n_out, 1, s);
        cudaStreamSynchronize(s);
        std::vector<float> ref(std::size_t(T) * n_out), got(ref.size());
        cudaMemcpy(ref.data(), yr, ref.size() * 4, cudaMemcpyDeviceToHost);
        std::printf("%5dx%-6d", n_in, n_out);
        for (int T2 : cols) {
            cudaMemset(y, 0xff, std::size_t(T) * n_out * 4);
            K::native_mmvq(12, w, xq, y, n_in, n_out, T2, s);
            cudaStreamSynchronize(s);
            cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost);
            double worst = 0;
            for (int j = 0; j < T2; ++j) {
                double mx = 0;
                for (int i = 0; i < n_out; ++i) mx = std::max(mx, (double) std::fabs(ref[std::size_t(j) * n_out + i]));
                for (int i = 0; i < n_out; ++i) {
                    const double g = got[std::size_t(j) * n_out + i], r = ref[std::size_t(j) * n_out + i];
                    worst = std::max(worst, std::isfinite(g) ? std::fabs(g - r) / (mx + 1e-30) : 1e9);
                }
            }
            if (worst > 2e-3) ok = false;
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0), cudaEventCreate(&e1);
            for (int i = 0; i < 5; ++i) K::native_mmvq(12, wbig + wb * (i % ncopy), xq, y, n_in, n_out, T2, s);
            cudaEventRecord(e0, s);
            for (int i = 0; i < 50; ++i) K::native_mmvq(12, wbig + wb * (i % ncopy), xq, y, n_in, n_out, T2, s);
            cudaEventRecord(e1, s);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("  T%-2d err %.1e %5.0fus", T2, worst, ms * 1000 / 50);
        }
        std::printf("\n");
        cudaFree(wbig), cudaFree(w), cudaFree(xq), cudaFree(x), cudaFree(y), cudaFree(yr);
    }
    std::printf(ok ? "PASS\n" : "FAIL\n");
    return ok ? 0 : 1;
}
