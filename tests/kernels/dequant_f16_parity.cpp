// tests/kernels/dequant_f16_parity.cpp - the device dequantizers' FP16 output on random blocks of every GGUF weight
// format: against ggml's CPU dequantizers, a slice against the whole, the FP32 path and the scalar-store instance where
// there is one, and a microbench line (us per call, GB/s over the bytes read and written).
//
//     dequant_f16_parity [rows cols iters]
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/tq_cpu.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "dequant_forms.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

// random codes with a normal scale in every block (random bytes make NaN/inf scales that a comparison cannot order)
std::vector<uint8_t> random_blocks(int t, size_t nb, size_t bs, std::mt19937& rng) {
    std::vector<uint8_t> m(nb * bs);
    for (uint8_t& c : m) c = (uint8_t) rng();
    for (size_t b = 0; b < nb; ++b) {
        uint8_t* p = m.data() + b * bs;
        const float s = 1.0f + (float) (rng() % 1000) / 333.0f;
        auto put = [&](size_t at, float v) {
            const ggml_fp16_t h = ggml_fp32_to_fp16(v);
            std::memcpy(p + at, &h, 2);
        };
        switch (t) {
            case GGML_TYPE_Q2_K: put(80, 0.0003f * s); put(82, 0.00045f * s); break;
            case GGML_TYPE_Q3_K: put(108, 0.0001f * s); break;
            case GGML_TYPE_Q4_K: put(0, 0.0002f * s); put(2, 0.0015f * s); break;
            case GGML_TYPE_Q5_K: put(0, 0.0001f * s); put(2, 0.00155f * s); break;
            case GGML_TYPE_Q6_K: put(208, 0.00002f * s); break;
            case GGML_TYPE_Q5_1: put(0, 0.002f * s); put(2, -0.031f * s); break;
            case GGML_TYPE_MXFP4: p[0] = (uint8_t) (118 + rng() % 6); break;
            case GGML_TYPE_MXFP8:
                for (int i = 0; i < 4; ++i) p[i] = (uint8_t) (118 + rng() % 6);
                for (size_t i = 4; i < bs; ++i) if ((p[i] & 0x7f) == 0x7f) p[i] ^= 1;   // not E4M3's NaN
                break;
            case GGML_TYPE_NVFP4:
                for (int i = 0; i < 4; ++i) p[i] = (uint8_t) (((5 + rng() % 4) << 3) | (rng() & 7));
                break;
            case GGML_TYPE_IQ1_M: {   // the block's scale: the top nibbles of the four scale words at byte 48
                const ggml_fp16_t h = ggml_fp32_to_fp16(0.002f * s);
                for (int i = 0; i < 4; ++i) p[48 + 2 * i + 1] = (uint8_t) ((p[48 + 2 * i + 1] & 0x0f) | (((h >> (4 * i)) & 0xf) << 4));
                break;
            }
            default: put(0, 0.002f * s); break;
        }
    }
    return m;
}

}  // namespace

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 10240, cols = argc > 2 ? std::atoll(argv[2]) : 2560;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 50;
    const int types[] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 19, 20, 21, 22, 23, 29, 39, 40, 42, 46,
                         144, 145, 146, 147, 148, 149};
    int fails = 0;
    std::mt19937 rng(7);
    for (const int type : types) {
        const bool tq = basalt::kernels::cpu::tq_supported(type);   // checked against the CPU in tq_parity
        const ggml_type_traits* tr = tq ? nullptr : ggml_get_type_traits((ggml_type) type);
        // (the vendored ggml has no Q4_0 entry: 32 values in 18 bytes, and no CPU reference)
        const int64_t be = tq ? 128 : tr ? tr->blck_size : 32;
        const size_t bb = tq ? basalt::kernels::cpu::tq_block_bytes(type) : tr ? tr->type_size : 18;
        const char* name = tq ? "trellis" : tr ? tr->type_name : "q4_0";
        const int64_t row_bytes = cols / be * (int64_t) bb, n = rows * cols;
        const std::vector<uint8_t> blk = random_blocks(type, (size_t) (rows * cols / be), bb, rng);
        uint8_t* d_b = nullptr;
        uint16_t *d_h = nullptr, *d_h2 = nullptr, *d_s = nullptr;
        cudaMalloc(&d_b, blk.size());
        cudaMalloc(&d_h, (size_t) n * 2 + 16);
        cudaMalloc(&d_h2, (size_t) n * 2 + 16);
        cudaMalloc(&d_s, (size_t) n * 2 + 16);
        cudaMemcpy(d_b, blk.data(), blk.size(), cudaMemcpyHostToDevice);
        basalt::kernels::dequant_f16(type, d_b, 0, rows, cols, d_h, nullptr);
        basalt::kernels::dequant_f16(type, d_b, 8, rows - 8, cols, d_s, nullptr);
        std::vector<uint16_t> h((size_t) n), sl((size_t) (n - 8 * cols));
        cudaMemcpy(h.data(), d_h, (size_t) n * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(sl.data(), d_s, sl.size() * 2, cudaMemcpyDeviceToHost);
        const int64_t bad_slice = std::memcmp(sl.data(), h.data() + 8 * cols, sl.size() * 2) != 0;
        int64_t bad_f32 = 0, bad_scalar = 0, bad_cpu = 0;
        if (basalt::kernels::dequant_bf16_supported(type)) {   // the one-kernel formats have an FP32 path and a scalar-store instance
            float* d_f = nullptr;
            cudaMalloc(&d_f, (size_t) n * 4);
            basalt::kernels::dequant_f32(type, d_b, 0, rows, cols, d_f, nullptr);
            basalt::kernels::dequant_f16(type, d_b, 0, rows, cols, d_h2 + 1, nullptr);
            std::vector<uint16_t> h2((size_t) n);
            std::vector<float> f((size_t) n);
            cudaMemcpy(h2.data(), d_h2 + 1, (size_t) n * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(f.data(), d_f, (size_t) n * 4, cudaMemcpyDeviceToHost);
            for (int64_t i = 0; i < n; ++i) {
                if (__half_as_ushort(__float2half_rn(f[(size_t) i])) != h[(size_t) i]) ++bad_f32;
                if (h[(size_t) i] != h2[(size_t) i]) ++bad_scalar;
            }
            cudaFree(d_f);
        }
        if (tr && tr->to_float) {
            const int64_t check_rows = std::min<int64_t>(rows, 64);
            std::vector<float> ref((size_t) cols);
            for (int64_t r = 0; r < check_rows; ++r) {
                tr->to_float(blk.data() + (size_t) (r * row_bytes), ref.data(), cols);
                for (int64_t k = 0; k < cols; ++k) {
                    const float v = ref[(size_t) k];
                    const double e = std::fabs((double) __half2float(__ushort_as_half(h[(size_t) (r * cols + k)])) - v);
                    if (!(e <= 1e-3 * std::fabs((double) v) + 1e-6)) ++bad_cpu;
                }
            }
        }
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int i = 0; i < 5; ++i) basalt::kernels::dequant_f16(type, d_b, 0, rows, cols, d_h, nullptr);
        cudaEventRecord(e0);
        for (int i = 0; i < iters; ++i) basalt::kernels::dequant_f16(type, d_b, 0, rows, cols, d_h, nullptr);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0;
        cudaEventElapsedTime(&ms, e0, e1);
        const double us = 1000.0 * ms / iters, gb = ((double) blk.size() + (double) n * 2) / (us * 1e3);
        const bool ok = !bad_slice && bad_f32 == 0 && bad_scalar == 0 && bad_cpu == 0;
        if (!ok) ++fails;
        std::printf("%-3d %-8s %lld x %lld: slice %s, vs f32 path %lld off, vs scalar-store %lld off, vs CPU %lld off%s (%s); %.1f us, %.0f GB/s\n",
                    type, name, (long long) rows, (long long) cols, bad_slice ? "differs" : "same", (long long) bad_f32,
                    (long long) bad_scalar, (long long) bad_cpu, (tr && tr->to_float) ? "" : " (no CPU reference)",
                    ok ? "ok" : "FAIL", us, gb);
        cudaFree(d_b); cudaFree(d_h); cudaFree(d_h2); cudaFree(d_s);
    }
    std::printf("dequant_f16_parity: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
