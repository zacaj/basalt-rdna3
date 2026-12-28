// tests/kernels/lora_parity.cpp - a LoRA adapter's side path (src/kernels/cuda/lora.cu).
//
//   1. lora_add_q8_1 and lora_add_f16 against a host reference in double over the same Q8_1 bytes, FP16 rows and BF16
//      adapter, on the model's matrix shapes and on small ones (ranks that are not a multiple of the 8 warps);
//   2. a column's bits are the same alone and among others, and therefore however its output rows were split;
//   3. native_mmvq on a matrix with an adapter is its own product followed by lora_add_q8_1, bit for bit, on the
//      one-column, the tiled and the width-free path; after lora_clear it is the bare product again.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/lora.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace basalt::kernels;

void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) { check(cudaMalloc(&p, n * sizeof(T)), "cudaMalloc"); }
    explicit Dev(const std::vector<T>& h) : Dev(h.size()) { up(h); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    void up(const std::vector<T>& h) { check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "upload"); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return h;
    }
};

std::vector<float> floats(std::mt19937& rng, size_t n, float scale) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (float& f : v) f = d(rng);
    return v;
}

std::vector<uint16_t> bf16s(const std::vector<float>& f) {
    std::vector<uint16_t> v(f.size());
    for (size_t i = 0; i < f.size(); ++i) v[i] = bf16_from_f32(f[i]);
    return v;
}

// the activation values a Q8_1 column stands for: blocks of {FP16 d, FP16 sum, 32 int8}
std::vector<double> q8_1_values(const std::vector<uint8_t>& q, int n_in, int ncols) {
    std::vector<double> v((size_t) n_in * ncols);
    for (size_t b = 0; b < (size_t) (n_in / 32) * ncols; ++b) {
        uint16_t d;
        std::memcpy(&d, &q[b * 36], 2);
        for (int i = 0; i < 32; ++i) v[b * 32 + i] = (double) f32_from_f16(d) * (int8_t) q[b * 36 + 4 + i];
    }
    return v;
}

// y + scale * B (A x), in double
std::vector<double> reference(const std::vector<double>& x, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b,
                              const std::vector<float>& y0, int n_in, int n_out, int rank, int ncols, float scale) {
    std::vector<double> y(y0.begin(), y0.end());
    for (int c = 0; c < ncols; ++c)
        for (int r = 0; r < rank; ++r) {
            double t = 0;
            for (int i = 0; i < n_in; ++i)
                t += (double) f32_from_bf16(a[(size_t) r * n_in + i]) * x[(size_t) c * n_in + i];
            for (int o = 0; o < n_out; ++o)
                y[(size_t) c * n_out + o] += (double) scale * f32_from_bf16(b[(size_t) r * n_out + o]) * t;
        }
    return y;
}

double rel_err(const std::vector<float>& got, const std::vector<double>& want, const std::vector<float>& base) {
    double d = 0, m = 0;   // against the size of what was added, not of the sum
    for (size_t i = 0; i < got.size(); ++i) {
        d += std::fabs((double) got[i] - want[i]);
        m += std::fabs(want[i] - (double) base[i]);
    }
    return d / (m > 1e-30 ? m : 1e-30);
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0;
}

// --bench: microseconds a launch of the side path, and of a Q8_0 product of the same shape (the smallest: about what a
// launch costs by itself)
void bench(cudaStream_t s) {
    cudaEvent_t e0, e1;
    check(cudaEventCreate(&e0), "event");
    check(cudaEventCreate(&e1), "event");
    const int shapes[][2] = {{256, 256}, {2560, 512}, {2560, 8192}};
    for (const auto& sh : shapes) {
        const int n_in = sh[0], n_out = sh[1], rank = 32;
        Dev<uint16_t> da((size_t) rank * n_in), db((size_t) rank * n_out);
        Dev<uint8_t> dq(native_q8_1_bytes(n_in, 8)), dw((size_t) n_out * (n_in / 32) * 34);
        Dev<float> dy((size_t) n_out * 8);
        check(cudaMemset(da.p, 0, da.n * 2), "memset");
        check(cudaMemset(db.p, 0, db.n * 2), "memset");
        check(cudaMemset(dq.p, 0, dq.n), "memset");
        check(cudaMemset(dw.p, 0, dw.n), "memset");
        const Lora l{da.p, db.p, n_in, n_out, rank, 1.0f};
        for (int ncols : {1, 8}) {
            auto us = [&](auto&& launch) {
                constexpr int kReps = 500;
                launch();
                float ms = 0;
                check(cudaEventRecord(e0, s), "record");
                for (int i = 0; i < kReps; ++i) launch();
                check(cudaEventRecord(e1, s), "record");
                check(cudaEventSynchronize(e1), "sync");
                check(cudaEventElapsedTime(&ms, e0, e1), "elapsed");
                return (double) ms * 1000.0 / kReps;
            };
            const double side = us([&] { lora_add_q8_1(l, dq.p, dy.p, ncols, s); });
            double chained = 0;   // as in a decode window: inside a PdlScope, where a launch may overlap the one before
            {
                PdlScope ps(true);
                chained = us([&] { lora_add_q8_1(l, dq.p, dy.p, ncols, s); });
            }
            const double base = us([&] { native_mmvq(8, dw.p, dq.p, dy.p, n_in, n_out, ncols, s); });
            std::printf("[%d, %d] %d columns: side path %.1f us (%.1f overlapped), Q8_0 product %.1f us\n", n_in, n_out, ncols,
                        side, chained, base);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    cudaStream_t s;
    check(cudaStreamCreate(&s), "stream");
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(s);
        return 0;
    }
    int bad = 0;
    auto fail = [&](const char* what, int n_in, int n_out, int rank, int ncols, double err) {
        std::fprintf(stderr, "FAIL %s [%d, %d] rank %d, %d columns (%.3g)\n", what, n_in, n_out, rank, ncols, err);
        ++bad;
    };

    struct Shape { int n_in, n_out, rank; };
    const Shape shapes[] = {
        {2560, 8192, 32}, {2560, 4096, 32}, {4096, 2560, 32}, {2560, 512, 32}, {8192, 2560, 32},   // the model's
        {64, 40, 1}, {256, 304, 3}, {512, 1000, 9}, {128, 16, 40}, {96, 2056, 75},
    };
    const float scale = 0.75f;
    for (const Shape& sh : shapes) {
        std::mt19937 rng(77u + sh.n_in + sh.n_out + sh.rank);
        const std::vector<uint16_t> a = bf16s(floats(rng, (size_t) sh.rank * sh.n_in, 0.05f));
        const std::vector<uint16_t> b = bf16s(floats(rng, (size_t) sh.rank * sh.n_out, 0.05f));
        Dev<uint16_t> da(a), db(b);
        const Lora l{da.p, db.p, sh.n_in, sh.n_out, sh.rank, scale};
        const int widest = 33;
        const std::vector<float> xf = floats(rng, (size_t) sh.n_in * widest, 1.0f);
        const std::vector<float> y0 = floats(rng, (size_t) sh.n_out * widest, 1.0f);
        Dev<float> dx(xf);
        Dev<uint8_t> dq(native_q8_1_bytes(sh.n_in, widest));
        native_quantize_q8_1(dx.p, dq.p, sh.n_in, widest, s);
        check(cudaStreamSynchronize(s), "quantize");
        const std::vector<uint8_t> q = dq.down();

        std::vector<float> one((size_t) sh.n_out);   // column 0 alone
        for (int ncols : {1, 3, 8, 16, 33}) {
            const std::vector<float> base(y0.begin(), y0.begin() + (size_t) sh.n_out * ncols);
            Dev<float> dy(base);
            lora_add_q8_1(l, dq.p, dy.p, ncols, s);
            check(cudaStreamSynchronize(s), "lora_add_q8_1");
            const std::vector<float> got = dy.down();
            const std::vector<uint8_t> qc(q.begin(), q.begin() + native_q8_1_bytes(sh.n_in, ncols));
            const double e = rel_err(got, reference(q8_1_values(qc, sh.n_in, ncols), a, b, base, sh.n_in, sh.n_out,
                                                    sh.rank, ncols, scale), base);
            if (e > 1e-3) fail("q8_1 against the reference", sh.n_in, sh.n_out, sh.rank, ncols, e);
            if (ncols == 1) one = got;
            else if (!std::equal(one.begin(), one.end(), got.begin()))
                fail("column 0 among others", sh.n_in, sh.n_out, sh.rank, ncols, 0);
        }

        // FP16 rows, the outputs a stride apart
        {
            const int rows = 5;
            const long long ldy = sh.n_out + 7;
            std::vector<uint16_t> x16((size_t) sh.n_in * rows);
            std::vector<double> xd(x16.size());
            for (size_t i = 0; i < x16.size(); ++i) {
                x16[i] = f16_from_f32(xf[i]);
                xd[i] = f32_from_f16(x16[i]);
            }
            std::vector<float> wide((size_t) ldy * rows, 0.0f);
            for (int r = 0; r < rows; ++r)
                std::copy_n(y0.begin() + (size_t) r * sh.n_out, sh.n_out, wide.begin() + (size_t) r * ldy);
            Dev<uint16_t> dx16(x16);
            Dev<float> dy(wide);
            lora_add_f16(l, dx16.p, dy.p, rows, ldy, s);
            check(cudaStreamSynchronize(s), "lora_add_f16");
            const std::vector<float> got = dy.down();
            std::vector<float> packed;
            for (int r = 0; r < rows; ++r)
                packed.insert(packed.end(), got.begin() + (size_t) r * ldy, got.begin() + (size_t) r * ldy + sh.n_out);
            const std::vector<float> base(y0.begin(), y0.begin() + (size_t) sh.n_out * rows);
            const double e = rel_err(packed, reference(xd, a, b, base, sh.n_in, sh.n_out, sh.rank, rows, scale), base);
            if (e > 1e-3) fail("fp16 against the reference", sh.n_in, sh.n_out, sh.rank, rows, e);
            for (int r = 0; r < rows; ++r)
                for (long long o = sh.n_out; o < ldy; ++o)
                    if (got[(size_t) r * ldy + o] != 0.0f) { fail("wrote between rows", sh.n_in, sh.n_out, sh.rank, rows, 0); r = rows; break; }
        }
    }

    // native_mmvq with an adapter attached to its weights: Q8_0, blocks of {FP16 d, 32 int8}
    {
        const int n_in = 2560, n_out = 512, rank = 32, widest = 20;
        std::mt19937 rng(5);
        std::vector<uint8_t> w((size_t) n_out * (n_in / 32) * 34);
        for (size_t b = 0; b < w.size() / 34; ++b) {
            const uint16_t d = f16_from_f32(1.0f / 127.0f);
            std::memcpy(&w[b * 34], &d, 2);
            for (int i = 0; i < 32; ++i) w[b * 34 + 2 + i] = (uint8_t) (int8_t) ((int) (rng() % 255) - 127);
        }
        const std::vector<uint16_t> a = bf16s(floats(rng, (size_t) rank * n_in, 0.05f));
        const std::vector<uint16_t> b = bf16s(floats(rng, (size_t) rank * n_out, 0.05f));
        Dev<uint8_t> dw(w), dq(native_q8_1_bytes(n_in, widest));
        Dev<uint16_t> da(a), db(b);
        Dev<float> dx(floats(rng, (size_t) n_in * widest, 1.0f));
        native_quantize_q8_1(dx.p, dq.p, n_in, widest, s);
        const Lora l{da.p, db.p, n_in, n_out, rank, scale};
        for (const bool width_free : {false, true}) {
            auto product = [&](Dev<float>& y, int ncols) {
                (width_free ? native_mmvq_width_free : native_mmvq)(8, dw.p, dq.p, y.p, n_in, n_out, ncols, s);
                check(cudaStreamSynchronize(s), "native_mmvq");
            };
            for (int ncols : {1, 5, 20}) {
                Dev<float> bare((size_t) n_out * ncols), with((size_t) n_out * ncols), after((size_t) n_out * ncols);
                lora_clear();
                product(bare, ncols);
                product(after, ncols);
                lora_add_q8_1(l, dq.p, after.p, ncols, s);
                lora_attach(dw.p, l);
                product(with, ncols);
                if (!same_bits(with.down(), after.down())) fail("native_mmvq + adapter", n_in, n_out, rank, ncols, 0);
                if (same_bits(with.down(), bare.down())) fail("the adapter changed nothing", n_in, n_out, rank, ncols, 0);
                lora_clear();
                product(with, ncols);
                if (!same_bits(with.down(), bare.down())) fail("after lora_clear", n_in, n_out, rank, ncols, 0);
            }
        }
    }

    check(cudaStreamDestroy(s), "stream destroy");
    if (bad) {
        std::fprintf(stderr, "lora_parity: %d failures\n", bad);
        return 1;
    }
    std::printf("lora_parity: ok\n");
    return 0;
}
