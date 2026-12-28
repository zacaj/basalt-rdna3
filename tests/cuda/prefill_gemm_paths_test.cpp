// prefill_gemm_paths_test - the DenseGemm entries no other test reaches through the class: native (Q8_0 and a
// dequantized type), q8_multi, i8 / i8_multi and thin_multi.
//
// Each against an FP64 product of the same inputs on the CPU, and bit for bit where the interface promises the same
// bits: several outputs in one call and each alone, a scratch that holds the Q8_0 planes and one that slices them, the
// BF16 and Add epilogues against the FP32 rows, thin_multi against bf16.  Exit 77 without a CUDA device.
#include "basalt/prefill/gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using basalt::prefill::DenseGemm;
namespace q8 = basalt::prefill::q8;
namespace i8 = basalt::prefill::i8;

constexpr int64_t K = 2048;
constexpr int64_t OUTS[] = {256, 640, 128};   // output rows of the three products over one X
constexpr int64_t ROWS[] = {1, 7, 129, 600, 2048};
constexpr int kQ4_0 = 2, kQ8_0 = 8;

uint32_t rng = 12345u;
uint32_t next_bits() {
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}
float next_value() { return (next_bits() & 0xFFFFFF) / 16777216.0f * 2.0f - 1.0f; }

int failures = 0;
void check(bool ok, const char* what, int64_t T, int64_t N, double worst) {
    if (ok) return;
    ++failures;
    std::printf("FAIL %s T=%lld N=%lld worst %.3g\n", what, (long long) T, (long long) N, worst);
}

template <class V>
struct Dev {
    V* p = nullptr;
    explicit Dev(size_t n) { cudaMalloc(&p, n * sizeof(V)); cudaMemset(p, 0, n * sizeof(V)); }
    explicit Dev(const std::vector<V>& h) : Dev(h.size()) { cudaMemcpy(p, h.data(), h.size() * sizeof(V), cudaMemcpyHostToDevice); }
    ~Dev() { cudaFree(p); }
    Dev(const Dev&) = delete;
    std::vector<V> host(size_t n) const {
        std::vector<V> h(n);
        cudaDeviceSynchronize();
        cudaMemcpy(h.data(), p, n * sizeof(V), cudaMemcpyDeviceToHost);
        return h;
    }
};

// |got - ref| against the largest reference value: `tol` covers the path's own rounding of weights and sums.
void near(const std::vector<float>& got, const std::vector<double>& ref, double tol, const char* what, int64_t T, int64_t N) {
    double top = 0.0, worst = 0.0;
    for (double v : ref) top = std::fmax(top, std::fabs(v));
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = std::fabs((double) got[i] - ref[i]);
        worst = std::isfinite(d) ? std::fmax(worst, d / top) : 1e30;
    }
    check(worst <= tol, what, T, N, worst);
}

template <class V>
void same(const std::vector<V>& a, const std::vector<V>& b, const char* what, int64_t T, int64_t N) {
    check(a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(V)) == 0, what, T, N, 0.0);
}

// y[t][n] = sum_k x[t][k] w[n][k]
std::vector<double> product(const std::vector<float>& x, const std::vector<float>& w, int64_t T, int64_t N) {
    std::vector<double> y((size_t) (T * N), 0.0);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t n = 0; n < N; ++n) {
            double s = 0.0;
            for (int64_t k = 0; k < K; ++k) s += (double) x[(size_t) (t * K + k)] * (double) w[(size_t) (n * K + k)];
            y[(size_t) (t * N + n)] = s;
        }
    return y;
}

// Rows of x rounded to int8 in blocks of `block` values as the kernels do it (code = rn(x * (127 / amax)), scale
// amax / 127), as the values the codes stand for.
std::vector<float> rounded(const std::vector<float>& x, int64_t block) {
    std::vector<float> out(x.size());
    for (size_t at = 0; at < x.size(); at += (size_t) block) {
        float amax = 0.0f;
        for (int64_t i = 0; i < block; ++i) amax = std::fmax(amax, std::fabs(x[at + (size_t) i]));
        const float d = amax / 127.0f, id = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int64_t i = 0; i < block; ++i) out[at + (size_t) i] = std::nearbyintf(x[at + (size_t) i] * id) * d;
    }
    return out;
}

struct Activations {
    std::vector<uint16_t> f16;
    std::vector<float> value;
    explicit Activations(int64_t T) : f16((size_t) (T * K)), value((size_t) (T * K)) {
        for (size_t i = 0; i < f16.size(); ++i) {
            const __half h = __float2half(next_value());
            std::memcpy(&f16[i], &h, 2);
            value[i] = __half2float(h);
        }
    }
};

// ggml blocks of 32 values (Q8_0: f16 scale + 32 int8; Q4_0: f16 scale + 16 bytes of nibbles) and their values.
struct Blocks {
    std::vector<uint8_t> bytes;
    std::vector<float> value;
    Blocks(int type, int64_t N) : value((size_t) (N * K)) {
        const size_t bb = type == kQ8_0 ? 34 : 18;
        bytes.resize((size_t) (N * (K / 32)) * bb);
        for (size_t b = 0; b < bytes.size() / bb; ++b) {
            const __half h = __float2half(0.001f + 0.01f * std::fabs(next_value()));
            std::memcpy(&bytes[b * bb], &h, 2);
            const float d = __half2float(h);
            for (size_t i = 0; i + 2 < bb; ++i) {
                const uint8_t c = (uint8_t) (next_bits() >> 8);
                bytes[b * bb + 2 + i] = c;
                if (type == kQ8_0) {
                    value[b * 32 + i] = (float) (int8_t) c * d;
                } else {
                    value[b * 32 + i] = (float) ((c & 15) - 8) * d;
                    value[b * 32 + i + 16] = (float) ((c >> 4) - 8) * d;
                }
            }
        }
    }
};

std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        uint32_t u;
        std::memcpy(&u, &v[i], 4);
        out[i] = (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);   // to nearest, ties to even
    }
    return out;
}

// q8_multi and native over Q8_0, the planes all in the scratch (`big`) or sliced through it (`small_`).
void q8_paths(DenseGemm& big, DenseGemm& small_) {
    const Blocks w0(kQ8_0, OUTS[0]), w1(kQ8_0, OUTS[1]), w2(kQ8_0, OUTS[2]);
    const Blocks* w[] = {&w0, &w1, &w2};
    const Dev<uint8_t> d0(w0.bytes), d1(w1.bytes), d2(w2.bytes);
    const void* dw[] = {d0.p, d1.p, d2.p};
    for (int64_t T : ROWS) {
        const Activations x(T);
        const Dev<uint16_t> dx(x.f16);
        const std::vector<float> xq = rounded(x.value, 32);
        std::vector<float> alone[3];
        for (int i = 0; i < 3; ++i) {
            const int64_t N = OUTS[i];
            const size_t n = (size_t) (T * N);
            Dev<float> y(n), ys(n), yn(n);
            const DenseGemm::Q8Out o{dw[i], N, y.p, 0}, os{dw[i], N, ys.p, 0};
            big.q8_multi(dx.p, T, K, &o, 1, q8::Epilogue::Store);
            small_.q8_multi(dx.p, T, K, &os, 1, q8::Epilogue::Store);
            big.native(dx.p, kQ8_0, dw[i], yn.p, T, N, K);
            alone[i] = y.host(n);
            near(alone[i], product(xq, w[i]->value, T, N), 1e-5, "q8_multi against FP64", T, N);
            same(ys.host(n), alone[i], "q8_multi with the planes sliced", T, N);
            same(yn.host(n), alone[i], "native Q8_0 against q8_multi", T, N);
            big.native(dx.p, kQ8_0, dw[i], yn.p, T, N, K, 0, 1.0f);
            std::vector<float> twice = alone[i];
            for (float& v : twice) v += v;
            same(yn.host(n), twice, "native Q8_0 adding", T, N);
        }
        Dev<float> y0((size_t) (T * OUTS[0])), y1((size_t) (T * OUTS[1])), y2((size_t) (T * OUTS[2]));
        const DenseGemm::Q8Out all[] = {{dw[0], OUTS[0], y0.p, 0}, {dw[1], OUTS[1], y1.p, 0}, {dw[2], OUTS[2], y2.p, 0}};
        big.q8_multi(dx.p, T, K, all, 3, q8::Epilogue::Store);
        same(y0.host((size_t) (T * OUTS[0])), alone[0], "q8_multi of three, first", T, OUTS[0]);
        same(y1.host((size_t) (T * OUTS[1])), alone[1], "q8_multi of three, second", T, OUTS[1]);
        same(y2.host((size_t) (T * OUTS[2])), alone[2], "q8_multi of three, third", T, OUTS[2]);
        const size_t n = (size_t) (T * OUTS[0]);
        Dev<uint16_t> yb(n);
        const DenseGemm::Q8Out ob{dw[0], OUTS[0], yb.p, 0};
        big.q8_multi(dx.p, T, K, &ob, 1, q8::Epilogue::StoreBF16);
        same(yb.host(n), to_bf16(alone[0]), "q8_multi to BF16", T, OUTS[0]);
    }
}

// native over a type it dequantizes to FP16, the weight whole (`big`) or in row slices (`small_`).
void native_dequantized(DenseGemm& big, DenseGemm& small_) {
    const int64_t N = OUTS[1];
    const Blocks w(kQ4_0, N);
    const Dev<uint8_t> dw(w.bytes);
    for (int64_t T : ROWS) {
        const Activations x(T);
        const Dev<uint16_t> dx(x.f16);
        const size_t n = (size_t) (T * N);
        Dev<float> y(n), ys(n);
        big.native(dx.p, kQ4_0, dw.p, y.p, T, N, K);
        small_.native(dx.p, kQ4_0, dw.p, ys.p, T, N, K);
        const std::vector<double> ref = product(x.value, w.value, T, N);
        near(y.host(n), ref, 2e-3, "native Q4_0", T, N);
        near(ys.host(n), ref, 2e-3, "native Q4_0 in slices", T, N);
    }
}

void i8_paths(DenseGemm& gemm) {
    std::vector<int8_t> codes[3];
    std::vector<float> scales[3], value[3];
    for (int i = 0; i < 3; ++i) {
        codes[i].resize((size_t) (OUTS[i] * K));
        scales[i].resize((size_t) OUTS[i]);
        value[i].resize(codes[i].size());
        for (float& s : scales[i]) s = 0.001f + 0.01f * std::fabs(next_value());
        for (size_t j = 0; j < codes[i].size(); ++j) {
            codes[i][j] = (int8_t) ((int) (next_bits() % 255) - 127);
            value[i][j] = (float) codes[i][j] * scales[i][j / (size_t) K];
        }
    }
    const Dev<int8_t> c0(codes[0]), c1(codes[1]), c2(codes[2]);
    const Dev<float> s0(scales[0]), s1(scales[1]), s2(scales[2]);
    const void* dc[] = {c0.p, c1.p, c2.p};
    const void* ds[] = {s0.p, s1.p, s2.p};
    constexpr int64_t kMost = ROWS[4];
    const Dev<uint8_t> plane(i8::plane_bytes(kMost, K));
    gemm.bind_i8(plane.p, i8::plane_bytes(kMost, K));
    for (int64_t T : ROWS) {
        const Activations x(T);
        const Dev<uint16_t> dx(x.f16);
        const std::vector<float> xq = rounded(x.value, K);
        std::vector<float> alone[3];
        for (int i = 0; i < 3; ++i) {
            const size_t n = (size_t) (T * OUTS[i]);
            Dev<float> y(n);
            gemm.i8(dx.p, 1, dc[i], ds[i], y.p, T, OUTS[i], K);
            alone[i] = y.host(n);
            near(alone[i], product(xq, value[i], T, OUTS[i]), 1e-5, "i8 against FP64", T, OUTS[i]);
            gemm.i8(dx.p, 1, dc[i], ds[i], y.p, T, OUTS[i], K, 0, 1.0f);
            std::vector<float> twice = alone[i];
            for (float& v : twice) v += v;
            same(y.host(n), twice, "i8 adding", T, OUTS[i]);
        }
        Dev<float> y0((size_t) (T * OUTS[0])), y1((size_t) (T * OUTS[1])), y2((size_t) (T * OUTS[2]));
        const DenseGemm::I8Out all[] = {{dc[0], ds[0], OUTS[0], y0.p, 0}, {dc[1], ds[1], OUTS[1], y1.p, 0},
                                        {dc[2], ds[2], OUTS[2], y2.p, 0}};
        gemm.i8_multi(nullptr, 1, T, K, all, 3);   // the plane still holds these rows
        same(y0.host((size_t) (T * OUTS[0])), alone[0], "i8_multi of three, first", T, OUTS[0]);
        same(y1.host((size_t) (T * OUTS[1])), alone[1], "i8_multi of three, second", T, OUTS[1]);
        same(y2.host((size_t) (T * OUTS[2])), alone[2], "i8_multi of three, third", T, OUTS[2]);
        const size_t n = (size_t) (T * OUTS[0]);
        Dev<uint16_t> yb(n);
        const DenseGemm::I8Out ob{dc[0], ds[0], OUTS[0], yb.p, 0};
        gemm.i8_multi(dx.p, 1, T, K, &ob, 1, i8::Epilogue::StoreBF16);
        same(yb.host(n), to_bf16(alone[0]), "i8_multi to BF16", T, OUTS[0]);
    }
}

// thin_multi: up to three products of at most 256 rows as one launch, the bits of separate bf16 calls.
void thin_paths(DenseGemm& gemm) {
    const int64_t Ns[] = {256, 64, 128};
    std::vector<float> wv[3];
    for (int i = 0; i < 3; ++i) {
        wv[i].resize((size_t) (Ns[i] * K));
        for (float& v : wv[i]) v = next_value();
    }
    const Dev<uint16_t> w0(to_bf16(wv[0])), w1(to_bf16(wv[1])), w2(to_bf16(wv[2]));
    const uint16_t* w[] = {w0.p, w1.p, w2.p};
    for (int64_t T : ROWS) {
        std::vector<float> xv((size_t) (T * K));
        for (float& v : xv) v = next_value();
        const Dev<uint16_t> dx(to_bf16(xv));
        Dev<float> y0((size_t) (T * Ns[0])), y1((size_t) (T * Ns[1])), y2((size_t) (T * Ns[2]));
        float* y[] = {y0.p, y1.p, y2.p};
        const DenseGemm::BF16Seg seg[] = {{w[0], y[0], Ns[0], 0}, {w[1], y[1], Ns[1], 0}, {w[2], y[2], Ns[2], 0}};
        check(gemm.thin_multi(dx.p, seg, 3, T, K), "thin_multi declined", T, Ns[0], 0.0);
        const std::vector<float> together[] = {y0.host((size_t) (T * Ns[0])), y1.host((size_t) (T * Ns[1])),
                                               y2.host((size_t) (T * Ns[2]))};
        for (int i = 0; i < 3; ++i) {
            const size_t n = (size_t) (T * Ns[i]);
            Dev<float> one(n);
            gemm.bf16(dx.p, w[i], one.p, T, Ns[i], K);
            same(one.host(n), together[i], "thin_multi against bf16", T, Ns[i]);
        }
    }
}

}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("no CUDA device - skipped\n");
        return 77;
    }
    // FP16 elements of scratch: `big` holds every weight here at once; `small_` is small enough that the 640-row weight
    // goes in slices, both as Q8_0 planes and dequantized
    DenseGemm big, small_;
    std::string err;
    if (!big.init(nullptr, 2 * (OUTS[0] + OUTS[1] + OUTS[2]) * K, err) || !small_.init(nullptr, 200 * K, err)) {
        std::fprintf(stderr, "prefill gemm paths: %s\n", err.c_str());
        return 1;
    }
    const size_t act = q8::act_bytes(ROWS[4], K);
    const Dev<uint8_t> plane(act), plane_small(act);
    big.bind_i8(plane.p, act);
    small_.bind_i8(plane_small.p, act);

    q8_paths(big, small_);
    std::printf("q8_multi, native Q8_0: %d failure(s)\n", failures);
    int seen = failures;
    native_dequantized(big, small_);
    std::printf("native dequantized:    %d failure(s)\n", failures - seen);
    seen = failures;
    i8_paths(big);
    std::printf("i8, i8_multi:          %d failure(s)\n", failures - seen);
    seen = failures;
    thin_paths(big);
    std::printf("thin_multi:            %d failure(s)\n", failures - seen);
    std::printf("prefill gemm paths: %s\n", failures ? "FAILED" : "OK");
    return failures ? 1 : 0;
}
