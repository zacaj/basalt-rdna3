// tests/kernels/tq_parity.cpp - the trellis (Gyro) experts: CPU rows, GPU grouped decode and the prompt dequantizer.
//
//     build/tq_parity
//
// Random blobs (every trellis type, 2048 x 512), with and without the Hadamard folding:
// (a) the CPU's AVX2 rows are bit for bit its scalar rows;
// (b) the GPU dequantizer's fp16 weights give the CPU rows' products (two independent decoders);
// (c) with the folding, the dequantizer's weights times x are the stored weights times H (s x);
// (d) native_expert_act_rows + native_expert_grouped are the CPU experts (quantize, rows, SwiGLU, rows) within the
//     int8 codebook's and the two activation quantizers' tolerance.
#include "basalt/kernels/cpu/hadamard.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/tq_cpu.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace cpu = basalt::kernels::cpu;
namespace k = basalt::kernels;

namespace {
constexpr int H = 2048, FF = 512, NT = 5;

#define CK(x) do { if ((x) != cudaSuccess) { std::fprintf(stderr, "line %d: %s: %s\n", __LINE__, #x, cudaGetErrorString(cudaGetLastError())); std::exit(1); } } while (0)

// sum |a - b| / sum |b|
double rel(const std::vector<float>& a, const std::vector<float>& b) {
    double n = 0, d = 0;
    for (size_t i = 0; i < b.size(); ++i) {
        if (!std::isfinite(a[i])) return 1e30;
        n += std::fabs((double) a[i] - b[i]);
        d += std::fabs(b[i]);
    }
    return n / (d + 1e-30);
}

int failures = 0;
void check(const char* what, int gu, int dn, bool had, double got, double tol) {
    const bool ok = got <= tol;
    std::printf("  %-44s types %d/%d %s: %.3g (<= %.3g) %s\n", what, gu, dn, had ? "folded" : "plain ", got, tol, ok ? "ok" : "FAIL");
    if (!ok) ++failures;
}

// random trellis blocks with scales of a trained expert's order
void fill_blocks(uint8_t* p, size_t bytes, size_t block, std::mt19937& rng) {
    std::uniform_real_distribution<float> d(0.004f, 0.02f);
    for (size_t at = 0; at + block <= bytes; at += block) {
        const uint16_t s = k::f16_from_f32(d(rng));
        std::memcpy(p + at, &s, 2);
        for (size_t i = 2; i < block; ++i) p[at + i] = (uint8_t) rng();
    }
}

void set_folding(bool on, std::mt19937& rng) {
    cpu::HadamardSpec h;
    if (on) {
        h.block = 128;
        for (const int w : {H, FF}) {
            auto& s = h.signs[w];
            s.resize((size_t) w);
            for (auto& v : s) v = (rng() & 1) ? 1.0f : -1.0f;
        }
    }
    cpu::hadamard_set(std::move(h));
}

std::vector<float> cpu_rows(cpu::TqIsa isa, int type, const uint8_t* w, size_t row_bytes, int n_in, int rows,
                            const std::vector<float>& x, int nt) {
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(type, type, n_in, FF, f, err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(1); }
    // Q8_0 activations of x (no rotation: the callers pass what the rows read)
    cpu::HadamardSpec saved = cpu::hadamard_spec();
    cpu::hadamard_set({});
    std::vector<std::vector<uint8_t>> q((size_t) nt, std::vector<uint8_t>(f.act_bytes));
    std::vector<const void*> act((size_t) nt);
    for (int t = 0; t < nt; ++t) {
        cpu::native_quant_act(f, x.data() + (size_t) t * n_in, q[(size_t) t].data());
        act[(size_t) t] = q[(size_t) t].data();
    }
    cpu::hadamard_set(std::move(saved));
    std::vector<float> out((size_t) nt * rows);
    std::vector<float*> op((size_t) nt);
    for (int t = 0; t < nt; ++t) op[(size_t) t] = out.data() + (size_t) t * rows;
    cpu::tq_rows(isa, type, w, row_bytes, n_in, act.data(), nt, op.data(), 0, rows);
    return out;
}

// the fp16 weights of the prompt path's dequantizer, as floats
std::vector<float> gpu_weights(int type, const uint8_t* w, int64_t rows, int width, cudaStream_t s) {
    const size_t bytes = (size_t) rows * (width / 128) * cpu::tq_block_bytes(type);
    uint8_t* dw = nullptr;
    uint16_t* dq = nullptr;
    CK(cudaMalloc(&dw, bytes));
    CK(cudaMalloc(&dq, (size_t) rows * width * 2));
    CK(cudaMemcpy(dw, w, bytes, cudaMemcpyHostToDevice));
    k::iq_dequant_rows_f16(type, dw, rows, width, dq, s);
    std::vector<uint16_t> h((size_t) rows * width);
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(h.data(), dq, h.size() * 2, cudaMemcpyDeviceToHost));
    cudaFree(dw);
    cudaFree(dq);
    std::vector<float> f(h.size());
    for (size_t i = 0; i < h.size(); ++i) f[i] = k::f32_from_f16(h[i]);
    return f;
}

std::vector<float> matvec(const std::vector<float>& w, int rows, int n_in, const std::vector<float>& x, int nt) {
    std::vector<float> y((size_t) nt * rows);
    for (int t = 0; t < nt; ++t)
        for (int r = 0; r < rows; ++r) {
            double s = 0;
            for (int i = 0; i < n_in; ++i) s += (double) w[(size_t) r * n_in + i] * x[(size_t) t * n_in + i];
            y[(size_t) t * rows + r] = (float) s;
        }
    return y;
}

void matrices(int type, cudaStream_t s, std::mt19937& rng) {
    constexpr int rows = 64;
    for (const int n_in : {H, FF}) {
        const size_t row_bytes = (size_t) (n_in / 128) * cpu::tq_block_bytes(type);
        std::vector<uint8_t> w(row_bytes * rows);
        fill_blocks(w.data(), w.size(), cpu::tq_block_bytes(type), rng);
        std::normal_distribution<float> g(0.f, 1.f);
        std::vector<float> x((size_t) NT * n_in);
        for (auto& v : x) v = g(rng);

        set_folding(false, rng);
        const auto sc = cpu_rows(cpu::TqIsa::scalar, type, w.data(), row_bytes, n_in, rows, x, NT);
        if (cpu::tq_isa() == cpu::TqIsa::avx2) {
            const auto av = cpu_rows(cpu::TqIsa::avx2, type, w.data(), row_bytes, n_in, rows, x, NT);
            const bool same = std::memcmp(sc.data(), av.data(), sc.size() * 4) == 0;
            check("CPU AVX2 == scalar (bits)", type, n_in, false, same ? 0.0 : 1.0, 0.0);
        }
        const auto wf = gpu_weights(type, w.data(), rows, n_in, s);
        check("GPU dequantizer x activations vs CPU rows", type, n_in, false, rel(matvec(wf, rows, n_in, x, NT), sc), 1e-2);

        set_folding(true, rng);
        const auto wu = gpu_weights(type, w.data(), rows, n_in, s);
        std::vector<float> hx = x;
        for (int t = 0; t < NT; ++t)
            cpu::hadamard_rotate(hx.data() + (size_t) t * n_in, n_in, 128, cpu::hadamard_signs(n_in));
        check("GPU unrotated weights x == stored x H(s x)", type, n_in, true,
              rel(matvec(wu, rows, n_in, x, NT), matvec(wf, rows, n_in, hx, NT)), 2e-3);
        set_folding(false, rng);
    }
}

void grouped(int gu, int dn, bool folded, cudaStream_t s, std::mt19937& rng) {
    set_folding(folded, rng);
    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(gu, dn, H, FF, f, err)) { std::fprintf(stderr, "%s\n", err.c_str()); std::exit(1); }
    if (!k::native_expert_supported(gu, dn, H, FF)) { check("native_expert_supported", gu, dn, folded, 1.0, 0.0); return; }
    const k::NativeExpertLayout L = k::native_expert_layout(gu, dn, H, FF);
    if (L.bytes != f.bytes || L.up_off != f.up_off || L.down_off != f.down_off || L.gu_row != f.gu_row || L.d_row != f.d_row) {
        check("GPU layout == CPU layout", gu, dn, folded, 1.0, 0.0);
        return;
    }
    constexpr int GROUPS = 3;
    std::vector<uint8_t> blobs(f.bytes * GROUPS);
    for (int g = 0; g < GROUPS; ++g) {
        fill_blocks(blobs.data() + g * f.bytes, f.down_off, cpu::tq_block_bytes(gu), rng);
        fill_blocks(blobs.data() + g * f.bytes + f.down_off, f.bytes - f.down_off, cpu::tq_block_bytes(dn), rng);
    }
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) NT * H);
    for (auto& v : x) v = nd(rng);
    // group g's entries: tokens
    const std::vector<std::vector<int>> plan = {{0, 1, 2, 3, 4, 2, 1}, {4}, {3, 0}};
    std::vector<int32_t> start, dst, tok;
    for (const auto& p : plan) {
        start.push_back((int32_t) tok.size());
        for (const int t : p) { dst.push_back((int32_t) tok.size()); tok.push_back(t); }
    }
    start.push_back((int32_t) tok.size());
    const int ne = (int) tok.size(), ng = (int) plan.size();

    // CPU reference
    std::vector<float> ref((size_t) ne * H);
    for (int g = 0; g < ng; ++g)
        for (int e = start[g]; e < start[g + 1]; ++e) {
            const uint8_t* blob = blobs.data() + g * f.bytes;
            std::vector<uint8_t> act(f.act_bytes), hq(f.h_bytes);
            cpu::native_quant_act(f, x.data() + (size_t) tok[e] * H, act.data());
            std::vector<float> ff(FF);
            const void* ap = act.data();
            float* fp = ff.data();
            cpu::native_gu_rows(f, blob, &ap, 1, &fp, 0, FF);
            cpu::native_quant_h(f, ff.data(), hq.data());
            const void* hp = hq.data();
            float* op = ref.data() + (size_t) dst[e] * H;
            cpu::native_down_rows(f, blob, &hp, 1, &op, 0, H);
        }

    uint8_t* dblobs = nullptr;
    void *dact = nullptr, *scr = nullptr;
    float *dx = nullptr, *out = nullptr;
    unsigned long long* ptr = nullptr;
    int32_t *dstart = nullptr, *dcount = nullptr, *ddst = nullptr, *dtok = nullptr;
    CK(cudaMalloc(&dblobs, blobs.size()));
    CK(cudaMalloc(&dact, NT * k::native_expert_act_bytes(f)));
    CK(cudaMalloc(&scr, k::native_expert_scratch_bytes(L, ne)));
    CK(cudaMalloc(&dx, x.size() * 4));
    CK(cudaMalloc(&out, (size_t) ne * H * 4));
    CK(cudaMalloc(&ptr, ng * 8));
    CK(cudaMalloc(&dstart, (ng + 1) * 4));
    CK(cudaMalloc(&dcount, 4));
    CK(cudaMalloc(&ddst, ne * 4));
    CK(cudaMalloc(&dtok, ne * 4));
    std::vector<unsigned long long> hp;
    for (int g = 0; g < ng; ++g) hp.push_back((unsigned long long) (dblobs + g * f.bytes));
    const int32_t count = ng;
    CK(cudaMemcpy(dblobs, blobs.data(), blobs.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ptr, hp.data(), hp.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dstart, start.data(), start.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dcount, &count, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ddst, dst.data(), dst.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dtok, tok.data(), tok.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(out, 0, (size_t) ne * H * 4));
    k::native_expert_act_rows(f, dx, NT, dact, s);
    {   // the activation blocks alone: q8_1 {half2 d/sum, 32 codes} against the CPU's Q8_0 {half d, 32 codes}
        std::vector<uint8_t> gq(NT * k::native_expert_act_bytes(f));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(gq.data(), dact, gq.size(), cudaMemcpyDeviceToHost));
        std::vector<float> ga, ca;
        for (int t = 0; t < NT; ++t) {
            std::vector<uint8_t> act(f.act_bytes);
            cpu::native_quant_act(f, x.data() + (size_t) t * H, act.data());
            for (int b = 0; b < H / 32; ++b) {
                const uint8_t* g = gq.data() + (size_t) (t * (H / 32) + b) * 36;
                const uint8_t* c = act.data() + (size_t) b * 34;
                uint16_t gd, cd;
                std::memcpy(&gd, g, 2);
                std::memcpy(&cd, c, 2);
                for (int i = 0; i < 32; ++i) {
                    ga.push_back(k::f32_from_f16(gd) * (int8_t) g[4 + i]);
                    ca.push_back(k::f32_from_f16(cd) * (int8_t) c[2 + i]);
                }
            }
        }
        check("GPU activation blocks vs CPU", gu, dn, folded, rel(ga, ca), 1e-3);
    }
    k::native_expert_grouped(L, ptr, dstart, dcount, ddst, dtok, ng, ne, dact, scr, out, s, 0);
    std::vector<float> got((size_t) ne * H);
    CK(cudaStreamSynchronize(s));
    CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
    check("GPU grouped experts vs CPU experts", gu, dn, folded, rel(got, ref), 3e-2);
    for (void* p : {(void*) dblobs, dact, scr, (void*) dx, (void*) out, (void*) ptr, (void*) dstart, (void*) dcount,
                    (void*) ddst, (void*) dtok})
        cudaFree(p);
    set_folding(false, rng);
}

}  // namespace

int main() {
    std::mt19937 rng(1234);
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    for (const int type : {144, 145, 146, 147, 148, 149}) matrices(type, s, rng);
    for (const bool folded : {false, true}) {
        grouped(144, 144, folded, s, rng);   // Gyro-M
        grouped(148, 149, folded, s, rng);   // Gyro-L
        grouped(145, 146, folded, s, rng);
        grouped(147, 147, folded, s, rng);
    }
    std::printf(failures ? "FAILED: %d\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
