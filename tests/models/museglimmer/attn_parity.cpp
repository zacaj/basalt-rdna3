// tests/models/museglimmer/attn_parity.cpp - prompt and decode attention against a CPU reference in double over the same
// queries and fp16 or int8 keys and values: 32 query heads over 2 key/value heads of 128, a sliding-window layer (window 2048, its ring
// of 4128 cells) and a global one, rows that start past the window, the output times sigmoid of the gate. Exits 77
// without a GPU. Cases follow PierpaoloPernici's community port.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace mg = basalt::models::museglimmer;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_failures;
}

void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("FAIL cuda: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

double fp16(float x) { return (double) __half2float(__float2half_rn(x)); }

// the FP8 caches' values: E4M3's positive values by code, E2M1's magnitudes by code
float e4m3(int b) { return (b >> 3) ? (8 + (b & 7)) / 8.f * std::ldexp(1.f, (b >> 3) - 7) : (b & 7) / 8.f * std::ldexp(1.f, -6); }
int e4m3_nearest(float a) {
    int best = 0;
    for (int b = 1; b < 127; ++b)
        if (std::fabs(e4m3(b) - a) < std::fabs(e4m3(best) - a)) best = b;
    return best;
}
constexpr float kE2m1[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};

// One layer: `rows` positions from pos0 over keys [max(0, p - window + 1), p] (window 0: [0, p]), a cache of `cap` cells.
void run(const char* name, int window, int64_t cap, int64_t pos0, int rows, double q_std,
         mg::KvType type = mg::KvType::F16, bool decode = false, bool flash = false) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    const int64_t keys = pos0 + rows;
    std::mt19937 rng(1234 + window);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> q((size_t) rows * H * HD), gate((size_t) rows * H * HD), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = (float) (nd(rng) * q_std);
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cell_bytes = mg::kv_cell_bytes(type, KV, HD);
    // Leave different amounts of padding between K and V cells to catch a copy using the other plane's stride.
    const int64_t ks = cell_bytes + (decode ? 16 : 0), vs = cell_bytes + (decode ? 32 : 0);
    // Keep the values actually stored in the cache for the double reference.
    auto pack = [&](std::vector<float>& x, int64_t stride) {
        std::vector<uint8_t> cache((size_t) (cap * stride));
        for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) {
            auto* cell = cache.data() + (p % cap) * stride;
            for (int i = 0; i < KV * HD; ++i) {
                float& value = x[(size_t) (p * KV * HD + i)];
                if (type == mg::KvType::F8) {
                    const int code = e4m3_nearest(std::fabs(value)) | (value < 0 ? 0x80 : 0);
                    cell[i] = (uint8_t) code;
                    value = (value < 0 ? -1.f : 1.f) * e4m3(code & 127);
                } else if (type == mg::KvType::N4) {   // [n_kv][HD / 2] codes, then [n_kv][HD / 16] group scales
                    const int group = i / mg::kKvGroup4;
                    uint8_t& sc = cell[KV * HD / 2 + group];
                    if (i % mg::kKvGroup4 == 0) {
                        float amax = 0;
                        for (int e = 0; e < mg::kKvGroup4; ++e) amax = std::max(amax, std::fabs(x[(size_t) (p * KV * HD + i + e)]));
                        sc = (uint8_t) std::max(1, e4m3_nearest(amax / 6));
                    }
                    const float v = std::fabs(value) / e4m3(sc);
                    int m = 0;
                    for (int c = 1; c < 8; ++c)
                        if (std::fabs(kE2m1[c] - v) < std::fabs(kE2m1[m] - v)) m = c;
                    const int code = m | (value < 0 ? 8 : 0);
                    cell[i / 2] = (uint8_t) (i & 1 ? cell[i / 2] | (code << 4) : code);
                    value = (value < 0 ? -1.f : 1.f) * kE2m1[m] * e4m3(sc);
                } else if (type == mg::KvType::F16) {
                    const __half v = __float2half_rn(value);
                    std::memcpy(cell + i * 2, &v, 2);
                } else {
                    const int group = i / mg::kKvGroup;
                    const float scale = (4 + group) / 128.f;
                    const __half sc = __float2half_rn(scale);
                    if (i % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + group * 2, &sc, 2);
                    const int code = std::clamp((int) std::round(value / scale), -127, 127);
                    cell[i] = (uint8_t) code;
                    value = (float) code * scale;
                }
            }
        }
        return cache;
    };
    const auto kc = pack(kf, ks), vc = pack(vf, vs);
    float *dq, *dg, *dout;
    void *dk, *dv;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, gate.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    mg::AttnPrompt a;
    a.q = dq, a.pos0 = pos0, a.gate = dg, a.ld_gate = (int64_t) H * HD, a.out = dout;
    a.sh.n_head = H, a.sh.n_kv = KV, a.sh.rot = 0, a.sh.window = window;
    a.kv.k = dk, a.kv.v = dv, a.kv.cap = cap;
    a.kv_type = type, a.kv.cs = ks, a.kv.vcs = vs;
    auto attend = [&](int n, float* dst) {
        const size_t count = (size_t) n * H * HD;
        if (!decode) {
            mg::attn_prompt(a, n, nullptr);
            ck(cudaMemcpy(dst, dout, count * sizeof(float), cudaMemcpyDeviceToHost));
            return;
        }
        std::vector<int32_t> pos(n);
        for (int r = 0; r < n; ++r) pos[r] = (int32_t) (a.pos0 + r);
        int32_t* dp;
        float* scratch;
        ck(cudaMalloc(&dp, n * sizeof(int32_t)));
        ck(cudaMemcpy(dp, pos.data(), n * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t bytes = mg::attn_scratch_floats(n, H, HD) * sizeof(float);
        ck(cudaMalloc(&scratch, bytes));
        ck(cudaMemset(scratch, 0xFF, bytes));
        mg::Attn d;
        d.q = a.q, d.pos = dp, d.gate = a.gate, d.ld_gate = a.ld_gate, d.sh = a.sh;
        d.kv.c[0] = a.kv, d.kv_type = type, d.max_keys = keys;
        d.scratch = scratch, d.act = dout;
        d.flash = flash, d.chunk_min = flash ? 128 : d.chunk_min;
        mg::attn_decode(d, n, nullptr);
        std::vector<uint16_t> bits(count);
        ck(cudaMemcpy(bits.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
        if (!window) {
            // A captured graph covers the full context even on its shortest call. Unused chunks stay untouched.
            std::vector<uint8_t> partial(bytes), replay(bytes);
            ck(cudaMemcpy(partial.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            d.max_keys = std::max<int64_t>(keys, 524288);
            ck(cudaMemset(scratch, 0xFF, bytes));
            ck(cudaMemset(dout, 0xFF, count * sizeof(uint16_t)));
            mg::attn_decode(d, n, nullptr);
            ck(cudaMemcpy(replay.data(), scratch, bytes, cudaMemcpyDeviceToHost));
            std::vector<uint16_t> wide(count);
            ck(cudaMemcpy(wide.data(), dout, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            check(partial == replay && bits == wide, "global decode partials and output match at full grid size");
        }
        std::transform(bits.begin(), bits.end(), dst, basalt::kernels::f32_from_bf16);
        ck(cudaFree(scratch));
        ck(cudaFree(dp));
    };
    std::vector<float> out(q.size()), again(q.size());
    attend(rows, out.data());
    attend(rows, again.data());
    void *sk = nullptr, *sv = nullptr;
    if (!decode && type == mg::KvType::I8) {
        const size_t bytes = (size_t)cap * KV * HD * sizeof(__half);
        ck(cudaMalloc(&sk, bytes));
        ck(cudaMalloc(&sv, bytes));
        a.stage_k = sk;
        a.stage_v = sv;
        a.stage_bytes = bytes;
        attend(rows, again.data());
        check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
              "INT8 prompt with expanded planes matches inline bits");
        a.stage_bytes = (size_t)std::min(cap, keys) * KV * HD * sizeof(__half) - 1;
        attend(rows, again.data());
        check(std::memcmp(out.data(), again.data(), q.size() * sizeof(float)) == 0,
              "undersized planes fall back to inline");
        a.stage_bytes = bytes;
        attend(rows, out.data());
        attend(rows, again.data());
    }
    // Check every seventh row and the last. The prompt rounds its queries to fp16.
    // Decode keeps the residual as a second term, so compare against the full query.
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    double max_relative = 0, worst_ref = 0, worst_out = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; r = r + 7 < rows || r == rows - 1 ? r + 7 : rows - 1) {
        const int64_t p = pos0 + r, lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double d = 0;
                for (int i = 0; i < HD; ++i)
                    d += (decode ? (double) qr[i] : fp16(qr[i])) * fp16(kf[(size_t) ((j * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = d;
                mx = std::max(mx, d);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((j * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - out[at]);
                max_err = std::max(max_err, e);
                if (decode && o != 0.0 && e / std::fabs(o) > max_relative) {
                    max_relative = e / std::fabs(o);
                    worst_ref = o;
                    worst_out = out[at];
                }
                sum_sq += e * e, ref_sq += o * o;
            }
        }
        if (r == rows - 1) break;
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    if (decode)
        std::printf("max relative error %.3g at reference %.6g, output %.6g\n", max_relative, worst_ref, worst_out);
    check(rel < 2e-3 && max_err < 2e-2, name);
    check(std::equal(out.begin(), out.end(), again.begin(), [](float x, float y) { return std::memcmp(&x, &y, 4) == 0; }),
          "the same bits on a second call");
    // Recompute the last position alone with the same prefix and ring contents.
    const size_t at = (size_t) (rows - 1) * H * HD;
    a.q = dq + at, a.gate = dg + at, a.pos0 += rows - 1;
    attend(1, again.data());
    check(std::memcmp(again.data(), out.data() + at, H * HD * 4) == 0, "the same bits alone and at the end of a batch");
    if (sk) ck(cudaFree(sk));
    if (sv) ck(cudaFree(sv));
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

// A tree window of `rows` rows from w0 (global or sliding `window`, ring of `cap` cells): row r hangs under one of the
// few rows before it, writes its key and value at cell position w0 + r, and reads its ancestors' cells for the window's
// keys.  Each row is checked against the FP64 attention over its path; `flash`: its bits also against a plain one-row
// window whose cache holds that path at the path's positions.
void run_tree(const char* name, int window, int64_t cap, int64_t w0, int rows, mg::KvType type, bool flash) {
    constexpr int H = 32, KV = 2, HD = mg::kHeadDim, G = H / KV;
    std::mt19937 rng(99 + (int) w0);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<int> depth(rows), parent(rows, -1);
    for (int r = 1; r < rows; ++r) {
        parent[r] = r - 1 - (int) (rng() % (unsigned) std::min(r, 3));
        depth[r] = depth[parent[r]] + 1;
    }
    std::vector<int32_t> tree((size_t) rows * mg::kTreeSlots, 0), pos(rows);
    std::vector<std::vector<int>> path(rows);
    for (int r = 0; r < rows; ++r) {
        for (int a = r; a >= 0; a = parent[a]) path[r].insert(path[r].begin(), a);
        tree[(size_t) r * mg::kTreeSlots] = (int32_t) w0;
        for (int d = 0; d <= depth[r]; ++d) tree[(size_t) r * mg::kTreeSlots + 1 + d] = (int32_t) (w0 + path[r][d]);
        pos[r] = (int32_t) (w0 + depth[r]);
    }
    const int64_t keys = w0 + rows;
    std::vector<float> q((size_t) rows * H * HD), gate(q.size()), kf((size_t) keys * KV * HD), vf(kf.size());
    for (float& x : q) x = nd(rng) * 0.25f;
    for (float& x : gate) x = nd(rng);
    for (float& x : kf) x = nd(rng);
    for (float& x : vf) x = nd(rng);
    const int64_t cs = mg::kv_cell_bytes(type, KV, HD) + 16;
    auto put = [&](std::vector<uint8_t>& cache, int64_t p, std::vector<float>& x, int64_t from) {
        uint8_t* cell = cache.data() + (p % cap) * cs;
        for (int i = 0; i < KV * HD; ++i) {
            float& value = x[(size_t) (from * KV * HD + i)];
            if (type == mg::KvType::F16) {
                const __half v = __float2half_rn(value);
                std::memcpy(cell + i * 2, &v, 2);
            } else {
                const float scale = (4 + i / mg::kKvGroup) / 128.f;
                const __half sc = __float2half_rn(scale);
                if (i % mg::kKvGroup == 0) std::memcpy(cell + KV * HD + i / mg::kKvGroup * 2, &sc, 2);
                const int code = std::clamp((int) std::round(value / scale), -127, 127);
                cell[i] = (uint8_t) code;
                value = (float) code * scale;
            }
        }
    };
    std::vector<uint8_t> kc((size_t) (cap * cs)), vc(kc.size());
    for (int64_t p = std::max<int64_t>(0, keys - cap); p < keys; ++p) put(kc, p, kf, p), put(vc, p, vf, p);
    float *dq, *dg, *dout;
    void *dk, *dv;
    int32_t *dp, *dt;
    float* scratch;
    ck(cudaMalloc(&dq, q.size() * 4));
    ck(cudaMalloc(&dg, q.size() * 4));
    ck(cudaMalloc(&dout, q.size() * 4));
    ck(cudaMalloc(&dk, kc.size()));
    ck(cudaMalloc(&dv, vc.size()));
    ck(cudaMalloc(&dp, rows * sizeof(int32_t)));
    ck(cudaMalloc(&dt, tree.size() * sizeof(int32_t)));
    ck(cudaMalloc(&scratch, mg::attn_scratch_floats(rows, H, HD) * sizeof(float)));
    ck(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dg, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dk, kc.data(), kc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dv, vc.data(), vc.size(), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dp, pos.data(), rows * sizeof(int32_t), cudaMemcpyHostToDevice));
    ck(cudaMemcpy(dt, tree.data(), tree.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    mg::Attn d;
    d.q = dq, d.pos = dp, d.gate = dg, d.ld_gate = (int64_t) H * HD;
    d.sh.n_head = H, d.sh.n_kv = KV, d.sh.rot = 0, d.sh.window = window;
    d.kv.c[0].k = dk, d.kv.c[0].v = dv, d.kv.c[0].cap = cap, d.kv.c[0].cs = cs, d.kv.c[0].vcs = cs;
    d.kv_type = type, d.max_keys = keys, d.scratch = scratch, d.act = dout, d.tree = dt;
    d.flash = flash, d.chunk_min = flash ? 128 : d.chunk_min;
    mg::attn_decode(d, rows, nullptr);
    std::vector<uint16_t> bits((size_t) rows * H * HD);
    ck(cudaMemcpy(bits.data(), dout, bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    double max_err = 0, sum_sq = 0, ref_sq = 0;
    std::vector<double> s;
    for (int r = 0; r < rows; ++r) {
        const int64_t p = pos[r], lo = window > 0 ? std::max<int64_t>(0, p - window + 1) : 0;
        const auto at_key = [&](int64_t j) { return j < w0 ? j : w0 + path[r][(size_t) (j - w0)]; };
        for (int h = 0; h < H; ++h) {
            const int kh = h / G;
            const float* qr = &q[((size_t) r * H + h) * HD];
            s.assign((size_t) (p - lo + 1), 0.0);
            double mx = -1e300;
            for (int64_t j = lo; j <= p; ++j) {
                double dot = 0;
                for (int i = 0; i < HD; ++i) dot += (double) qr[i] * fp16(kf[(size_t) ((at_key(j) * KV + kh) * HD + i)]);
                s[(size_t) (j - lo)] = dot;
                mx = std::max(mx, dot);
            }
            double l = 0;
            for (double& x : s) l += (x = std::exp(x - mx));
            for (int i = 0; i < HD; ++i) {
                double o = 0;
                for (int64_t j = lo; j <= p; ++j) o += s[(size_t) (j - lo)] * fp16(vf[(size_t) ((at_key(j) * KV + kh) * HD + i)]);
                const size_t at = ((size_t) r * H + h) * HD + i;
                o = o / l / (1.0 + std::exp(-(double) gate[at]));
                const double e = std::fabs(o - basalt::kernels::f32_from_bf16(bits[at]));
                max_err = std::max(max_err, e);
                sum_sq += e * e, ref_sq += o * o;
            }
        }
    }
    const double rel = std::sqrt(sum_sq / std::max(ref_sq, 1e-300));
    std::printf("%s: max abs error %.3g, relative rms %.3g\n", name, max_err, rel);
    check(rel < 2e-3 && max_err < 2e-2, name);
    if (flash) {
        // the row alone in a plain window: the path's keys copied to the path's positions
        int differ = 0;
        for (int r = 0; r < rows; ++r) {
            std::vector<uint8_t> pk = kc, pv = vc;
            for (int dd = 0; dd <= depth[r]; ++dd) {
                std::memcpy(pk.data() + ((w0 + dd) % cap) * cs, kc.data() + ((w0 + path[r][dd]) % cap) * cs, (size_t) cs);
                std::memcpy(pv.data() + ((w0 + dd) % cap) * cs, vc.data() + ((w0 + path[r][dd]) % cap) * cs, (size_t) cs);
            }
            ck(cudaMemcpy(dk, pk.data(), pk.size(), cudaMemcpyHostToDevice));
            ck(cudaMemcpy(dv, pv.data(), pv.size(), cudaMemcpyHostToDevice));
            mg::Attn one = d;
            one.q = dq + (size_t) r * H * HD, one.gate = dg + (size_t) r * H * HD, one.pos = dp + r, one.tree = nullptr;
            mg::attn_decode(one, 1, nullptr);
            std::vector<uint16_t> alone((size_t) H * HD);
            ck(cudaMemcpy(alone.data(), dout, alone.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
            differ += std::memcmp(alone.data(), bits.data() + (size_t) r * H * HD, alone.size() * sizeof(uint16_t)) != 0;
        }
        if (differ) std::printf("%s: %d of %d rows differ from the row alone\n", name, differ, rows);
        check(differ == 0, "a tree row has the bits of its path's one-row window");
    }
    ck(cudaFree(scratch));
    ck(cudaFree(dt));
    ck(cudaFree(dp));
    cudaFree(dq), cudaFree(dg), cudaFree(dout), cudaFree(dk), cudaFree(dv);
}

}  // namespace

int main() {
#if defined(__HIP_PLATFORM_AMD__)
    const bool kHip = true;
#else
    const bool kHip = false;
#endif
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    run("sliding window 2048, ring of 4128, rows 3000..3299", 2048, 4128, 3000, 300, 0.25);
    run("global, rows 2048..2347 over every key", 0, 2048 + 300, 2048, 300, 0.25);
    run("global, sharp scores, rows 0..199", 0, 200, 0, 200, 0.6);
    run("int8, global, expanded planes", 0, 4352, 4096, 160, 0.25, mg::KvType::I8);
    run("int8, global, both sides of a tile boundary", 0, 128, 29, 68, 0.25, mg::KvType::I8);
    run("int8, sliding window, ring wrap", 2048, 4128, 4093, 99, 0.25, mg::KvType::I8);
    run("int8 decode, unequal cell strides", 0, 128, 29, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, one and two tiles in the same group", 0, 1088, 1017, 63, 0.25, mg::KvType::I8, true);
    run("int8 decode, across 4096 keys", 0, 4160, 4089, 16, 0.25, mg::KvType::I8, true);
    run("int8 decode, unequal strides across ring wrap", 2048, 4128, 4120, 16, 0.25, mg::KvType::I8, true);
#if defined(__HIP_PLATFORM_AMD__)
    // the native-WMMA flash kernel (Attn::flash), every cache format
    const mg::KvType kinds[] = {mg::KvType::F16, mg::KvType::I8, mg::KvType::F8, mg::KvType::N4};
    const char* names[] = {"fp16", "int8", "fp8", "nvfp4"};
    for (int k = 0; k < 4; ++k) {
        char name[96];
        std::snprintf(name, sizeof name, "flash %s, one and two tiles in the same group", names[k]);
        run(name, 0, 1088, 1017, 63, 0.25, kinds[k], true, true);
        std::snprintf(name, sizeof name, "flash %s, across 4096 keys", names[k]);
        run(name, 0, 4160, 4089, 16, 0.25, kinds[k], true, true);
        std::snprintf(name, sizeof name, "flash %s, unequal strides across ring wrap", names[k]);
        run(name, 2048, 4128, 4120, 16, 0.25, kinds[k], true, true);
    }
#endif
    for (int flash = 0; flash < (kHip ? 2 : 1); ++flash) {   // tree windows (drafted decode)
        const std::string how = flash ? "flash tree" : "tree";
        run_tree((how + ", int8, 16 rows over a chunk boundary").c_str(), 0, 1088, 1017, 16, mg::KvType::I8, flash);
        run_tree((how + ", fp16, across 4096 keys").c_str(), 0, 4160, 4089, 16, mg::KvType::F16, flash);
        run_tree((how + ", int8, sliding window over a ring wrap").c_str(), 2048, 4128, 4120, 16, mg::KvType::I8, flash);
        run_tree((how + ", int8, a short prefix").c_str(), 0, 128, 9, 16, mg::KvType::I8, flash);
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
