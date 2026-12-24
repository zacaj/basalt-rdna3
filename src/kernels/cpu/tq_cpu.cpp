// src/kernels/cpu/tq_cpu.cpp - see basalt/kernels/cpu/tq_cpu.hpp: the state table, the scalar reference kernel, the
// ISA choice, and the Hadamard transform of folded experts (hadamard.hpp).  Ported from Strata.  Built for the
// baseline x86-64; the AVX2 rows are tq_avx2.cpp.
#include "basalt/kernels/cpu/tq_cpu.hpp"
#include "basalt/kernels/cpu/hadamard.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"   // cpu_avx2_ok
#include "basalt/ggml/ggml_common_tq.h"
#include "tq_states.hpp"

#include <cmath>
#include <memory>
#include <mutex>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#define BASALT_TQ_X86 1
#endif

namespace basalt::kernels::cpu {
namespace {

alignas(64) int16_t g_table[(tq_detail::kTqStateMask + 1) * 4];

void fill_table() {
    for (uint32_t s = 0; s <= tq_detail::kTqStateMask; ++s) {
        const uint32_t x = s * 0x9e3779b1u;
        const uint32_t pts[2] = {x >> 21, (x >> 10) & 2047u};   // the hash's two codebook points
        for (int h = 0; h < 2; ++h)
            for (int j = 0; j < 2; ++j) {
                // fp16 * 2^13 is exact in float; round half away from zero, as the fork's ggml-cpu table does
                const float v = tq_detail::tq_half_to_float(tq_lut_f16[2 * pts[h] + j]) * 8192.0f;
                g_table[4 * s + 2 * h + j] = (int16_t) (v < 0.0f ? v - 0.5f : v + 0.5f);
            }
    }
}

// The scalar kernel of both layouts.  4 weights a step (TQ2_T / TQK): 32 steps, one table row each.  2 weights a step
// (TQP): 64 steps, the first pair of the state's row.
template <int KB, bool PAIR>
void rows_scalar(const uint8_t* w, size_t row_bytes, int n, const tq_detail::TqAct* const* a, int nt, float* const* out,
                 int r0, int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + (PAIR ? 8 : 4) * KB;
    constexpr int steps = PAIR ? 64 : 32, per = PAIR ? 2 : 4;
    const int16_t* tab = tq_detail::tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        float acc[kTqMaxTokens][4] = {};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            const float dx = tq_detail::tq_half_to_float(tq_detail::tq_ld16(blk));
            uint32_t st[steps];
            if constexpr (PAIR) tq_detail::tq_states_tqp<KB>(blk + 2, st);
            else tq_detail::tq_states<KB>(blk + 2, st);
            for (int t = 0; t < nt; ++t) {
                const int16_t* q = a[t]->q + 128 * i;
                for (int k = 0; k < 4; ++k) {
                    int32_t s = 0;
                    for (int j = 0; j < steps / 4; ++j) {
                        const int16_t* wv = tab + 4 * st[(steps / 4) * k + j];
                        const int16_t* qv = q + 32 * k + per * j;
                        for (int c = 0; c < per; ++c) s += wv[c] * qv[c];
                    }
                    acc[t][k] = std::fma((float) s, dx * a[t]->d[4 * i + k], acc[t][k]);
                }
            }
        }
        for (int t = 0; t < nt; ++t)
            out[t][r] = ((acc[t][0] + acc[t][1]) + (acc[t][2] + acc[t][3])) * (1.0f / 8192.0f);
    }
}

void unpack_act(const void* q8_0, int n, tq_detail::TqAct& a) {
    const uint8_t* p = (const uint8_t*) q8_0;
    for (int b = 0; b < n / 32; ++b, p += 34) {   // block_q8_0: fp16 d, 32 x int8
        a.d[b] = tq_detail::tq_half_to_float(tq_detail::tq_ld16(p));
        const int8_t* q = (const int8_t*) (p + 2);
        for (int j = 0; j < 32; ++j) a.q[32 * b + j] = q[j];
    }
}

// the activations of one call, unpacked once for all its rows
struct ActSet {
    tq_detail::TqAct act[kTqMaxTokens];
    const tq_detail::TqAct* ptr[kTqMaxTokens];
};

const ActSet& unpack_all(const void* const* act, int n, int nt) {
    thread_local std::unique_ptr<ActSet> set;
    if (!set) set.reset(new ActSet);
    for (int t = 0; t < nt; ++t) {
        unpack_act(act[t], n, set->act[t]);
        set->ptr[t] = &set->act[t];
    }
    return *set;
}

void rows_on(TqIsa isa, int type, const uint8_t* w, size_t row_bytes, int n, const tq_detail::TqAct* const* a, int nt,
             float* const* out, int r0, int r1) {
    const int kb = tq_kbits(type);
    const bool pair = tq_pair_layout(type);
#if defined(BASALT_TQ_X86)
    if (isa == TqIsa::avx2) {
        if (pair) tq_detail::tq_rows_avx2_tqp(kb, w, row_bytes, n, a, nt, out, r0, r1);
        else tq_detail::tq_rows_avx2(kb, w, row_bytes, n, a, nt, out, r0, r1);
        return;
    }
#else
    (void) isa;
#endif
    if (pair) {
        if (kb == 5) rows_scalar<5, true>(w, row_bytes, n, a, nt, out, r0, r1);
        else if (kb == 6) rows_scalar<6, true>(w, row_bytes, n, a, nt, out, r0, r1);
        else rows_scalar<7, true>(w, row_bytes, n, a, nt, out, r0, r1);
    } else {
        if (kb == 8) rows_scalar<8, false>(w, row_bytes, n, a, nt, out, r0, r1);
        else if (kb == 6) rows_scalar<6, false>(w, row_bytes, n, a, nt, out, r0, r1);
        else rows_scalar<7, false>(w, row_bytes, n, a, nt, out, r0, r1);
    }
}

}  // namespace

namespace tq_detail {
const int16_t* tq_state_table() {
    static std::once_flag once;
    std::call_once(once, fill_table);
    return g_table;
}
}  // namespace tq_detail

TqIsa tq_isa() {
#if defined(BASALT_TQ_X86)
    static const TqIsa isa = cpu_avx2_ok() ? TqIsa::avx2 : TqIsa::scalar;
    return isa;
#else
    return TqIsa::scalar;
#endif
}

void tq_rows(TqIsa isa, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
             float* const* out, int r0, int r1) {
    const ActSet& s = unpack_all(act, n, nt);
    rows_on(isa, type, w, row_bytes, n, s.ptr, nt, out, r0, r1);
}

void tq_gu_rows(TqIsa isa, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act,
                int nt, float* const* ff, int r0, int r1) {
    const ActSet& s = unpack_all(act, n, nt);
    thread_local std::vector<float> gbuf, ubuf;
    const size_t nr = (size_t) r1;   // row r of token t at [t * r1 + r]
    if (gbuf.size() < nr * kTqMaxTokens) {
        gbuf.resize(nr * kTqMaxTokens);
        ubuf.resize(nr * kTqMaxTokens);
    }
    float* gp[kTqMaxTokens];
    float* up[kTqMaxTokens];
    for (int t = 0; t < nt; ++t) {
        gp[t] = gbuf.data() + (size_t) t * nr;
        up[t] = ubuf.data() + (size_t) t * nr;
    }
    rows_on(isa, type, blob, gu_row, n, s.ptr, nt, gp, r0, r1);
    rows_on(isa, type, blob + up_off, gu_row, n, s.ptr, nt, up, r0, r1);
    for (int t = 0; t < nt; ++t)
        for (int r = r0; r < r1; ++r) {
            const float g = gp[t][r];
            ff[t][r] = (g / (1.f + std::exp(-g))) * up[t][r];
        }
}

void hadamard_rotate(float* x, int n, int block, const float* signs) {
    if (signs)
        for (int i = 0; i < n; ++i) x[i] *= signs[i];
    const float scale = 1.0f / std::sqrt((float) block);
    for (int b0 = 0; b0 < n; b0 += block) {
        float* v = x + b0;
        // the in-place fast Walsh-Hadamard transform in natural (Sylvester) order: entry (-1)^popcount(r & c)
        for (int len = 1; len < block; len <<= 1)
            for (int i = 0; i < block; i += len << 1)
                for (int j = i; j < i + len; ++j) {
                    const float a = v[j], c = v[j + len];
                    v[j] = a + c;
                    v[j + len] = a - c;
                }
        for (int i = 0; i < block; ++i) v[i] *= scale;
    }
}

}  // namespace basalt::kernels::cpu
