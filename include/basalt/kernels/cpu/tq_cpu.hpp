// include/basalt/kernels/cpu/tq_cpu.hpp - the trellis (APR) expert formats TQ2_T / TQK6 / TQK7 / TQP5 / TQP6 / TQP7
// (ggml types 144-149 of Agention's llama.cpp fork, the "Gyro" GGUFs) on the CPU: decode-and-dot against Q8_0
// activations, ported from Strata.  Block formats: basalt/ggml/ggml_common_tq.h.
//
// A 32768 x 4 int16 table maps a trellis state to its four codebook values at scale 2^13.  Per row:
//   S[i][k] = sum_j w16[i][32k + j] * q8[i][k][j]        exact in int32
//   acc[k]  = fma((float) S[i][k], d_w[i] * d_a[i][k], acc[k])
//   dot     = ((acc[0] + acc[1]) + (acc[2] + acc[3])) * 2^-13
// so the scalar and AVX2 kernels give the same bits, as does any token-group size.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

/// Values per block of every trellis type.
constexpr int kTqBlock = 128;
inline constexpr bool tq_supported(int type) noexcept { return type >= 144 && type <= 149; }
/// TQP5/6/7: 64 steps of 2 weights instead of 32 steps of 4.
inline constexpr bool tq_pair_layout(int type) noexcept { return type >= 147 && type <= 149; }
/// Bits per trellis step (0 for any other type).
inline constexpr int tq_kbits(int type) noexcept {
    return type == 144 ? 8 : type == 145 || type == 148 ? 6 : type == 146 || type == 149 ? 7 : type == 147 ? 5 : 0;
}
/// Bytes of a 128-value block: fp16 scale and the steps (34, 26, 30, 42, 50, 58).
inline constexpr size_t tq_block_bytes(int type) noexcept {
    return tq_supported(type) ? (size_t) (2 + (tq_pair_layout(type) ? 8 : 4) * tq_kbits(type)) : 0;
}

enum class TqIsa : int { scalar = 0, avx2 = 1 };
/// AVX2 where this CPU has it, else scalar.
TqIsa tq_isa();

/// Largest token group per call and widest row the kernels take.
inline constexpr int kTqMaxTokens = 8;
inline constexpr int kTqMaxN = 5120;

/// Rows [r0, r1) of a trellis matrix (`row_bytes` per row, `n` weights per row) against `nt` (<= 8) Q8_0
/// activations of n values: out[t][r] = w_r . a[t].
void tq_rows(TqIsa isa, int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt,
             float* const* out, int r0, int r1);
/// Gate and up rows [r0, r1) (gate at blob, up at blob + up_off): ff[t][r] = silu(g) * u.
void tq_gu_rows(TqIsa isa, int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n,
                const void* const* act, int nt, float* const* ff, int r0, int r1);

namespace tq_detail {
/// One token's Q8_0 activation unpacked: the int8 values widened to int16 and the scales as floats.
struct TqAct {
    alignas(64) int16_t q[kTqMaxN];
    alignas(64) float d[kTqMaxN / 32];
};
/// The 32768 x 4 int16 state table (filled on first use; thread-safe).
const int16_t* tq_state_table();
void tq_rows_avx2(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out,
                  int r0, int r1);
/// The pair layout (147-149).
void tq_rows_avx2_tqp(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                      float* const* out, int r0, int r1);
}  // namespace tq_detail

}  // namespace basalt::kernels::cpu
