#pragma once

#include <cstdint>

namespace basalt::kernels {

// A LoRA adapter beside one weight matrix W [n_out][n_in]: every product y = W x by that matrix also adds
// scale * B (A x), so W itself stays as it was quantized.  A is [rank][n_in] and B [rank][n_out], both BF16 and both
// on the device (B by rank, not by output row, so a launch's threads read it side by side).
struct Lora {
    const uint16_t* a = nullptr;
    const uint16_t* b = nullptr;
    int n_in = 0, n_out = 0, rank = 0;
    float scale = 0.0f;   ///< the user's scale times alpha / rank
};

constexpr int kLoraMaxRank = 256;

/// The adapters of the process, keyed by the matrix's device pointer: the products below a model's layer code
/// (native_mmvq, the prompt path's GEMM) look their weights up here.  Attach and clear while nothing is running.
/// Throws std::invalid_argument on a shape the kernel does not take (rank 1..kLoraMaxRank, n_in a multiple of 32,
/// n_out of 8, A and B 16-byte aligned).
void lora_attach(const void* weights, const Lora& l);
void lora_clear();
/// The adapter of `weights`, or nullptr.  A kernel that reads a matrix's blocks itself, not through native_mmvq or the
/// prompt path, must not run on a matrix that has one.
const Lora* lora_of(const void* weights) noexcept;

/// y[c * n_out + o] += scale * (B (A x_c))[o] for ncols activation columns given as Q8_1 blocks (native_mmvq's x).
/// FP32 throughout; a column's bits do not depend on ncols.  No scratch: safe in recorded graphs and across streams.
void lora_add_q8_1(const Lora& l, const void* x_q8_1, float* y, int ncols, void* stream);

/// The same for FP16 rows x [rows][n_in] (the prompt path's activations), y's rows ldy floats apart.
void lora_add_f16(const Lora& l, const uint16_t* x, float* y, long long rows, long long ldy, void* stream);

}  // namespace basalt::kernels
