// include/basalt/kernels/cpu/hadamard.hpp - the activation-side transform of Hadamard-folded experts (ported from
// Strata).
//
// Agention's "Gyro" GGUFs store their routed experts in a block-Hadamard-rotated basis (metadata `prism.hadamard.*`):
// each expert weight W was replaced by W' = W diag(s) H_b^T per block of b input columns, H_b the normalized
// Sylvester-Walsh-Hadamard matrix (entry (-1)^popcount(r & c) / sqrt(b)) and s a +/-1 vector of the input width.  H_b
// is orthonormal and symmetric, so W x = W' (H_b (s * x)): every activation that enters a folded weight (the gate/up
// input and the down input) is rotated first, or the weights rotated back (w = s * (H_b w')) when they are dequantized.
//
// The spec is per process: the model's pack sets it before its expert layout is loaded.  It covers every layer's gate,
// up and down (the files fold all of them; a file that folds only some is refused).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {

struct HadamardSpec {
    int block = 0;                              ///< 0: no folded experts
    std::map<int, std::vector<float>> signs;    ///< width -> +1/-1 per input value
    bool any() const { return block > 0; }
};

// inline: the GPU kernel library reads it without linking the CPU kernels
inline HadamardSpec& hadamard_state() {
    static HadamardSpec spec;
    return spec;
}
inline const HadamardSpec& hadamard_spec() { return hadamard_state(); }
inline void hadamard_set(HadamardSpec h) { hadamard_state() = std::move(h); }
/// The sign vector of `width`, or nullptr (identity signs).  Valid until the next hadamard_set.
inline const float* hadamard_signs(int width) {
    const auto it = hadamard_state().signs.find(width);
    return it == hadamard_state().signs.end() ? nullptr : it->second.data();
}
/// In place: x[i] *= signs[i] (when signs is not null), then each block of `block` values -> H_block x / sqrt(block).
void hadamard_rotate(float* x, int n, int block, const float* signs);

}  // namespace basalt::kernels::cpu
