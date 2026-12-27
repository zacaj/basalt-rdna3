// include/basalt/models/qwen4exp/prefill/gemm.hpp - the shared prompt projections (basalt/prefill/gemm.hpp) with what
// only Qwen4 / Flash-Next need: the warm-ups, and matrices that are in VRAM only as 8-bit copies (hc_fused.hpp).
#pragma once

#include <cstdint>
#include <string>

#include "basalt/prefill/gemm.hpp"

namespace basalt::prefill {

class Gemm : public DenseGemm {
public:
    /// Creates the current device's cuBLAS handle ahead of the first `init_external` there, which then takes it, and
    /// warms the prompt path's kernels. A server calls this before sizing the expert cache so the handle's device memory
    /// is already out of the free figure the cache is sized from.
    static bool prepare_handle(std::string& err);

    /// The PLE block's two BF16 products at `rows` tokens (the key's and the value's shapes), run once over zeroed memory
    /// on the calling thread when the device has headroom for the temporary buffers: cuBLAS loads the kernel it picks
    /// for a new row count on its first launch (ten-odd milliseconds), which a chunk's last, shorter sub-batch would
    /// otherwise pay with the GPU idle.  When VRAM is tight, the prompt path loads the kernel in its own buffers
    /// instead of oversubscribing device memory.  The call blocks until the warm-up is done; each row count warms once
    /// per engine lifetime.
    static void warm_ple_products(int64_t rows);

    /// `bf16`, or, when W is an 8-bit copy standing for a BF16 matrix that is not
    /// in VRAM (hc_fused.hpp), the same product with W's row slices dequantized to BF16 in the scratch.
    void bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0);

    /// Up to three `bf16_w` products over the same X: Y_i[T, N_i] = X . W_i^T.  When every W_i is a resident BF16 matrix the
    /// thin kernel takes (at most 256 rows each), they run as ONE launch (X is read once); the same bits as separate calls.
    void bf16_multi(const uint16_t* X, const BF16Seg* segs, int n, int64_t T, int64_t K);

    /// W [N, K] as BF16 rows for a kernel of the caller's own, the values `bf16_w` multiplies by: W itself, or its 8-bit
    /// copy dequantized into the scratch (valid until the next product that uses the scratch).  nullptr: the
    /// scratch cannot hold the N rows at once.
    const uint16_t* bf16_rows(const uint16_t* W, int64_t N, int64_t K);
};

/// fp16(silu(g) * u), saturated, of `rows` rows of `width` BF16 values (out may be g or u).
void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t rows, int64_t width, void* stream);

}  // namespace basalt::prefill
