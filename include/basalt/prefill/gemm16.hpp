#pragma once
// The 16-bit tensor-core GEMM of the prompt path on RDNA3 (src/prefill/gemm16.cu).  On other devices gemm16_fits is false.
#include <cstdint>

namespace basalt::prefill {

/// Whether `gemm16` takes this product: K a multiple of 64, 16-byte aligned operands, beta 0 or 1.
bool gemm16_fits(const uint16_t* X, const uint16_t* W, int64_t T, int64_t N, int64_t K, float beta);

/// Y[T, N] (FP32, row stride ldy) = X[T, K] . W[N, K]^T (+ Y when beta is 1), X and W both FP16 (`f16`) or both BF16.
/// Each output is one FP32 chain over K, so its bits do not depend on T, N or how the rows are split.  False when the
/// launch failed.
bool gemm16(bool f16, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
            float beta, void* stream);

/// The same against W given as [N][K] GGUF blocks of `ggml_type` (any type dequant_f16 takes), X in FP16: W is
/// dequantized into `scratch` a slice of rows at a time.  False when the scratch holds no row or a launch failed.
bool gemm16_blocks(int ggml_type, const void* blocks, const uint16_t* X, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy, uint16_t* scratch, int64_t scratch_elems, void* stream);

}  // namespace basalt::prefill
