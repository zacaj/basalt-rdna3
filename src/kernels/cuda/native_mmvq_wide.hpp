// Internal entry point for wide (ncols > 8) exact masked-MMA MMVQ kernels.
#pragma once

namespace basalt::kernels {

/// Wide exact MMVQ for ncols > 8 (Q8_0=8, Q4_K=12, Q5_K=13, Q6_K=14).
/// Returns true if a tensor-core kernel was launched; returns false to fall back to tiled launches.
/// Every output column is bitwise identical to a single-column native_mmvq call on the same Q8_1 input.
bool native_mmvq_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream);

namespace detail {

bool launch_q80_wide(const void* weights, const void* x_q8_1, float* y,
                     int n_in, int n_out, int ncols, void* stream);

bool launch_kquant_wide(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, void* stream);

#if defined(__HIP_PLATFORM_AMD__)
/// RDNA3 Q4_K at 5..N columns on wmma iu8 (fewer columns: the multi-column dp4a kernels are as fast) (n_out % 16 == 0, n_in % 256 == 0); false = not taken. BASALT_Q4K_WMMA=0 turns it off.
bool launch_q4k_wmma(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream);
#endif

}  // namespace detail
}  // namespace basalt::kernels
