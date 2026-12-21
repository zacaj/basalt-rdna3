// src/models/museglimmer/kernels/stq_hip_stubs.cpp - the dense STQ-Trellis entry points on HIP: not ported (the trellis decode
// and the block-scaled mxf8f6f4 MMA have no RDNA3 form). A pack with STQ tensors is refused at load on HIP (see model.cpp),
// so the gemm entries are never reached; the scratch sizes are zero so a Q4_K pack reserves nothing for them.
#include "basalt/models/museglimmer/stq_dense.hpp"

#include <atomic>
#include <stdexcept>

namespace basalt::models::museglimmer {
namespace {
[[noreturn]] void unported(const char* what) {
    throw std::runtime_error(std::string("museglimmer ") + what + ": STQ-Trellis packs are not supported on HIP");
}
std::atomic<int> g_mode{(int) StqPromptMode::Mxfp8All};
}  // namespace

StqPromptMode stq_prompt_mode() { return (StqPromptMode) g_mode.load(); }
void stq_set_prompt_mode(StqPromptMode m) { g_mode.store((int) m); }
size_t stq_decode_scratch_bytes(int, int64_t, int64_t) { return 0; }
void stq_decode_scratch_init(StqDecodeScratch&, void*, int, int64_t, int64_t) {}
size_t stq_prompt_scratch_bytes(int, int64_t, int64_t) { return 0; }
void stq_prompt_scratch_init(StqPromptScratch&, void*, int, int64_t, int64_t) {}
void stq_dense_prepare_device() {}
void stq_dense_gemm(const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqDecodeScratch&, void*) { unported("stq_dense_gemm"); }
void stq_dense_swiglu(const StqDenseMat&, const StqDenseMat&, const void*, bool, uint16_t*, float*, int, const StqDecodeScratch&, void*) { unported("stq_dense_swiglu"); }
void stq_dense_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqDecodeScratch&, void*) { unported("stq_dense_mlp"); }
void stq_dense_gemm_prepped(const StqDenseMat&, float*, int64_t, int, const StqDecodeScratch&, void*) { unported("stq_dense_gemm_prepped"); }
void stq_rms_norm_f32(const float*, const float*, float, int, int, float*, void*) { unported("stq_rms_norm_f32"); }
void stq_prompt_gemm(const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqPromptScratch&, void*) { unported("stq_prompt_gemm"); }
void stq_prompt_swiglu(const StqDenseMat&, const StqDenseMat&, const void*, bool, float*, uint16_t*, int, const StqPromptScratch&, void*) { unported("stq_prompt_swiglu"); }
void stq_prompt_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const void*, bool, float*, int64_t, int, const StqPromptScratch&, void*) { unported("stq_prompt_mlp"); }
void stq_prompt_norm_mlp(const StqDenseMat&, const StqDenseMat&, const StqDenseMat&, const float*, const float*, float, float*, int64_t, int, const StqPromptScratch&, void*) { unported("stq_prompt_norm_mlp"); }

}  // namespace basalt::models::museglimmer
