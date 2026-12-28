// src/kernels/cuda/dequant_bf16.cu - see include/basalt/kernels/dequant_bf16.hpp.
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "dequant_blocks.cuh"
#include "basalt/kernels/cpu/tq_cpu.hpp"

namespace basalt::kernels {

bool dequant_bf16_supported(int ggml_type) noexcept {
    int a, b;
    return geometry(ggml_type, a, b);
}

namespace {
// the formats only the decode kernels' unpackers read (iq_kernels.cu): Q2_K, the IQ types but IQ4_NL and IQ4_XS, the
// FP4 / FP8 block formats, and the trellis experts
bool via_iq(int t) {
    return t == 10 || (t >= 16 && t <= 19) || t == 21 || t == 22 || t == 29 || t == 39 || t == 40 || t == 46 ||
           cpu::tq_supported(t);
}
}  // namespace

void dequant_f16(int ggml_type, const void* blocks, int64_t row0, int64_t rows, int64_t cols, uint16_t* out,
                 void* stream) {
    if (via_iq(ggml_type)) {
        iq_dequant_rows_f16(ggml_type, (const uint8_t*) blocks + (size_t) row0 * iq_row_bytes(ggml_type, cols), rows, cols,
                            out, stream);
        return;
    }
    launch<H16>(ggml_type, blocks, row0, rows, cols, reinterpret_cast<H16*>(out), stream);
}

}  // namespace basalt::kernels
