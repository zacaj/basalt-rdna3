// src/models/museglimmer/kernels/q4k_ops.cu - the small kernels a Q4_K pack's forward needs beside the native Q4_K products: the
// embedding rows (dequantized Q4_K, then the weightless RMS norm), a weighted RMS norm over fp32 rows and a bf16 widening.
#include "basalt/models/museglimmer/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer {
namespace {

constexpr int kThreads = 256;

__device__ __forceinline__ float block_sum(float v, float* part) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = 0.f;
    for (int i = 0; i < kThreads / 32; ++i) t += part[i];
    __syncthreads();
    return t;
}

// element `e` (0..255) of a Q4_K block: ggml's dequantize_row_q4_K
__device__ __forceinline__ float q4k_value(const uint8_t* blk, int e) {
    const float d = __half2float(*reinterpret_cast<const __half*>(blk)), dmin = __half2float(*reinterpret_cast<const __half*>(blk + 2));
    const uint8_t* sc = blk + 4;
    const uint8_t* qs = blk + 16;
    const int g = e >> 6, hi = (e >> 5) & 1, l = e & 31, j = g * 2 + hi;
    uint8_t s, m;
    if (j < 4) {
        s = sc[j] & 63;
        m = sc[j + 4] & 63;
    } else {
        s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
    }
    const uint8_t byte = qs[g * 32 + l];
    const int q = hi ? (byte >> 4) : (byte & 0xF);
    return d * (float) s * (float) q - dmin * (float) m;
}

// grid: a row each; thread t takes element t of each 256-value block
template<bool BF16>   // the table's rows: Q4_K blocks, or BF16 values
__global__ void __launch_bounds__(kThreads) embed_q4k_kernel(const uint8_t* table, int64_t n_rows, const int32_t* tokens, int width, float eps,
                                                             float* out, bool norm) {
    __shared__ float part[kThreads / 32];
    const int64_t tok = tokens[blockIdx.x];
    const int blocks = width / 256;
    float* o = out + (size_t) blockIdx.x * width;
    float ss = 0.f;
    if (tok >= 0 && tok < n_rows) {
        const uint8_t* row = table + (size_t) tok * blocks * (BF16 ? 512 : 144);
        for (int b = 0; b < blocks; ++b) {
            float v;
            if constexpr (BF16) v = __uint_as_float((uint32_t) reinterpret_cast<const uint16_t*>(row)[b * 256 + threadIdx.x] << 16);
            else v = q4k_value(row + (size_t) b * 144, threadIdx.x);
            o[b * 256 + threadIdx.x] = v;
            ss += v * v;
        }
    } else {
        for (int b = 0; b < blocks; ++b) o[b * 256 + threadIdx.x] = 0.f;
    }
    if (!norm) return;
    const float tot = block_sum(ss, part);
    const float inv = rsqrtf(tot / (float) width + eps);
    for (int b = 0; b < blocks; ++b) o[b * 256 + threadIdx.x] *= inv;
}

// out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * w (w null: no weight)
__global__ void __launch_bounds__(kThreads) rms_rows_kernel(const float* x, const float* w, float eps, int width, float* out) {
    __shared__ float part[kThreads / 32];
    const float* xr = x + (size_t) blockIdx.x * width;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) ss += xr[i] * xr[i];
    const float tot = block_sum(ss, part);
    const float inv = rsqrtf(tot / (float) width + eps);
    float* o = out + (size_t) blockIdx.x * width;
    for (int i = threadIdx.x; i < width; i += kThreads) o[i] = xr[i] * inv * (w ? w[i] : 1.0f);
}

__global__ void swiglu_kernel(const float* gate, const float* up, float* out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float g = gate[i];
        out[i] = g / (1.0f + expf(-g)) * up[i];
    }
}

__global__ void widen_kernel(const uint16_t* in, float* out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __uint_as_float((uint32_t) in[i] << 16);
}

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("museglimmer ") + what + ": " + cudaGetErrorString(e));
}

}  // namespace

void embed_rows_q4k(const void* table, int64_t n_rows, const int32_t* tokens, int rows, int width, float eps, float* out, void* stream,
                    bool norm, bool bf16) {
    if (rows <= 0) return;
    if (width % 256) throw std::invalid_argument("museglimmer embed_rows_q4k: a row is whole 256-value blocks");
    const uint8_t* t = static_cast<const uint8_t*>(table);
    if (bf16) embed_q4k_kernel<true><<<rows, kThreads, 0, (cudaStream_t) stream>>>(t, n_rows, tokens, width, eps, out, norm);
    else embed_q4k_kernel<false><<<rows, kThreads, 0, (cudaStream_t) stream>>>(t, n_rows, tokens, width, eps, out, norm);
    check("embed_rows_q4k");
}

void rms_norm_rows(const float* x, const float* w, float eps, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(x, w, eps, width, out);
    check("rms_norm_rows");
}

void swiglu_f32(const float* gate, const float* up, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_kernel<<<(unsigned) std::min<int64_t>((n + 255) / 256, 65535), 256, 0, (cudaStream_t) stream>>>(gate, up, out, n);
    check("swiglu_f32");
}

void widen_bf16(const uint16_t* in, float* out, int64_t n, void* stream) {
    if (n <= 0) return;
    widen_kernel<<<(unsigned) std::min<int64_t>((n + 255) / 256, 65535), 256, 0, (cudaStream_t) stream>>>(in, out, n);
    check("widen_bf16");
}

}  // namespace basalt::models::museglimmer
