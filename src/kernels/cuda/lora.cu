// src/kernels/cuda/lora.cu - the side path of a LoRA adapter: y += scale * B (A x), after the matrix's own product.
#include "basalt/kernels/lora.hpp"
#include "basalt/kernels/pdl.hpp"

#include "native_mmvq_common.cuh"   // Q81Block

#include <algorithm>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace basalt::kernels {
namespace {

constexpr int LORA_THREADS = 256, LORA_WARPS = LORA_THREADS / 32;
constexpr int LORA_RANKS_AT_ONCE = 4;       // a warp's ranks per pass over x
constexpr int LORA_MAX_SPLIT = 8;          // blocks a column's output rows are split over, at few columns
constexpr int LORA_WIDE_COLS = 16;         // from this many columns on, one block per column

__device__ __forceinline__ float lora_bf16(uint32_t h) { return __uint_as_float(h << 16); }

// eight BF16 values (one 16-byte load), low half of each word first
__device__ __forceinline__ void lora_bf16x8(const uint4 w, float* v) {
    v[0] = lora_bf16(w.x & 0xffffu); v[1] = __uint_as_float(w.x & 0xffff0000u);
    v[2] = lora_bf16(w.y & 0xffffu); v[3] = __uint_as_float(w.y & 0xffff0000u);
    v[4] = lora_bf16(w.z & 0xffffu); v[5] = __uint_as_float(w.z & 0xffff0000u);
    v[6] = lora_bf16(w.w & 0xffffu); v[7] = __uint_as_float(w.w & 0xffff0000u);
}

// the activation's values 8 j .. 8 j + 7 in column c
struct LoraActQ81 {
    const Q81Block* x;
    int blocks;
    __device__ __forceinline__ void load(int c, int j, float* v) const {
        const Q81Block& q = x[(size_t) c * blocks + j / 4];
        const float d = __half2float(q.ds.x);
        const int8_t* p = q.qs + (j % 4) * 8;
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(p), hi = *reinterpret_cast<const uint32_t*>(p + 4);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = d * (float) (int8_t) (lo >> (8 * i));
            v[i + 4] = d * (float) (int8_t) (hi >> (8 * i));
        }
    }
};
struct LoraActF16 {
    const uint16_t* x;
    int n_in;
    __device__ __forceinline__ void load(int c, int j, float* v) const {
        const uint32_t* p = reinterpret_cast<const uint32_t*>(x + (size_t) c * n_in) + 4 * j;
        const uint32_t w[4] = {p[0], p[1], p[2], p[3]};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[2 * i] = __half2float(__ushort_as_half((uint16_t) w[i]));
            v[2 * i + 1] = __half2float(__ushort_as_half((uint16_t) (w[i] >> 16)));
        }
    }
};

// Each block computes t = A x itself, then adds scale * B t to its own output rows.  t: warp w takes the ranks w, w + 8,
// ...; lane l the values' eights l, l + 32, ... .  Rows: a thread takes eight at a time.  Loads are 16 bytes wide and
// several are in flight at once: one value per load made a launch wait out memory latency 320 times in a row.
// t and every output row's sum do not depend on how the rows are split over blocks.
template <class Act>
__global__ void lora_add_kernel(const uint16_t* a, const uint16_t* b, Act x, float* y, int n_in, int n_out, int rank,
                                float scale, long long ldy) {
    __shared__ float t[kLoraMaxRank];
    pdl_wait();   // x and y are the kernels' before this one; only the launch overlaps them
    const int c = blockIdx.y, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const uint4* a8 = reinterpret_cast<const uint4*>(a);
    for (int first = warp; first < rank; first += LORA_WARPS * LORA_RANKS_AT_ONCE) {
        const int n = min(LORA_RANKS_AT_ONCE, (rank - first + LORA_WARPS - 1) / LORA_WARPS);
        float s[LORA_RANKS_AT_ONCE] = {};
#pragma unroll 2
        for (int j = lane; j < n_in / 8; j += 32) {
            uint4 w[LORA_RANKS_AT_ONCE];
#pragma unroll
            for (int q = 0; q < LORA_RANKS_AT_ONCE; ++q)
                if (q < n) w[q] = a8[(size_t) (first + q * LORA_WARPS) * (n_in / 8) + j];
            float v[8];
            x.load(c, j, v);
#pragma unroll
            for (int q = 0; q < LORA_RANKS_AT_ONCE; ++q) {
                if (q >= n) continue;
                float u[8];
                lora_bf16x8(w[q], u);
#pragma unroll
                for (int i = 0; i < 8; ++i) s[q] += u[i] * v[i];
            }
        }
        for (int q = 0; q < n; ++q) {
            float sum = s[q];
            for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, off);
            if (lane == 0) t[first + q * LORA_WARPS] = sum;
        }
    }
    __syncthreads();
    const int eights = n_out / 8, per_block = (eights + (int) gridDim.x - 1) / (int) gridDim.x;
    const int begin = (int) blockIdx.x * per_block, end = min(eights, begin + per_block);
    const uint4* b8 = reinterpret_cast<const uint4*>(b);
    for (int e = begin + (int) threadIdx.x; e < end; e += LORA_THREADS) {
        float d[8] = {};
#pragma unroll 8
        for (int r = 0; r < rank; ++r) {
            float u[8];
            lora_bf16x8(b8[(size_t) r * eights + e], u);
            const float tr = t[r];
#pragma unroll
            for (int i = 0; i < 8; ++i) d[i] += u[i] * tr;
        }
        float* out = y + (size_t) c * ldy + (size_t) e * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] += scale * d[i];
    }
}

template <class Act>
void lora_launch(const Lora& l, Act x, float* y, long long cols, long long ldy, void* stream) {
    if (cols <= 0) return;
    if (y == nullptr || stream == nullptr) throw std::invalid_argument("lora: needs an output and an explicit stream");
    const int split = cols >= LORA_WIDE_COLS ? 1 : std::min(LORA_MAX_SPLIT, (l.n_out / 8 + LORA_THREADS - 1) / LORA_THREADS);
    constexpr long long kMaxGridY = 65535;
    if (cols > kMaxGridY) throw std::invalid_argument("lora: too many columns for one launch");
    launch_pdl(lora_add_kernel<Act>, dim3((unsigned) split, (unsigned) cols), dim3(LORA_THREADS), 0, (cudaStream_t) stream,
               l.a, l.b, x, y, l.n_in, l.n_out, l.rank, l.scale, ldy);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("lora launch: ") + cudaGetErrorString(e));
}

std::unordered_map<const void*, Lora>& lora_registry() {
    static std::unordered_map<const void*, Lora> r;
    return r;
}

}  // namespace

void lora_attach(const void* weights, const Lora& l) {
    if (weights == nullptr || l.a == nullptr || l.b == nullptr || l.n_out < 8 || l.n_out % 8 != 0 || l.n_in < 32 ||
        l.n_in % 32 != 0 || l.rank < 1 || l.rank > kLoraMaxRank || (reinterpret_cast<uintptr_t>(l.a) & 15) != 0 ||
        (reinterpret_cast<uintptr_t>(l.b) & 15) != 0)
        throw std::invalid_argument("lora: unsupported shape (rank 1.." + std::to_string(kLoraMaxRank) +
                                    ", n_in a multiple of 32, n_out of 8, A and B 16-byte aligned)");
    lora_registry()[weights] = l;
}

void lora_clear() { lora_registry().clear(); }

const Lora* lora_of(const void* weights) noexcept {
    const auto& r = lora_registry();
    if (r.empty()) return nullptr;
    const auto it = r.find(weights);
    return it == r.end() ? nullptr : &it->second;
}

void lora_add_q8_1(const Lora& l, const void* x_q8_1, float* y, int ncols, void* stream) {
    lora_launch(l, LoraActQ81{static_cast<const Q81Block*>(x_q8_1), l.n_in / 32}, y, ncols, l.n_out, stream);
}

void lora_add_f16(const Lora& l, const uint16_t* x, float* y, long long rows, long long ldy, void* stream) {
    lora_launch(l, LoraActF16{x, l.n_in}, y, rows, ldy, stream);
}

}  // namespace basalt::kernels
