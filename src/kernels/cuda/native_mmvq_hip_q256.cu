// src/kernels/cuda/native_mmvq_hip_q256.cu - RDNA3 window kernel for the GGUF types native_q4k_wmma_kernel does not take
// (Q2_K, Q3_K, Q5_K, Q6_K, IQ1, IQ2, IQ3, IQ4_XS): y[cols][n_out] = W . the q8_1 columns, 16 columns a wave, where the
// matrix-vector kernels take 8 a launch.  The kernel is Strata's (MIT, the notice is in native_mmvq_hip_q256_decode.cuh).
// Its sums run in another order than the one-column kernels': same values to rounding, not the same bits.
#include "basalt/kernels/native_mmvq.hpp"

#if defined(__HIP_PLATFORM_AMD__)
#include "native_mmvq_hip_q256_decode.cuh"

#include "basalt/kernels/cuda_launch.hpp"
#include "basalt/log.hpp"

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace basalt::kernels {
namespace hip_q256 {
namespace {

template <int QT, int NT, int NWAVES, bool SPLIT_K, bool FusedSiLUMul>
__global__ void __launch_bounds__(NWAVES * 32) k_hip_wmma_q256(
    const uint8_t* __restrict__ weights,
    const Q81Block* __restrict__ xq,
    float* __restrict__ y,
    int K, int N, int T, int t_base, int n_splits) {
#if GLIMMER_HIP_HAS_WMMA
    constexpr int T_TILE = NT * 16;
    constexpr int BN = NWAVES * 16;
    constexpr int BBYTES = Quant256Traits<QT>::kBlockBytes;
    constexpr int W_WORDS = (BBYTES + 3) / 4;
    constexpr int W_STRIDE = W_WORDS | 1;  // ODD uint32 stride -> ZERO LDS bank conflicts!
    const int T_cur = min(T_TILE, T - t_base);
    if (T_cur <= 0) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int n0 = static_cast<int>(blockIdx.x) * BN + wave * 16;
    const int row = n0 + l16;
    const bool valid = row < N;

    const int chunks = K >> 8;
    const int nb32   = K >> 5;
    const int split_id = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
    const int ch_start = SPLIT_K ? ((chunks * split_id) / n_splits) : 0;
    const int ch_end   = SPLIT_K ? ((chunks * (split_id + 1)) / n_splits) : chunks;
    const size_t rbytes = static_cast<size_t>(chunks) * static_cast<size_t>(BBYTES);
    const Q81Block* xq_tile = xq + static_cast<size_t>(t_base) * static_cast<size_t>(nb32);

    // Precompute clamped row pointers ONCE outside K-loop (0 branches, 0 64-bit muls inside K-loop!).
    const uint8_t* w_ptrs[8];
    const int r_sub = lane >> 4;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const int g_row = min(n0 + p * 2 + r_sub, N - 1);
        w_ptrs[p] = weights + static_cast<size_t>(g_row) * rbytes;
    }

    constexpr int XS32_R = Quant256Traits<QT>::kNeedsXs32 ? 8 : 1;
    constexpr int XS16_R = Quant256Traits<QT>::kNeedsXs16 ? 16 : 1;
    __shared__ alignas(8) int8_t s_xq[T_TILE][kXqRowBytes];
    __shared__ float s_dx[8][T_TILE];
    __shared__ float s_xs32[XS32_R][T_TILE];
    __shared__ float s_xs16[XS16_R][T_TILE];
    __shared__ alignas(4) uint32_t s_w[NWAVES][16][W_STRIDE];

    f32x8_t acc[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[nt] = f32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    constexpr int THREADS = NWAVES * 32;
    constexpr int XQ_ITERS = (T_TILE * 8) / THREADS;  // 1 for NT=1 NW=4, 2 for NT=2 NW=4!
    auto stage_xq = [&](int ch_idx) {
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = it * THREADS + tid;
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const bool tk_ok = (tk < T_cur);
            const int tk_clamped = tk_ok ? tk : (T_cur - 1);
            const Q81Block& blk = xq_tile[static_cast<size_t>(tk_clamped) * nb32 + ch_idx * 8 + b];
            const __half2 ds = __ldg(&blk.ds);
            const float dx = tk_ok ? __low2float(ds) : 0.0f;
            s_dx[b][tk] = dx;
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(blk.qs);
            const uint32_t x0 = __ldg(s32 + 0), x1 = __ldg(s32 + 1), x2 = __ldg(s32 + 2), x3 = __ldg(s32 + 3);
            const uint32_t x4 = __ldg(s32 + 4), x5 = __ldg(s32 + 5), x6 = __ldg(s32 + 6), x7 = __ldg(s32 + 7);
            uint2* dst2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
            dst2[0] = make_uint2(x0, x1);
            dst2[1] = make_uint2(x2, x3);
            dst2[2] = make_uint2(x4, x5);
            dst2[3] = make_uint2(x6, x7);
            // The offset terms take d * the bytes' own sum, as basalt's other kernels do, not the block's stored sum of the
            // unquantized values.
            if constexpr (Quant256Traits<QT>::kNeedsXs16 || Quant256Traits<QT>::kNeedsXs32) {
                int q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x0), 0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x1), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x2), q0);
                q0 = hip_dev::dp4a(0x01010101, static_cast<int>(x3), q0);
                int q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x4), 0);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x5), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x6), q1);
                q1 = hip_dev::dp4a(0x01010101, static_cast<int>(x7), q1);
                if constexpr (Quant256Traits<QT>::kNeedsXs16) {
                    s_xs16[2 * b + 0][tk] = dx * static_cast<float>(q0);
                    s_xs16[2 * b + 1][tk] = dx * static_cast<float>(q1);
                }
                if constexpr (Quant256Traits<QT>::kNeedsXs32) s_xs32[b][tk] = dx * static_cast<float>(q0 + q1);
            }
        }
    };

    if (ch_start < ch_end) {
        WaveWeightBuf<BBYTES> wbuf;
        prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch_start) * static_cast<size_t>(BBYTES), lane);
        stage_xq(ch_start);
        commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
        hip_dev::lds_barrier();

        for (int ch = ch_start; ch < ch_end; ++ch) {
            const bool has_next = (ch + 1 < ch_end);
            if (has_next) {
                // Issue NEXT superblock's 16-row GDDR6 fetch into registers BEFORE WMMA compute!
                prefetch_wave_weights<BBYTES>(wbuf, w_ptrs, static_cast<size_t>(ch + 1) * static_cast<size_t>(BBYTES), lane);
            }
            eval_sb256_lds<QT, NT>(reinterpret_cast<const uint8_t*>(s_w[wave][l16]),
                                   acc, s_xq, s_dx, s_xs32, s_xs16, l16, hi);
            if (has_next) {
                hip_dev::lds_barrier();
                stage_xq(ch + 1);
                commit_wave_weights<BBYTES, W_STRIDE>(s_w[wave], wbuf, lane);
                hip_dev::lds_barrier();
            }
        }
    }

    if (valid) {
        float* dst_base = SPLIT_K ? (y + static_cast<size_t>(split_id) * static_cast<size_t>(T) * static_cast<size_t>(N)) : y;
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int out_t = t_base + nt * 16 + wmma_d_row(i, hi);
                if (out_t < T) {
                    const size_t idx = static_cast<size_t>(out_t) * static_cast<size_t>(N) + row;
                    if constexpr (FusedSiLUMul && !SPLIT_K) {
                        const float g = dst_base[idx];
                        dst_base[idx] = (g / (1.0f + __expf(-g))) * acc[nt][i];
                    } else {
                        dst_base[idx] = acc[nt][i];
                    }
                }
            }
        }
    }
#else
    (void)weights; (void)xq; (void)y; (void)K; (void)N; (void)T; (void)t_base; (void)n_splits;
#endif
}

constexpr int kSplits = 4;
constexpr std::size_t kScratchFloats = std::size_t(kSplits) * 16 * 8192;   // 2 MiB: up to 8192 output rows of 16 columns

__global__ void __launch_bounds__(256) splitk_reduce(const float* __restrict__ partials, float* __restrict__ out, int n) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    float a = 0.0f;
#pragma unroll
    for (int p = 0; p < kSplits; ++p) a += partials[std::size_t(p) * n + i];
    out[i] = a;
}

// A stream's partial sums, kept for the process's life (a captured graph holds the address); null when VRAM is full, and
// the call then runs unsplit.
float* scratch_of(cudaStream_t s) {
    static std::mutex lock;
    static std::unordered_map<cudaStream_t, float*> all;
    const std::lock_guard<std::mutex> hold(lock);
    const auto [it, is_new] = all.try_emplace(s, nullptr);
    if (is_new && cudaMalloc(&it->second, kScratchFloats * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        it->second = nullptr;
    }
    return it->second;
}

template <int QT>
void launch(const uint8_t* w, const Q81Block* x, float* y, int K, int N, int T, cudaStream_t s) {
    if (T <= 16) {   // few output rows: a wave a workgroup, so that there are enough workgroups
        // a long row over few rows (an ffn's down, an attention's output) still leaves compute units idle: split K
        if (float* const part = N > 512 && N <= 8192 && (K >> 8) >= 24 ? scratch_of(s) : nullptr) {
            k_hip_wmma_q256<QT, 1, 4, true, false><<<dim3((N + 63) / 64, kSplits), 128, 0, s>>>(w, x, part, K, N, T, 0, kSplits);
            splitk_reduce<<<dim3((T * N + 255) / 256), 256, 0, s>>>(part, y, T * N);
            return;
        }
        if (N <= 512) k_hip_wmma_q256<QT, 1, 1, false, false><<<dim3((N + 15) / 16), 32, 0, s>>>(w, x, y, K, N, T, 0, 1);
        else k_hip_wmma_q256<QT, 1, 4, false, false><<<dim3((N + 63) / 64), 128, 0, s>>>(w, x, y, K, N, T, 0, 1);
        return;
    }
    if constexpr (Quant256Traits<QT>::kAllowNt4) {
        if (T > 32 && T <= 64) {
            k_hip_wmma_q256<QT, 4, 2, false, false><<<dim3((N + 31) / 32), 64, 0, s>>>(w, x, y, K, N, T, 0, 1);
            return;
        }
    }
    const int step = QT == 14 ? 16 : 32;   // (Q6_K at 32 columns a wave spills)
    for (int t = 0; t < T; t += step) {
        if (T - t <= 16 || step == 16)
            k_hip_wmma_q256<QT, 1, 4, false, false><<<dim3((N + 63) / 64), 128, 0, s>>>(w, x, y, K, N, T, t, 1);
        else
            k_hip_wmma_q256<QT, 2, 2, false, false><<<dim3((N + 31) / 32), 64, 0, s>>>(w, x, y, K, N, T, t, 1);
    }
}

}  // namespace
}  // namespace hip_q256

bool native_wmma_window(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                        void* stream) {
    static const bool off = [] { const char* e = std::getenv("BASALT_GGUF_WMMA"); return e && e[0] == '0'; }();
    // one or two columns, and an attention's few hundred key or value rows, are faster on the matrix-vector kernels
    if (off || ncols < 3 || n_in % 256 != 0 || (n_out <= 512 && ncols <= 16)) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const hip_q256::Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ggml_type) {
        case 10: hip_q256::launch<10>(w, x, y, n_in, n_out, ncols, s); break;
        case 11: hip_q256::launch<11>(w, x, y, n_in, n_out, ncols, s); break;
        case 13: hip_q256::launch<13>(w, x, y, n_in, n_out, ncols, s); break;
        case 14: hip_q256::launch<14>(w, x, y, n_in, n_out, ncols, s); break;
        case 16: hip_q256::launch<16>(w, x, y, n_in, n_out, ncols, s); break;
        case 17: hip_q256::launch<17>(w, x, y, n_in, n_out, ncols, s); break;
        case 18: hip_q256::launch<18>(w, x, y, n_in, n_out, ncols, s); break;
        case 19: hip_q256::launch<19>(w, x, y, n_in, n_out, ncols, s); break;
        case 21: hip_q256::launch<21>(w, x, y, n_in, n_out, ncols, s); break;
        case 22: hip_q256::launch<22>(w, x, y, n_in, n_out, ncols, s); break;
        case 23: hip_q256::launch<23>(w, x, y, n_in, n_out, ncols, s); break;
        case 29: hip_q256::launch<29>(w, x, y, n_in, n_out, ncols, s); break;
        default: return false;
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        basalt::log::error("basalt", "the WMMA window kernel failed to launch: %s", cudaGetErrorString(e));
        std::abort();
    }
    return true;
}
}  // namespace basalt::kernels

#else

namespace basalt::kernels {
bool native_wmma_window(int, const void*, const void*, float*, int, int, int, void*) { return false; }
}  // namespace basalt::kernels

#endif
