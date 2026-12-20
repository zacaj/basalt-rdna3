// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Two kernels, with R' = R + bo_prev * 2 sigmoid(inj_prev / hc) when a write
// is pending (else R) and rs[c] = rsqrt(mean(R'[c]^2) + eps):
//
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs, and rs
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo), and R' into R_out
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/kernels/q8_1_fm.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kHc8MaxT;
constexpr int TILE = 8;   // tokens a CTA takes; a wider window runs its tiles side by side (grid z)
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 4;      // rows per cluster (even)
constexpr int DOWN_THREADS = 256;   // two halves of one stream's columns
constexpr int UP_THREADS = 256;
constexpr int UP_THREADS_Q8 = 1024;   // 32 columns a CTA: a whole q8_1 block of `mixed` per token (AMD, xq requested)

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    basalt::kernels::Q81Fm* xq[MT];   // q8_1 rows of mixed (AMD, up kernel with Q8)
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    int t_base;   // the launch's first token; tile z takes tokens t_base + z * TT ..
    bool apply;
    float eps;
};

__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// The pending write's weight for stream c of token t: R' = R + bo * w.
__device__ __forceinline__ float pend_w(const Hc8Gr& p, int t, int c) {
    return 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
}

// A warp's P values summed over its 32 lanes as a reduce-scatter: lane l ends with the total of value index (l >> (5 -
// log2 P)).  Each total is the same tree as the full butterfly (pairs at lane distance 16, 8, 4, 2, 1, and a + b is b + a),
// so the bits do not depend on P.
template <int P>
__device__ __forceinline__ float warp_reduce_scatter(float (&v)[P], int lane) {
    static_assert(P >= 1 && P <= 32 && (P & (P - 1)) == 0, "a power of two up to 32");
    int o = 16;
#pragma unroll
    for (int m = P; m > 1; m >>= 1, o >>= 1) {
        const bool upper = (lane & o) != 0;
#pragma unroll
        for (int i = 0; i < m / 2; ++i) {
            const float send = upper ? v[i] : v[i + m / 2];
            const float keep = upper ? v[i + m / 2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, o);
        }
    }
    float x = v[0];
#pragma unroll
    for (; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
    return x;
}
__host__ __device__ constexpr int pow2_at_least(int x) { return x <= 1 ? 1 : 2 * pow2_at_least((x + 1) / 2); }
__host__ __device__ constexpr int log2_of(int p) { return p <= 1 ? 0 : 1 + log2_of(p / 2); }

// A cluster of MAX_HC CTAs takes DOWN_ROWS rows of [q_down; q_inject]: CTA c the columns of stream c (its dot products,
// unscaled, and the stream's sum of squares), then CTA c finishes the rows r with r % MAX_HC == c from all the streams'
// partials in the cluster's shared memory, scaling each stream's by its rsqrt.  So each CTA moves one stream's
// activations once, and nothing goes through global memory or atomics.  A thread takes 4-column slices, consecutive
// threads consecutive slices (every load coalesced).  Cluster 0 writes rs.
#if defined(__HIP_PLATFORM_AMD__)
// No clusters on AMD: one block takes the streams of its rows one after another (stream c's columns, the same reduce-scatter and
// warp sum as the cluster's CTA c), keeping every stream's partials in its own shared memory, then finishes the rows from them
// in the same order over the streams.  The bits match the cluster kernel's.
constexpr int DOWN_GX = 1;
constexpr int DOWN_BLOCK = DOWN_THREADS * MAX_HC;   // the streams side by side: group c of 256 threads takes stream c
template <int TT>
__device__ void hc8_down(const Hc8Gr& p, int /*c*/, int grp) {
    constexpr int NW = DOWN_THREADS / 32;
    __shared__ float red[MAX_HC][NW][DOWN_ROWS + 1][TT];
    __shared__ float part[MAX_HC][DOWN_ROWS + 1][TT];
    const int D = p.n * p.hc, nrows = p.lr + p.ninj, ns = p.n / 4;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(grp * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    const int c = threadIdx.x / DOWN_THREADS, lt = threadIdx.x % DOWN_THREADS;   // this thread's stream, its place in the stream's group
    const int warp = lt >> 5, lane = threadIdx.x & 31;
    float acc[DOWN_ROWS + 1][TT];
#pragma unroll
    for (int t = 0; t < TT; ++t)
#pragma unroll
        for (int r = 0; r <= DOWN_ROWS; ++r) acc[r][t] = 0.0f;
    if (c < p.hc) {
        float wt[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) wt[t] = p.apply ? pend_w(p, t0 + t, c) : 0.0f;
        for (int sl = lt; sl < ns; sl += DOWN_THREADS) {
            const int cn = 4 * sl, col0 = c * p.n + cn, g = col0 / G8;
            const float4 wn = *reinterpret_cast<const float4*>(p.w_norm + col0);
            float wq[DOWN_ROWS][4];
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(q[r] + col0);
                const float sc = f16f(s[r][g]);
                wq[r][0] = s8(w, 0) * wn.x * sc; wq[r][1] = s8(w, 1) * wn.y * sc;
                wq[r][2] = s8(w, 2) * wn.z * sc; wq[r][3] = s8(w, 3) * wn.w * sc;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                float4 v = *reinterpret_cast<const float4*>(p.R[t0 + t] + col0);
                if (p.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(p.bo[t0 + t] + cn);
                    v.x = fmaf(b.x, wt[t], v.x); v.y = fmaf(b.y, wt[t], v.y);
                    v.z = fmaf(b.z, wt[t], v.z); v.w = fmaf(b.w, wt[t], v.w);
                }
                float sq = v.x * v.x;
                sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
                acc[DOWN_ROWS][t] += sq;
#pragma unroll
                for (int r = 0; r < DOWN_ROWS; ++r) {
                    float d = wq[r][0] * v.x;
                    d = fmaf(wq[r][1], v.y, d); d = fmaf(wq[r][2], v.z, d); d = fmaf(wq[r][3], v.w, d);
                    acc[r][t] += d;
                }
            }
        }
    }
    {   // the rows' dot products (value r * TT + t), then the sums of squares (value t), as reduce-scatters; a stream past hc adds zeros
        constexpr int P1 = pow2_at_least(DOWN_ROWS * TT), P2 = pow2_at_least(TT);
        float v1[P1], v2[P2];
#pragma unroll
        for (int i = 0; i < P1; ++i) v1[i] = i < DOWN_ROWS * TT ? acc[i / TT][i % TT] : 0.0f;
#pragma unroll
        for (int i = 0; i < P2; ++i) v2[i] = i < TT ? acc[DOWN_ROWS][i] : 0.0f;
        constexpr int S1 = 5 - log2_of(P1), S2 = 5 - log2_of(P2);
        const float t1 = warp_reduce_scatter<P1>(v1, lane), t2 = warp_reduce_scatter<P2>(v2, lane);
        const int i1 = lane >> S1, i2 = lane >> S2;
        if ((lane & ((1 << S1) - 1)) == 0 && i1 < DOWN_ROWS * TT) red[c][warp][i1 / TT][i1 % TT] = t1;
        if ((lane & ((1 << S2) - 1)) == 0 && i2 < TT) red[c][warp][DOWN_ROWS][i2] = t2;
    }
    __syncthreads();
    if (lt < (DOWN_ROWS + 1) * TT) {
        const int r = lt / TT, t = lt % TT;
        float v = 0.0f;
        for (int w = 0; w < NW; ++w) v += red[c][w][r][t];
        part[c][r][t] = v;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < DOWN_ROWS * TT; i += DOWN_BLOCK) {
        const int r = i / TT, t = i % TT, k = grp * DOWN_ROWS + r;
        if (k >= nrows) continue;
        float v = 0.0f;
        for (int cc = 0; cc < p.hc; ++cc)
            v = fmaf(rsqrtf(part[cc][DOWN_ROWS][t] / (float) p.n + p.eps), part[cc][r][t], v);
        if (k < p.lr) {
            const float x = v / (float) p.hc;
            p.lo[t0 + t][k] = x / (1.0f + expf(-x));
        } else {
            p.inj_out[t0 + t][k - p.lr] = v;
        }
    }
    if (grp == 0 && threadIdx.x < TT)
        for (int cc = 0; cc < p.hc; ++cc)
            p.rs[t0 + threadIdx.x][cc] = rsqrtf(part[cc][DOWN_ROWS][threadIdx.x] / (float) p.n + p.eps);
}
#else
constexpr int DOWN_GX = MAX_HC;
constexpr int DOWN_BLOCK = DOWN_THREADS;
template <int TT>
__device__ void hc8_down(const Hc8Gr& p, int c, int grp) {
    namespace cg = cooperative_groups;
    constexpr int NW = DOWN_THREADS / 32;
    __shared__ float red[NW][DOWN_ROWS + 1][TT];   // the rows' dot products, then the sum of squares
    __shared__ float part[DOWN_ROWS + 1][TT];
    cg::cluster_group cl = cg::this_cluster();
    const int D = p.n * p.hc, nrows = p.lr + p.ninj, ns = p.n / 4;
    const int8_t* q[DOWN_ROWS];
    const uint16_t* s[DOWN_ROWS];
#pragma unroll
    for (int r = 0; r < DOWN_ROWS; ++r) {
        const int k = min(grp * DOWN_ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    float acc[DOWN_ROWS + 1][TT], wt[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        wt[t] = (p.apply && c < p.hc) ? pend_w(p, t0 + t, c) : 0.0f;
#pragma unroll
        for (int r = 0; r <= DOWN_ROWS; ++r) acc[r][t] = 0.0f;
    }
    if (c < p.hc) {
        for (int sl = threadIdx.x; sl < ns; sl += DOWN_THREADS) {
            const int cn = 4 * sl, col0 = c * p.n + cn, g = col0 / G8;
            const float4 wn = *reinterpret_cast<const float4*>(p.w_norm + col0);
            float wq[DOWN_ROWS][4];
#pragma unroll
            for (int r = 0; r < DOWN_ROWS; ++r) {
                const uint32_t w = *reinterpret_cast<const uint32_t*>(q[r] + col0);
                const float sc = f16f(s[r][g]);
                wq[r][0] = s8(w, 0) * wn.x * sc; wq[r][1] = s8(w, 1) * wn.y * sc;
                wq[r][2] = s8(w, 2) * wn.z * sc; wq[r][3] = s8(w, 3) * wn.w * sc;
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                {
                    float4 v = *reinterpret_cast<const float4*>(p.R[t0 + t] + col0);
                    if (p.apply) {
                        const float4 b = *reinterpret_cast<const float4*>(p.bo[t0 + t] + cn);
                        v.x = fmaf(b.x, wt[t], v.x); v.y = fmaf(b.y, wt[t], v.y);
                        v.z = fmaf(b.z, wt[t], v.z); v.w = fmaf(b.w, wt[t], v.w);
                    }
                    float sq = v.x * v.x;
                    sq = fmaf(v.y, v.y, sq); sq = fmaf(v.z, v.z, sq); sq = fmaf(v.w, v.w, sq);
                    acc[DOWN_ROWS][t] += sq;
#pragma unroll
                    for (int r = 0; r < DOWN_ROWS; ++r) {
                        float d = wq[r][0] * v.x;
                        d = fmaf(wq[r][1], v.y, d); d = fmaf(wq[r][2], v.z, d); d = fmaf(wq[r][3], v.w, d);
                        acc[r][t] += d;
                    }
                }
            }
        }
    }
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    {   // the rows' dot products (value r * TT + t), then the sums of squares (value t), as reduce-scatters
        constexpr int P1 = pow2_at_least(DOWN_ROWS * TT), P2 = pow2_at_least(TT);
        static_assert(P1 <= 32, "a warp holds every row's dot products");
        float v1[P1], v2[P2];
#pragma unroll
        for (int i = 0; i < P1; ++i) v1[i] = i < DOWN_ROWS * TT ? acc[i / TT][i % TT] : 0.0f;
#pragma unroll
        for (int i = 0; i < P2; ++i) v2[i] = i < TT ? acc[DOWN_ROWS][i] : 0.0f;
        constexpr int S1 = 5 - log2_of(P1), S2 = 5 - log2_of(P2);
        const float t1 = warp_reduce_scatter<P1>(v1, lane), t2 = warp_reduce_scatter<P2>(v2, lane);
        const int i1 = lane >> S1, i2 = lane >> S2;
        if ((lane & ((1 << S1) - 1)) == 0 && i1 < DOWN_ROWS * TT) red[warp][i1 / TT][i1 % TT] = t1;
        if ((lane & ((1 << S2) - 1)) == 0 && i2 < TT) red[warp][DOWN_ROWS][i2] = t2;
    }
    __syncthreads();
    if (threadIdx.x < (DOWN_ROWS + 1) * TT) {
        const int r = threadIdx.x / TT, t = threadIdx.x % TT;
        float v = 0.0f;
        for (int w = 0; w < NW; ++w) v += red[w][r][t];
        part[r][t] = v;
    }
    cl.sync();
    for (int i = threadIdx.x; i < DOWN_ROWS * TT; i += DOWN_THREADS) {
        const int r = i / TT, t = i % TT, k = grp * DOWN_ROWS + r;
        if (r % MAX_HC != c || k >= nrows) continue;
        float v = 0.0f;
        for (int cc = 0; cc < p.hc; ++cc) {
            const float* rp = cl.map_shared_rank(&part[0][0], cc);
            v = fmaf(rsqrtf(rp[DOWN_ROWS * TT + t] / (float) p.n + p.eps), rp[r * TT + t], v);
        }
        if (k < p.lr) {
            const float x = v / (float) p.hc;
            p.lo[t0 + t][k] = x / (1.0f + expf(-x));
        } else {
            p.inj_out[t0 + t][k - p.lr] = v;
        }
    }
    if (grp == 0 && c < p.hc && threadIdx.x < TT)
        p.rs[t0 + threadIdx.x][c] = rsqrtf(part[DOWN_ROWS][threadIdx.x] / (float) p.n + p.eps);
    cl.sync();   // the other CTAs have read this one's partials
}
#endif
template <int TT>
__global__ void __cluster_dims__(MAX_HC, 1, 1) __launch_bounds__(DOWN_BLOCK) hc8_down_kernel(Hc8Gr p) {
    hc8_down<TT>(p, blockIdx.x, blockIdx.y);
}

// One warp per output column d: the hc rows c*n + d as 16-byte chunks spread over the lanes, loaded before lo is staged in
// shared memory; a lane reads its chunk's lo values in a rotated order so the lanes of a phase hit distinct banks.  Then
// lane t writes token t's mixed value and, with a pending write, R' of that column (only this warp touches those values,
// so R_out may be R).
__device__ __forceinline__ uint32_t pick4(const uint4& w, int j) {
    return j == 0 ? w.x : j == 1 ? w.y : j == 2 ? w.z : w.w;
}
// native_quantize_q8_1's 32-value block (its file is built with -ffast-math: reciprocal multiplies, not IEEE divisions) from a warp
// that holds the block's values; checked bit-for-bit against a fast-math build on 16.7M values.  AMD only.
__device__ __forceinline__ void hc8_q8_store(float xi, basalt::kernels::Q81Fm* y, int lane) {
#if defined(__HIP_PLATFORM_AMD__)
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = basalt::kernels::q8_1_finite(amax * (1.0f / 127.0f));
    int8_t q = 0;
    if (amax != 0.0f) {
        const float r = roundf(xi * __builtin_amdgcn_rcpf(d));
        q = (int8_t) (r > 127.0f ? 127.0f : r < -127.0f ? -127.0f : r);
    }
    y->qs[lane] = q;
    if (lane == 0) y->ds = basalt::kernels::q8_1_ds(d, sum);
#else
    (void) xi; (void) y; (void) lane;
#if defined(__HIP_PLATFORM_AMD__)
    BASALT_HIP_BODY_UNPORTED();   // no body for this target: a faulting store that reaches the console (a __trap() can hang the GPU)
#else
    __trap();
#endif
#endif
}

template <int TT, bool Q8>
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    constexpr int NTH = Q8 ? UP_THREADS_Q8 : UP_THREADS;
    __shared__ float smx[Q8 ? TT * 32 : 1];
    constexpr int MAXCH = MAX_HC * MAX_LR / 16 / 32;   // chunks per lane at most
    constexpr int P = pow2_at_least(MAX_HC * TT);
    __shared__ __align__(16) float slo[TT * MAX_LR];
    const int lr = p.lr, U = lr / 16, nch = p.hc * U;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int d = blk * (NTH / 32) + warp;
    uint4 w[MAXCH];
    float sc[MAXCH];
    float xr[MAX_HC], xb = 0.0f, xw[MAX_HC], xs[MAX_HC];   // lane t: token t's R, bo, w_norm and rs for this column
    const int t0 = p.t_base + (int) blockIdx.z * TT;
    if (d < p.n && lane < TT) {
        const float* R = p.R[t0];
        const float* bo = p.bo[t0];
        const float* rs = p.rs[t0];
#pragma unroll
        for (int tt = 1; tt < TT; ++tt)
            if (tt == lane) { R = p.R[t0 + tt]; bo = p.bo[t0 + tt]; rs = p.rs[t0 + tt]; }
        if (p.apply) xb = bo[d];
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            const size_t i = (size_t) min(c, p.hc - 1) * p.n + d;
            xr[c] = R[i]; xw[c] = p.w_norm[i]; xs[c] = rs[min(c, p.hc - 1)];
        }
    }
    if (d < p.n) {
#pragma unroll
        for (int j = 0; j < MAXCH; ++j) {
            const int idx = lane + 32 * j;
            if (idx < nch) {
                const int c = idx / U, k = idx - c * U;
                const size_t row = (size_t) c * p.n + d;
                w[j] = reinterpret_cast<const uint4*>(p.qu + row * lr)[k];
                sc[j] = f16f(p.su[row * p.su_row + (16 * k) / G8]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t)
        for (int i = threadIdx.x; i < lr; i += blockDim.x) slo[t * lr + i] = p.lo[t0 + t][i];
    __syncthreads();
    if (d >= p.n) return;
    float part[P];   // value c * TT + t
#pragma unroll
    for (int i = 0; i < P; ++i) part[i] = 0.0f;
#pragma unroll
    for (int j = 0; j < MAXCH; ++j) {
        const int idx = lane + 32 * j;
        if (idx < nch) {
            const int c = idx / U, k = idx - c * U;
            float qf[16];   // in the lane's rotated order
#pragma unroll
            for (int jj = 0; jj < 4; ++jj) {
                const uint32_t ww = pick4(w[j], (jj + lane) & 3);
#pragma unroll
                for (int b = 0; b < 4; ++b) qf[4 * jj + b] = s8(ww, b);
            }
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                const float* lt = slo + t * lr + 16 * k;
                float v = 0.0f;
#pragma unroll
                for (int jj = 0; jj < 4; ++jj) {
                    const float4 l = *reinterpret_cast<const float4*>(lt + 4 * ((jj + lane) & 3));
                    v = fmaf(qf[4 * jj], l.x, v);
                    v = fmaf(qf[4 * jj + 1], l.y, v);
                    v = fmaf(qf[4 * jj + 2], l.z, v);
                    v = fmaf(qf[4 * jj + 3], l.w, v);
                }
#pragma unroll
                for (int cc = 0; cc < MAX_HC; ++cc)
                    if (cc == c) part[cc * TT + t] = fmaf(sc[j], v, part[cc * TT + t]);
            }
        }
    }
    constexpr int SH = 5 - log2_of(P);
    const float tot = warp_reduce_scatter<P>(part, lane);   // value lane >> SH
    float g[MAX_HC];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) g[c] = __shfl_sync(0xffffffffu, tot, ((c * TT + min(lane, TT - 1)) << SH) & 31);
    if (lane < TT) {
        const int t = lane;
        float m = 0.0f;
#pragma unroll
        for (int c = 0; c < MAX_HC; ++c) {
            if (c < p.hc) {
                float v = xr[c];
                if (p.apply) {
                    v = fmaf(xb, pend_w(p, t0 + t, c), v);
                    p.R_out[t0 + t][(size_t) c * p.n + d] = v;
                }
                const float xn = v * xw[c] * xs[c];
                m = fmaf(xn, 1.0f / (1.0f + expf(-g[c])), m);
            }
        }
        float* mixed = p.mixed[t0];
#pragma unroll
        for (int tt = 1; tt < TT; ++tt) if (tt == t) mixed = p.mixed[t0 + tt];
        const float mv = m / (float) p.hc;
        mixed[d] = mv;
        if constexpr (Q8) smx[t * 32 + warp] = mv;
    }
    if constexpr (Q8) {   // n_embd % 32 == 0: every warp is here.  Warp t quantizes token t's block `blk`, from the stored values
        __syncthreads();
        if (warp < TT) hc8_q8_store(smx[warp * 32 + lane], p.xq[t0 + warp] + blk, lane);
    }
}
template <int TT, bool Q8>
__global__ void __launch_bounds__(Q8 ? UP_THREADS_Q8 : UP_THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up<TT, Q8>(p, blockIdx.x); }

}  // namespace

bool hc8_gr_q8_ok(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc) {
#if defined(__HIP_PLATFORM_AMD__)
    if (!hc8_enabled() || n_tok < 1 || n_tok > MT || a == nullptr || n_embd % G8 != 0 || n_embd % 32 != 0) return false;
    if (hc_fp8_mix_has(a[0].w_down)) return false;   // the FP8 form reads (no xq)
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd) || !hc8_view(a[0].w_up, vu)) return false;
    const bool inj = a[0].w_inject != nullptr;
    if (inj && !hc8_view(a[0].w_inject, vi)) return false;
    const int64_t D = n_embd * hc;
    return hc >= 1 && hc <= MAX_HC && vd.cols == D && vu.rows == D && vu.cols == vd.rows && vd.rows <= MAX_LR &&
           (!inj || (vi.rows == hc && vi.cols == D));
#else
    (void) a; (void) n_tok; (void) n_embd; (void) hc;
    return false;
#endif
}

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    bool q8 = false;
#if defined(__HIP_PLATFORM_AMD__)
    q8 = a[0].xq != nullptr && n_embd % 32 == 0 && n_tok <= MT;
    for (int t = 0; q8 && t < n_tok; ++t) q8 = a[t].xq != nullptr;
    if (q8) for (int t = 0; t < n_tok; ++t) p.xq[t] = static_cast<basalt::kernels::Q81Fm*>(a[t].xq);
#endif
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    cudaStream_t st = (cudaStream_t) stream;
    const unsigned rows = (unsigned) ((p.lr + p.ninj + DOWN_ROWS - 1) / DOWN_ROWS);
    const unsigned cols = q8 ? (unsigned) (n_embd / 32) : (unsigned) ((n_embd + UP_THREADS / 32 - 1) / (UP_THREADS / 32));
    // the up kernel's launch for TT tokens (grid z tiles), with the q8_1 epilogue and 1024-thread CTAs when xq is wanted
    const auto up = [&](auto tt, dim3 grid) {
        constexpr int TTv = decltype(tt)::value;
        if (q8) hc8_up_kernel<TTv, true><<<grid, UP_THREADS_Q8, 0, st>>>(p);
        else hc8_up_kernel<TTv, false><<<grid, UP_THREADS, 0, st>>>(p);
    };
    // whole tiles of 8 tokens side by side in one launch pair, then the rest: every token's values are the same
    // operations whatever its tile or the window's width
    const int full = n_tok / TILE, rest = n_tok % TILE;
    if (full > 0) {
        p.t_base = 0;
        hc8_down_kernel<TILE><<<dim3((unsigned) DOWN_GX, rows, (unsigned) full), DOWN_BLOCK, 0, st>>>(p);
        up(std::integral_constant<int, TILE>{}, dim3(cols, 1, (unsigned) full));
    }
    p.t_base = full * TILE;
    const dim3 down_grid((unsigned) DOWN_GX, rows), up_grid(cols);
    switch (rest) {
        case 0: break;
        case 1: hc8_down_kernel<1><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 1>{}, up_grid); break;
        case 2: hc8_down_kernel<2><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 2>{}, up_grid); break;
        case 3: hc8_down_kernel<3><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 3>{}, up_grid); break;
        case 4: hc8_down_kernel<4><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 4>{}, up_grid); break;
        case 5: hc8_down_kernel<5><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 5>{}, up_grid); break;
        case 6: hc8_down_kernel<6><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 6>{}, up_grid); break;
        default: hc8_down_kernel<7><<<down_grid, DOWN_BLOCK, 0, st>>>(p); up(std::integral_constant<int, 7>{}, up_grid); break;
    }
    static_assert(TILE == 8, "one instantiation per token count below a tile");
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
