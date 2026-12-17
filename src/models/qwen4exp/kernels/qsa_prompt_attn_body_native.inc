// src/models/qwen4exp/kernels/qsa_prompt_attn_body_native.inc - the AMD matrix-core prompt attention (int8 K/V),
// included by qsa_prompt_attn_body.inc after the warp kernel, once per shape.
//
// Why this exists: the warp kernel above is the same per-(query, KV head) design, but it stages its operands in
// NVIDIA's m16n8k16 fragment layout, which on AMD costs ~24-40 shuffles an MMA (hip_wmma's rearrangement) plus a
// synchronous staging (the shim's cp_async is a plain load; commit/wait are no-ops), and its 42.5 KiB of LDS leaves
// one 4-wave CTA per CU.  Flash-Next's 12 heads/KV declined the union kernel and fell back to it at ~6x the union's
// per-query cost.  This kernel is modeled on Strata's prompt_attn_wmma_kernel (the reference RDNA3 implementation):
// q and the K codes load STRAIGHT into AMD's wave32 WMMA fragments from global memory, only each wave's 64-dim V
// slice goes through LDS, the next chunk's gathers are prefetched in registers (no cp.async), and the LDS rows are
// trimmed so three CTAs fit a CU.  It takes any G <= 16 (one M16 tile), so it covers Flash-Next's 12 and every
// future geometry, and it replaces the warp kernel as the AMD fallback whenever the union path declines.
//
// Fragment layout (16x16x16 wave32 WMMA, Strata's S6 encoding): gfx12 - A lane l holds A[l % 16][(l / 16) * 8 + i],
// B lane l holds B[(l / 16) * 8 + i][l % 16], C/D lane l holds D[(l / 16) * 8 + i][l % 16], i = 0..7.  gfx11 - the
// same instruction with another layout: A lane l holds all 16 k of row l % 16 (lanes 16..31 repeat 0..15), B lane l
// all 16 k of column l % 16, C/D lane l holds D[2 * i + l / 16][l % 16].  PA_KL is the k values per lane,
// PA_KOFF(half) the first one, PA_ROW the C row.
//
// Numerics (int8 K/V): q is prescaled by a power of two to keep the FP16 products in range (scale_log2 folded
// into the prescale's inverse), the K/V codes enter exactly as FP16 (|code| <= 128), each wave's q.k partial is
// multiplied by its 64-dim group's K scale in FP32 and the four waves' partials are added in a fixed order
// ((g0+g1)+g2)+g3, the V scale is folded into p by a max normalization (vup = 16384/vmax) with vdown applied to the
// accumulator in FP32, and the softmax runs in the log2 domain.  One FP16 image of q and p - the warp kernel's
// accuracy class for this KV form ("rounding-level", as Strata's docs put it); SPLIT=true carries q and p as FP16
// hi+lo pairs (~22 bits, "FP32-level") at twice the matrix work.  FP32-level or rounding-level by summation order:
// NOT bitwise equal to the warp kernel or to qsa_decode_attn_batch (Strata measured teacher-forced KL 0.0003-0.0014
// against its own older kernel for this design).
//
// Enablement: on by default for AMD HIP builds (gfx11/gfx12 fragment layouts select inside); BASALT_QSA_NATIVE=0
// turns it off (the warp kernel runs).
// A launch that fails takes this path off for the rest of the process instead of ending it (Strata's rule), with
// the decline logged through basalt::fastpath_declined (fastpath.hpp, included by qsa_prompt_attn.cu - this file
// includes no headers of its own: the body is included inside a namespace, and libstdc++ headers cannot be
// included inside one).
//
// No include guard on purpose: qsa_prompt_attn_body.inc includes this file once per shape (the Q4_NS/Q4_SHAPE
// copies), like its sibling body files; the Q4_PA_NATIVE macro define is benign on the second pass.

// Both compile passes must see this guard: the __gfx1100__-style macros exist only in the device pass, and a
// device-only guard compiles the host launcher and the dispatch calls away - the kernel gets built into the
// module but nothing ever launches it, silently.  This is hip_wmma.cuh's guard: the platform define plus one
// that holds in both passes (__HIPCC__ is defined in the host pass too).  The gfx11/gfx12 fragment layouts
// below still select on the device-pass macros.
#if defined(__HIP_PLATFORM_AMD__) && (defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__))
#define Q4_PA_NATIVE 1
#endif

#ifdef Q4_PA_NATIVE

namespace Q4_NS {
namespace {

#if defined(__gfx1200__) || defined(__gfx1201__)
constexpr int PA_KL = 8;
#define PA_KOFF(half) ((half) * 8)
#define PA_ROW(i, half) ((half) * 8 + (i))
#else
constexpr int PA_KL = 16;
#define PA_KOFF(half) 0
#define PA_ROW(i, half) (2 * (i) + (half))
#endif

using pa_h8 = _Float16 __attribute__((ext_vector_type(PA_KL)));
using pa_f8 = float __attribute__((ext_vector_type(8)));

constexpr int PA_WCH = 32;   // cells per chunk (two 16-cell tiles)
constexpr int PA_WVS = 80;   // staged V row stride in bytes: 64 codes, then padding that spreads the banks
constexpr int PA_TR = 2;     // the LDS trim this kernel runs with (0 = the untrimmed experiment)

// TR=2: part/p rows are G instead of 16 (the WMMA's rows G..15 are zero queries whose scores nothing reads, and the
// kernel never stores or reads them), and the V rows are 72 bytes.  LDS, not VGPRs, caps the occupancy here.
template <int R, int VS = PA_WVS>
struct alignas(16) PaSmem {
    float part[4][R][PA_WCH + 1];   // the q.k partial of each 64-dim group (4 waves x rows x cells)
    float p[R][PA_WCH + 1];         // this chunk's probabilities
    float vs[4][PA_WCH];            // each wave's V scale per cell
    int valid[PA_WCH];              // the cell has a resident pool row
    uint8_t v[4][PA_WCH][VS];       // per wave: the chunk's V codes of its 64-dim group, one row per cell
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

__device__ __forceinline__ pa_f8 pa_wmma(pa_h8 a, pa_h8 b, pa_f8 c) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#endif
}

// PA_KL int8 codes as exact FP16 halves (|code| <= 128 is exact in FP16)
__device__ __forceinline__ pa_h8 pa_i8_to_h(const uint32_t* x) {
    pa_h8 h;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) h[i] = (_Float16)(int)(int8_t)(x[i / 4] >> (8 * (i % 4)));
    return h;
}

template <bool SPLIT, bool GATE, bool RPF, int TR>
__device__ __forceinline__ void prompt_attn_native_body(const float* __restrict__ q, QsaAttnPools p,
                                                        const int32_t* __restrict__ ids,
                                                        const int32_t* __restrict__ steps, int n_kv_heads,
                                                        int page_size, float scale_log2,
                                                        float* __restrict__ attn, int cap,
                                                        const float* __restrict__ qf,
                                                        uint16_t* __restrict__ o16) {
    static_assert(G <= 16, "the native prompt attention takes one M16 tile of heads");
    extern __shared__ __align__(16) unsigned char pa_smem_raw[];
    PaSmem<TR ? G : 16, TR >= 2 ? 72 : PA_WVS>& S = *reinterpret_cast<PaSmem<TR ? G : 16, TR >= 2 ? 72 : PA_WVS>*>(pa_smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    if constexpr (GATE) {
        o16 += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        qf += (size_t) qi * n_head * 2 * HD + (size_t) kvh * G * 2 * HD + HD;   // this KV head's gate half
    }
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // the fragment's column / k half
    const int dim0 = warp * 64;                    // this wave's 64 dims: one int8 scale group

    // q's power-of-two prescale: the max over this KV head's G rows, then the exponent's inverse into q and the
    // log2-domain scale into qdown (the warp kernel's prescale, so the FP16 products stay in range the same way)
    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) {
        S.mrow[t] = -INFINITY;
        S.lsum[t] = 0.0f;
    }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);

    // this wave's 64 dims of q as A fragments, straight from global memory: row = col (rows G..15 zero),
    // k = dim0 + kk * 16 + PA_KOFF(half) + i
    pa_h8 qh[4];
    [[maybe_unused]] pa_h8 ql[4];   // the lo half, SPLIT only
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (col < G) {
            const float4* src =
                reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16 + PA_KOFF(half));
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x;
                x[4 * j + 1] = a.y;
                x[4 * j + 2] = a.z;
                x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            if constexpr (SPLIT) ql[kk][i] = (_Float16)(v - (float) hi);
        }
    }

    pa_f8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + PA_WCH - 1) / PA_WCH;
    // chunk ci's cell for this lane (lane = the cell index): its pool row, or -1 (past the selection, or a block
    // the KV streaming left non-resident: masked as in the warp kernel)
    auto row_of = [&](int ci) -> long long {
        const int c0 = ci * PA_WCH;
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        return r;
    };
    // a chunk's global reads: this wave's V slice (64 bytes of each row) and V scale, and the K fragments (PA_KL
    // consecutive codes per lane) and K scales of its two 16-cell tiles
    struct Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    auto fetch = [&](long long row, Chunk& d) {
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = __ldg(src);
            d.v[1] = __ldg(src + 1);
            d.v[2] = __ldg(src + 2);
            d.v[3] = __ldg(src + 3);
            d.vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / 64) + warp)));
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            d.ksc[nt] = 0.0f;
            if (rr >= 0) d.ksc[nt] = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / 64) + warp)));
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                for (int i = 0; i < PA_KL / 4; ++i) d.kx[nt][kk][i] = 0;
                if (rr >= 0) {
                    const uint32_t* src =
                        reinterpret_cast<const uint32_t*>(p.k_q + rr * HD + dim0 + kk * 16 + PA_KOFF(half));
#if defined(__gfx1200__) || defined(__gfx1201__)
                    const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
                    d.kx[nt][kk][0] = v.x;
                    d.kx[nt][kk][1] = v.y;
#else
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
                    d.kx[nt][kk][0] = v.x;
                    d.kx[nt][kk][1] = v.y;
                    d.kx[nt][kk][2] = v.z;
                    d.kx[nt][kk][3] = v.w;
#endif
                }
            }
        }
    };
    auto chunk = [&](const Chunk& cd) {
        // stage this wave's V slice and scale
        {
            if constexpr (TR >= 2) {   // 72-byte rows (8-byte aligned): 1,024 bytes less LDS a block
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cd.v[0].x, cd.v[0].y);
                dst[1] = make_uint2(cd.v[0].z, cd.v[0].w);
                dst[2] = make_uint2(cd.v[1].x, cd.v[1].y);
                dst[3] = make_uint2(cd.v[1].z, cd.v[1].w);
                dst[4] = make_uint2(cd.v[2].x, cd.v[2].y);
                dst[5] = make_uint2(cd.v[2].z, cd.v[2].w);
                dst[6] = make_uint2(cd.v[3].x, cd.v[3].y);
                dst[7] = make_uint2(cd.v[3].z, cd.v[3].w);
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0];
                dst[1] = cd.v[1];
                dst[2] = cd.v[2];
                dst[3] = cd.v[3];
            }
            S.vs[warp][lane] = cd.vsc;
            if (warp == 0) S.valid[lane] = cd.row >= 0;
        }
        // q.k over this wave's 64 dims for the two 16-cell tiles, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pa_f8 s = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const pa_h8 b = pa_i8_to_h(cd.kx[nt][kk]);
                s = pa_wmma(qh[kk], b, s);
                if constexpr (SPLIT) s = pa_wmma(ql[kk], b, s);
            }
            // the WMMA needs the whole wave: pin s here, so a store guard that only one half of the wave passes
            // (G <= 8: rows 8..15 are all padding) cannot pull the WMMAs into that branch
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
            for (int i = 0; i < 8; ++i)
                if (!TR || PA_ROW(i, half) < G)
                    S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cd.ksc[nt];
        }
        __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t / 8, 4 cells per thread
        if (!TR || t < G * 8) {   // (TR: with G <= 8 the 4th wave has only padding rows and skips; a whole wave,
                                  // so the shuffles stay uniform)
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                // past the selection, or a masked cell: no weight
                x[j] = S.valid[c]
                           ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                           : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : ex2(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : ex2(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        __syncthreads();
        // p.v over this wave's 64 dims: 4 tiles of 16 dims, 2 k-steps of 16 cells.  The V scale rides into p by a
        // max normalization (the codes stay exact FP16); vdown comes back out in the accumulator's FP32 epilogue.
        {
            float vmax = S.vs[warp][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            pa_f8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = pa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + PA_KOFF(half);   // this lane's PA_KL cells
                pa_h8 ah;
                [[maybe_unused]] pa_h8 al;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    const float pv = (!TR || col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][cb + i] * vup);
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    if constexpr (SPLIT) al[i] = (_Float16)(pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    pa_h8 b;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16)(int)(int8_t) S.v[warp][cb + i][d];
                    tmp[j] = pa_wmma(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = pa_wmma(al, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
        // no barrier here: v/vs are this wave's own, and p/alpha/valid are rewritten only after the next chunk's
        // first barrier (which every wave reaches after its p.v)
    };
    // all of a chunk's reads are issued before its compute (RPF: the next chunk's row lookups ride along) - Strata
    // measured this ordering worth ~10% on gfx1151 with the same bits
    if constexpr (RPF) {
        long long nrow = n_chunks > 0 ? row_of(0) : -1;
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(nrow, d);
            if (ci + 1 < n_chunks) nrow = row_of(ci + 1);
            chunk(d);
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(row_of(ci), d);
            chunk(d);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) {
                const int d = dim0 + j * 16 + col;
                if constexpr (GATE) {
                    const float a = acc[j][i] * inv[i];
                    o16[(size_t) row * HD + d] = gate_out(a, qf[(size_t) row * 2 * HD + d]);
                } else {
                    attn[(size_t) row * HD + d] = acc[j][i] * inv[i];
                }
            }
        }
}

template <bool GATE>
__global__ void __launch_bounds__(THREADS)
    prompt_attn_native_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                              const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                              float* __restrict__ attn, int cap, const float* __restrict__ qf,
                              uint16_t* __restrict__ o16) {
    prompt_attn_native_body</*SPLIT=*/false, GATE, /*RPF=*/true, PA_TR>(q, p, ids, steps, n_kv_heads, page_size,
                                                                       scale_log2, attn, cap, qf, o16);
}

// The int8-KV entry: false (nothing launched) when this kernel does not take the call - then the warp kernel runs.
// G is this shape's compile-time heads-per-KV (static_asserted <= 16 above); the geometry guards (head_dim, n_head,
// cap, the pools) are the caller's, as for launch_warp.
template <bool GATE>
bool launch_native(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                   const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* q_full,
                   uint16_t* out16) {
    // BASALT_QSA_NATIVE=0: keep the warp kernel (the A/B the profile comparison runs on)
    static const bool is_off = [] {
        const char* e = std::getenv("BASALT_QSA_NATIVE");
        return e != nullptr && e[0] == '0';
    }();
    if (is_off) return false;
    if ((reinterpret_cast<uintptr_t>(q) & 15) != 0) {   // the kernel reads q in float4s
        fastpath_declined("qsa_prompt_attn_native", "q is not 16-byte aligned");
        return false;
    }
    static std::atomic<bool> failed;   // a failed launch takes this path off for the rest of the process
    if (failed.load(std::memory_order_relaxed)) return false;
    static std::atomic<bool> attr[64];   // the shared-memory opt-in is per device
    int dev = 0;
    cudaGetDevice(&dev);
    constexpr int bytes = (int) sizeof(PaSmem<PA_TR ? G : 16, PA_TR >= 2 ? 72 : PA_WVS>);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(prompt_attn_native_kernel<GATE>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[dev].store(true, std::memory_order_release);
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_native_kernel<GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATE ? nullptr : attn + q0 * s.n_head * HD, (int) cap,
            GATE ? q_full + q0 * s.n_head * 2 * HD : nullptr, GATE ? out16 + q0 * s.n_head * HD : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        // A new kernel's launch failing is this path's bug, not a fatal engine error: log it, take the path
        // off for the process and let the warp kernel run (the caller's bits stay correct).
        basalt::log::error("basalt", "qsa_prompt_attn_native: launch failed (%s); the warp kernel runs for the "
                                     "rest of the process",
                           cudaGetErrorString(e));
        fastpath_declined("qsa_prompt_attn_native", "the launch failed, downgraded for the process");
        failed.store(true);
        return false;
    }
    return true;
}

}  // namespace
}  // namespace Q4_NS

#endif  // Q4_PA_NATIVE