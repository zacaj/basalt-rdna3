// src/models/museglimmer/session_q4k.cpp - a GGUF pack's forward (tools/convert/arch/museglimmer.py): the layers' products run
// on the matrix-vector kernels of each matrix's GGUF type against q8_1 activation rows (prompt windows: the MMQ GEMM), the
// norms, the attention and the head's softcap on the kernels the NVFP4 forward shares. Unfused: each product reads its own
// rows. One card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"


#include <algorithm>
#include <limits>

namespace basalt::models::museglimmer {

namespace {
constexpr int kQ4K = 12;   // GGML_TYPE_Q4_K

void quantize(const float* x, void* q8, int n_in, int rows, cudaStream_t st) { bk::native_quantize_q8_1(x, q8, n_in, rows, st); }

constexpr int kIQ4XS = 23;   // runs on iq_mmvq, as the dense engine runs it
// y [rows][m.rows] = m . the q8_1 rows.  Q4_K takes the whole window in one call; the other types 8 columns a call, which
// every one of their kernels covers.
void q4_product(const Q4Mat& m, const void* q8, float* y, int rows, cudaStream_t st) {
    if (m.type == kQ4K) return bk::native_mmvq(kQ4K, m.w, q8, y, (int) m.K, (int) m.rows, rows, st);
    if (bk::native_wmma_window(m.type, m.w, q8, y, (int) m.K, (int) m.rows, rows, st)) return;
    constexpr int kColumns = 8;
    for (int r = 0; r < rows; r += kColumns) {
        const int n = std::min(kColumns, rows - r);
        const void* x8 = static_cast<const char*>(q8) + (size_t) r * (size_t) (m.K / 32) * 36;
        float* const out = y + (size_t) r * m.rows;
        if (bk::native_mmvq_supported(m.type) && m.type != kIQ4XS) bk::native_mmvq(m.type, m.w, x8, out, (int) m.K, (int) m.rows, n, st);
        else bk::iq_mmvq(m.type, m.w, x8, out, (int) m.K, (int) m.rows, n, st);
    }
}
}  // namespace

void Session::body_q4k(int rows, int head, float* logits, bool tree, int64_t dma_prefix) {
    Shared& x = *x_;
    const int E = g_.n_embd, qd = g_.n_head * g_.hd, kd = g_.n_kv * g_.hd;
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    bk::PdlScope pdl(true, true);
    cudaStream_t st = stream_;
    // a prompt window's products go to the MMQ GEMM (mmq_), whose activations have their own q8_1 layout
    namespace mmq = prefill::mmq;
    const bool is_gemm = mmq_ && rows > kRows;
    // q8_1 rows serve every type's matrix-vector kernel; MMQ's activations are made for a type, when a product needs it
    const float* act_in = nullptr;
    int act_n = 0, act_type = -1;
    const bool is16 = is_gemm && x.w16 && rows >= kPrompt16Rows;   // (converting the weights: FP16 activations serve every type)
    constexpr int kF16 = -2;
    uint16_t* const x16 = static_cast<uint16_t*>(x.mmq_q);
    const auto quant = [&](const float* in, int n_in) {
        act_in = in, act_n = n_in, act_type = -1;
        if (!is_gemm) quantize(in, x.q8, n_in, rows, st);
    };
    const auto product = [&](const Q4Mat& m, float* y) {
        if (!is_gemm) return q4_product(m, x.q8, y, rows, st);
        if (is16) {
            if (act_type != kF16) basalt::kernels::f32_to_f16_bulk(act_in, x16, (int64_t) rows * act_n, st), act_type = kF16;
            if (!prefill::gemm16_blocks(m.type, m.w, x16, y, rows, m.rows, m.K, m.rows, x.w16, kW16Elems, st)) {
                basalt::log::error("basalt", "museglimmer: a prompt window's 16-bit product failed");
                std::exit(1);
            }
            return;
        }
        if (m.type != act_type) mmq::quantize(act_in, nullptr, x.mmq_q, act_type = m.type, act_n, act_n, rows, st);
        mmq::Product p;
        p.w = m.w, p.type = m.type, p.w_rows = m.rows, p.w_cols = m.K, p.expert_bytes = mmq::matrix_bytes(m.type, m.rows, m.K);
        p.n = 1, p.xq = x.mmq_q, p.bounds = x.mmq_bounds + 2 * rows, p.ids = x.mmq_ids, p.total_rows = rows, p.max_rows = rows;
        p.dst = y, p.ld_dst = m.rows;
        mmq_->run(p, st);
    };
    if (x.img_rows) {   // [vision] a picture's rows, read in place of the embeddings after their norm
        cudaMemcpyAsync(x.x, x.img_rows, (size_t) rows * E * 4, cudaMemcpyHostToDevice, st);
        cudaStreamSynchronize(st);   // `img_rows` may be pageable and go away after the call
    } else {
        const Q4Mat& em = m_.embedding_q4();
        embed_rows_q4k(em.w, em.rows, tok, rows, E, g_.rms_eps, x.x, st, true, em.type == kTypeBF16);
    }
    rms_norm_rows(x.x, m_.layer(0).attn_norm, g_.rms_eps, rows, E, x.xn, st);   // layer 0's attention input
    // the projections' outputs side by side in x.qg: q, the output gate, k, v ([rows][width] each)
    float* const yq = x.qg;
    float* const yg = yq + (size_t) x.R * qd;
    float* const yk = yg + (size_t) x.R * qd;
    float* const yv = yk + (size_t) x.R * kd;
    HostKvStage host{x, pos, tree ? x.tree : nullptr, rows, g_.n_layers, dma_prefix, st};
    host_stage_begin(host, 0);
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        quant(x.xn, E);
        product(w.q4_q, yq);
        product(w.q4_g, yg);
        product(w.q4_k, yk);
        product(w.q4_v, yv);
        Prep p;
        p.q = yq, p.k = yk, p.v = yv, p.ldq = qd, p.ldk = p.ldv = kd;
        p.pos = pos;
        p.q_scale = g_.q_scale / std::sqrt((float) g_.hd), p.rope = w.rope, p.eps = g_.rms_eps;
        p.sh = s;
        p.kv_type = m_.layer_kv_type(l);
        p.q_out = x.qp;
        p.kv = kv_segs(l);
        p.tree = tree ? x.tree : nullptr;
        attn_prep(p, rows, st);
        host_stage_layer(host, l, p);
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = yg, a.ld_gate = qd, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : std::max<int64_t>(1024, m_.context());   // (upstream sizes it so: no full_keys parameter)
        a.scratch = x.attn_scr;
        a.act = x.act;   // the gated output as bf16 rows
        a.tree = p.tree;
        // HIP: the native-WMMA flash kernel (attn_mma.cu) where it covers the cache, with 128-key chunks. A prompt window's rows
        // (more than a decode window's) also take the chunks on the other kernels (the decode split's 32-key chunks are all
        // setup; 256 and up leave the SMs idle) and score on one fp16 term of the queries, as llama.cpp's f16 attention does
        a.flash = !getenv("BASALT_NO_FLASH");
        const bool is_prompt = rows > kRows;
        if (is_prompt || a.flash) a.chunk_min = 128;
        if (is_prompt) a.lo_q = false;
        attn_rows(a, qd, rows, st);
        host_stage_end(host);
        widen_bf16(static_cast<const uint16_t*>(x.act), x.mlp, (int64_t) rows * qd, st);
        quant(x.mlp, qd);
        product(w.q4_o, x.tmp);
        add_norm(x.x, x.tmp, w.post_attn, g_.post_eps, rows, E, st);   // the post-attention norm and the residual
        rms_norm_rows(x.x, w.ffn_norm, g_.rms_eps, rows, E, x.xn, st);   // the MLP's input
        quant(x.xn, E);
        product(w.q4_gate, x.q4_g);
        product(w.q4_up, x.q4_u);
        if (is16) {   // unclamped SwiGLU, as the other paths
            bk::swiglu_clamped(x.q4_g, x.q4_u, std::numeric_limits<float>::infinity(), x.q4_g, rows, g_.n_ff, g_.n_ff, st);
            basalt::kernels::f32_to_f16_bulk(x.q4_g, x16, (int64_t) rows * g_.n_ff, st);
            act_type = kF16;
        } else if (is_gemm) mmq::swiglu_clamped_quantize(x.q4_g, x.q4_u, x.mmq_q, act_type = w.q4_down.type, rows, g_.n_ff, 0.f, st, nullptr, true);
        else bk::native_swiglu_quantize_q8_1(x.q4_g, x.q4_u, x.q8, g_.n_ff, rows, st);
        product(w.q4_down, x.mlp);
        FfnEnd fe;
        fe.x = x.x, fe.mlp = x.mlp, fe.n_post = w.post_ffw, fe.eps_post = g_.post_eps, fe.eps = g_.rms_eps;
        fe.next_w = l + 1 < g_.n_layers ? m_.layer(l + 1).attn_norm : m_.output_norm();   // the next attention input, or the final norm
        fe.xn = x.xn;
        ffn_end(fe, rows, E, st);
        for (int j = 0; j < kTaps; ++j)
            if (kTapLayers[j] == l) drafter_tap(j, x.x, rows);   // the drafter's view of this layer's output (a no-op without one)
    }
    if (head <= 0) return;
    const Q4Mat& hm = m_.head_q4();
    quantize(x.xn + (size_t) (rows - head) * E, x.q8, E, head, st);
    q4_product(hm, x.q8, x.hraw, head, st);
    softcap_rows(x.hraw, hm.rows, head, g_.n_vocab, g_.out_mult, g_.softcap, logits, st);
}

}  // namespace basalt::models::museglimmer
