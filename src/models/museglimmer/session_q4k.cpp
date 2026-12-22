// src/models/museglimmer/session_q4k.cpp - a Q4_K pack's forward (tools/convert/arch/museglimmer.py): the layers' products run
// on the native Q4_K MMVQ kernels against q8_1 activation rows, the norms, the attention and the head's softcap on the kernels the
// NVFP4 forward shares. Unfused: each product reads its own q8_1 rows. Text only, no drafter, one card.
#include "models/museglimmer/session_internal.hpp"

#include "basalt/kernels/native_mmvq.hpp"


namespace basalt::models::museglimmer {

namespace {
constexpr int kQ4K = 12;   // GGML_TYPE_Q4_K

void quantize(const float* x, void* q8, int n_in, int rows, cudaStream_t st) { bk::native_quantize_q8_1(x, q8, n_in, rows, st); }

void q4_product(const Q4Mat& m, const void* q8, float* y, int rows, cudaStream_t st) {
    bk::native_mmvq(kQ4K, m.w, q8, y, (int) m.K, (int) m.rows, rows, st);
}
}  // namespace

void Session::body_q4k(int rows, int head, int64_t full_keys, float* logits, bool tree) {
    Shared& x = *x_;
    const int E = g_.n_embd, qd = g_.n_head * g_.hd, kd = g_.n_kv * g_.hd;
    const int32_t* tok = x.io;
    const int32_t* pos = x.io + x.R;
    bk::PdlScope pdl(true, true);
    cudaStream_t st = stream_;
    const Q4Mat& em = m_.embedding_q4();
    embed_rows_q4k(em.w, em.rows, tok, rows, E, g_.rms_eps, x.x, st);
    rms_norm_rows(x.x, m_.layer(0).attn_norm, g_.rms_eps, rows, E, x.xn, st);   // layer 0's attention input
    // the projections' outputs side by side in x.qg: q, the output gate, k, v ([rows][width] each)
    float* const yq = x.qg;
    float* const yg = yq + (size_t) x.R * qd;
    float* const yk = yg + (size_t) x.R * qd;
    float* const yv = yk + (size_t) x.R * kd;
    for (int l = 0; l < g_.n_layers; ++l) {
        const LayerWeights& w = m_.layer(l);
        const LayerShape& s = w.sh;
        quantize(x.xn, x.q8, E, rows, st);
        q4_product(w.q4_q, x.q8, yq, rows, st);
        q4_product(w.q4_g, x.q8, yg, rows, st);
        q4_product(w.q4_k, x.q8, yk, rows, st);
        q4_product(w.q4_v, x.q8, yv, rows, st);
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
        Attn a;
        a.q = x.qp, a.pos = pos, a.gate = yg, a.ld_gate = qd, a.sh = s, a.kv_type = m_.layer_kv_type(l);
        a.kv = p.kv;
        a.max_keys = s.window > 0 ? s.window : full_keys;
        a.scratch = x.attn_scr;
        a.act = x.act;   // the gated output as bf16 rows
        a.tree = p.tree;
        // HIP: the native-WMMA flash kernel (attn_mma.cu) where it covers the cache, with 128-key chunks. A prompt window's rows
        // (more than a decode window's) also take the chunks on the other kernels (the decode split's 32-key chunks are all
        // setup; 256 and up leave the SMs idle) and score on one fp16 term of the queries, as llama.cpp's f16 attention does
        a.flash = !getenv("BASALT_NO_FLASH");
        const bool is_prompt = rows > kRows;
        if (is_prompt || (a.flash && !a.tree && (a.kv_type == KvType::F16 || a.kv_type == KvType::I8))) a.chunk_min = 128;
        if (is_prompt) a.lo_q = false;
        attn_rows(a, qd, rows, st);
        widen_bf16(static_cast<const uint16_t*>(x.act), x.mlp, (int64_t) rows * qd, st);
        quantize(x.mlp, x.q8, qd, rows, st);
        q4_product(w.q4_o, x.q8, x.tmp, rows, st);
        add_norm(x.x, x.tmp, w.post_attn, g_.post_eps, rows, E, st);   // the post-attention norm and the residual
        rms_norm_rows(x.x, w.ffn_norm, g_.rms_eps, rows, E, x.xn, st);   // the MLP's input
        quantize(x.xn, x.q8, E, rows, st);
        q4_product(w.q4_gate, x.q8, x.q4_g, rows, st);
        q4_product(w.q4_up, x.q8, x.q4_u, rows, st);
        bk::native_swiglu_quantize_q8_1(x.q4_g, x.q4_u, x.q8, g_.n_ff, rows, st);
        q4_product(w.q4_down, x.q8, x.mlp, rows, st);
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
