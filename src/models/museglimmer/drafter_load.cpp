// src/models/museglimmer/drafter_load.cpp - the drafter's weights to the main card (drafter.hpp): its NVFP4 projections as
// the release stores them, the convolutions' kernel projections and the selector BF16 as stored, the norms' and base
// kernels' BF16 values as fp32 (exact).
#include "models/museglimmer/drafter.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <cstring>

namespace basalt::models::museglimmer {
namespace {
constexpr int kTypeBF16 = 30;
}  // namespace

float* MuseGlimmerModel::f32_of_bf16(const std::string& name, int64_t n, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) n * 2) {
        err = name + (t ? " is not BF16 of " + std::to_string(n) + " values" : " is missing");
        return nullptr;
    }
    std::vector<uint16_t> raw((size_t) n);
    if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
        err = "cannot read " + name;
        return nullptr;
    }
    std::vector<float> f((size_t) n);
    for (int64_t i = 0; i < n; ++i) {
        const uint32_t u = (uint32_t) raw[(size_t) i] << 16;
        std::memcpy(&f[(size_t) i], &u, 4);
    }
    float* p = (float*) device_buf((uint64_t) n * 4);
    if (!p || core::device_copy(p, f.data(), f.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    return p;
}

const uint16_t* MuseGlimmerModel::bf16_as_stored(const std::string& name, int64_t rows, int64_t cols, core::LoadPlan& reads, int file,
                                                 std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * cols * 2 || t->shape.size() != 2 || (int64_t) t->shape[0] != cols ||
        (int64_t) t->shape[1] != rows) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(cols) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

// A Q4_K pack's drafter, from the drafter GGUF tensors the pack lists in dtensors (pack.cpp): Q4_K matrices as stored (queued
// reads), BF16 conv/selector matrices as stored, F32 norms and base kernels as they are. The GGUF's one fc matrix [E][5E] is cut
// by columns into the taps' [E][E] blocks (256-value blocks stay whole) as it is read.
bool MuseGlimmerModel::load_drafter_q4k(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    auto find = [&](const std::string& name, int type, int64_t K, int64_t rows) -> const TensorRef* {
        const auto it = pack_.dtensors.find(name);
        if (it == pack_.dtensors.end()) {
            err = "the drafter GGUF has no " + name;
            return nullptr;
        }
        const TensorRef& t = it->second;
        if (t.type != type || t.shape.size() < 2 || (int64_t) t.shape[0] != K || (int64_t) t.shape[1] != rows) {
            err = "the drafter's " + name + " is not type " + std::to_string(type) + " [" + std::to_string(rows) + "][" + std::to_string(K) + "]";
            return nullptr;
        }
        return &t;
    };
    auto queue = [&](const TensorRef& t) -> void* {
        void* p = device_buf(t.bytes);
        if (!p) {
            err = "out of device memory loading the drafter's " + t.name;
            return nullptr;
        }
        core::LoadItem it;
        it.file = file;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.dev = p;
        it.device = device_;
        reads.add(it);
        weight_bytes_ += t.bytes;
        return p;
    };
    auto q4 = [&](const std::string& name, int64_t rows, int64_t K, Q4Mat& m) {
        const TensorRef* t = find(name, 12, K, rows);
        if (!t) return false;
        void* p = queue(*t);
        if (!p) return false;
        m = {static_cast<const uint8_t*>(p), rows, K};
        return true;
    };
    auto bf16 = [&](const std::string& name, int64_t rows, int64_t K, const uint16_t*& out) {
        const TensorRef* t = find(name, 30, K, rows);
        if (!t) return false;
        void* p = queue(*t);
        if (!p) return false;
        out = static_cast<const uint16_t*>(p);
        return true;
    };
    auto f32 = [&](const std::string& name, int64_t n, const float*& out) {
        const auto it = pack_.dtensors.find(name);
        if (it == pack_.dtensors.end() || it->second.type != 0 || it->second.bytes != (uint64_t) n * 4) {
            err = "the drafter's " + name + (it == pack_.dtensors.end() ? " is missing" : " is not " + std::to_string(n) + " F32 values");
            return false;
        }
        std::vector<float> h((size_t) n);
        if (!platform::pread_all(fd_, h.data(), it->second.bytes, it->second.offset)) {
            err = "cannot read the drafter's " + name;
            return false;
        }
        float* p = (float*) device_buf((uint64_t) n * 4);
        if (!p || core::device_copy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "out of device memory loading the drafter's " + name;
            return false;
        }
        out = p;
        return true;
    };
    {   // fc: [E rows][T E] cut by columns
        const TensorRef* t = find("fc.weight", 12, (int64_t) kTaps * E, E);
        if (!t) return false;
        const uint64_t row_blocks = (uint64_t) (kTaps * E / 256), tap_blocks = (uint64_t) (E / 256), bytes_blk = 144;
        std::vector<uint8_t> raw(t->bytes);
        if (!platform::pread_all(fd_, raw.data(), t->bytes, t->offset)) {
            err = "cannot read the drafter's fc.weight";
            return false;
        }
        for (int j = 0; j < kTaps; ++j) {
            std::vector<uint8_t> cut((uint64_t) E * tap_blocks * bytes_blk);
            for (int64_t r = 0; r < E; ++r)
                std::memcpy(cut.data() + (uint64_t) r * tap_blocks * bytes_blk,
                            raw.data() + ((uint64_t) r * row_blocks + (uint64_t) j * tap_blocks) * bytes_blk, tap_blocks * bytes_blk);
            void* p = device_buf(cut.size());
            if (!p || core::device_copy(p, cut.data(), cut.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "out of device memory loading the drafter's fc";
                return false;
            }
            weight_bytes_ += cut.size();
            w->fc4[j] = {static_cast<const uint8_t*>(p), E, E};
        }
    }
    if (!f32("enc.output_norm.weight", E, w->hidden_norm) || !f32("output_norm.weight", E, w->norm) ||
        !bf16("selector_hidden.weight", d.rank, E, w->sel_h) || !bf16("selector_predecessor.weight", g.n_vocab, d.rank, w->pred) ||
        !bf16("selector_successor.weight", g.n_vocab, d.rank, w->succ))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!q4(b + "attn_q.weight", qd, E, L.q4q) || !q4(b + "attn_k.weight", kd, E, L.q4k) || !q4(b + "attn_v.weight", kd, E, L.q4v) ||
            !q4(b + "attn_output.weight", E, qd, L.q4o) || !q4(b + "ffn_gate.weight", d.n_ff, E, L.q4gate) ||
            !q4(b + "ffn_up.weight", d.n_ff, E, L.q4up) || !q4(b + "ffn_down.weight", E, d.n_ff, L.q4down))
            return false;
        if (!bf16(b + "attn_conv_proj.weight", dyn, E, L.conv_a) || !bf16(b + "ffn_conv_proj.weight", dyn, E, L.conv_f) ||
            !f32(b + "attn_norm.weight", E, L.attn_norm) || !f32(b + "ffn_norm.weight", E, L.ffn_norm) ||
            !f32(b + "attn_q_norm.weight", d.hd, L.q_norm) || !f32(b + "attn_k_norm.weight", d.hd, L.k_norm) ||
            !f32(b + "attn_conv_base", 4 * E, L.base_a) || !f32(b + "ffn_conv_base", 4 * E, L.base_f))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2 (Q4_K), %d layers, blocks of %d, %.2f GiB on the card", d.layers, d.block,
                      (double) w->bytes / (double) (1ull << 30));
    draft_ = std::move(w);
    return true;
}

bool MuseGlimmerModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    if (pack_.geo.q4k) return load_drafter_q4k(reads, file, err);
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    w->g = d;
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.hd, kd = (int64_t) d.n_kv * d.hd, dyn = 4 * E / d.conv_group;
    for (int j = 0; j < kTaps; ++j)
        if (!mat("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
    if (!(w->hidden_norm = f32_of_bf16("dflash.hidden_norm.weight", E, err)) || !(w->norm = f32_of_bf16("dflash.norm.weight", E, err)) ||
        !(w->sel_h = bf16_as_stored("dflash.selector.hidden.weight", d.rank, E, reads, file, err)) ||
        !(w->pred = bf16_as_stored("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16_as_stored("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        if (!mat(b + "attn_q", qd, E, reads, file, L.q, err) || !mat(b + "attn_k", kd, E, reads, file, L.k, err) ||
            !mat(b + "attn_v", kd, E, reads, file, L.v, err) || !mat(b + "attn_output", E, qd, reads, file, L.o, err) ||
            !mat(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mat(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
            !mat(b + "ffn_down", E, d.n_ff, reads, file, L.down, err))
            return false;
        if (!(L.conv_a = bf16_as_stored(b + "attn_conv.weight", dyn, E, reads, file, err)) ||
            !(L.conv_f = bf16_as_stored(b + "ffn_conv.weight", dyn, E, reads, file, err)) ||
            !(L.attn_norm = f32_of_bf16(b + "attn_norm.weight", E, err)) || !(L.ffn_norm = f32_of_bf16(b + "post_attention_norm.weight", E, err)) ||
            !(L.q_norm = f32_of_bf16(b + "attn_q_norm.weight", d.hd, err)) || !(L.k_norm = f32_of_bf16(b + "attn_k_norm.weight", d.hd, err)) ||
            !(L.base_a = f32_of_bf16(b + "attn_conv.base", 4 * E, err)) || !(L.base_f = f32_of_bf16(b + "ffn_conv.base", 4 * E, err)))
            return false;
    }
    w->bytes = weight_bytes_ - before;
    basalt::log::info("basalt museglimmer", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card as the release stores it",
                      d.layers, d.block, (double) w->bytes / (double) (1ull << 30));
    draft_ = std::move(w);
    return true;
}

}  // namespace basalt::models::museglimmer
