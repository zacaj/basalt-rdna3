#include "lora.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/kernels/lora.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/decode/native_dense.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace basalt::models::qwen4exp::generate {
namespace {

constexpr uint32_t kBf16 = 30;
constexpr const char* kA = ".lora_a";
constexpr const char* kB = ".lora_b";

uint64_t aligned(uint64_t n) { return (n + 15) & ~uint64_t(15); }

// one matrix's pair in the file: lora_a is [n_in, rank] and lora_b [rank, n_out] in GGUF order
struct Pair {
    std::string name;
    const basalt::TensorInfo* a = nullptr;
    const basalt::TensorInfo* b = nullptr;
    int n_in = 0, n_out = 0, rank = 0;
    uint64_t a_bytes() const { return (uint64_t) rank * n_in * 2; }
    uint64_t b_bytes() const { return (uint64_t) rank * n_out * 2; }
};

std::vector<Pair> pairs_of(const basalt::GgufFile& gguf) {
    auto text = [&](const char* key) {
        const basalt::MetaValue* v = gguf.get(key);
        return v != nullptr && v->type == basalt::MetaType::STRING ? v->s : std::string();
    };
    if (text("general.type") != "adapter" || text("adapter.type") != "lora")
        throw std::runtime_error("not a LoRA adapter GGUF (tools/convert/lora.py makes one)");
    if (text("general.architecture") != "qwen4exp")
        throw std::runtime_error("an adapter for '" + text("general.architecture") + "', not qwen4exp");
    std::vector<Pair> out;
    size_t used = 0;
    for (const basalt::TensorInfo& a : gguf.tensors()) {
        if (!a.name.ends_with(kA)) continue;
        Pair p;
        p.name = a.name.substr(0, a.name.size() - std::strlen(kA));
        p.a = &a;
        p.b = gguf.find(p.name + kB);
        if (p.b == nullptr) throw std::runtime_error(p.name + ": lora_a without lora_b");
        if (a.type != kBf16 || p.b->type != kBf16) throw std::runtime_error(p.name + ": the adapter's matrices must be BF16");
        if (a.shape.size() != 2 || p.b->shape.size() != 2 || a.shape[1] != p.b->shape[0])
            throw std::runtime_error(p.name + ": lora_a and lora_b do not fit each other");
        p.n_in = (int) a.shape[0];
        p.rank = (int) a.shape[1];
        p.n_out = (int) p.b->shape[1];
        used += 2;
        out.push_back(p);
    }
    if (out.empty() || used != gguf.tensors().size()) throw std::runtime_error("tensors that are not lora_a/lora_b pairs");
    return out;
}

uint64_t block_bytes(const std::vector<Pair>& pairs) {
    uint64_t n = 0;
    for (const Pair& p : pairs) n += aligned(p.a_bytes()) + aligned(p.b_bytes());
    return n;
}

}  // namespace

bool LoraAdapter::device_bytes(const std::string& path, uint64_t& out, std::string& err) {
    try {
        const basalt::GgufFile gguf(path);
        out = block_bytes(pairs_of(gguf));
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool LoraAdapter::load(const std::string& path, float scale, const core::WeightTable& table, std::string& err) {
    try {
        const basalt::GgufFile gguf(path);
        const std::vector<Pair> pairs = pairs_of(gguf);
        const basalt::MetaValue* alpha = gguf.get("adapter.lora.alpha");
        if (alpha == nullptr || !alpha->is_num() || !(alpha->num() > 0)) {
            err = "the adapter has no adapter.lora.alpha";
            return false;
        }
        // every target checked before anything is allocated or attached
        std::vector<const core::WeightRef*> refs;
        for (const Pair& p : pairs) {
            const core::WeightRef* r = core::NativeDense::projection_name(p.name) ? table.find(p.name) : nullptr;
            if (r == nullptr || r->native_data == nullptr || r->native_type == basalt::kernels::kNativeI8Row) {
                err = p.name + ": not a projection this model serves from GGUF blocks";
                return false;
            }
            if (r->ne0 != p.n_in || r->ne1 != p.n_out) {
                err = p.name + ": the adapter is " + std::to_string(p.n_in) + " x " + std::to_string(p.n_out) +
                      ", the model's matrix " + std::to_string(r->ne0) + " x " + std::to_string(r->ne1);
                return false;
            }
            refs.push_back(r);
        }
        bytes_ = block_bytes(pairs);
        std::vector<uint8_t> host(bytes_);
        std::vector<std::pair<uint64_t, uint64_t>> at;   // each pair's A and B in the block
        uint64_t off = 0;
        for (const Pair& p : pairs) {
            const uint64_t a_at = off, b_at = off + aligned(p.a_bytes());
            std::memcpy(host.data() + a_at, gguf.tensor_data(*p.a), p.a_bytes());
            // the file's B is by output row, the kernel's by rank
            const auto* src = reinterpret_cast<const uint8_t*>(gguf.tensor_data(*p.b));
            for (int o = 0; o < p.n_out; ++o)
                for (int r = 0; r < p.rank; ++r)
                    std::memcpy(host.data() + b_at + ((uint64_t) r * p.n_out + o) * 2,
                                src + ((uint64_t) o * p.rank + r) * 2, 2);
            at.emplace_back(a_at, b_at);
            off = b_at + aligned(p.b_bytes());
        }
        if (const cudaError_t e = cudaMalloc(&block_, bytes_); e != cudaSuccess) {
            block_ = nullptr;
            err = std::string("no room for the adapter: ") + cudaGetErrorString(e);
            return false;
        }
        if (const cudaError_t e = cudaMemcpy(block_, host.data(), bytes_, cudaMemcpyHostToDevice); e != cudaSuccess) {
            err = std::string("adapter upload: ") + cudaGetErrorString(e);
            return false;
        }
        auto* base = static_cast<uint8_t*>(block_);
        for (size_t i = 0; i < pairs.size(); ++i) {
            const Pair& p = pairs[i];
            basalt::kernels::Lora l;
            l.a = reinterpret_cast<const uint16_t*>(base + at[i].first);
            l.b = reinterpret_cast<const uint16_t*>(base + at[i].second);
            l.n_in = p.n_in;
            l.n_out = p.n_out;
            l.rank = p.rank;
            l.scale = scale * (float) (alpha->num() / p.rank);
            basalt::kernels::lora_attach(refs[i]->native_data, l);
            rank_ = std::max(rank_, p.rank);
        }
        matrices_ = pairs.size();
        alpha_ = alpha->num();
        return true;
    } catch (const std::exception& e) {
        basalt::kernels::lora_clear();
        err = e.what();
        return false;
    }
}

LoraAdapter::~LoraAdapter() {
    if (block_ == nullptr) return;
    basalt::kernels::lora_clear();
    cudaFree(block_);
}

}  // namespace basalt::models::qwen4exp::generate
