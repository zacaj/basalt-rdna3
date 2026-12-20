#pragma once
// A thin pack's experts: instead of an `experts` section holding every expert's [gate | up | down] slices, the pack names
// where each layer's three expert tensors lie in the source GGUF shards (meta.external.experts, model_file.hpp) and the
// arena is filled by gathering the slices from there.  The arena's layout is the same as for a pack with the section.
#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::kernels::cpu {
struct ExpertLayout;
}

namespace basalt::core {

/// One expert tensor (`blk.N.ffn_{gate,up,down}_exps.weight`) in a source GGUF shard: `bytes` at the absolute file
/// offset `off` of `path`, `n_expert` equal slices (one per expert) of ggml type `type`.
struct ExpertGatherRole {
    std::string path;
    uint64_t off = 0, bytes = 0;
    uint32_t type = 0;
};

/// The gate, up and down tensors of every layer the expert layout lists, by position in the layout.
struct ExpertGather {
    int64_t n_expert = 0;
    std::vector<std::array<ExpertGatherRole, 3>> layers;   ///< [layout row][gate, up, down]
    bool empty() const { return layers.empty(); }
};

/// One read of the gather: `bytes` at `src` of `path` go to `dst`, an offset in the arena (the layout's own offsets).
struct ExpertGatherCopy {
    const std::string* path = nullptr;
    uint64_t src = 0, dst = 0, bytes = 0;
};

/// The reads that fill the arena of `layout` from `gather`, in layer, expert, role order.  False with `err` (naming the
/// layer and the numbers) unless every layer's tensors are exactly what the layout's blobs hold: the tensor types are the
/// layer's gate, up and down types, each tensor is `n_expert` equal slices, and the three slices of an expert are the
/// layout's blob size.  A layout with per-expert sizes (v8) is refused: a gather cannot reinterpret it.
bool plan_expert_gather(const ExpertGather& gather, const basalt::kernels::cpu::ExpertLayout& layout,
                        std::vector<ExpertGatherCopy>& out, std::string& err);

}  // namespace basalt::core
