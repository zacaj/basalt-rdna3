// src/core/expert_gather.cpp - the reads that fill the expert arena from a thin pack's source GGUF shards.
#include "basalt/core/expert_gather.hpp"

#include "basalt/kernels/cpu/expert_layout.hpp"

namespace basalt::core {

bool plan_expert_gather(const ExpertGather& gather, const basalt::kernels::cpu::ExpertLayout& lay,
                        std::vector<ExpertGatherCopy>& out, std::string& err) {
    out.clear();
    const auto fail = [&](int64_t layer, const std::string& why) {
        err = "thin pack: layer " + std::to_string((long long) layer) + "'s experts: " + why;
        return false;
    };
    if (gather.n_expert != lay.n_expert) {
        err = "thin pack: the expert gather is for " + std::to_string((long long) gather.n_expert) +
              " experts, the layout has " + std::to_string((long long) lay.n_expert);
        return false;
    }
    if ((int64_t) gather.layers.size() != lay.n_layers) {
        err = "thin pack: the expert gather lists " + std::to_string(gather.layers.size()) + " layers, the layout has " +
              std::to_string((long long) lay.n_layers);
        return false;
    }
    const uint64_t n = (uint64_t) lay.n_expert;
    out.reserve((size_t) (lay.n_layers * lay.n_expert * 3));
    for (int64_t l = 0; l < lay.n_layers; ++l) {
        if (lay.has_per_expert(l)) return fail(l, "the layout gives per-expert types and sizes (v8), which a gather does not support");
        const auto& roles = gather.layers[(size_t) l];
        const auto& f = lay.fmt[(size_t) l];
        const int want_type[3] = {f.gu_type, f.up_type, f.d_type};
        const char* names[3] = {"gate", "up", "down"};
        uint64_t per[3];
        uint64_t blob = 0;
        for (int r = 0; r < 3; ++r) {
            const ExpertGatherRole& t = roles[(size_t) r];
            if (t.path.empty()) return fail(l, std::string("the ") + names[r] + " tensor names no file");
            if ((int) t.type != want_type[r])
                return fail(l, std::string("the ") + names[r] + " tensor is ggml type " + std::to_string(t.type) +
                                   ", the layout says " + std::to_string(want_type[r]));
            if (t.bytes == 0 || t.bytes % n != 0)
                return fail(l, std::string("the ") + names[r] + " tensor is " + std::to_string((unsigned long long) t.bytes) +
                                   " B, not " + std::to_string((unsigned long long) n) + " equal slices");
            per[r] = t.bytes / n;
            blob += per[r];
        }
        if (blob != lay.blob_bytes(l))
            return fail(l, "gate + up + down slices are " + std::to_string((unsigned long long) blob) + " B, the layout's blob is " +
                               std::to_string((unsigned long long) lay.blob_bytes(l)) + " B");
        for (int64_t e = 0; e < lay.n_expert; ++e) {
            uint64_t dst = lay.blob_offset(l, e);
            for (int r = 0; r < 3; ++r) {
                const ExpertGatherRole& t = roles[(size_t) r];
                out.push_back(ExpertGatherCopy{&t.path, t.off + (uint64_t) e * per[r], dst, per[r]});
                dst += per[r];
            }
        }
    }
    return true;
}

}  // namespace basalt::core
