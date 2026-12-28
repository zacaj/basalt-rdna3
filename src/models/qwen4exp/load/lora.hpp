#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::core {
class WeightTable;
}

namespace basalt::models::qwen4exp::generate {

/// The --lora adapter (a GGUF as tools/convert/lora.py writes it): its matrices in one block of the current device,
/// each attached to the projection it names (kernels/lora.hpp) until this object is gone.  Load it after NativeDense
/// (the adapters are keyed by the projections' device pointers) and before any graph is captured.
class LoraAdapter {
public:
    LoraAdapter() = default;
    ~LoraAdapter();
    LoraAdapter(const LoraAdapter&) = delete;
    LoraAdapter& operator=(const LoraAdapter&) = delete;

    /// The device bytes `load` of `path` will take, from the file's header.
    static bool device_bytes(const std::string& path, uint64_t& out, std::string& err);
    /// `scale` is the user's; each matrix's own factor is scale * alpha / rank.  Fails, attaching nothing, on a file
    /// that is not a qwen4exp BF16 LoRA adapter or that names a matrix this engine does not serve from GGUF blocks.
    bool load(const std::string& path, float scale, const core::WeightTable& table, std::string& err);

    size_t matrices() const { return matrices_; }
    uint64_t bytes() const { return bytes_; }
    int rank() const { return rank_; }
    double alpha() const { return alpha_; }

private:
    void* block_ = nullptr;
    uint64_t bytes_ = 0;
    size_t matrices_ = 0;
    int rank_ = 0;
    double alpha_ = 0.0;
};

}  // namespace basalt::models::qwen4exp::generate
