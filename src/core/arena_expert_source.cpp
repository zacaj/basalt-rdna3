// src/core/arena_expert_source.cpp - the shared-arena expert source.
#include "basalt/core/expert_source.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/direct_file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>
#include "basalt/log.hpp"

namespace basalt::core {

namespace {

void hash_u64(uint64_t& h, uint64_t v) {
    h = fnv1a64((const uint8_t*) &v, sizeof v, h);
}

void hash_text(uint64_t& h, const std::string& s) {
    h = fnv1a64((const uint8_t*) s.data(), (uint64_t) s.size(), h);
}

// The fingerprint of the model's experts: the index and the layout in full, the experts sampled.
bool shared_arena_range_hash(const ExpertFiles& files, const basalt::kernels::cpu::ExpertLayout& lay, uint64_t& out,
                             std::string& err) {
    uint64_t h = 1469598103934665603ull;
    hash_text(h, "basalt-shared-expert-arena-pack-v1");
    hash_u64(h, (uint64_t) lay.n_layers);
    hash_u64(h, (uint64_t) lay.n_expert);
    hash_u64(h, lay.total);
    hash_u64(h, lay.max_blob);
    hash_u64(h, lay.native ? 1 : 0);
    const std::pair<const char*, const FileRange*> small[] = {{"index", &files.index}, {"layout", &files.layout}};
    for (const auto& [name, r] : small) {
        hash_text(h, name);
        std::vector<uint8_t> raw;
        std::string e;
        if (r->empty() || !read_range(*r, raw, e)) { hash_u64(h, 0); continue; }
        hash_u64(h, 1);
        h = fnv1a64(raw.data(), (uint64_t) raw.size(), h);
    }
    if (!files.gather.empty()) {
        // a thin pack: the places of the experts in the source GGUF and a sample of each end of the first and the last
        // layer's tensors, read through the gather
        hash_text(h, "gather");
        for (const auto& roles : files.gather.layers)
            for (const ExpertGatherRole& t : roles) {
                hash_text(h, t.path);
                hash_u64(h, t.off);
                hash_u64(h, t.bytes);
                hash_u64(h, t.type);
            }
        constexpr uint64_t sample = 64u << 10;
        for (const ExpertGatherRole* t : {&files.gather.layers.front()[0], &files.gather.layers.back()[2]}) {
            std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, t->bytes));
            const uint64_t starts[2] = {0, t->bytes - buf.size()};
            for (uint64_t at : starts) {
                if (!read_range_at(FileRange(t->path), t->off + at, buf.data(), buf.size(), err)) {
                    err = "ArenaExpertSource: cannot sample the experts: " + err;
                    return false;
                }
                hash_u64(h, at);
                h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
            }
        }
        out = h == 0 ? 1 : h;
        return true;
    }
    const uint64_t bytes = files.experts.size();
    hash_text(h, "experts");
    hash_u64(h, bytes);
    constexpr uint64_t sample = 64u << 10;
    const uint64_t starts[3] = {0, bytes / 2, bytes > sample ? bytes - sample : 0};
    std::vector<uint8_t> buf((size_t) std::min<uint64_t>(sample, bytes));
    for (uint64_t off : starts) {
        if (buf.empty()) break;
        const uint64_t at = std::min<uint64_t>(off, bytes - (uint64_t) buf.size());
        if (!read_range_at(files.experts, at, buf.data(), buf.size(), err)) {
            err = "ArenaExpertSource: cannot sample the experts: " + err;
            return false;
        }
        hash_u64(h, at);
        h = fnv1a64(buf.data(), (uint64_t) buf.size(), h);
    }
    out = h == 0 ? 1 : h;
    return true;
}

}  // namespace

ArenaExpertSource::~ArenaExpertSource() { close(); }

bool ArenaExpertSource::open(const ExpertFiles& files_in, int64_t n_layers, int64_t n_expert, int threads,
                             std::string& err,
                             const std::string& shared_arena_file,
                             const std::vector<std::pair<int32_t, int32_t>>* rank) {
    close();
    const bool thin = !files_in.gather.empty();
    const std::string path = thin ? std::string("the source GGUF (thin pack)") : files_in.experts.path;
    // the layout (the per-layer blobs) was loaded by the driver
    const basalt::kernels::cpu::ExpertLayout& lay = basalt::kernels::cpu::expert_layout();
    if (lay.n_layers != n_layers || lay.n_expert != n_expert) {
        err = "ArenaExpertSource: the expert layout was loaded for a different geometry";
        return false;
    }
    const int64_t blob = (int64_t) lay.max_blob;
    const uint64_t want = lay.total;

    // SIZE CHECK BEFORE THE ALLOCATION, not after.  A wrong file should name the two numbers rather than spend a
    // minute of loading first.
    std::vector<ExpertGatherCopy> gather_copies;
    if (thin) {
        // the gather is checked against the layout: types, slice sizes and blob size must be exactly what the layout holds
        if (!plan_expert_gather(files_in.gather, lay, gather_copies, err)) return false;
    } else {
        if (!files_in.experts.exists()) { err = "ArenaExpertSource: cannot open " + path; return false; }
        const uint64_t got = files_in.experts.size();
        if (got != want && got != want + (uint64_t) blob) {   // + one blob: a file padded for whole-slot copies
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: %s is %llu B but %lld layers x %lld experts (blobs up to %lld B) "
                          "make %llu B - this is not the model this geometry came from",
                          path.c_str(), (unsigned long long) got, (long long) n_layers, (long long) n_expert,
                          (long long) blob, (unsigned long long) want);
            err = buf;
            return false;
        }
    }

    // THE RAM BEFORE THE ALLOCATION.  The arena is an anonymous mapping that succeeds whatever the host has;
    // its pages are committed as the load writes them, so a container whose memory limit is below the arena would be
    // killed by the OOM killer part-way through the load, without a message.  A hard cgroup limit below it is certain
    // to end that way: refused, with the numbers.  Less RAM available than the arena (another program, an engine
    // still exiting) is refused as well, with the numbers: the arena is locked resident, so the room is needed up front.
    ram_warning_.clear();
    // (a shared arena, --shared-expert-arena, may already be in RAM for another engine: not checked)
    if (basalt::platform::HostMemory hm; shared_arena_file.empty() && basalt::platform::host_available_memory(hm)) {
        const uint64_t need = want + (uint64_t) blob;
        const double gib = 1073741824.0;
        char buf[512];
        if (hm.cgroup_limit < need) {
            std::snprintf(buf, sizeof buf,
                          "ArenaExpertSource: the expert arena needs %.2f GiB of RAM but this process's memory limit "
                          "(cgroup memory.max / memory.limit_in_bytes) is %.2f GiB: it would be killed while loading. "
                          "Raise the container's limit, or run with less RAM: --mmap-experts with "
                          "--resident-budget-gib N keeps only the hottest experts in RAM",
                          (double) need / gib, (double) hm.cgroup_limit / gib);
            err = buf;
            return false;
        }
        // the arena is locked resident: it must leave the reserve free, or the machine swaps
        bool known = false;
        const uint64_t budget = platform::ram_budget(&known);
        if ((known && need > budget) || hm.pinnable < need) {
            std::snprintf(buf, sizeof buf,
                          "the experts need %.1f GiB of RAM, %.1f GiB can be pinned; use --resident-experts or "
                          "--mmap-experts", (double) need / gib,
                          (double) (known ? std::min(budget, hm.pinnable) : hm.pinnable) / gib);
            err = buf;
            return false;
        }
    }

    // one layer per registration slice, so no expert straddles two registrations.  The arena is one blob
    // longer than the file: a copy of a whole VRAM slot (the largest blob) may then start at any expert.
    std::vector<uint64_t> bounds, loff, lbytes;
    for (int64_t l = 0; l < n_layers; ++l) {
        bounds.push_back(lay.layer_offset(l));
        loff.push_back(lay.layer_offset(l));
        lbytes.push_back(lay.layer_total_bytes(l));
    }
    bounds.push_back(want);
    // Engines that share one arena file fill it one at a time, and one that finds it filled for this pack reads
    // nothing: the reads would rewrite the pages the others serve from.
    basalt::platform::FileLock fill_lock;
    struct Unlock {
        basalt::platform::FileLock& lock;
        ~Unlock() { basalt::platform::unlock_file(lock); }
    } unlock{fill_lock};
    if (!shared_arena_file.empty() && !basalt::platform::lock_file(shared_arena_file + ".lock", fill_lock)) {
        err = "ArenaExpertSource: cannot lock " + shared_arena_file + ".lock";
        return false;
    }
    uint64_t arena_hash = 0, fill_id = 0;
    std::string version;
    if (!shared_arena_file.empty()) {
        version = basalt::platform::arena_source_version(path);
        if (version.empty()) {
            err = "ArenaExpertSource: cannot identify the shared arena source on this platform";
            return false;
        }
        if (!shared_arena_range_hash(files_in, lay, arena_hash, err)) return false;
        // The original model hash samples just three ranges. Bind reuse to this file and range too.
        fill_id = arena_hash;
        hash_text(fill_id, version);
        hash_u64(fill_id, files_in.experts.offset);
        if (!fill_id) fill_id = 1;
    }
    // Over the page-lock budget, only part of the arena can be read over PCIe.  Which part is chosen after the VRAM
    // cache is filled (pin_experts); here each layer's experts are placed hottest first, so that what is chosen is a
    // few long runs a layer rather than thousands of single experts.
    {
        uint64_t allowance = 0;
        std::string why;
        deferred_ = basalt::platform::kBoundHostRegistration && shared_arena_file.empty() && host_pin_budget(allowance, why) &&
                    want + (uint64_t) blob > allowance;
    }
    // Deferred: every expert starts on a page of its own, so that a registration never ends inside one (CUDA refuses a
    // copy that is only partly in a registered range)
    const uint64_t page = basalt::platform::system_page_size();
    const auto whole_pages = [page](uint64_t n) { return (n + page - 1) / page * page; };
    uint64_t arena_want = want;
    if (deferred_) {
        std::vector<int64_t> place((size_t) (n_layers * n_expert), INT64_MAX);
        if (rank)
            for (size_t i = 0; i < rank->size(); ++i) {
                const int64_t l = (*rank)[i].first, e = (*rank)[i].second;
                if (l >= 0 && l < n_layers && e >= 0 && e < n_expert) place[(size_t) (l * n_expert + e)] = (int64_t) i;
            }
        at_.assign((size_t) (n_layers * n_expert), 0);
        std::vector<int64_t> order((size_t) n_expert);
        uint64_t off = 0;
        for (int64_t l = 0; l < n_layers; ++l) {
            for (int64_t e = 0; e < n_expert; ++e) order[(size_t) e] = e;
            std::stable_sort(order.begin(), order.end(), [&](int64_t x, int64_t y) {
                return place[(size_t) (l * n_expert + x)] < place[(size_t) (l * n_expert + y)];
            });
            for (int64_t e : order) {
                at_[(size_t) (l * n_expert + e)] = off;
                off += whole_pages(lay.blob_size(l, e));
            }
        }
        arena_want = off;
        // the gather's destinations are in the layout's order: move each to its expert's place
        if (thin) {
            std::vector<std::pair<uint64_t, uint64_t>> moved;   // (layout offset, arena offset)
            moved.reserve((size_t) (n_layers * n_expert));
            for (int64_t l = 0; l < n_layers; ++l)
                for (int64_t e = 0; e < n_expert; ++e)
                    moved.emplace_back(lay.blob_offset(l, e), at_[(size_t) (l * n_expert + e)]);
            std::sort(moved.begin(), moved.end());
            for (ExpertGatherCopy& c : gather_copies) {
                auto it = std::upper_bound(moved.begin(), moved.end(), std::make_pair((uint64_t) c.dst, UINT64_MAX));
                if (it == moved.begin()) { err = "ArenaExpertSource: a gathered expert is outside the layout"; return false; }
                --it;
                c.dst = it->second + (c.dst - it->first);
            }
        }
    }
    PinnedArena* a = new PinnedArena(arena_want + (uint64_t) blob, bounds, shared_arena_file,
                                     arena_hash, !deferred_);
    if (!a->valid()) {
        const std::string why = a->note;
        delete a;
        err = "ArenaExpertSource: the arena could not be reserved (" +
              std::to_string(want + (uint64_t) blob) + " B)" +
              (why.empty() ? std::string{} : ": " + why);
        return false;
    }
    const uint64_t recorded = basalt::platform::shared_region_fill_id(a->mapping_base, arena_hash);
    if (recorded && recorded != fill_id) {
        delete a;
        err = "ArenaExpertSource: shared arena source changed, use a new arena file";
        return false;
    }
    const bool filled = recorded != 0;
    double arena_s = 0.0;
    if (!filled) {
        // read through the file cache, which a warm restart serves from
        std::map<std::string, int> fds;   // the open source files (one for an experts section, the shards for a gather)
        const auto close_all = [&fds] { for (const auto& kv : fds) basalt::platform::close_fd(kv.second); };
        const auto open_source = [&](const std::string& file) {
            const auto found = fds.find(file);
            if (found != fds.end()) return found->second;
            const int opened = basalt::platform::open_fd_utf8(file);
            if (opened >= 0) fds.emplace(file, opened);
            return opened;
        };
        LoadPlan arena_plan;
        if (thin) {
            std::map<const std::string*, int> plan_file;
            for (const ExpertGatherCopy& c : gather_copies) {
                auto at = plan_file.find(c.path);
                if (at == plan_file.end()) {
                    const int fd = open_source(*c.path);
                    if (fd < 0) {
                        close_all();
                        delete a;
                        err = "ArenaExpertSource: cannot open " + *c.path + " (a source GGUF of the thin pack)";
                        return false;
                    }
                    at = plan_file.emplace(c.path, arena_plan.file_fd(fd)).first;
                }
                LoadItem it;
                it.file = at->second;
                it.off = c.src;
                it.bytes = c.bytes;
                it.host = a->data() + (size_t) c.dst;
                arena_plan.add(it);
            }
        } else {
            const int fd = open_source(path);
            if (fd < 0) {
                delete a;
                err = "ArenaExpertSource: cannot open " + path;
                return false;
            }
            const int arena_file = arena_plan.file_fd(fd);
            if (at_.empty()) {
                for (size_t l = 0; l < (size_t) n_layers; ++l) {
                    LoadItem it;
                    it.file = arena_file;
                    it.off = files_in.experts.offset + loff[l];
                    it.bytes = lbytes[l];
                    it.host = a->data() + (size_t) loff[l];
                    arena_plan.add(it);
                }
            } else {
                for (int64_t l = 0; l < n_layers; ++l)
                    for (int64_t e = 0; e < n_expert; ++e) {
                        LoadItem it;
                        it.file = arena_file;
                        it.off = files_in.experts.offset + lay.blob_offset(l, e);
                        it.bytes = lay.blob_size(l, e);
                        it.host = a->data() + (size_t) at_[(size_t) (l * n_expert + e)];
                        arena_plan.add(it);
                    }
            }
        }
        Loader arena_loader(std::max(threads, 1));
        const auto arena_t0 = std::chrono::steady_clock::now();
        std::string read_err;
        const bool read_ok = arena_loader.run(arena_plan, read_err);
        arena_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - arena_t0).count();
        close_all();
        if (!read_ok) {
            delete a;
            err = "ArenaExpertSource: the expert load was refused: " + read_err;
            return false;
        }
    }
    if (!shared_arena_file.empty()) {
        if (basalt::platform::arena_source_version(path) != version) {
            delete a;
            err = "ArenaExpertSource: shared arena source changed while opening";
            return false;
        }
        if (!filled) basalt::platform::mark_shared_region_filled(a->mapping_base, arena_hash, fill_id);
    }
    arena_ = a;
    base_ = a->data();
    pinned_bytes_ = a->registered_bytes;
    // device aliases of the mapped registration, for the PCIe share of the misses
    dev_slice_.clear();
    slice_bytes_ = a->slice_bytes;
    if (a->registered_bytes > 0) {
        std::vector<uint64_t> starts = a->slice_bytes > 0 ? a->slice_starts : std::vector<uint64_t>{0};
        for (uint64_t off : starts) {
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, (void*) (base_ + off), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_slice_.clear();
                break;
            }
            dev_slice_.push_back((const uint8_t*) d);
        }
    }
    blobs_ = n_layers * n_expert;
    n_expert_ = n_expert;
    reads_ = 0;
    note_ = filled ? a->note + "; filled by another engine, nothing read" : a->note;
    if (deferred_) note_ = "over the page-lock budget: experts are page-locked after the VRAM fill; " + note_;
    gib_per_s_ = arena_s > 0 ? (double) want / 1073741824.0 / arena_s : 0.0;
    return true;
}

void ArenaExpertSource::close() {
    map_.reset();
    if (arena_ != nullptr) {
        delete (PinnedArena*) arena_;
        arena_ = nullptr;
    }
    base_ = nullptr;
    blobs_ = 0;
    n_expert_ = 0;
    at_.clear();
    alias_.clear();
    layer_pinned_.clear();
    deferred_ = false;
}

uint64_t ArenaExpertSource::at(int64_t layer, int64_t expert) const {
    return at_.empty() ? basalt::kernels::cpu::expert_layout().blob_offset(layer, expert)
                       : at_[(size_t) (layer * n_expert_ + expert)];
}

int64_t ArenaExpertSource::pin_experts(const std::vector<std::pair<int32_t, int32_t>>& priority, std::string& note) {
    note.clear();
    if (!deferred_ || arena_ == nullptr || !alias_.empty()) return 0;
    PinnedArena* a = (PinnedArena*) arena_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const int64_t n_layers = blobs_ / n_expert_;
    uint64_t allowance = 0;
    std::string why;
    if (!host_pin_budget(allowance, why)) allowance = lay.total;
    const uint64_t page = basalt::platform::system_page_size();
    const auto whole_pages = [page](uint64_t n) { return (n + page - 1) / page * page; };
    std::vector<char> want((size_t) blobs_, 0);
    uint64_t sum = 0;
    for (const auto& p : priority) {
        const uint64_t b = whole_pages(lay.blob_size(p.first, p.second));
        if (sum + b > allowance) break;
        sum += b;
        want[(size_t) (p.first * n_expert_ + p.second)] = 1;
    }
    alias_.assign((size_t) blobs_, nullptr);
    layer_pinned_.assign((size_t) n_layers, 0);
    std::vector<std::pair<uint64_t, int64_t>> in_layer((size_t) n_expert_);
    bool refused = false;
    for (int64_t l = 0; l < n_layers && !refused; ++l) {
        for (int64_t e = 0; e < n_expert_; ++e) in_layer[(size_t) e] = {at(l, e), e};
        std::sort(in_layer.begin(), in_layer.end());
        for (size_t i = 0; i < in_layer.size() && !refused;) {
            if (!want[(size_t) (l * n_expert_ + in_layer[i].second)]) { ++i; continue; }
            size_t j = i;
            while (j < in_layer.size() && want[(size_t) (l * n_expert_ + in_layer[j].second)]) ++j;
            // whole experts on whole pages
            const uint64_t beg = in_layer[i].first;
            const uint64_t end = in_layer[j - 1].first + whole_pages(lay.blob_size(l, in_layer[j - 1].second));
            void* host = (void*) (base_ + beg);
            void* dev = nullptr;
            cudaError_t st = cudaHostRegister(host, (size_t) (end - beg),
                                              cudaHostRegisterPortable | cudaHostRegisterMapped);
            if (st == cudaSuccess) {
                st = cudaHostGetDevicePointer(&dev, host, 0);
                if (st != cudaSuccess) (void) cudaHostUnregister(host);
            }
            if (st != cudaSuccess) {
                (void) cudaGetLastError();
                note = std::string("cudaHostRegister: ") + cudaGetErrorString(st);
                refused = true;
                break;
            }
            a->slice_bytes = 1;   // the destructor unregisters each range of slice_starts
            a->slice_starts.push_back(beg);
            a->registered_bytes += end - beg;
            ++a->registered_slices;
            for (size_t k = i; k < j; ++k)
                alias_[(size_t) (l * n_expert_ + in_layer[k].second)] = (const uint8_t*) dev + (in_layer[k].first - beg);
            layer_pinned_[(size_t) l] = 1;
            i = j;
        }
    }
    pinned_bytes_ = a->registered_bytes;
    int64_t head = 0;
    while (head < (int64_t) priority.size() &&
           alias_[(size_t) (priority[(size_t) head].first * n_expert_ + priority[(size_t) head].second)] != nullptr)
        ++head;
    if (note.empty()) note = std::to_string(a->registered_slices) + " ranges, budget " + why;
    return head;
}

bool ArenaExpertSource::pcie_layer(int64_t layer) const {
    if (!deferred_) return ExpertSource::pcie_layer(layer);
    return layer >= 0 && layer < (int64_t) layer_pinned_.size() && layer_pinned_[(size_t) layer] != 0;
}

void ArenaExpertSource::prefetch(int64_t layer, int64_t expert) {
    if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    map_.prefetch(at(layer, expert), lay.blob_size(layer, expert));
}

// Only the pages wholly inside the blob: a page shared with a neighbour the CPU may still read stays (see
// MappedFile::release).
uint64_t ArenaExpertSource::release(int64_t layer, int64_t expert) {
    if (!map_ || layer < 0 || expert < 0 || expert >= n_expert_) return 0;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    return map_.release(at(layer, expert), lay.blob_size(layer, expert));
}

bool ArenaExpertSource::pinned(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_) return false;
    if (deferred_) return !alias_.empty() && alias_[(size_t) (layer * n_expert_ + expert)] != nullptr;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    return lay.blob_offset(layer, expert) + lay.blob_size(layer, expert) <= pinned_bytes_;
}

const uint8_t* ArenaExpertSource::device_alias(int64_t layer, int64_t expert) const {
    if (deferred_) return pinned(layer, expert) ? alias_[(size_t) (layer * n_expert_ + expert)] : nullptr;
    if (dev_slice_.empty() || !pinned(layer, expert)) return nullptr;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    if (slice_bytes_ == 0) return dev_slice_[0] + lay.blob_offset(layer, expert);
    // one registration slice per layer
    if ((size_t) layer >= dev_slice_.size()) return nullptr;
    return dev_slice_[(size_t) layer] + (lay.blob_offset(layer, expert) - lay.layer_offset(layer));
}

const uint8_t* ArenaExpertSource::resident_blob(int64_t layer, int64_t expert) const {
    if (base_ == nullptr || layer < 0 || expert < 0 || expert >= n_expert_ || layer * n_expert_ + expert >= blobs_)
        return nullptr;
    return base_ + at(layer, expert);
}

const uint8_t* ArenaExpertSource::blob(int64_t layer, int64_t expert) {
    if (base_ == nullptr) return nullptr;
    if (layer < 0 || expert < 0 || expert >= n_expert_) return nullptr;
    const int64_t idx = layer * n_expert_ + expert;
    if (idx < 0 || idx >= blobs_) return nullptr;
    ++reads_;
    // Pointer arithmetic into resident memory.  No fault, no copy, no mapping - which is the entire point of
    // this class over `FileExpertSource`.
    return base_ + at(layer, expert);
}

}  // namespace basalt::core
