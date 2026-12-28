// src/core/vmm.cpp - the driver's virtual memory functions through the runtime's entry points (no link against the
// driver library).  Read the header first.
#include "basalt/core/vmm.hpp"
#include "basalt/log.hpp"

#if defined(BASALT_HIP)
#include <hip/hip_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace basalt::core::vmm {
namespace {
// ROCm 7.2's hipMemSetAccess() walks every sub-buffer in the parent reservation's std::set<amd::Memory*>
// and fails with hipErrorInvalidValue if total_size overshoots the requested size. Backing every allocation
// in uniform granularity() pieces keeps all sub-buffers in a reservation the same size so hipMemSetAccess()
// always matches on the first entry.
struct HandleGroup {
    std::vector<hipMemGenericAllocationHandle_t> parts;
    size_t piece = 0;   // the bytes of each part (what a release adds to the wipe backlog)
};

int current_device() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) {
        (void) hipGetLastError();
        dev = 0;
    }
    return dev;
}

// ROCm releases a page's memory asynchronously: after hipMemRelease returns, the driver still wipes the freed pages in the background, and a
// hipMemCreate that is handed some of them before that is done (the next KV grow after a shrink, the next page a reservoir creates) can have
// the wipe land on top of what its owner has already written.  Standalone repro, no basalt code: kernel writes into two adjacent ranges and
// the first one released: 8-11 of 200 cycles zeroed 0.6-2 MiB of the OTHER range (0 when the pages were not released), 145 of 200 cycles
// lost parts of a memset when each cycle's pages were freed and re-created; with a long enough pause after the release, 0.  How long
// depends on how much was freed: 0.5 ms for 8 MiB, 20 ms for 128 MiB, ~50 ms for 256 MiB, ~100 ms or more for 512 MiB (about 5 GB/s, with a
// rare tail), so a release adds its bytes at 2 GB/s (2.5x the measured) to a "wipes done" time and a create waits for that plus
// one 10 ms margin.  The margin is not per release: a range is freed a 2 MiB page at a time, and 10 ms a page stalled a prompt's tier reclaim
// for ~55 s after a 10 GiB lend.  Nothing waits when nothing was released recently.  See hip-port/KNOWN_FAILING_TESTS.md.
std::atomic<int64_t> g_wipe_done_ns{0};
constexpr double kWipeNsPerByte = 0.5;           // 2 GB/s
constexpr int64_t kWipeSlackNs = 10'000'000;     // margin after the last queued wipe

int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

hipError_t release_page(hipMemGenericAllocationHandle_t h, size_t bytes) {
    const hipError_t r = hipMemRelease(h);
    const int64_t now = steady_ns(), add = static_cast<int64_t>(static_cast<double>(bytes) * kWipeNsPerByte);
    int64_t done = g_wipe_done_ns.load(std::memory_order_relaxed);
    while (!g_wipe_done_ns.compare_exchange_weak(done, std::max(done, now) + add, std::memory_order_acq_rel)) {}
    return r;
}

hipError_t create_page(hipMemGenericAllocationHandle_t* h, size_t bytes, const hipMemAllocationProp* prop, unsigned long long flags) {
    const int64_t done = g_wipe_done_ns.load(std::memory_order_acquire);
    const int64_t wait = done != 0 ? done + kWipeSlackNs - steady_ns() : 0;
    if (wait > 0) std::this_thread::sleep_for(std::chrono::nanoseconds(wait));
    return hipMemCreate(h, bytes, prop, flags);
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp prop{};
    prop.type = hipMemAllocationTypePinned;
    prop.requestedHandleType = hipMemHandleTypeNone;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = dev;
    return prop;
}

// On ROCm, hipMemcpyPeerAsync / SDMA P2P accesses require the peer GPU to also be in hipMemSetAccess(),
// otherwise SDMA0/gfxhub raises PERMISSION_FAULTS: 0x5 on VMM-backed buffers (e.g., TP2 ElasticArray).
std::vector<hipMemAccessDesc> device_access_descs(int dev, bool read_only = false) {
    const hipMemAccessFlags flags = read_only ? hipMemAccessFlagsProtRead : hipMemAccessFlagsProtReadWrite;
    std::vector<hipMemAccessDesc> desc;
    desc.push_back({{hipMemLocationTypeDevice, dev}, flags});
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess) {
        (void) hipGetLastError();
        return desc;
    }
    for (int d = 0; d < count; ++d) {
        if (d == dev) continue;
        int can = 0;
        if (hipDeviceCanAccessPeer(&can, d, dev) != hipSuccess) {
            (void) hipGetLastError();
            continue;
        }
        if (can != 0) {
            desc.push_back({{hipMemLocationTypeDevice, d}, flags});
        }
    }
    return desc;
}

// Host memory as hipMemCreate places it: pinned, on NUMA node 0.
hipMemAllocationProp host_prop() {
    hipMemAllocationProp prop = device_prop(0);
    prop.location.type = hipMemLocationTypeHost;
    return prop;
}

uint64_t prop_granularity(const hipMemAllocationProp& prop) {
    size_t g = 0;
    if (hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityRecommended) != hipSuccess) {
        (void) hipGetLastError();
        return 0;
    }
    constexpr uint64_t kMinGran = 2ull << 20;
    return g ? ((kMinGran + g - 1) / g) * g : 0;
}

unsigned long long group_to_ull(HandleGroup* g) {
    return static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(g));
}

HandleGroup* ull_to_group(unsigned long long h) {
    return reinterpret_cast<HandleGroup*>(static_cast<uintptr_t>(h));
}

// `bytes` of `prop`'s memory in equal pieces of `gran` (HandleGroup), or 0.
unsigned long long create_group(uint64_t bytes, uint64_t gran, const hipMemAllocationProp& prop, bool* out_of_memory) {
    if (out_of_memory != nullptr) *out_of_memory = false;
    if (bytes == 0 || gran == 0) return 0;
    const uint64_t piece = (bytes % gran == 0) ? gran : bytes;
    const size_t n_parts = static_cast<size_t>(bytes / piece);
    auto* grp = new HandleGroup();
    grp->piece = static_cast<size_t>(piece);
    grp->parts.reserve(n_parts);
    for (size_t i = 0; i < n_parts; ++i) {
        hipMemGenericAllocationHandle_t h = nullptr;
        if (const hipError_t r = create_page(&h, static_cast<size_t>(piece), &prop, 0); r != hipSuccess) {
            (void) hipGetLastError();
            if (out_of_memory != nullptr && r == hipErrorOutOfMemory) *out_of_memory = true;
            for (hipMemGenericAllocationHandle_t prev : grp->parts) {
                if (release_page(prev, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
            }
            delete grp;
            return 0;
        }
        grp->parts.push_back(h);
    }
    return group_to_ull(grp);
}
}  // namespace

bool supported() {
    int supported = 0;
    if (hipDeviceGetAttribute(&supported, hipDeviceAttributeVirtualMemoryManagementSupported, current_device()) !=
        hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return supported != 0;
}

uint64_t granularity() { return prop_granularity(device_prop(current_device())); }

uint64_t host_granularity() { return prop_granularity(host_prop()); }
// Only the KV arrays' pieces (map_host) are host VMM on HIP.  The whole-range allocations of alloc_host are used by
// Windows's RAM tiers and by the shared direct slots (off on HIP): the callers fall back to pinned allocations.
uint8_t* alloc_host(uint64_t /*bytes*/, uint64_t& mapped, bool /*all_devices*/, const std::vector<int>* /*devices*/, uint8_t* /*at*/) {
    mapped = 0;
    return nullptr;
}
void free_host(uint8_t* /*ptr*/, uint64_t /*mapped*/, bool /*own_range*/) {}
unsigned long long map_host(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    const unsigned long long h = create_group(bytes, host_granularity(), host_prop(), out_of_memory);
    if (h == 0) return 0;
    if (map_only(va, bytes, h)) {
        if (set_access(va, bytes, false, out_of_memory)) return h;
        (void) unmap_only(va, bytes);
    }
    (void) release(h);
    return 0;
}

uint8_t* reserve(uint64_t bytes, uint64_t align) {
    const uint64_t gran = granularity();
    if (gran == 0) return nullptr;
    if (align < gran) align = gran;   // an alignment below the mapping granularity still has to be a multiple of it
    void* va = nullptr;
    if (hipMemAddressReserve(&va, static_cast<size_t>(bytes), static_cast<size_t>(align), nullptr, 0) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    return static_cast<uint8_t*>(va);
}

bool release_range(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    if (hipMemAddressFree(va, static_cast<size_t>(bytes)) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return true;
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    if (va == nullptr || bytes == 0) return 0;
    const uint64_t gran = granularity();
    if (gran == 0) return 0;
    const uint64_t piece = (bytes % gran == 0) ? gran : bytes;
    const size_t n_parts = static_cast<size_t>(bytes / piece);
    const int dev = current_device();
    const hipMemAllocationProp prop = device_prop(dev);
    const std::vector<hipMemAccessDesc> access = device_access_descs(dev);

    auto* grp = new HandleGroup();
    grp->piece = static_cast<size_t>(piece);
    grp->parts.reserve(n_parts);
    const auto rollback = [&]() {
        for (size_t j = 0; j < grp->parts.size(); ++j) {
            if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, static_cast<size_t>(piece)) != hipSuccess)
                (void) hipGetLastError();
            if (release_page(grp->parts[j], static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
        }
        delete grp;
    };
    for (size_t i = 0; i < n_parts; ++i) {
        uint8_t* const at = va + static_cast<uint64_t>(i) * piece;
        hipMemGenericAllocationHandle_t h = nullptr;
        if (const hipError_t r = create_page(&h, static_cast<size_t>(piece), &prop, 0); r != hipSuccess) {
            if (out_of_memory) *out_of_memory = (r == hipErrorOutOfMemory || r == hipErrorMemoryAllocation);
            (void) hipGetLastError();
            rollback();
            return 0;
        }
        if (hipMemMap(at, static_cast<size_t>(piece), 0, h, 0) != hipSuccess) {
            (void) hipGetLastError();
            if (release_page(h, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
            rollback();
            return 0;
        }
        if (hipMemSetAccess(at, static_cast<size_t>(piece), access.data(), access.size()) != hipSuccess) {
            (void) hipGetLastError();
            if (hipMemUnmap(at, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
            if (release_page(h, static_cast<size_t>(piece)) != hipSuccess) (void) hipGetLastError();
            rollback();
            return 0;
        }
        grp->parts.push_back(h);
    }
    return group_to_ull(grp);
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0 || va == nullptr || bytes == 0) return false;
    HandleGroup* grp = ull_to_group(handle);
    const size_t n_parts = grp->parts.size();
    if (n_parts == 0 || bytes % n_parts != 0) {
        delete grp;
        return false;
    }
    const size_t piece = static_cast<size_t>(bytes / n_parts);
    bool ok = true;
    for (size_t i = 0; i < n_parts; ++i) {
        if (hipMemUnmap(va + static_cast<uint64_t>(i) * piece, piece) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
        if (release_page(grp->parts[i], piece) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
    }
    delete grp;
    return ok;
}

unsigned long long create(uint64_t bytes, bool* out_of_memory) {
    return create_group(bytes, granularity(), device_prop(current_device()), out_of_memory);
}

bool map_only(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    if (handle == 0 || va == nullptr || bytes == 0) return false;
    const HandleGroup* grp = ull_to_group(handle);
    const size_t n_parts = grp->parts.size();
    if (n_parts == 0 || bytes % n_parts != 0) return false;
    const size_t piece = static_cast<size_t>(bytes / n_parts);
    for (size_t i = 0; i < n_parts; ++i) {
        if (hipMemMap(va + static_cast<uint64_t>(i) * piece, piece, 0, grp->parts[i], 0) != hipSuccess) {
            (void) hipGetLastError();
            for (size_t j = 0; j < i; ++j) {
                if (hipMemUnmap(va + static_cast<uint64_t>(j) * piece, piece) != hipSuccess) (void) hipGetLastError();
            }
            return false;
        }
    }
    return true;
}

bool set_access(uint8_t* va, uint64_t bytes, bool read_only, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    if (va == nullptr || bytes == 0) return false;
    const std::vector<hipMemAccessDesc> access = device_access_descs(current_device(), read_only);
    if (const hipError_t e = hipMemSetAccess(va, static_cast<size_t>(bytes), access.data(), access.size()); e != hipSuccess) {
        if (out_of_memory) *out_of_memory = e == hipErrorOutOfMemory;
        (void) hipGetLastError();
        return false;
    }
    return true;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle, bool read_only) {
    if (!map_only(va, bytes, handle)) return false;
    if (set_access(va, bytes, read_only)) return true;
    (void) unmap_only(va, bytes);
    return false;
}

bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    bool ok = true;
    const uint64_t gran = granularity();
    const uint64_t piece = (gran > 0 && bytes % gran == 0) ? gran : bytes;
    for (uint64_t off = 0; off < bytes; off += piece) {
        if (hipMemUnmap(va + off, static_cast<size_t>(piece)) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
    }
    return ok;
}

bool release(unsigned long long handle) {
    if (handle == 0) return true;
    HandleGroup* grp = ull_to_group(handle);
    bool ok = true;
    for (hipMemGenericAllocationHandle_t h : grp->parts) {
        if (release_page(h, grp->piece) != hipSuccess) {
            (void) hipGetLastError();
            ok = false;
        }
    }
    delete grp;
    return ok;
}
}  // namespace basalt::core::vmm
#else
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <vector>

namespace basalt::core::vmm {
namespace {
struct Fns {
    CUresult (CUDAAPI* device_get)(CUdevice*, int) = nullptr;
    CUresult (CUDAAPI* attribute)(int*, CUdevice_attribute, CUdevice) = nullptr;
    CUresult (CUDAAPI* granularity)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags) = nullptr;
    CUresult (CUDAAPI* reserve)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long) = nullptr;
    CUresult (CUDAAPI* address_free)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* create)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*,
                               unsigned long long) = nullptr;
    CUresult (CUDAAPI* release)(CUmemGenericAllocationHandle) = nullptr;
    CUresult (CUDAAPI* map)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long) = nullptr;
    CUresult (CUDAAPI* unmap)(CUdeviceptr, size_t) = nullptr;
    CUresult (CUDAAPI* set_access)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t) = nullptr;
    CUresult (CUDAAPI* error_name)(CUresult, const char**) = nullptr;   // optional: only the warnings use it
    bool ok = false;
};

const Fns& fns() {
    static const Fns v = [] {
        Fns x;
        x.ok = driver_entry("cuDeviceGet", x.device_get) && driver_entry("cuDeviceGetAttribute", x.attribute) &&
               driver_entry("cuMemGetAllocationGranularity", x.granularity) &&
               driver_entry("cuMemAddressReserve", x.reserve) && driver_entry("cuMemAddressFree", x.address_free) &&
               driver_entry("cuMemCreate", x.create) && driver_entry("cuMemRelease", x.release) &&
               driver_entry("cuMemMap", x.map) && driver_entry("cuMemUnmap", x.unmap) &&
               driver_entry("cuMemSetAccess", x.set_access);
        (void) driver_entry("cuGetErrorName", x.error_name);
        return x;
    }();
    return v;
}

/// The driver's name for `r` (CUDA_ERROR_OUT_OF_MEMORY), or "unknown" when the driver gives none.
const char* error_name(CUresult r) {
    const char* s = nullptr;
    const Fns& v = fns();
    return v.error_name && v.error_name(r, &s) == CUDA_SUCCESS && s ? s : "unknown";
}

int current_device() {
    int dev = 0;
    cudaGetDevice(&dev);
    return dev;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    return prop;
}
}  // namespace

bool supported() {
    const Fns& v = fns();
    int supported = 0;
    CUdevice cu = 0;
    return v.ok && v.device_get(&cu, current_device()) == CUDA_SUCCESS &&
           v.attribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           supported != 0;
}

uint64_t granularity() {
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    size_t g = 0;
    if (v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS) return 0;
    return (uint64_t) g;
}

namespace {
// Separate backing allocations avoid the driver's single-allocation limit while preserving one address range.
constexpr uint64_t kHostPieceBytes = 2ull << 30;

bool host_prop(CUmemAllocationProp& prop, size_t& g) {
    const Fns& v = fns();
    int dev = 0, supported = 0, node = -1;
    CUdevice cu;
    if (!v.ok || cudaGetDevice(&dev) != cudaSuccess || v.device_get(&cu, dev) != CUDA_SUCCESS ||
        v.attribute(&supported, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) != CUDA_SUCCESS ||
        !supported || v.attribute(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, cu) != CUDA_SUCCESS) return false;
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_HOST_NUMA, node < 0 ? 0 : node};
    return v.granularity(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g;
}
}

uint64_t host_granularity() {
    CUmemAllocationProp prop{};
    size_t g = 0;
    return host_prop(prop, g) ? g : 0;
}

bool host_mappable(int dev) {
    const Fns& v = fns();
    CUdevice cu = 0;
    int can = 0;
    return v.ok && v.device_get(&cu, dev) == CUDA_SUCCESS &&
           v.attribute(&can, CU_DEVICE_ATTRIBUTE_HOST_NUMA_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu) == CUDA_SUCCESS &&
           can != 0;
}

namespace {
// Who may read and write a host VMM piece: the host, the current card, and every other card that can map host VMM
// memory.  The device aliases of a host VMM range are read by more than the card that made it: a layer split's later
// stage with experts out of VRAM stages its PCIe groups out of the experts' RAM copy with a copy kernel on its own
// card, and a card left out of the access list faults on that read (an illegal memory access that ends the engine).
std::vector<CUmemAccessDesc> host_access(const CUmemLocation& host, int dev, bool all_devices,
                                         const std::vector<int>* devices) {
    std::vector<CUmemAccessDesc> a = {{host, CU_MEM_ACCESS_FLAGS_PROT_READWRITE},
                                      {{CU_MEM_LOCATION_TYPE_DEVICE, dev}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE}};
    if (!all_devices) return a;
    if (devices != nullptr) {
        for (const int d : *devices)
            if (d >= 0 && d != dev && host_mappable(d) &&
                std::find_if(a.begin(), a.end(), [d](const CUmemAccessDesc& x) {
                    return x.location.type == CU_MEM_LOCATION_TYPE_DEVICE && x.location.id == d;
                }) == a.end())
                a.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, d}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
        return a;
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess) { (void) cudaGetLastError(); return a; }
    for (int d = 0; d < count; ++d)
        if (d != dev && host_mappable(d))
            a.push_back({{CU_MEM_LOCATION_TYPE_DEVICE, d}, CU_MEM_ACCESS_FLAGS_PROT_READWRITE});
    return a;
}
}  // namespace

uint8_t* alloc_host(uint64_t bytes, uint64_t& mapped, bool all_devices, const std::vector<int>* devices, uint8_t* at) {
    mapped = 0;
    const Fns& v = fns();
    CUmemAllocationProp prop{};
    size_t g = 0;
    if (!bytes || !host_prop(prop, g) || kHostPieceBytes % g != 0) return nullptr;
    const int dev = current_device();
    if (bytes > SIZE_MAX - (g - 1)) return nullptr;
    size_t n = (bytes + g - 1) / g * g;
    auto p = reinterpret_cast<CUdeviceptr>(at);
    const auto refused = [&](const char* op, CUresult error, uint64_t off) {
        basalt::log::warn("basalt memory", "host VMM %s at %.2f of %.2f GiB on CUDA%d failed: %s (%d)",
                          op, off / 1073741824.0, n / 1073741824.0, dev, error_name(error), (int) error);
    };
    CUresult error = at != nullptr ? CUDA_SUCCESS : v.reserve(&p, n, 0, 0, 0);
    if (error != CUDA_SUCCESS) { refused("reserve", error, 0); return nullptr; }
    std::vector<CUmemAccessDesc> access = host_access(prop.location, dev, all_devices, devices);
    uint64_t off = 0;
    for (; off < n;) {
        const uint64_t piece = std::min<uint64_t>(kHostPieceBytes, n - off);
        CUmemGenericAllocationHandle h;
        const char* op = "create";
        error = v.create(&h, piece, &prop, 0);
        if (error == CUDA_SUCCESS) {
            op = "map";
            error = v.map(p + off, piece, 0, h, 0);
            v.release(h);   // a successful mapping owns the physical allocation
            if (error == CUDA_SUCCESS) {
                op = "access";
                error = v.set_access(p + off, piece, access.data(), access.size());
                if (error == CUDA_SUCCESS) { off += piece; continue; }
                v.unmap(p + off, piece);
            }
        }
        refused(op, error, off);
        for (uint64_t done = 0; done < off; done += kHostPieceBytes)
            v.unmap(p + done, std::min<uint64_t>(kHostPieceBytes, off - done));
        if (at == nullptr) v.address_free(p, n);
        return nullptr;
    }
    mapped = n;
    return reinterpret_cast<uint8_t*>(p);
}

void free_host(uint8_t* ptr, uint64_t mapped, bool own_range) {
    if (!ptr) return;
    auto p = reinterpret_cast<CUdeviceptr>(ptr);
    for (uint64_t off = 0; off < mapped; off += kHostPieceBytes)
        fns().unmap(p + off, std::min<uint64_t>(kHostPieceBytes, mapped - off));
    if (own_range) fns().address_free(p, mapped);
}

uint8_t* reserve(uint64_t bytes, uint64_t align) {
    const Fns& v = fns();
    CUdeviceptr va = 0;
    if (!v.ok || v.reserve(&va, (size_t) bytes, (size_t) align, 0, 0) != CUDA_SUCCESS) return nullptr;
    return reinterpret_cast<uint8_t*>(va);
}

bool release_range(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const CUresult r = v.address_free(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
    if (r == CUDA_SUCCESS) return true;
    basalt::log::error("basalt memory", "cuMemAddressFree failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

unsigned long long map(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const int dev = current_device();
    const CUmemAllocationProp prop = device_prop(dev);
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    CUmemGenericAllocationHandle h = 0;
    if (const CUresult r = v.create(&h, (size_t) bytes, &prop, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        return 0;
    }
    if (const CUresult r = v.map(p, (size_t) bytes, 0, h, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        basalt::log::warn("basalt memory", "cuMemMap failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.release(h);
        return 0;
    }
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (const CUresult r = v.set_access(p, (size_t) bytes, &access, 1); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        basalt::log::warn("basalt memory", "cuMemSetAccess failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.unmap(p, (size_t) bytes);
        v.release(h);
        return 0;
    }
    return (unsigned long long) h;
}

unsigned long long map_host(uint8_t* va, uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    CUmemAllocationProp prop{};
    size_t g = 0;
    if (!v.ok || !host_prop(prop, g)) return 0;
    const int dev = current_device();
    const CUdeviceptr p = reinterpret_cast<CUdeviceptr>(va);
    CUmemGenericAllocationHandle h = 0;
    if (const CUresult r = v.create(&h, (size_t) bytes, &prop, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        basalt::log::warn("basalt memory", "host VMM cuMemCreate failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        return 0;
    }
    if (const CUresult r = v.map(p, (size_t) bytes, 0, h, 0); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        basalt::log::warn("basalt memory", "host VMM cuMemMap failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.release(h);
        return 0;
    }
    std::vector<CUmemAccessDesc> access = host_access(prop.location, dev, false, nullptr);
    if (const CUresult r = v.set_access(p, (size_t) bytes, access.data(), access.size()); r != CUDA_SUCCESS) {
        if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
        basalt::log::warn("basalt memory", "host VMM cuMemSetAccess failed: %s (%d) for %llu B", error_name(r), (int) r,
                          (unsigned long long) bytes);
        v.unmap(p, (size_t) bytes);
        v.release(h);
        return 0;
    }
    return (unsigned long long) h;
}

bool unmap(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || va == nullptr || bytes == 0 || handle == 0) return false;
    const CUresult ru = v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
    if (ru != CUDA_SUCCESS) {
        basalt::log::warn("basalt memory", "cuMemUnmap failed: %s (%d) for %llu B", error_name(ru), (int) ru,
                          (unsigned long long) bytes);
        return false;
    }
    const CUresult rr = v.release((CUmemGenericAllocationHandle) handle);
    if (rr != CUDA_SUCCESS) {
        basalt::log::warn("basalt memory", "cuMemRelease failed: %s (%d) after unmapping %llu B", error_name(rr),
                          (int) rr, (unsigned long long) bytes);
    }
    return true;
}

unsigned long long create(uint64_t bytes, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok) return 0;
    const CUmemAllocationProp prop = device_prop(current_device());
    CUmemGenericAllocationHandle h = 0;
    const CUresult r = v.create(&h, (size_t) bytes, &prop, 0);
    if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
    return r == CUDA_SUCCESS ? (unsigned long long) h : 0;
}

bool map_only(uint8_t* va, uint64_t bytes, unsigned long long handle) {
    const Fns& v = fns();
    if (!v.ok || va == nullptr || bytes == 0 || handle == 0) return false;
    return v.map(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes, 0, (CUmemGenericAllocationHandle) handle, 0) ==
           CUDA_SUCCESS;
}

bool map_handle(uint8_t* va, uint64_t bytes, unsigned long long handle, bool read_only) {
    if (!map_only(va, bytes, handle)) return false;
    if (set_access(va, bytes, read_only)) return true;
    (void) unmap_only(va, bytes);
    return false;
}

bool set_access(uint8_t* va, uint64_t bytes, bool read_only, bool* out_of_memory) {
    if (out_of_memory) *out_of_memory = false;
    const Fns& v = fns();
    if (!v.ok || va == nullptr || bytes == 0) return false;
    CUmemAccessDesc access{};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = current_device();
    access.flags = read_only ? CU_MEM_ACCESS_FLAGS_PROT_READ : CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    const CUresult r = v.set_access(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes, &access, 1);
    if (r == CUDA_SUCCESS) return true;
    if (out_of_memory) *out_of_memory = r == CUDA_ERROR_OUT_OF_MEMORY;
    basalt::log::warn("basalt memory", "cuMemSetAccess failed: %s (%d) for %llu B", error_name(r), (int) r,
                      (unsigned long long) bytes);
    return false;
}

bool unmap_only(uint8_t* va, uint64_t bytes) {
    if (va == nullptr || bytes == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const CUresult r = v.unmap(reinterpret_cast<CUdeviceptr>(va), (size_t) bytes);
    if (r == CUDA_SUCCESS) return true;
    basalt::log::error("basalt memory", "cuMemUnmap failed: %s (%d) for %llu B",
                       error_name(r), (int) r, (unsigned long long) bytes);
    return false;
}

bool release(unsigned long long handle) {
    if (handle == 0) return true;
    const Fns& v = fns();
    if (!v.ok) return false;
    const CUresult r = v.release((CUmemGenericAllocationHandle) handle);
    if (r == CUDA_SUCCESS) return true;
    basalt::log::error("basalt memory", "cuMemRelease failed: %s (%d)", error_name(r), (int) r);
    return false;
}

}  // namespace basalt::core::vmm
#endif
