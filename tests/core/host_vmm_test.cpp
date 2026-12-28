// core::ElasticArray backed by host memory mapped into the device (host VMM, what `--kv-resident host` puts the KV rows
// in): grows keep the bytes and zero the new ones, the device reads and writes them, the staging copy's kind
// (cudaMemcpyDefault from the mapped address) reads them, and a trimmed range is zeroed again. Skips (77) without a
// device that maps host memory.
#include "basalt/core/elastic_array.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}

std::vector<uint8_t> read(const uint8_t* from, uint64_t n) {
    std::vector<uint8_t> h(n);
    if (cudaMemcpy(h.data(), from, n, cudaMemcpyDeviceToHost) != cudaSuccess) h.clear();
    return h;
}
}  // namespace

int main() {
    namespace vmm = basalt::core::vmm;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !vmm::supported() || vmm::host_granularity() == 0) {
        (void) cudaGetLastError();
        std::puts("no device that maps host memory: skipped");
        return 77;
    }
    const uint64_t gran = vmm::host_granularity();
    basalt::core::ElasticArray a;
    std::string err;
    const uint64_t cap = gran * 64;
    check(a.open(cap, err, 4, false, true) && a.host_vmm(), "open reserves a host range");
    if (fails) return 1;

    const uint64_t first = gran * 4;
    check(a.ensure(first, 0, err) && a.backed() == first, "the first grow backs one step of host memory");
    if (fails) return 1;
    std::vector<uint8_t> want(first);
    for (uint64_t i = 0; i < first; ++i) want[i] = (uint8_t) (i * 131u + i / gran + 7u);
    check(cudaMemcpy(a.data(), want.data(), first, cudaMemcpyHostToDevice) == cudaSuccess, "write the first step");

    check(a.ensure(gran * 40, 0, err) && a.backed() == gran * 40, "grow past the first step");
    if (fails) return 1;
    check(read(a.data(), first) == want, "the bytes backed before the grow are unchanged");
    const std::vector<uint8_t> fresh = read(a.data() + first, gran * 40 - first);
    bool zero = !fresh.empty();
    for (uint8_t b : fresh) zero = zero && b == 0;
    check(zero, "the bytes a grow adds are zero");

    // the device writes across a piece boundary, then the prompt path's staging copy reads the range on a stream
    check(cudaMemset(a.data() + first - gran / 2, 0x5a, gran) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess,
          "the device writes the mapped range");
    for (uint64_t i = first - gran / 2; i < first; ++i) want[i] = 0x5a;
    want.resize(first + gran / 2, 0x5a);
    void* stage = nullptr;
    cudaStream_t st = nullptr;
    check(cudaMalloc(&stage, want.size()) == cudaSuccess && cudaStreamCreate(&st) == cudaSuccess, "staging buffer");
    if (fails) return 1;
    check(cudaMemcpyAsync(stage, a.data(), want.size(), cudaMemcpyDefault, st) == cudaSuccess &&
              cudaStreamSynchronize(st) == cudaSuccess,
          "stage the mapped range into device memory");
    check(read((const uint8_t*) stage, want.size()) == want, "the staged bytes are the range's");

    a.trim(first);
    check(a.backed() == first, "trim gives back the later step");
    check(a.ensure(gran * 8, 0, err), "grow again");
    const std::vector<uint8_t> again = read(a.data() + first, gran * 8 - first);
    zero = !again.empty();
    for (uint8_t b : again) zero = zero && b == 0;
    check(zero, "a trimmed range is zero when backed again");

    (void) cudaFree(stage);
    (void) cudaStreamDestroy(st);
    if (cudaGetLastError() != cudaSuccess) check(false, "no CUDA error was left behind");
    std::printf("%s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
