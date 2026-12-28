// cudaMemcpy2D over a virtual-memory range backed by several separate mappings, as a pooled KV cache is: short rows
// at a wide pitch, both directions, blocking and on a stream. (HIP's runtime refuses such a copy; the shim splits it.)
// Skips (77) without virtual memory management.
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
int fails = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++fails;
    }
}
}  // namespace

int main() {
    namespace vmm = basalt::core::vmm;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0 || !vmm::supported() || vmm::granularity() == 0) {
        (void) cudaGetLastError();
        std::puts("no device with virtual memory management: skipped");
        return 77;
    }
    const uint64_t gran = vmm::granularity(), pieces = 16, bytes = gran * pieces;
    const size_t pitch = 7072, row = 272, rows = (bytes - row) / pitch + 1, span = (rows - 1) * pitch + row;
    uint8_t* va = vmm::reserve(bytes);
    check(va != nullptr, "reserve");
    if (fails) return 1;
    std::vector<unsigned long long> handles;
    for (uint64_t i = 0; i < pieces; ++i) handles.push_back(vmm::map(va + i * gran, gran));
    for (auto h : handles) check(h != 0, "map a piece");
    if (fails) return 1;
    cudaStream_t st = nullptr;
    check(cudaStreamCreate(&st) == cudaSuccess, "stream");

    for (const bool async : {false, true}) {
        const char* mode = async ? "on a stream" : "blocking";
        std::vector<uint8_t> packed(rows * row), back(span);
        for (size_t i = 0; i < packed.size(); ++i) packed[i] = (uint8_t) (i * 131u + i / row + (async ? 3u : 1u));
        const auto copy = [&](void* dst, size_t dp, const void* src, size_t sp, cudaMemcpyKind kind) {
            const cudaError_t e = async ? cudaMemcpy2DAsync(dst, dp, src, sp, row, rows, kind, st)
                                        : cudaMemcpy2D(dst, dp, src, sp, row, rows, kind);
            return e == cudaSuccess && cudaStreamSynchronize(st) == cudaSuccess;
        };
        check(cudaMemset(va, 0xee, bytes) == cudaSuccess && cudaDeviceSynchronize() == cudaSuccess, "fill the range");
        check(copy(va, pitch, packed.data(), row, cudaMemcpyHostToDevice), mode);
        check(cudaMemcpy(back.data(), va, span, cudaMemcpyDeviceToHost) == cudaSuccess, "read the range whole");
        bool rows_ok = true, gaps_ok = true;
        for (size_t i = 0; i < span; ++i) {
            if (i % pitch < row) rows_ok = rows_ok && back[i] == packed[i / pitch * row + i % pitch];
            else gaps_ok = gaps_ok && back[i] == 0xee;
        }
        check(rows_ok, "the rows arrive up");
        check(gaps_ok, "the bytes between rows are left alone");
        std::vector<uint8_t> out(rows * row);
        check(copy(out.data(), row, va, pitch, cudaMemcpyDeviceToHost), mode);
        check(out == packed, "the rows come back down");
    }

    for (uint64_t i = 0; i < pieces; ++i) check(vmm::unmap(va + i * gran, gran, handles[i]), "unmap");
    check(vmm::release_range(va, bytes), "release the range");
    (void) cudaStreamDestroy(st);
    check(cudaGetLastError() == cudaSuccess, "no error was left behind");
    std::printf("%s\n", fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
