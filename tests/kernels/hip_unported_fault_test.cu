// HIP only: a kernel body marked BASALT_HIP_BODY_UNPORTED() must end the process with the HSA "Memory access fault" abort (a clean, console-visible
// failure), not hang the GPU the way __builtin_trap() did (2026-12-19: ring timeout, full GPU reset).  The parent runs this binary again as a child
// that launches the marked kernel and checks that the child died of SIGABRT within the time limit and said so on stderr.
#include <cuda_runtime.h>

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

namespace {

__global__ void unported_marker_kernel(int* out) {
    if (threadIdx.x == 0) out[0] = 1;
    BASALT_HIP_BODY_UNPORTED();
}

int run_child() {
    int* d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) return 3;
    unported_marker_kernel<<<4, 128>>>(d);
    const cudaError_t e = cudaDeviceSynchronize();
    // reaching this line means the fault was not fatal: the marker would be a silent no-op again
    std::fprintf(stderr, "child: kernel returned (%s)\n", cudaGetErrorString(e));
    return 4;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--child") == 0) return run_child();
    int fds[2];
    if (pipe(fds) != 0) return 2;
    const pid_t pid = fork();
    if (pid < 0) return 2;
    if (pid == 0) {
        dup2(fds[1], 2);
        close(fds[0]);
        alarm(60);   // a hung wave is the failure this test exists for: bound it
        execl("/proc/self/exe", argv[0], "--child", static_cast<char*>(nullptr));
        _exit(5);
    }
    close(fds[1]);
    std::string err;
    char buf[512];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) err.append(buf, std::size_t(n));
    int status = 0;
    waitpid(pid, &status, 0);
    const bool aborted = WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
    // "... on address 0x<hex>.": the marker's address is 0xDEAD0000 + (line << 12), so a line-numbered range
    bool said = false;
    const std::size_t at = err.find("Memory access fault by GPU");
    const std::size_t on = at == std::string::npos ? at : err.find("on address 0x", at);
    if (on != std::string::npos) {
        const unsigned long long addr = std::strtoull(err.c_str() + on + std::strlen("on address 0x"), nullptr, 16);
        said = addr >= 0xDEAD0000ull && addr < 0xDEAD0000ull + (1ull << 28);
    }
    std::printf("hip_unported_fault_test: child %s, stderr %s\n", aborted ? "aborted (SIGABRT)" : "did NOT abort",
                said ? "names the marker's fault address" : "lacks the memory-access-fault line");
    if (!aborted || !said) {
        std::printf("--- child stderr ---\n%s\n", err.c_str());
        return 1;
    }
    return 0;
}
