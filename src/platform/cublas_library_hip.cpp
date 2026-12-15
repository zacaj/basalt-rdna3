// src/platform/cublas_library_hip.cpp - the cuBLAS loader's report, for the HIP build: hipBLAS and hipBLASLt are linked, so there is
// nothing to load and nothing missing.
#include "basalt/platform/cublas_library.hpp"

namespace basalt::platform {

const CublasLibrary& cublas_library() {
    static const CublasLibrary lib = [] {
        CublasLibrary l;
        l.loaded = true;
        l.file = "libhipblaslt.so";
        return l;
    }();
    return lib;
}

std::string cublas_missing_line(const CublasLibrary&) { return "hipBLAS is linked into this build"; }

}  // namespace basalt::platform
