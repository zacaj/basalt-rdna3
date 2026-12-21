// include/basalt/hip_shim/cublasLt.h - cuBLASLt under HIP: hipBLASLt with the cuBLASLt names the sources use.  The two
// calls hipBLASLt has no form of (an algorithm check, the split-K attribute of an algorithm) report "not supported", so a
// caller that pins an algorithm falls back to the plain GEMM.
#pragma once
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include "cublas_v2.h"

typedef hipblasLtHandle_t cublasLtHandle_t;
typedef hipblasLtMatrixLayout_t cublasLtMatrixLayout_t;
typedef hipblasLtMatmulDesc_t cublasLtMatmulDesc_t;
typedef hipblasLtMatmulPreference_t cublasLtMatmulPreference_t;
typedef hipblasLtMatmulAlgo_t cublasLtMatmulAlgo_t;
typedef hipblasLtMatmulHeuristicResult_t cublasLtMatmulHeuristicResult_t;
#define cublasLtCreate hipblasLtCreate
#define cublasLtDestroy hipblasLtDestroy
#define cublasLtMatrixLayoutCreate hipblasLtMatrixLayoutCreate
#define cublasLtMatrixLayoutDestroy hipblasLtMatrixLayoutDestroy
#define cublasLtMatmulDescCreate hipblasLtMatmulDescCreate
#define cublasLtMatmulDescSetAttribute hipblasLtMatmulDescSetAttribute
#define cublasLtMatmulPreferenceCreate hipblasLtMatmulPreferenceCreate
#define cublasLtMatmulPreferenceDestroy hipblasLtMatmulPreferenceDestroy
#define cublasLtMatmulPreferenceSetAttribute hipblasLtMatmulPreferenceSetAttribute
#define cublasLtMatmulAlgoGetHeuristic hipblasLtMatmulAlgoGetHeuristic
#define cublasLtMatmul hipblasLtMatmul
#define CUBLASLT_MATMUL_DESC_TRANSA HIPBLASLT_MATMUL_DESC_TRANSA
#define CUBLASLT_MATMUL_DESC_TRANSB HIPBLASLT_MATMUL_DESC_TRANSB
typedef hipblasLtPointerMode_t cublasLtPointerMode_t;
#define CUBLASLT_MATMUL_DESC_POINTER_MODE HIPBLASLT_MATMUL_DESC_POINTER_MODE
#define CUBLASLT_POINTER_MODE_DEVICE HIPBLASLT_POINTER_MODE_DEVICE
#define CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES
#define CUBLASLT_ALGO_CONFIG_SPLITK_NUM 0
inline hipblasStatus_t cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t*, int, void*, size_t, size_t*) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
}
inline hipblasStatus_t cublasLtMatmulAlgoCheck(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t,
                                              cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*,
                                              cublasLtMatmulHeuristicResult_t*) {
    return HIPBLAS_STATUS_NOT_SUPPORTED;
}
