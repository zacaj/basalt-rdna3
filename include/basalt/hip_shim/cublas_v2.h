// include/basalt/hip_shim/cublas_v2.h - cuBLAS under HIP: hipBLAS with the cuBLAS names the sources use.
#pragma once
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <cuda_runtime.h>

typedef hipblasHandle_t cublasHandle_t;
typedef hipblasStatus_t cublasStatus_t;
typedef hipblasOperation_t cublasOperation_t;
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_STATUS_NOT_SUPPORTED HIPBLAS_STATUS_NOT_SUPPORTED
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define CUBLAS_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define CUBLAS_GEMM_DEFAULT_TENSOR_OP HIPBLAS_GEMM_DEFAULT   // hipBLAS has no separate tensor-op flag: the default may use WMMA
#define CUBLAS_DEFAULT_MATH 0
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasSetStream hipblasSetStream
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define cublasSetWorkspace hipblasSetWorkspace
#define cublasSetPointerMode hipblasSetPointerMode
#define CUBLAS_POINTER_MODE_DEVICE HIPBLAS_POINTER_MODE_DEVICE
inline hipblasStatus_t cublasSetMathMode(hipblasHandle_t, int) { return HIPBLAS_STATUS_SUCCESS; }
#define CUBLAS_STATUS_ALLOC_FAILED HIPBLAS_STATUS_ALLOC_FAILED
