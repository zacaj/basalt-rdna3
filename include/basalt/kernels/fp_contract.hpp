// include/basalt/kernels/fp_contract.hpp - per-function control of floating-point contraction (a*b+c fused into one fma).
//
// clang's HIP default is -ffp-contract=fast and the fusion decisions it makes differ between instantiations of the same template
// (unrolled vs looped, one column vs four), while nvcc fuses `s += d * f` the same way everywhere.  Code whose result has to be the
// same bits whichever kernel inlines it says so at the top of its body: BASALT_FP_NOCONTRACT keeps every multiply and add apart,
// BASALT_FP_CONTRACT lets them fuse (to match a path that is written with an explicit fma).  Both are empty off HIP.
#pragma once

#if defined(__HIP_PLATFORM_AMD__)
#define BASALT_FP_NOCONTRACT _Pragma("clang fp contract(off)")
#define BASALT_FP_CONTRACT _Pragma("clang fp contract(fast)")
#else
#define BASALT_FP_NOCONTRACT
#define BASALT_FP_CONTRACT
#endif
