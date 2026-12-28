# basalt: a local inference engine for one NVIDIA GPU.
cmake_minimum_required(VERSION 3.24)
# The GPU backend: CUDA (NVIDIA Blackwell, the default) or HIP (AMD, one card of BASALT_HIP_ARCH).  The HIP build compiles the
# same .cu sources as HIP (the shim in include/basalt/hip_shim stands in for the CUDA headers); see hip-port/README.md.
set(BASALT_BACKEND "CUDA" CACHE STRING "GPU backend: CUDA or HIP")
set_property(CACHE BASALT_BACKEND PROPERTY STRINGS CUDA HIP)
set(BASALT_HIP_ARCH "gfx1100" CACHE STRING "AMD GPU architecture when BASALT_BACKEND=HIP")
set(BASALT_ROCM_ROOT "$ENV{ROCM_PATH}" CACHE PATH "ROCm install root when BASALT_BACKEND=HIP (default: $ROCM_PATH, ~/opt/rocm or /opt/rocm)")
if(NOT BASALT_BACKEND STREQUAL "CUDA" AND NOT BASALT_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "BASALT_BACKEND is '${BASALT_BACKEND}'; expected CUDA or HIP")
endif()
# The compute capability defaults by target architecture (120 on x86-64, 121 on Arm64), which is known only after
# project(): cmake/target_arch.cmake sets it there when the caller named none.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT BASALT_BACKEND STREQUAL "HIP")
  set(_basalt_cuda_arch_default ON)
endif()
# The generator, its build tool and nvcc, before project() runs any of them (cmake/requirements.cmake).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/requirements.cmake)
basalt_check_build_tools()
# Set the default after reading the toolchain and before enabling the languages.
list(APPEND CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if(BASALT_BACKEND STREQUAL "HIP")
  project(basalt VERSION 0.11.0 LANGUAGES C CXX)
else()
  project(basalt VERSION 0.11.0 LANGUAGES C CXX CUDA)
endif()
list(REMOVE_ITEM CMAKE_PROJECT_TOP_LEVEL_INCLUDES "${CMAKE_CURRENT_LIST_DIR}/cmake/default_build_type.cmake")
if("${CMAKE_PROJECT_TOP_LEVEL_INCLUDES}" STREQUAL "")
  unset(CMAKE_PROJECT_TOP_LEVEL_INCLUDES)
endif()
basalt_check_host_compiler()
include(cmake/target_arch.cmake)
# The version reaches the sources that print it as a header (on the include path of the targets that hold them), not
# as a definition on every compile command: a new version recompiles those sources alone.
file(CONFIGURE OUTPUT ${CMAKE_BINARY_DIR}/generated/basalt_version.h
     CONTENT "#define BASALT_VERSION \"@PROJECT_VERSION@\"\n" @ONLY)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(BUILD_TESTING "Build the tests and parity programs" OFF)
option(BASALT_BUILD_BENCH "Build microbenchmark executables when BUILD_TESTING is ON" OFF)
# Covers the project's own C++ and CUDA sources only; off by default so a newer compiler's new warning cannot break a user build.
option(WERROR "Treat compiler warnings as errors" OFF)
# Optional peer architectures: building the peer-tier kernels for sm_89 (Ada) in addition to sm_120
# allows a non-Blackwell card to serve as the expert tier, but adds build time.
option(PEER_ADA "Compile peer kernels for sm_89 (Ada) in addition to sm_120" OFF)
option(PEER_AMPERE "Compile peer kernels for sm_86 and sm_80 (Ampere) in addition to sm_120" OFF)
option(BASALT_NVTX "NVTX ranges and marks in domain basalt (header-only, no cost without a tool attached)" ON)
# Test-only failure injection in the async loan return (env BASALT_TEST_LOAN_FAIL_BATCH); off in shipped builds.
option(BASALT_TEST_INJECTION "Compile the loan-return failure-injection test hook" OFF)
if(BASALT_TEST_INJECTION)
  add_compile_definitions(BASALT_TEST_INJECTION=1)
endif()
# A CUDA toolkit installed without its nvtx3 headers builds with NVTX off.
if(BASALT_NVTX AND NOT BASALT_BACKEND STREQUAL "HIP")
  find_path(BASALT_NVTX_INCLUDE_DIR nvtx3/nvToolsExt.h HINTS ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES} NO_DEFAULT_PATH)
  if(NOT BASALT_NVTX_INCLUDE_DIR)
    message(STATUS "basalt: NVTX off, the CUDA toolkit has no nvtx3/nvToolsExt.h")
  endif()
endif()
if(BUILD_TESTING)
  enable_testing()
endif()

# With Ninja a static library's archive waits for its own files only, not for the archives it names. Ninja starts the
# files with the longest chain of steps behind them first; without the false steps between archives those are the kernels
# (their stack sizes are measured before the engine links), in the order their libraries are declared, and the C++
# files fill the end of the build. Not for Makefiles: `make -j` without a number would start every compile at once.
if(CMAKE_GENERATOR MATCHES "Ninja")
  set(CMAKE_OPTIMIZE_DEPENDENCIES ON)
endif()

# Every test is registered through one of these so it carries a label: `cpu` tests run with no GPU or driver present,
# `gpu` tests need a device. `ctest -L cpu` is what the hosted CI runs.
function(_basalt_labelled_test label)
  add_test(${ARGN})
  cmake_parse_arguments(_t "" "NAME" "" ${ARGN})
  set_property(TEST ${_t_NAME} APPEND PROPERTY LABELS ${label})
endfunction()
function(basalt_cpu_test)
  _basalt_labelled_test(cpu ${ARGN})
endfunction()
function(basalt_gpu_test)
  _basalt_labelled_test(gpu ${ARGN})
  if(BASALT_BACKEND STREQUAL "HIP")
    # a wedged kernel on AMD stalls the card until the driver resets it (and takes the desktop with it): bound every test.
    # A later set_tests_properties(... TIMEOUT n) replaces this.
    cmake_parse_arguments(_g "" "NAME" "" ${ARGN})
    set_property(TEST ${_g_NAME} PROPERTY TIMEOUT 300)
  endif()
endfunction()

# A GPU test of a kernel that needs an NVIDIA-only instruction (mma.sync / TMA / clusters...): on HIP the kernel body is a __builtin_trap(), so the
# test can only abort.  It stays registered but DISABLED there (ctest lists it as "Not Run (Disabled)"), see hip-port/KNOWN_FAILING_TESTS.md.
function(basalt_gpu_test_nvidia_only)
  basalt_gpu_test(${ARGN})
  if(BASALT_BACKEND STREQUAL "HIP")
    cmake_parse_arguments(_n "" "NAME" "" ${ARGN})
    set_property(TEST ${_n_NAME} PROPERTY DISABLED TRUE)
  endif()
endfunction()

# A GPU test of a feature that does not work on HIP YET (a TODO in hip-port/TODO.md, not a hardware limit): registered, DISABLED on HIP, labelled
# known_failing.  Remove the wrapper when the feature works.
function(basalt_gpu_test_hip_known_failing)
  basalt_gpu_test(${ARGN})
  if(BASALT_BACKEND STREQUAL "HIP")
    cmake_parse_arguments(_k "" "NAME" "" ${ARGN})
    set_property(TEST ${_k_NAME} PROPERTY DISABLED TRUE)
    set_property(TEST ${_k_NAME} APPEND PROPERTY LABELS known_failing)
  endif()
endfunction()

# nvcc's --use_fast_math is -ftz=true -prec-div=false -prec-sqrt=false (it does NOT reassociate or drop +0.0f); clang's -ffast-math under HIP does,
# which breaks the bitwise contracts between kernels (mmvf_multi_parity), so HIP gets the matching subset.
if(BASALT_BACKEND STREQUAL "HIP")
  set(BASALT_FAST_MATH_FLAG "-fgpu-flush-denormals-to-zero;-fno-hip-fp32-correctly-rounded-divide-sqrt")
else()
  set(BASALT_FAST_MATH_FLAG "--use_fast_math")
endif()
if(BASALT_BACKEND STREQUAL "HIP")
  # AMD: the ROCm toolchain at BASALT_ROCM_ROOT.  The .cu sources are tagged LANGUAGE HIP when the configure ends (below), and
  # include/basalt/hip_shim stands in for cuda_runtime.h, cuda_fp16.h, cub/ and the rest ahead of every other include.
  if(NOT BASALT_ROCM_ROOT)
    foreach(_r "$ENV{HOME}/opt/rocm" /opt/rocm)
      if(IS_DIRECTORY "${_r}" AND NOT BASALT_ROCM_ROOT)
        set(BASALT_ROCM_ROOT "${_r}" CACHE PATH "ROCm install root" FORCE)
      endif()
    endforeach()
  endif()
  if(NOT BASALT_ROCM_ROOT)
    message(FATAL_ERROR "basalt: BASALT_BACKEND=HIP needs ROCm: set -DBASALT_ROCM_ROOT=/path/to/rocm or ROCM_PATH")
  endif()
  if(NOT CMAKE_HIP_COMPILER)
    find_program(BASALT_AMDCLANG NAMES amdclang++ clang++ HINTS "${BASALT_ROCM_ROOT}/lib/llvm/bin" "${BASALT_ROCM_ROOT}/llvm/bin" NO_DEFAULT_PATH)
    if(BASALT_AMDCLANG)
      set(CMAKE_HIP_COMPILER "${BASALT_AMDCLANG}")
    endif()
  endif()
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)   # the HIP driver (clang) links position-independent executables
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  set(CMAKE_HIP_ARCHITECTURES "${BASALT_HIP_ARCH}")
  list(APPEND CMAKE_PREFIX_PATH "${BASALT_ROCM_ROOT}")
  enable_language(HIP)
  find_package(hip REQUIRED CONFIG PATHS "${BASALT_ROCM_ROOT}" "${BASALT_ROCM_ROOT}/lib/cmake/hip" NO_DEFAULT_PATH)
  message(STATUS "basalt: HIP ${CMAKE_HIP_COMPILER} arch ${CMAKE_HIP_ARCHITECTURES}, ROCm ${BASALT_ROCM_ROOT}")
  add_library(basalt_hip_runtime INTERFACE)
  target_include_directories(basalt_hip_runtime BEFORE INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim ${BASALT_ROCM_ROOT}/include)
  target_compile_definitions(basalt_hip_runtime INTERFACE BASALT_HIP=1 __HIP_PLATFORM_AMD__=1)
  target_link_libraries(basalt_hip_runtime INTERFACE hip::host)
  find_library(BASALT_HIPBLAS hipblas HINTS "${BASALT_ROCM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  find_library(BASALT_HIPBLASLT hipblaslt HINTS "${BASALT_ROCM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(basalt_hip_runtime INTERFACE ${BASALT_HIPBLAS} ${BASALT_HIPBLASLT})
  target_link_options(basalt_hip_runtime INTERFACE "LINKER:--enable-new-dtags,-rpath,${BASALT_ROCM_ROOT}/lib")
  include_directories(BEFORE ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim)
  include_directories(${BASALT_ROCM_ROOT}/include)
  add_compile_definitions(BASALT_HIP=1 __HIP_PLATFORM_AMD__=1)
  # clang only warns on a value-returning function that falls off its end, and it then runs into whatever follows: two
  # such functions once crashed every teardown
  add_compile_options($<$<COMPILE_LANGUAGE:C,CXX,HIP>:-Werror=return-type>)
  string(APPEND CMAKE_HIP_FLAGS " -DOCML_BASIC_ROUNDED_OPERATIONS -include \"${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim/cuda_runtime.h\"")
  set(_gpu_runtime_target basalt_hip_runtime)
  set(_gpu_include_directories ${CMAKE_CURRENT_SOURCE_DIR}/include/basalt/hip_shim ${BASALT_ROCM_ROOT}/include)
else()
# the toolkit libraries (cudart, cuBLAS) come from the CUDA compiler's own toolkit: without a root, FindCUDAToolkit can take
# them from a distribution package's library root instead (Debian's nvidia-cuda-toolkit), an older cuBLAS beside a newer nvcc
if(NOT DEFINED CUDAToolkit_ROOT AND NOT DEFINED ENV{CUDAToolkit_ROOT} AND CMAKE_CUDA_COMPILER_TOOLKIT_ROOT)
  set(CUDAToolkit_ROOT "${CMAKE_CUDA_COMPILER_TOOLKIT_ROOT}")
endif()
# the CUDA language gives the .cu compile rules but not the imported targets, so the runtime is brought in explicitly
# for the host-side programs that call it themselves
find_package(CUDAToolkit REQUIRED)
# Main kernels (NVFP4 tensor cores, TMA, Blackwell instructions) compile for sm_120 only.
# When PEER_ADA or PEER_AMPERE is enabled, peer kernels (Q8_1/Q2_0 expert rows, standard CUDA) additionally
# compile for sm_89 (Ada) or sm_86 / sm_80 (Ampere) so a non-Blackwell card can serve as the expert tier.
# cmake/target_arch.cmake has checked CMAKE_CUDA_ARCHITECTURES: one capability, 12.0 or 12.1 (BASALT_CUDA_CC).
message(STATUS "basalt: CUDA arch ${CMAKE_CUDA_ARCHITECTURES}")
# The CUDA runtime is linked statically everywhere (CUDA code takes it so by default, CMAKE_CUDA_RUNTIME_LIBRARY), so a
# program never needs a cudart library at run time; only the driver's own library loads. cuBLAS is reached through
# `cublas_library` (cmake/cublas.cmake), never linked.
set(_gpu_runtime_target CUDA::cudart_static)
set(_gpu_include_directories ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES})
endif()

# MSVC reports __cplusplus as 199711L unless /Zc:__cplusplus is given. cuda.h applies alignas(TENSOR_MAP_ALIGN) to
# CUtensorMap only when __cplusplus says C++11 or later, so without the option the type keeps the 8-byte alignment
# of its single array member and the TMA descriptors inside a __grid_constant__ kernel-argument struct fault on a
# misaligned address. The option has to be global: the alignment is decided in the translation unit that reads the
# header, which is not necessarily one that links the target carrying a compile option.
if(CMAKE_C_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:C>:/Zc:__cplusplus>)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "MSVC")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/Zc:__cplusplus>)
  # nvcc takes host-compiler options through -Xcompiler, and this reaches every CUDA target.
  string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:__cplusplus")
endif()
# CCCL in CUDA 13.2 and later rejects cl.exe's traditional preprocessor (C1189); nvcc's default Windows host is cl.exe.
if(WIN32)
  file(TO_CMAKE_PATH "${CMAKE_CUDA_HOST_COMPILER}" _cuda_host)
  get_filename_component(_cuda_host "${_cuda_host}" NAME)
  string(TOLOWER "${_cuda_host}" _cuda_host)
  if(_cuda_host STREQUAL "" OR _cuda_host MATCHES "^cl(\\.exe)?$")
    string(APPEND CMAKE_CUDA_FLAGS " -Xcompiler=/Zc:preprocessor")
  endif()
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/cuda_host_flags.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/host_tuning.cmake)

# The `warnings` and `platform` targets, one file shared with the standalone `tools/vision` configuration.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/platform.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cublas.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/python_env.cmake)

# BASALT_MODELS: which models this build contains (all by default).
include(${CMAKE_CURRENT_LIST_DIR}/cmake/models.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/flag_table.cmake)

# The application manifest, for every program that names a file path in its command line. Windows decodes argv and
# the CRT's narrow opens in the machine's ANSI code page unless the image says otherwise, so the same pack path
# opens at one call site and fails at another. The manifest says the process code page is UTF-8 and that long paths
# are in use; it is listed as a source, so CMake hands it to its own manifest step, which embeds it in the
# RT_MANIFEST resource. Nothing changes on Linux, where a path is bytes.
set(_basalt_manifest ${CMAKE_CURRENT_SOURCE_DIR}/src/platform/basalt.exe.manifest)
function(basalt_embed_manifest target)
  if(MSVC)
    target_sources(${target} PRIVATE ${_basalt_manifest})
    # a manifest edit has to relink the program, and the link command is the only thing that reads the file
    set_property(TARGET ${target} APPEND PROPERTY LINK_DEPENDS ${_basalt_manifest})
  endif()
endfunction()

# The vector-extension flags per file, in each compiler's spelling. MSVC has no per-feature ISA switches: /arch:
# turns on the whole rung (and a TU built with it may use those instructions anywhere in itself, exactly as the
# GNU flags do), so the run-time probe still decides which of these objects runs.
#
# /arch:AVX512 predefines __AVX__, __AVX2__ and __AVX512F/BW/VL/DQ__ but leaves __F16C__, __AVX512VNNI__ and
# __AVX512VBMI__ undefined, while accepting the intrinsics of all three. The sources branch on those macros (the
# ggml dot products pick their VNNI form by __AVX512VNNI__), so they are defined to match what the GNU flags give:
# without it a file compiles down its no-VNNI path and runs slower than the same build on Linux. __BMI2__ is left
# alone because -mavx2 and -mavx512* do not enable BMI2 either, so that branch is out on both platforms.
if(MSVC)
  # /arch:AVX512 also permits conflict detection instructions in the dispatched objects.
  set_property(SOURCE src/kernels/cpu/expert_layout.cpp APPEND PROPERTY COMPILE_DEFINITIONS BASALT_REQUIRE_AVX512CD)
  set(_isa_avx512_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1;-D__AVX512VBMI__=1")
  set(_isa_avx512_novbmi_flags "/arch:AVX512;-D__F16C__=1;-D__AVX512VNNI__=1")
  set(_isa_avx2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avx2_bmi2_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnni_flags "/arch:AVX2;-D__F16C__=1")
  set(_isa_avxvnniint8_flags "/arch:AVX2;-D__F16C__=1;-D__AVXVNNIINT8__=1")
  set(_isa_avx1_flags "/arch:AVX")
else()
  set(_isa_avx512_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx512vbmi;-mf16c;-mfma")
  set(_isa_avx512_novbmi_flags "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mno-avx512vbmi;-mf16c;-mfma")
  # A per-feature -mavx2 does not disable AVX-512 inherited from a global -march=native. Keep every lower-ISA
  # file below EVEX: the compiler may otherwise use AVX-512 forms anywhere in the file, including its fallback code.
  set(_isa_avx2_flags "-mavx2;-mfma;-mf16c;-mno-avx512f")
  set(_isa_avx2_bmi2_flags "-mavx2;-mfma;-mf16c;-mbmi2;-mno-avx512f")
  set(_isa_avxvnni_flags "-mavx2;-mfma;-mf16c;-mavxvnni;-mbmi2;-mno-avx512f")
  set(_isa_avxvnniint8_flags "-mavx2;-mfma;-mf16c;-mavxvnniint8;-mno-avx512f")
  set(_isa_avx1_flags "-mavx;-mno-avx512f")
endif()

include(${CMAKE_CURRENT_LIST_DIR}/cmake/long_compiles.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/model_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/artifact_tools.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/core_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/programs.cmake)
if(BUILD_TESTING)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_runs_kernels.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_host.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/cpu_prefill_libs.cmake)
include(${CMAKE_CURRENT_LIST_DIR}/cmake/tests_prefill_cpu.cmake)

# AMD: every .cu source of every target compiles as HIP.  CMake does not know the extension for a HIP-only project, and a source
# property has to be set per target directory, so this runs once all targets exist, at the end of the configure.
if(BASALT_BACKEND STREQUAL "HIP")
  function(_basalt_hip_retag)
    get_property(_targets DIRECTORY ${CMAKE_SOURCE_DIR} PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_t IN LISTS _targets)
      get_target_property(_type ${_t} TYPE)
      if(_type MATCHES "^(STATIC_LIBRARY|EXECUTABLE|OBJECT_LIBRARY|SHARED_LIBRARY|MODULE_LIBRARY)$")
        get_target_property(_srcs ${_t} SOURCES)
        foreach(_s IN LISTS _srcs)
          if(_s MATCHES "\\.cu$" OR _s IN_LIST BASALT_HIP_CLANG_SOURCES)
            set_property(SOURCE ${_s} TARGET_DIRECTORY ${_t} PROPERTY LANGUAGE HIP)
          endif()
          if(_s IN_LIST BASALT_HIP_NO_CONTRACT_SOURCES)
            set_property(SOURCE ${_s} TARGET_DIRECTORY ${_t} APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")
          endif()
        endforeach()
      endif()
    endforeach()
  endfunction()
  # host-side test sources that include the fp8/bf16 headers, which ROCm only supports in clang (not g++)
  set(BASALT_HIP_CLANG_SOURCES tests/kernels/window_gemm_parity.cpp
      src/models/inkling2/kernels/kernels_parity.cpp
      src/models/inkling2/kernels/kernels_parity_batch.cpp
      src/models/inkling2/kernels/kernels_parity_cpu_abort.cpp
      src/models/inkling2/kernels/kernels_parity_cpu_ring.cpp
      src/models/inkling2/kernels/kernels_parity_decode.cpp
      src/models/inkling2/kernels/experts_parity.cpp
      src/models/inkling2/kernels/prompt_parity.cpp
      src/models/inkling2/kernels/prompt_parity_attention.cpp
      src/models/inkling2/kernels/prompt_parity_experts.cpp)
  # The grouped expert kernels and the persistent decode MoE kernel run the same row_dot_multi, the former with a compile-time K
  # (unrolled) and the latter looped; clang's HIP default -ffp-contract=fast fuses their multiply-adds differently (about 1 ulp, Q5_1 down
  # at 2-entry chunks) and breaks the "same bits whichever kernel runs" contract the parity tests check.  No measurable decode cost
  # (hip-port/KNOWN_FAILING_TESTS.md); the IQ Split types pin their own fma (split_acc), the flag covers the rest.  APPEND, in the deferred step: COMPILE_OPTIONS is one property and a later set replaces it.
  # Every translation unit that compiles the persistent kernel's code (dec_moe_prelude.cuh) has to agree with iq_kernels.cu, or the
  # paths disagree again (the VRAM/fused stages did with only dec_moe.cu changed).
  set(BASALT_HIP_NO_CONTRACT_SOURCES
      src/kernels/cuda/iq_kernels.cu
      src/models/qwen4exp/kernels/dec_moe.cu
      src/kernels/cuda/iq_grouped_down.cu
      src/kernels/cuda/iq_mmvq.cu
      src/models/qwen4exp/kernels/dec_moe_peer.cu
      src/models/qwen4exp/kernels/dec_moe_peer_mix.cu
      src/models/qwen4exp/kernels/dec_moe_peer_exl3.cu
      src/models/qwen4exp/kernels/dec_moe_peer_tile.cu)
  cmake_language(DEFER DIRECTORY ${CMAKE_SOURCE_DIR} CALL _basalt_hip_retag)
endif()
# Sources compiled together, and the standard library as one precompiled header: after every target.
if(NOT BASALT_BACKEND STREQUAL "HIP")   # batching would merge sources that need their own flags on HIP
  include(${CMAKE_CURRENT_LIST_DIR}/cmake/batches.cmake)
endif()
include(${CMAKE_CURRENT_LIST_DIR}/cmake/precompiled_header.cmake)
