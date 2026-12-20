> **Superseded 2026-12-20:** the device-flag design below was dropped (every TU gets its own `__device__` globals, so there is no single flag to poll).  What was
> built instead: `BASALT_HIP_BODY_UNPORTED()` stores to an unmapped address `0xDEAD0000 + (line << 12)`, which makes the HSA runtime print
> "Memory access fault by GPU ... on address ..." and abort (verified on gfx1100: clean exit 134, no ring timeout), plus `hip_unported_fault_test`.

# Unported kernel bodies: fail loudly without hanging the GPU

## Problem
19 `BASALT_HIP_BODY_UNPORTED()` sites (15 files; list: `grep -rn "BASALT_HIP_BODY_UNPORTED()" src`) expand to `__builtin_trap()`.  On gfx1100 under ROCm a
trap does not give a clean fault report: `mmvq_wide_parity` hung 30+ min, `q6k_vhead_parity` hung, killing them caused a compute-ring timeout and a MODE1
GPU reset (2026-12-19 21:23 / 21:26, desktop lost).  A real model reaching one of these kernels would do the same.

## Goal
Reaching an unported body ends the run with a message on stderr/console naming the kernel, with no wedged wave, no reset, no trap.

## Design (device flag, host check at every sync)
1. `hip_shim/cuda_runtime.h`: `BASALT_HIP_BODY_UNPORTED()` becomes `basalt_hip_unported(__func__)`: a device function that stores the kernel's id (a
   small hash/index of `__func__`) into a host-mapped, coherent pinned flag and `return`s (the body does nothing, as it did silently before, but now flagged).
   The flag's device pointer lives in a `__device__` global set once by the host (first use / `hipMemcpyToSymbol`).
2. Host side (shim, one place): the shim's sync entry points (`cudaStreamSynchronize`, `cudaDeviceSynchronize`, `cudaEventSynchronize`, sync `cudaMemcpy*`,
   and `cudaGetLastError`/`cudaPeekAtLastError`, which every `launch_check()` calls) read the flag after the underlying call.  If set: print
   `basalt: unported HIP kernel <name> ran (output is garbage): <file>` to stderr once, clear nothing, and return `hipErrorNotSupported` so `ck()` /
   `CUDA_CHECK` / `throw` paths in the engine and tests turn it into an error that reaches the console.
3. Belt and braces where it is cheap: the host launchers whose kernels are *only* unported on HIP (wide-mma, q80 proxy/screen, qsa mid) refuse up front
   on `__HIP_PLATFORM_AMD__` with a `std::runtime_error` (several already do via `mmvq_mma_sms() == 0`).  Those tests are gated anyway.
4. Keep the 6 gated tests gated; add ONE new always-on HIP test, `hip_unported_flag_test`: launches a dummy kernel containing
   `BASALT_HIP_BODY_UNPORTED()`, syncs, and expects the error + message (no trap, so it cannot hang the card).

## Not doing
- No change to the ported kernels or the CUDA build (`BASALT_HIP_BODY_UNPORTED` stays HIP-only; CUDA never expands it).
- No attempt to port the wide-MMA bodies here.

## Risks / open questions
- Flag latency: the host sees the write only at the next sync (fine: every decode step syncs); a graph-captured kernel is flagged after replay.
- Host-mapped memory needs `hipHostMalloc(..., hipHostMallocMapped | hipHostMallocCoherent)`; if ROCm refuses it (HMM-less setups), fall back to a
  `__device__` int read back with `hipMemcpyFromSymbol` at the sync points (costs one tiny D2H per sync).
- Verify with `rocminfo`-independent test only; do NOT run the hanging tests again.
