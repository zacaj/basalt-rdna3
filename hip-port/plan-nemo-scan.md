# Plan: NemoChonk prompt scan (and the Qwen4 drafter check)

Looked into on 2026-12-26 by reading code. Nothing built, run or measured.

## Scan: use the decode scan on the prompt path (HIP)

`gdp_scan_prompt_kernel` on HIP is a port of a TMA/mbarrier kernel with plain loads.
KNOWN_FAILING_TESTS.md records 3.3 ms against 2.2 ms for `gdp_scan` (2048 rows x 24 heads), 2026-12-20.

`gdp_scan` reads the same q / k / v and decay / beta layout. The one difference: it assumes tightly packed
conv rows, while the prompt's rows are `P` floats apart (`w.proj`).

Change:
- `scan_rows` / `gdp_scan` (ops.cu): take the conv row stride. Window, commit and segment callers pass `cols`.
- `session_forward.cpp`, prompt branch, HIP only: call `gdp_scan` and skip `gdp_gram`. CUDA unchanged.

Expected: scan was 9.4% of prefill kernel time (2026-12-24), so a third off is about 3%, plus `gdp_gram`'s time.
Under the 5% bar, but a small change. It also makes the prompt and window scan sum in the same order (today they
differ).

Check:
1. Before: `mistral5_kernels_parity` prints the `gdp_scan`, `gdp_gram` and `gdp_scan_prompt` timings. Re-take them.
2. Parity: strided `gdp_scan` against the FP64 oracle. `test_scan_bits` still covers the old kernel (CUDA).
3. Served: greedy drafted vs `spec 0`; cold prompt vs cached prefix; `bench.py code-25k` before / after.

## Only if the scan is still over 5%: Strata's wave kernel

`engine/src/nemochonk/ncx/ncx_hip_gdp_scan.cuh` (Strata v0.2.44, MIT, on by default for gfx10+): 8 rows a
chunk, 32 dot products reduced together, triangular solve in registers.

Needed: drop its normalisation (basalt's conv rows are already prepared), fp32 input with a stride, 3 taps fixed
there against basalt's 1..4, new HIP hashes in `scan_parity.hpp`. Its low bits depend on where the 8-row chunks
start, so cold and prefix-cached reads could differ unless chunks align to the absolute position.
Speed against `gdp_scan` is unknown.

## Qwen4 drafter: nothing to port

- Carnelian's Wave32 drafter GEMM: basalt has `window_gemm_gfx11.cuh` (Q8 and BF16, any width to 64 columns).
- Its resident-card cold-start prior: basalt has `kResidentRow` (0.14; Carnelian uses 0.098). The policy is built
  once per server, so it only shapes the first windows after a start.
- Open: the MTP vs DFlash2 table in DONE.md (2026-12-23) predates the native GEMM and the Q8_0 head fix
  (2026-12-24). A re-bench would say whether DFlash2 is still behind.
