# Plan: Glimmer KV streaming on HIP

Status: for review, 2026-12-27.  Nothing built.

## Why

Global-layer K/V in VRAM costs up to about 1.2 GiB at a 180k context (6.9 KiB a position, all layers).  Spilling it to
host memory gives that back: room for wider prompt windows ([plan-shared-prefill-gemm.md](plan-shared-prefill-gemm.md)
step 5 is 86 MiB short at 180k) or a longer context.

## What upstream has

`--kv-resident auto|host` for Glimmer (68daadb98, 4a9bbb5cc and follow-ups, to 2026-12-25): each global layer's K/V is
either on the card or in **host NUMA memory mapped into the card's address range** (VMM).  Window rings stay on the
card.  Decode and prompt paths prefetch host layers into staging slots.

On HIP the host side of `core/vmm.cpp` is a stub (`host_granularity` 0, `alloc_host` nullptr).  ROCm documents
`hipMemCreate` with `hipMemLocationTypeHost`; whether it maps and how fast kernels read it is being probed
(`~/tmp/llama-ab/basalt-gemmmove/vmm/probe.cpp`).

## The divergence

`upstream/main` is 898 commits past the merge base (3033a4906, 2026-12-23), 79 of them in Glimmer; `zac` has 295 of
its own.  A trial merge gives about 111 conflicts, mostly `models/qwen4exp`, `models/mistral5`, `models/museglimmer`
and `kernels/cuda`.  Upstream has no Q4_K Glimmer path (`session_q4k.cpp` is this fork's).  The KV commits sit on top
of other Glimmer rewrites, so they do not cherry-pick on their own.

## Steps

1. **Probe** host VMM on gfx1100: map, grow in pieces, read and write from a kernel, copy rate.  If it fails, the
   fallback is whole host layers in `hipHostAlloc` memory (a flat mapped pointer, full context up front).
2. **`core/vmm.cpp` on HIP**: the host functions, with their tests.  Needed by upstream's code whichever way it comes.
3. **Rebase onto upstream** ([plan-upstream-rebase.md](plan-upstream-rebase.md)).  Its own project.
4. **Glimmer streaming on HIP** after the rebase: the kernels upstream added or changed for host layers, the flag, and
   the Q4_K route's K/V views.  Output bitwise the resident cache's (as upstream requires), decode speed measured at
   long context.

Not proposed: a smaller streaming of our own on today's Glimmer code.  The rebase would replace it.

## Open questions

- Rebase now (step 3), or stop after step 2 until it is wanted for other reasons?
- Step 5 of the shared-prefill plan (wider Q4_K window) is small but touches files upstream rewrote: before the rebase
  or after?
