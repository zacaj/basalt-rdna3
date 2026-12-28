# Plan: KV streaming (`--kv-resident host`) on HIP: NemoChonk and Glimmer

Status, 2026-12-28: steps 1-4 done.  Glimmer is bit-identical; NemoChonk runs, identity not shown yet.

## Why

Global K/V in VRAM costs about 1 GiB at these models' context sizes.  Keeping it in host memory gives that back, for
wider prompt windows ([plan-shared-prefill-gemm.md](plan-shared-prefill-gemm.md) step 5) or a longer context.

## Steps

1. **Probe** host VMM on gfx1100: done.  `hipMemCreate` host memory maps, grows in 2 MiB pieces, kernels read and write
   it, 19.1 GB/s each way (`~/tmp/llama-ab/basalt-gemmmove/vmm/probe.cpp`).
2. **`core/vmm.cpp` on HIP**: done.  `host_granularity` and `map_host` (test `host_vmm_test`).  `alloc_host` stays a
   stub: only Windows's RAM tiers and deepseek41's shared direct slots use it (the slots are off on HIP).
3. **Merge upstream**: done (f38916900).
4. **Glimmer**: below.

## NemoChonk (mistral5)

No engine change needed.  Indexer keys stay in VRAM, K/V rows are in host memory, prompt chunks stage each layer's
prefix into VRAM, decode reads its selected rows straight from host memory (upstream's design, the same on CUDA).

Measured 2026-12-28, automatic placement, 200k context (`~/tmp/llama-ab/hostkv/`, `res` and `host`): KV pool at load
1535 -> 538 MiB; prefill under 1% slower; decode `code` 113.6 -> 110.8, 25k 107.0 -> 100.2, 125k 113.1 -> 100.6 tok/s
(rough: the two runs placed 215 and 218 experts a layer on the card and drafted other text).

Open:
- **Bit identity with the resident cache is not shown.**  Automatic placement repeats bit for bit, but host mode places
  3 more experts a layer, and CPU and GPU experts round differently.  Next: raise host mode's `vram-reserve-mib` until
  both place the same count.
- A pinned `expert-cache` does not repeat itself in either mode (not looked into), and its runs coincided with GPU
  resets.

## Glimmer (step 4)

Upstream copies every host layer's K/V into VRAM buffers each decode window: the prefix (to a 16K-row boundary) by
`cudaMemcpyAsync` on a second stream, ping-ponged one global layer ahead, and the new rows by `stage_host_kv`.
The user's pack is Q4_K, whose `body_q4k` had none of this.  Now both bodies share `Session::host_stage_*`, and a Q4_K
pack never stages in the prompt path's buffers (it has none; the planner would have skipped staging silently).

Output: host and resident greedy tokens bit for bit, 17 prompts from 40 to 37,928 tokens, 64 drafted tokens each
(`~/tmp/llama-ab/hostkv/gl-res/rep`, `gl-host/rep`).  So the graph capture over two streams and the staged reads behave
on gfx1100.

Speed, 170k context, 1536 MiB reserve, 2026-12-28 (`ab-gl.sh`; sampled replies, so drafted runs differ in text; the
141k row is one request).  tok/s, resident -> host:

| prompt | drafted | `spec 0` |
|---|---|---|
| `code` | 81.3 -> 78.0 | 32.2 -> 31.9 |
| `code-25k` | 72.1 -> 63.2 | 29.9 -> 23.9 |
| `p125` (141k) | 77.3 -> 47.9 | 26.4 -> 12.3 |

Prompt read: under 5% slower.  VRAM at 180k with a 1536 MiB reserve: resident is refused (56 MiB short), host loads.

All cells of the global layers are read every window (no sparse selection as in NemoChonk), so the cost grows with the
conversation.  `auto` (spill only what does not fit) has not been run on HIP.
