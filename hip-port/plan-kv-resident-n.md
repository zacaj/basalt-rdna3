# Plan: `--kv-resident N` for the dense-stack engines (Glimmer, mistral5)

Status: not built (written 2026-12-29 during the unattended run).

## What it does

The first N positions of each full-context K/V cache stay in VRAM; positions past N go to host memory. A context
shorter than N costs nothing over resident. Sliding-window caches are unchanged.

## Changes

1. `core::ElasticArray::open(..., host_vmm, device_prefix_bytes)`: extents below the prefix (rounded up to the
   granularity) map device pages, the rest `map_host`; an extent never crosses the boundary.
2. `core::PooledKv`: `add(..., resident_cells)`, and the pool accounting (`fit`, `grow`, undo, `mapped`) counts the
   device part of a host array (today `host_vmm()` arrays count as nothing).
3. Glimmer: `finish_flags` takes N > 0 as host mode with a prefix. The sizing (`kv_floor_shape`, `device_kv_fits`,
   `attach_bytes`, `conv_bytes`) adds N cells per spilled layer to the device side. The staging copies stay as they
   are: the prefix part becomes VRAM to VRAM.
4. mistral5: the same in `plan()` (`vram_row` for the first N cells, `kv_host_bytes` for the rest). Decode reads its
   rows from wherever they are.

## Check first

- HIP refuses some copies that span two mappings (`1e2d688dc`): the staging copy crosses the boundary at N. If it does
  here, copy in two ranges.

## Tests

- Greedy tokens and logprobs, N against resident: Glimmer 17 prompts to 38k (host was bit-identical), N below and
  above the prompt length, and one prompt that crosses N during decode.
- `code` with a context under N: the same tok/s as resident.
- `p125` drafted and `spec 0`: between resident (77 / 26) and host (48 / 12).

## Open (your call)

- With Glimmer's `auto` (your config): does N apply to the layers `auto` would spill whole (recommended: yes, N is the
  floor of what stays in VRAM per spilled layer), or does `auto` pick N itself from what fits?
