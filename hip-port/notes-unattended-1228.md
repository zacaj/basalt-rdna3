# Unattended TODO run, started 2026-12-28 ~23:00

Working through TODO.md top to bottom.  One entry per item: what was done, what was found, whether it was doable.
Measurements and scripts: `~/tmp/llama-ab/basalt-unattended-1228/`.

Status key: DONE (fixed/answered, moved to DONE.md), NOTED (investigated, left open with findings), SKIPPED (why),
PENDING.

## Before starting

- Committed the finished, uncommitted work of the previous session (`c97f0e469`, Glimmer prompt-window buffers).
- Disk: `/var/home` 5.8 G free, `/var/mnt/S980-A` 6.6 G free, `/var/mnt/3TB-D` 787 G free.  New packs go to 3TB-D.
- Python tests cannot run: `.venv` has no `pytest` (not installing packages without permission).

## Items (TODO.md order)

1. **Upstream paths off on HIP** (`launch_kq_rows`, 8-row Glimmer attention): NOTED.  Neither runs for any model here
   (shapes) or would be superseded (batched segments -> flash kernel).  Findings in TODO.md.
2. **HIP `hc_slice_tokens`**: DONE (answered: no size helps).  `hcslice.sh`, `hcslice.txt`.
9. **convert.py thin BASE crash**: DONE (refuses at the start, both --exl3 and --checkpoint).
