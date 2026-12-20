"""Compare tools/mistral5_gguf_weights.py with an official Mistral 5 Nano .basalt pack, tensor by tensor.

The abliterated NemoChonk GGUF and the official pack share most weights up to quantization, so every mapped tensor should have
the same shape and a small relative error (Q3_K/Q4_K vs MXFP8 rounds to a few percent). A wrong concatenation order, a transpose
or a mis-inverted residual port shows up as an error near 1 or a shape mismatch. Abliteration moves a few tensors on purpose; those
are the ones to read about, not to fix.

    python tools/mistral5_gguf_check.py --gguf NemoChonk.gguf --pack Mistral-5-Nano-Preview-MXFP4.basalt [--skip output,token_embd]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "convert"))

import mistral5_reference as R  # noqa: E402
from mistral5_gguf_weights import GgufWeights  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--skip", default="", help="comma-separated name fragments to leave out")
    ap.add_argument("--experts", type=int, default=2, help="experts compared per MoE layer (0: none)")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    skip = [s for s in a.skip.split(",") if s]
    g, p = GgufWeights(a.gguf), R.PackWeights(a.pack)
    print("layer pattern equal:", g.pattern == p.kv["mistral5.layer_pattern"])
    for k, v in g.kv.items():
        if k in p.kv and abs(float(p.kv[k]) - float(v)) > 1e-6 * max(1.0, abs(float(v))) if not isinstance(v, str) else p.kv.get(k) != v:
            print(f"  kv differs: {k}: gguf {v!r} pack {p.kv[k]!r}")
    bad = 0
    worst = {}
    for name in g.names:
        if any(s in name for s in skip):
            continue
        if not p.has(name):
            print(f"  not in the pack: {name}")
            continue
        x, y = g.get(name).float(), p.get(name).float()
        if name.endswith(("_read", "_write", "readout")):   # a stored 0 or 1 is an infinite logit: compare the ports themselves
            x, y = torch.sigmoid(x), torch.sigmoid(y)
        if x.shape != y.shape:
            print(f"  SHAPE {name}: gguf {tuple(x.shape)} pack {tuple(y.shape)}")
            bad += 1
            continue
        den = y.norm().item()
        err = ((x - y).norm() / den).item() if den > 0 else (x - y).norm().item()
        if not torch.isfinite(torch.tensor(err)):
            err = float("inf")
        key = name.split(".", 2)[-1] if name.startswith("blk.") else name
        if err > worst.get(key, (-1, ""))[0]:
            worst[key] = (err, name)
    print("worst relative error per tensor kind (pack MXFP8/BF16 vs the GGUF's own quant):")
    for k, (e, n) in sorted(worst.items(), key=lambda kv: -kv[1][0]):
        print(f"  {e:8.4f}  {k:18s} ({n})")
    if a.experts:
        c = g.kv
        errs = []
        for l in range(len(g.moe_block)):
            for e in (0, c["mistral5.expert_count"] // 2)[:a.experts]:
                up, dn = g.expert(l, e, c["mistral5.expert_latent_length"], c["mistral5.expert_feed_forward_length"])
                pu, pd = p.expert(l, e, c["mistral5.expert_latent_length"], c["mistral5.expert_feed_forward_length"])
                errs.append((((up - pu).norm() / pu.norm()).item(), ((dn - pd).norm() / pd.norm()).item(), l, e))
        print("experts (up, down relative error), worst 5 of", len(errs))
        for r in sorted(errs, key=lambda r: -max(r[0], r[1]))[:5]:
            print("  up %.4f down %.4f  layer %d expert %d" % r)
    print("shape mismatches:", bad)


if __name__ == "__main__":
    main()
