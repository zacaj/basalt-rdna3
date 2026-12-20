#!/usr/bin/env python3
"""MTP decode benchmark on the 7900 XT: the same two prompts the Strata runs in model-configs/bench used (code.json, prose.json), sampled
the way those runs were (temperature 1.0, top_p 0.95, top_k 20, thinking off), basalt's generate path, several seeds.

    TMPDIR=/some/writable/dir .venv/bin/python hip-port/bench_mtp.py [--runs 3] [--specs 0,2,3,4] [--out FILE.md]

"off" = the plain pack served with `"spec": 0` (always measure through serve: generate mode needs --spec >= 2 and runs 2-row windows), benched through
model-configs/bench/bench.py like the Strata runs, first (expert-adaptation warm-up) run discarded; the others are the MTP pack with `--drafter mtp --spec N`.  Prints a table of decode tok/s (median of the runs), accepted drafts and
tokens per round.  Strata's numbers for the same prompts and card live in bench/results.jsonl of model-configs (engine strata, prompt
code.json / prose.json, model Qwen4-35B-A3B-UD-IQ3_XXS).
"""
import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from tokenizer import Tokenizer  # noqa: E402

PROMPTS = Path("/var/home/zacaj/bin/model-configs/bench/prompts")
GGUF = "/mnt/S980-A/export/models/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
PACK = "/mnt/S980-A/export/models/Qwen4-35B-A3B-IQ3_XXS-mtp-thin.basalt"
PLAIN = "/mnt/S980-A/export/models/Qwen4-35B-A3B-IQ3_XXS.basalt"   # no drafter in it: the "off" rows (it is faster than the MTP pack with spec 0)
BENCH = "/var/home/zacaj/bin/model-configs/bench/bench.py"
SERVE_PORT = 3013


def chat_ids(tok, content):
    # the pack's chat template with thinking off: effort "off", an empty think block
    text = ("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n" + content.strip() +
            "<|im_end|>\n<|im_start|>assistant\n<think></think>")
    return tok.encode(text, parse_special=True)


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    out = p.stdout + p.stderr
    r = {"ok": p.returncode == 0}
    m = re.search(r"^decode\s+(\d+) tokens in ([\d.]+) ms\s+->\s+([\d.]+) tok/s", out, re.M)
    if m:
        r["tokens"], r["tps"] = int(m.group(1)), float(m.group(3))
    m = re.search(r"drafts accepted (\d+) of (\d+) \(([\d.]+)\), ([\d.]+) tokens per round", out)
    if m:
        r["acc"], r["tpr"] = float(m.group(3)), float(m.group(4))
    m = re.search(r"^mtp\s+([\d.]+) ms/round drafting", out, re.M)
    if m:
        r["draft_ms"] = float(m.group(1))
    return r


def run_off(name, runs, pack, max_new):
    """spec off: `basalt serve` with spec 0 on the pack, the prompt replayed through bench.py; returns one result per run."""
    import os
    import tempfile
    import time
    import urllib.request
    tmp = Path(os.environ.get("TMPDIR", "/tmp"))
    cfg = tmp / "bench_mtp_off.json"
    cfg.write_text(json.dumps({"version": 2, "models": [{"alias": "Qwen4-35B-A3B-IQ3_XXS", "model": pack, "kv": "int8", "kv-resident": 32768,
                                                        "max-context": 131072, "max-running": 1, "spec": 0, "adapt-swaps": 12}],
                               "server": {"host": "127.0.0.1", "port": SERVE_PORT}}))
    log = open(tmp / "bench_mtp_off.log", "w")
    srv = subprocess.Popen([str(ROOT / "bin/basalt"), "serve", "--config", str(cfg)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(200):
            if srv.poll() is not None:
                raise RuntimeError("basalt serve exited, see " + str(tmp / "bench_mtp_off.log"))
            try:
                if json.load(urllib.request.urlopen(f"http://127.0.0.1:{SERVE_PORT}/health", timeout=2)).get("loaded"):
                    break
            except Exception:
                pass
            time.sleep(3)
        env = {**os.environ, "BENCH_RESULTS": str(tmp / "bench_mtp_off.jsonl")}
        out = subprocess.run([sys.executable, BENCH, "run", name, "-n", str(runs + 1), "--port", str(SERVE_PORT), "--keep-going",
                              "--set", "temperature=1.0", "--set", "top_p=0.95", "--set", "top_k=20", "--set", "presence_penalty=0",
                              "--max-tokens", str(max_new)], capture_output=True, text=True, timeout=1800, env=env)
        speeds = [float(m) for m in re.findall(r"^\s*Gen speed\s*:\s*([\d.]+) tok/s", out.stdout, re.M)]
        return [{"ok": True, "tps": v} for v in speeds[1:]]   # the first run adapts the expert cache
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=60)
        except subprocess.TimeoutExpired:
            srv.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--specs", default="0,2,3,4")
    ap.add_argument("--prompts", default="code,prose")
    ap.add_argument("--max-new", type=int, default=600)
    ap.add_argument("--pack", default=PACK)
    ap.add_argument("--off-pack", default=PLAIN, help="the pack of the off rows (served with spec 0)")
    ap.add_argument("--out")
    a = ap.parse_args()
    tok = Tokenizer.from_gguf(GGUF)
    rows = []
    for name in a.prompts.split(","):
        req = json.load(open(PROMPTS / (name + ".json")))
        ids = chat_ids(tok, req["messages"][-1]["content"])
        tf = Path("/tmp") / f"bench_mtp_{name}.txt"
        tf = Path(__import__("os").environ.get("TMPDIR", "/tmp")) / f"bench_mtp_{name}.txt"
        tf.write_text(",".join(map(str, ids)))
        for spec in [int(s) for s in a.specs.split(",")]:
            res = []
            if spec == 0:
                res = run_off(name, a.runs, a.off_pack, a.max_new)
                print(name, "spec off", res, flush=True)
            for seed in range(1, 1 if spec == 0 else a.runs + 1):
                cmd = [str(ROOT / "bin/basalt"), "--model", a.pack, "--prefill", "512", "--kv", "int8",
                       "--tokens-file", str(tf), "--max-new", str(a.max_new), "--seed", str(seed),
                       "--temperature", "1.0", "--top-p", "0.95", "--top-k", "20"]
                cmd += ["--drafter", "mtp", "--spec", str(spec)]
                if spec == 0:
                    break
                r = run(cmd)
                res.append(r)
                print(name, "spec", spec, "seed", seed, r, flush=True)
            good = [r for r in res if r.get("tps")]
            row = {"prompt": name, "spec": spec, "n": len(good),
                   "tps": statistics.median(r["tps"] for r in good) if good else None,
                   "best": max((r["tps"] for r in good), default=None),
                   "acc": statistics.median(r["acc"] for r in good if "acc" in r) if any("acc" in r for r in good) else None,
                   "tpr": statistics.median(r["tpr"] for r in good if "tpr" in r) if any("tpr" in r for r in good) else None,
                   "draft_ms": statistics.median(r["draft_ms"] for r in good if "draft_ms" in r) if any("draft_ms" in r for r in good) else None}
            rows.append(row)
    lines = ["| prompt | spec | decode tok/s (median) | best | accepted | tokens/round | draft ms/round |", "|---|---:|---:|---:|---:|---:|---:|"]
    f = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
    for r in rows:
        lines.append(f"| {r['prompt']} | {'off' if r['spec'] == 0 else r['spec']} | {f(r['tps'])} | {f(r['best'])} | {f(r['acc'], 2)} | {f(r['tpr'], 2)} | {f(r['draft_ms'], 2)} |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")


if __name__ == "__main__":
    main()
