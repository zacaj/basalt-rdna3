#!/usr/bin/env python3
"""Teacher-forced next-token distributions of Muse Glimmer Q4_K: llama.cpp (server, one prefix a request) vs basalt (engine score mode)."""
import json, math, os, subprocess, sys, time, urllib.request

LLAMA = "/var/home/zacaj/bin/llama.cpp/build-rocm/bin/llama-server"
GGUF = "/var/mnt/3TB-D/models/Muse-Glimmer-1.5-30B-INT4-Q4_K-meta-models.gguf"
PACK = "/var/home/zacaj/models/Muse-Glimmer-1.5-30B-Q4K.basalt"
BASALT = "/var/home/zacaj/bin/basalt/bin/basalt"
S = os.path.dirname(os.path.abspath(__file__))
TOP = 64
TEXTS = [
    "The history of the lighthouse at Gull Rock begins in 1842, when the Admiralty decided that the reefs off the northern coast had claimed too many ships. "
    "Stone was quarried on the mainland and carried across the strait in flat-bottomed boats, a process that took nearly six years. "
    "The first keeper, a retired naval officer named Elias Whitcombe, wrote in his journal that the wind never stopped, and that the gulls seemed to resent the intrusion.",
    "def fibonacci(n):\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n\nprint([fibonacci(i) for i in range(10)])\n",
]

def post(url, obj, timeout=300):
    req = urllib.request.Request(url, json.dumps(obj).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def llama_side():
    p = subprocess.Popen([LLAMA, "-m", GGUF, "-ngl", "99", "-c", "4096", "--port", "18099", "-np", "1", "--no-warmup"],
                         stdout=open(S + "/llama_server.log", "w"), stderr=subprocess.STDOUT)
    try:
        for _ in range(180):
            try:
                urllib.request.urlopen("http://127.0.0.1:18099/health", timeout=2)
                break
            except Exception:
                if p.poll() is not None:
                    raise SystemExit("llama-server exited")
                time.sleep(2)
        out = []
        for text in TEXTS:
            ids = post("http://127.0.0.1:18099/tokenize", {"content": text, "add_special": True, "parse_special": True})["tokens"]
            rows = []
            for t in range(1, len(ids)):
                r = post("http://127.0.0.1:18099/completion", {"prompt": ids[:t], "n_predict": 1, "n_probs": TOP, "temperature": 0,
                                                              "post_sampling_probs": False, "cache_prompt": True, "samplers": []})
                tp = r["completion_probabilities"][0].get("top_logprobs") or r["completion_probabilities"][0].get("top_probs")
                d = {}
                for e in tp:
                    d[e["id"]] = e.get("logprob", math.log(max(e.get("prob", 1e-30), 1e-30)))
                rows.append(d)
            out.append({"ids": ids, "rows": rows})
        return out
    finally:
        p.terminate()
        p.wait(timeout=60)

def basalt_side(ids):
    tsv = S + "/glim_ppl.tsv"
    if os.path.exists(tsv):
        os.unlink(tsv)
    p = subprocess.Popen([BASALT, "--serve", "--model", PACK, "--max-context", "4096", "--kv", "fp16", "--ppl-out", tsv],
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(S + "/basalt_score.err", "w"), text=True, bufsize=1)
    try:
        for line in p.stdout:
            if line.startswith("READY"):
                break
        p.stdin.write(f"GEN 1 temperature=0 score=1 score_top={TOP} {','.join(map(str, ids))}\n")
        p.stdin.flush()
        for line in p.stdout:
            if line.startswith("DONE") or line.startswith("ERR"):
                print("basalt:", line.strip())
                break
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(timeout=120)
    finally:
        if p.poll() is None:
            p.kill()
    rows = {}
    for line in open(tsv).read().splitlines():
        parts = line.split("\t")
        if len(parts) < 5 or not parts[0].lstrip("-").isdigit():
            continue
        d = {}
        for e in parts[4:]:
            i, _, lp = e.partition(":")
            if lp:
                d[int(i)] = float(lp)
        rows[int(parts[0])] = (int(parts[1]), float(parts[2]), d)
    return rows

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "llama"):
        json.dump(llama_side(), open(S + "/glim_llama.json", "w"))
    if mode in ("all", "basalt"):
        ref = json.load(open(S + "/glim_llama.json"))
        res = []
        for item in ref:
            res.append(basalt_side(item["ids"]))
        json.dump([{str(k): v for k, v in r.items()} for r in res], open(S + "/glim_basalt.json", "w"))
    ref = json.load(open(S + "/glim_llama.json"))
    got = json.load(open(S + "/glim_basalt.json"))
    for item, rows in zip(ref, got):
        n = agree = 0
        kld_sum = 0.0
        nll_ref = nll_new = 0.0
        worst = 0.0
        for t, d in enumerate(item["rows"], start=1):
            tgt = item["ids"][t]
            b = rows.get(str(t - 1)) or rows.get(str(t))
            if b is None:
                continue
            btarget, bnll, bd = b
            bd = {int(k): v for k, v in bd.items()}
            d = {int(k): v for k, v in d.items()}
            common = [i for i in d if i in bd]
            if len(common) < 8:
                continue
            # KLD over the common top ids, renormalized (an approximation: both lists are the top 64)
            za = math.log(sum(math.exp(d[i]) for i in common)); zb = math.log(sum(math.exp(bd[i]) for i in common))
            kld = sum(math.exp(d[i] - za) * ((d[i] - za) - (bd[i] - zb)) for i in common)
            kld_sum += kld
            worst = max(worst, kld)
            n += 1
            agree += max(d, key=d.get) == max(bd, key=bd.get)
            nll_ref += -d.get(tgt, -30.0)
            nll_new += bnll
        print(f"tokens {n}: top-1 agree {agree}/{n}  mean KLD {kld_sum / max(n,1):.5f}  worst {worst:.4f}  mean nll llama {nll_ref/max(n,1):.4f} basalt {nll_new/max(n,1):.4f}")

main()
