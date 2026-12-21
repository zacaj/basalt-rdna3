"""A thin mistral5 pack from a NemoChonk GGUF (arch `nemochonk`): the pack names the GGUF's quantized tensors and the engine reads
them where they lie; only what has to be computed is stored in the pack.

    python3 tools/convert/convert.py --gguf NemoChonk-...gguf --thin --no-vision --out THIN.basalt [--name NAME] [--external-path abs|relative]
    python3 tools/convert/convert.py --verify THIN.basalt --gguf NemoChonk-...gguf

Format (`meta.external.format` 2; Qwen4's thin packs are format 1 and unchanged). The pack has `tokenizer/*`, `experts.layout`, a
`gguf` section of the tensors computed here, and `meta`. No `experts` section.

  meta.external = {"kind": "gguf", "format": 2, "shards": [{path, bytes, header_bytes, header_fnv1a64}],
                   "experts": {"n_expert": N, "layers": {"<layout row>": [[shard, offset, bytes, ggml type] for gate, up, down]}}}
                   (the gate role is [0, 0, 0, 0]: the experts are gateless, their blob is [up | down])

  meta.tensors[name] is the pack's name for the tensor (the same names as the MXFP4 release's pack), one of
    in the pack:  {type, type_id, shape, bytes, offset}                  offset into the `gguf` section; F32 or BF16
    in the GGUF:  {type, type_id, shape, bytes, "external": [part, ...]}  the tensor is the parts' rows in order
  part = {"shard", "offset" (absolute), "bytes", "rows", and "reorder": {"steps", "heads", "rows_per"} when the source rows are
  [step][head][row] and the tensor's are [head][step][row]}. `shape` is ggml order [row length, rows], as in the GGUF.

What the GGUF stores differently from the release's pack, and what this does about it (found by comparing numbers with the
MXFP4 pack; tools/mistral5_gguf_check.py): the Householder steps come before the heads in the key / value projections, the beta
rows and the convolution's key / value channels (a `reorder`, applied to rows or to the in-pack bytes); the residual ports are
stored activated (read = sigmoid(logit), write = 2 sigmoid(logit), retention on the diagonal of hc_*_mix) and the pack holds the
logits, clamped to +-30 where the stored value is exactly 0 or 1; ssm_a is -exp(A_log); the router is F32 and the engine takes BF16.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import model_sections as S  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402
from model_file import TENSOR_ALIGN  # noqa: E402

ARCH = "mistral5"
SOURCE_ARCH = "nemochonk"
TYPE_IDS = {"F32": 0, "BF16": 30, "Q3_K": 11, "Q4_K": 12, "Q5_K": 13, "Q6_K": 14, "IQ3_XXS": 18, "MXFP4": 39}
IDS_TYPE = {v: k for k, v in TYPE_IDS.items()}
# not in the GGUF's metadata: constants of the architecture, equal to the MXFP4 release's (tools/mistral5_gguf_check.py)
MAX_FORGET = 0.1
ACTIVATION_CLAMP = 16.0
LOGIT_CLAMP = 30.0
EXPERT_FF = 4096
NEXTN_DEPTH = 3   # drafts the official pack allows in a chain


def die_if(cond: bool, msg: str) -> None:
    if cond:
        raise S.ConvertError(msg)


def bf16_bytes(x: np.ndarray) -> bytes:
    """float32 -> bfloat16, round to nearest even."""
    u = np.ascontiguousarray(x, dtype="<f4").view("<u4").astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) >> 16
    return u.astype("<u2").tobytes()


def reorder_rows(a: np.ndarray, steps: int, heads: int, per: int) -> np.ndarray:
    """Rows [step][head][per] -> [head][step][per]."""
    return a.reshape(steps, heads, per, -1).transpose(1, 0, 2, 3).reshape(steps * heads * per, -1)


def logit(p: np.ndarray) -> np.ndarray:
    p = p.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(p) - np.log1p(-p)
    return np.clip(np.nan_to_num(x, nan=0.0, posinf=LOGIT_CLAMP, neginf=-LOGIT_CLAMP), -LOGIT_CLAMP, LOGIT_CLAMP)


class Source:
    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.g = GGUFFile(self.path)
        die_if(self.g.metadata.get("general.architecture") != SOURCE_ARCH, f"{path}: not a {SOURCE_ARCH} GGUF")
        self.T = {t.name: t for t in self.g.tensors}
        self.mm = np.memmap(self.path, dtype=np.uint8, mode="r")

    def info(self, name: str):
        die_if(name not in self.T, f"{self.path.name}: no tensor {name}")
        t = self.T[name]
        die_if(t.type_name not in TYPE_IDS, f"{name}: type {t.type_name} is not one this converter knows")
        return t

    def has(self, name: str) -> bool:
        return name in self.T

    def rows(self, name: str) -> tuple[int, int]:
        """(rows, bytes per row) of a 2-D tensor (a 3-D one: rows of all its matrices)."""
        t = self.info(name)
        ne0 = t.shape[0]
        n = t.expected_bytes()
        die_if(n is None, f"{name}: size unknown")
        return t.elements // ne0, n * ne0 // t.elements

    def bytes2d(self, name: str) -> np.ndarray:
        t = self.info(name)
        rows, rb = self.rows(name)
        o = self.g.data_start + t.offset
        return np.asarray(self.mm[o:o + rows * rb]).reshape(rows, rb)

    def f32(self, name: str) -> np.ndarray:
        t = self.info(name)
        b = self.bytes2d(name)
        if t.type_name == "F32":
            return np.ascontiguousarray(b).view("<f4").reshape(b.shape[0], -1)
        die_if(t.type_name != "BF16", f"{name}: {t.type_name} is not float")
        return (np.ascontiguousarray(b).view("<u2").astype(np.uint32) << 16).view("<f4").reshape(b.shape[0], -1)

    def vec(self, name: str) -> np.ndarray:
        return self.f32(name).reshape(-1)


class Plan:
    """Every tensor of the pack: in-pack ones with their bytes made on demand, external ones as part lists."""

    def __init__(self, src: Source, mtp: "Source | None" = None):
        self.src = src
        self.mtp = mtp        # the drafter's GGUF (one block, shard 1): its tensors become mtp.*
        kv = src.g.metadata
        A = SOURCE_ARCH + "."
        self.kv = kv
        self.H = kv[A + "embedding_length"]
        self.gh = kv[A + "ssm.group_count"]
        self.gk = kv[A + "ssm.state_size"]
        self.gv = kv[A + "ssm.inner_size"] // self.gh
        self.gn = src.info("blk.0.attn_k.weight").shape[1] // (self.gh * self.gk)
        self.idx_heads = kv[A + "attention.indexer.head_count"]
        self.items: list[tuple] = []        # (name, "mem", type_name, shape, fn)  |  (name, "ext", type_name, shape, parts)
        self.moe_blocks: list[int] = []
        self.pattern = ""
        self._build(kv[A + "block_count"])
        if mtp is not None:
            self._build_mtp(mtp)

    # ---- item makers
    def mem(self, name, type_name, shape, fn):
        self.items.append((name, "mem", type_name, list(shape), fn))

    def f32(self, name, fn, shape):
        self.mem(name, "F32", shape, lambda: np.ascontiguousarray(fn(), dtype="<f4").tobytes())

    def ext(self, name, sources, src=None, shard=0):
        """sources: [(GGUF tensor, reorder or None)] concatenated by rows; one quantization type among them."""
        s = src or self.src
        types = {s.info(n).type_name for n, _ in sources}
        die_if(len(types) != 1, f"{name}: parts of different types {sorted(types)}")
        ne0 = {s.info(n).shape[0] for n, _ in sources}
        die_if(len(ne0) != 1, f"{name}: parts of different row lengths")
        parts, total_rows, total = [], 0, 0
        for n, ro in sources:
            t = s.info(n)
            rows, rb = s.rows(n)
            part = {"shard": shard, "offset": s.g.data_start + t.offset, "bytes": rows * rb, "rows": rows}
            if ro:
                part["reorder"] = {"steps": ro[0], "heads": ro[1], "rows_per": ro[2]}
                die_if(rows != ro[0] * ro[1] * ro[2], f"{n}: {rows} rows are not {ro[0]} x {ro[1]} x {ro[2]}")
            parts.append(part)
            total_rows += rows
            total += rows * rb
        self.items.append((name, "ext", types.pop(), [ne0.pop(), total_rows], parts, total))

    # ---- the layout
    def _build(self, n_blocks: int) -> None:
        s, gh, gn, gk, gv, H = self.src, self.gh, self.gn, self.gk, self.gv, self.H
        sub = 0

        def ports(b, kind, gb, mix):
            self.f32(f"{b}{kind}_read", lambda: logit(s.vec(f"blk.{gb}.hc_{mix}_read.weight")), [3])
            self.f32(f"{b}{kind}_write", lambda: logit(s.vec(f"blk.{gb}.hc_{mix}_write.weight") / 2.0), [3])
            self.f32(f"{b}{kind}_retain",
                     lambda: -logit((1.0 - s.vec(f"blk.{gb}.hc_{mix}_mix.weight").astype(np.float64)[[0, 4, 8]]) / MAX_FORGET), [3])

        for gb in range(n_blocks):
            p, b = f"blk.{gb}.", f"blk.{sub}."
            is_gdp = s.has(p + "ssm_a.weight")
            self.f32(b + "attn_norm", lambda p=p: s.vec(p + "attn_norm.weight"), [self.H])
            ports(b, "attn", gb, "attn")
            if is_gdp:
                self.pattern += "M"
                self.ext(b + "gdp_in", [(p + "attn_q.weight", None), (p + "attn_k.weight", (gn, gh, gk)),
                                        (p + "attn_v.weight", (gn, gh, gv)), (p + "attn_gate.weight", None)])

                def ab(p=p):
                    alpha, beta = s.bytes2d(p + "ssm_alpha.weight"), s.bytes2d(p + "ssm_beta.weight")
                    die_if(s.info(p + "ssm_alpha.weight").type_name != "BF16" or s.info(p + "ssm_beta.weight").type_name != "BF16",
                           f"{p}ssm_alpha / ssm_beta are not BF16")
                    return np.concatenate([alpha, reorder_rows(beta, gn, gh, 1)], 0).tobytes()
                self.mem(b + "gdp_ab", "BF16", [H, gh + gh * gn], ab)

                def conv(p=p):
                    c = s.f32(p + "ssm_conv1d.weight")
                    nq, nk = gh * gk, gh * gn * gk
                    return np.concatenate([c[:nq], reorder_rows(c[nq:nq + nk], gn, gh, gk), reorder_rows(c[nq + nk:], gn, gh, gv)], 0)
                self.f32(b + "gdp_conv", conv, list(s.info(p + "ssm_conv1d.weight").shape[:2]))
                self.f32(b + "gdp_a_log", lambda p=p: np.log(-s.vec(p + "ssm_a.weight").astype(np.float64)), [gh])
                self.f32(b + "gdp_dt_bias", lambda p=p: s.vec(p + "ssm_dt.bias"), [gh])
                self.f32(b + "gdp_norm", lambda p=p: s.vec(p + "ssm_norm.weight"), [s.info(p + "ssm_norm.weight").shape[0]])
                self.ext(b + "gdp_out", [(p + "attn_output.weight", None)])
            else:
                self.pattern += "*"
                self.ext(b + "attn_qkv", [(p + "attn_q.weight", None), (p + "attn_k.weight", None), (p + "attn_v.weight", None)])
                self.ext(b + "attn_out", [(p + "attn_output.weight", None)])
                die_if(s.info(p + "indexer.attn_q_b.weight").type_name != "BF16", f"{p}indexer.attn_q_b is not BF16")
                self.mem(b + "idx_q", "BF16", list(s.info(p + "indexer.attn_q_b.weight").shape[:2]),
                         lambda p=p: s.bytes2d(p + "indexer.attn_q_b.weight").tobytes())

                def kw(p=p):
                    k = s.bytes2d(p + "indexer.attn_k.weight")
                    w = np.frombuffer(bf16_bytes(s.f32(p + "indexer.proj.weight")), dtype=np.uint8).reshape(self.idx_heads, -1)
                    pad = np.zeros((16 - self.idx_heads, k.shape[1]), dtype=np.uint8)
                    return np.concatenate([k, w, pad], 0).tobytes()
                self.mem(b + "idx_kw", "BF16", [H, s.info(p + "indexer.attn_k.weight").shape[1] + 16], kw)   # the key rows, then the weights projection padded to 16
                for n_, g_ in (("idx_q_norm", "q_norm"), ("idx_k_norm", "k_norm")):
                    for suf, key in (("", "weight"), ("_b", "bias")):
                        self.f32(f"{b}{n_}{suf}", lambda p=p, g_=g_, key=key: s.vec(p + f"indexer.{g_}.{key}"),
                                 [s.info(p + f"indexer.{g_}.{key}").shape[0]])
            sub += 1
            if s.has(p + "ffn_down_exps.weight"):
                self.pattern += "E"
                self.moe_blocks.append(gb)
                self.f32(b + "moe_norm", lambda p=p: s.vec(p + "ffn_pre_exp_norm.weight"), [H])
                self.f32(b + "moe_read", lambda gb=gb: logit(s.vec(f"blk.{gb}.hc_moe_read.weight")), [3])
                n_exp = s.info(p + "ffn_gate_inp.weight").shape[1]
                self.mem(b + "moe_router", "BF16", [H, n_exp], lambda p=p: bf16_bytes(s.f32(p + "ffn_gate_inp.weight")))
                self.f32(b + "moe_router_bias", lambda p=p: s.vec(p + "exp_probs_b.bias"), [n_exp])
                self.ext(b + "moe_lat_down", [(p + "ffn_latent_down.weight", None)])
                self.f32(b + "moe_lat_norm", lambda p=p: s.vec(p + "ffn_routed_norm.weight"), [s.info(p + "ffn_routed_norm.weight").shape[0]])
                self.ext(b + "moe_lat_up", [(p + "ffn_latent_up.weight", None)])
                self.f32(b + "ffn_norm", lambda p=p: s.vec(p + "ffn_norm.weight"), [H])
                ports(b, "ffn", gb, "ffn")
                self.ext(b + "shexp_up", [(p + "ffn_up_shexp.weight", None)])
                self.ext(b + "shexp_down", [(p + "ffn_down_shexp.weight", None)])
                sub += 1
            elif s.has(p + "ffn_up.weight"):
                self.pattern += "-"
                b = f"blk.{sub}."
                self.f32(b + "ffn_norm", lambda p=p: s.vec(p + "ffn_norm.weight"), [H])
                ports(b, "ffn", gb, "ffn")
                self.ext(b + "ffn_up", [(p + "ffn_up.weight", None)])
                self.ext(b + "ffn_down", [(p + "ffn_down.weight", None)])
                sub += 1
        self.f32("readout", lambda: logit(s.vec("hc_head_read.weight")), [3])
        self.f32("output_norm", lambda: s.vec("output_norm.weight"), [H])
        self.ext("token_embd", [("token_embd.weight", None)])
        self.ext("output", [("output.weight", None)])

    def _build_mtp(self, m: Source) -> None:
        """The drafter's block (the GGUF's last, with nextn.* tensors) under the names the official pack gives it. Read in place from
        shard 1; its router, indexer key rows and norms are recomputed like the trunk's."""
        eh = [n for n in m.T if n.endswith("nextn.eh_proj.weight")]
        die_if(len(eh) != 1, f"{m.path.name}: no single nextn.eh_proj.weight (is this the drafter's GGUF?)")
        p, H = eh[0][:-len("nextn.eh_proj.weight")], self.H
        self.mtp_prefix = p

        def e(name, parts):
            self.ext("mtp." + name, [(p + n, None) for n in parts], src=m, shard=1)

        def v(name, key):
            self.f32("mtp." + name, lambda: m.vec(p + key), [m.info(p + key).shape[0]])

        v("enorm", "nextn.enorm.weight")
        v("hnorm", "nextn.hnorm.weight")
        v("norm", "nextn.shared_head_norm.weight")
        e("eh_proj", ["nextn.eh_proj.weight"])
        v("attn_norm", "attn_norm.weight")
        e("attn_qkv", ["attn_q.weight", "attn_k.weight", "attn_v.weight"])
        e("attn_out", ["attn_output.weight"])
        die_if(m.info(p + "indexer.attn_q_b.weight").type_name != "BF16", f"{p}indexer.attn_q_b is not BF16")
        self.mem("mtp.idx_q", "BF16", list(m.info(p + "indexer.attn_q_b.weight").shape[:2]),
                 lambda: m.bytes2d(p + "indexer.attn_q_b.weight").tobytes())

        def kw():
            k = m.bytes2d(p + "indexer.attn_k.weight")
            w = np.frombuffer(bf16_bytes(m.f32(p + "indexer.proj.weight")), dtype=np.uint8).reshape(self.idx_heads, -1)
            return np.concatenate([k, w, np.zeros((16 - self.idx_heads, k.shape[1]), dtype=np.uint8)], 0).tobytes()
        self.mem("mtp.idx_kw", "BF16", [H, m.info(p + "indexer.attn_k.weight").shape[1] + 16], kw)
        for n_, g_ in (("idx_q_norm", "q_norm"), ("idx_k_norm", "k_norm")):
            v(n_, f"indexer.{g_}.weight")
            v(n_ + "_b", f"indexer.{g_}.bias")
        v("ffn_norm", "ffn_norm.weight")
        v("moe_norm", "ffn_pre_exp_norm.weight")
        n_exp = m.info(p + "ffn_gate_inp.weight").shape[1]
        self.mem("mtp.moe_router", "BF16", [H, n_exp], lambda: bf16_bytes(m.f32(p + "ffn_gate_inp.weight")))
        v("moe_router_bias", "exp_probs_b.bias")
        e("moe_lat_down", ["ffn_latent_down.weight"])
        v("moe_lat_norm", "ffn_routed_norm.weight")
        e("moe_lat_up", ["ffn_latent_up.weight"])
        e("shexp_up", ["ffn_up_shexp.weight"])
        e("shexp_down", ["ffn_down_shexp.weight"])
        # the draft head: the drafter's own BF16 output matrix, whose rows the engine takes for the draft vocabulary only
        self.ext("mtp.head", [("output.weight", None)], src=m, shard=1)

    # ---- the experts
    def expert_layers(self):
        """[(layout row, up tensor info, down tensor info, shard)] with the per-layer geometry checked: the trunk's MoE layers, then
        the drafter's."""
        s, out = self.src, []
        for row, gb in enumerate(self.moe_blocks):
            up, dn = s.info(f"blk.{gb}.ffn_up_exps.weight"), s.info(f"blk.{gb}.ffn_down_exps.weight")
            die_if(up.shape[2] != dn.shape[2], f"blk.{gb}: experts of different counts")
            die_if(up.shape[1] != EXPERT_FF or dn.shape[0] != EXPERT_FF, f"blk.{gb}: expert width is not {EXPERT_FF}")
            out.append((row, up, dn, 0))
        if self.mtp is not None:
            p = self.mtp_prefix
            up, dn = self.mtp.info(p + "ffn_up_exps.weight"), self.mtp.info(p + "ffn_down_exps.weight")
            die_if(up.shape[2] != dn.shape[2] or up.shape[1] != EXPERT_FF or dn.shape[0] != EXPERT_FF, f"{p}: the drafter's experts do not fit")
            out.append((len(out), up, dn, 1))
        return out


def model_kv(src: Source, plan: Plan, name: str) -> dict:
    m, A = src.g.metadata, SOURCE_ARCH + "."
    M = ARCH + "."
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    for k in ("general.license", "general.license.name", "general.license.link", "general.quantization_version", "general.file_type"):
        if k in m:
            kv[k] = m[k]
    kv.update({
        M + "block_count": len(plan.pattern),
        M + "layer_pattern": plan.pattern,
        M + "context_length": m[A + "context_length"],
        M + "embedding_length": plan.H,
        M + "feed_forward_length": max(m[A + "feed_forward_length"]),
        M + "vocab_size": m[A + "vocab_size"],
        M + "attention.layer_norm_rms_epsilon": m[A + "attention.layer_norm_rms_epsilon"],
        M + "attention.head_count": m[A + "attention.head_count"],
        M + "attention.head_count_kv": 1,
        M + "attention.key_length": m[A + "attention.key_length"],
        M + "attention.indexer.head_count": plan.idx_heads,
        M + "attention.indexer.key_length": m[A + "attention.indexer.key_length"],
        M + "attention.indexer.top_k": m[A + "attention.indexer.top_k"],
        M + "attention.indexer.layer_norm_epsilon": m[A + "attention.layer_norm_epsilon"],
        M + "gdp.head_count": plan.gh,
        M + "gdp.key_length": plan.gk,
        M + "gdp.value_length": plan.gv,
        M + "gdp.householder_count": plan.gn,
        M + "gdp.conv_kernel": m[A + "ssm.conv_kernel"],
        M + "residual.stream_count": m[A + "hyper_connection.count"],
        M + "residual.max_forget": MAX_FORGET,
        M + "expert_count": m[A + "expert_count"],
        M + "expert_used_count": m[A + "expert_used_count"],
        M + "expert_shared_count": m[A + "expert_shared_count"],
        M + "expert_feed_forward_length": EXPERT_FF,
        M + "expert_latent_length": m[A + "moe_latent_size"],
        M + "expert_weights_scale": m[A + "expert_weights_scale"],
        M + "expert_layer_count": len(plan.moe_blocks),
        M + "activation_clamp": ACTIVATION_CLAMP,
        M + "nextn_predict_layers": 1 if plan.mtp is not None else 0,   # the drafter is in the other GGUF (shard 1)
        M + "nextn_depth": NEXTN_DEPTH if plan.mtp is not None else 0,
    })
    for k, v in m.items():
        if k.startswith("tokenizer."):
            kv[k] = v
    kv["tokenizer.ggml.pre"] = ARCH   # the GGUF says tekken-num3; the pack's tokenizer reads its pattern and ignore_merges by this name
    return kv


def layout_text(plan: Plan) -> bytes:
    rows, off = [], 0
    n_exp = plan.kv[SOURCE_ARCH + ".expert_count"]
    for row, up, dn, _ in plan.expert_layers():
        blob = up.expected_bytes() // up.shape[2] + dn.expected_bytes() // dn.shape[2]
        rows.append(f"{row} {up.type_id} {dn.type_id} {off} {blob}\n")
        off += blob * n_exp
    head = f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {n_exp}, total {off}; blob [up | down], no gate; read in place from the GGUF)\n"
    return (head + "".join(rows)).encode()


def shard_entry(src: Source, out: pathlib.Path, relative: bool) -> dict:
    with open(src.path, "rb") as f:
        head = f.read(src.g.data_start)
    given = os.path.relpath(os.path.abspath(src.path), os.path.abspath(out.parent)) if relative else os.path.abspath(src.path)
    return {"path": given, "bytes": src.path.stat().st_size, "header_bytes": src.g.data_start, "header_fnv1a64": S.fnv1a64(head)}


def external_meta(plan: Plan, out: pathlib.Path, relative: bool) -> dict:
    srcs = [plan.src] + ([plan.mtp] if plan.mtp is not None else [])
    layers = {}
    for row, up, dn, shard in plan.expert_layers():
        # [gate, up, down] as in format 1; the experts have no gate: its role is all zeros
        base = srcs[shard].g.data_start
        layers[str(row)] = [[0, 0, 0, 0]] + [[shard, base + t.offset, t.expected_bytes(), t.type_id] for t in (up, dn)]
    return {"kind": "gguf", "format": 2, "shards": [shard_entry(x, out, relative) for x in srcs],
            "experts": {"n_expert": plan.kv[SOURCE_ARCH + ".expert_count"], "layers": layers}}


def split_sources(paths: list) -> tuple:
    """(trunk Source, drafter Source or None) of one or two GGUF paths: the drafter's has the nextn.* tensors and no trunk."""
    srcs = [Source(p) for p in paths]
    die_if(len(srcs) not in (1, 2), "one NemoChonk GGUF, or it and the drafter's (two)")
    drafters = [x for x in srcs if any(n.endswith("nextn.eh_proj.weight") for n in x.T)]
    trunks = [x for x in srcs if x not in drafters]
    die_if(len(trunks) != 1 or len(drafters) > 1, "give the trunk GGUF and, optionally, the drafter's GGUF (which has nextn.* tensors)")
    return trunks[0], (drafters[0] if drafters else None)


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        paths = S.expand_shards(pathlib.Path(a.gguf[0])) if len(a.gguf) == 1 else [pathlib.Path(p) for p in a.gguf]
        die_if(len(paths) not in (1, 2), "a split NemoChonk GGUF is not handled (the trunk's one file, and the drafter's)")
        src, mtp = split_sources(paths)
        plan = Plan(src, mtp)
        name = a.name or str(src.g.metadata.get("general.name", "NemoChonk"))
        kv = model_kv(src, plan, name)
        ext = external_meta(plan, out, a.external_path == "relative")
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
        job.bytes("experts.layout", layout_text(plan))
        t0 = time.time()
        parts, tens, mem_names = [], {}, []
        for it in plan.items:
            if it[1] == "mem":
                _, _, tname, shape, fn = it
                data = fn()
                n = int(np.prod(shape)) * (4 if tname == "F32" else 2)
                die_if(len(data) != n, f"{it[0]}: {len(data)} bytes, expected {n}")
                parts.append(data)
                mem_names.append((it[0], tname, shape, len(data)))
        offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
        job._report("gguf", w.entries[-1][2], time.time() - t0)
        for (n, tname, shape, nbytes), off in zip(mem_names, offs):
            tens[n] = {"type": tname, "type_id": TYPE_IDS[tname], "shape": shape, "bytes": nbytes, "offset": off}
        for it in plan.items:
            if it[1] == "ext":
                _, _, tname, shape, ps, total = it
                tens[it[0]] = {"type": tname, "type_id": TYPE_IDS[tname], "shape": shape, "bytes": total, "external": ps}
        tens = {n: tens[it[0]] for it in plan.items for n in [it[0]]}
        meta = {
            "format": "basalt", "version": 2, "name": name, "arch": ARCH,
            "converter": {"tool": "tools/convert/convert.py"},
            "sources": [{"path": x.path.name, "size": x.path.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(x.path)} for x in [src] + ([mtp] if mtp else [])],
            "gguf_kv": kv, "tensors": tens, "external": ext,
            "license": {"name": "Mistral 5 Ecosystem Open-Weight License"},
            "thin": {"source_arch": SOURCE_ARCH,
                     "ports": "logits recomputed from the stored activated values, clamped to +-30",
                     "router": "F32 rounded to BF16 (nearest even)"},
        }
        job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def verify(pack: str, gguf: list) -> bool:
    """Read a thin NemoChonk pack back against its source GGUF; writes nothing. Re-plans from the GGUF and checks the shard's size
    and header fingerprint, every tensor entry (type, shape, bytes, each part), the bytes the pack holds (recomputed), the experts'
    places and layout, and the metadata."""
    from model_file import ModelFile
    mf = ModelFile(pack)
    meta = json.loads(mf.read("meta"))
    problems: list[str] = []

    def bad(msg):
        problems.append(msg)

    if meta.get("arch") != ARCH or meta.get("external", {}).get("format") != 2:
        raise S.ConvertError(f"{pack}: not a thin {SOURCE_ARCH} pack (arch {meta.get('arch')!r}, external {meta.get('external', {}).get('format')!r})")
    src, mtp = split_sources([pathlib.Path(g) for g in gguf])
    plan = Plan(src, mtp)
    ext = meta["external"]
    sh = ext["shards"]
    srcs = [src] + ([mtp] if mtp else [])
    if len(sh) != len(srcs):
        bad(f"{len(sh)} shards, expected {len(srcs)}")
    else:
        for x, e in zip(srcs, sh):
            given = e["path"]
            path = given if os.path.isabs(given) else os.path.join(os.path.dirname(os.path.abspath(pack)), given)
            if os.path.abspath(path) != os.path.abspath(x.path):
                bad(f"the pack names {path}, checked against {x.path}")
            with open(x.path, "rb") as f:
                head = f.read(x.g.data_start)
            if e["bytes"] != x.path.stat().st_size or e["header_bytes"] != x.g.data_start or e["header_fnv1a64"] != S.fnv1a64(head):
                bad(f"the shard {x.path.name}: size or header fingerprint differs from the GGUF's")
    expect_ext = external_meta(plan, pathlib.Path(pack), not os.path.isabs(sh[0]["path"]) if sh else False)
    if ext["experts"] != expect_ext["experts"]:
        bad("meta.external.experts differs from the GGUF's expert tensors")
    if mf.read("experts.layout") != layout_text(plan):
        bad("experts.layout differs")
    kv = model_kv(src, plan, meta.get("name", ""))
    if meta["gguf_kv"] != kv:
        bad("meta.gguf_kv differs: " + ", ".join(sorted(k for k in set(kv) | set(meta["gguf_kv"]) if kv.get(k) != meta["gguf_kv"].get(k))[:8]))
    names = {it[0] for it in plan.items}
    for n in meta["tensors"]:
        if n not in names:
            bad(f"tensor {n} is not in the plan")
    gpath, goff, gsize = mf.at("gguf")
    gmap = np.memmap(gpath, dtype=np.uint8, mode="r")
    n_mem = n_ext = 0
    for it in plan.items:
        n, kind, tname = it[0], it[1], it[2]
        t = meta["tensors"].get(n)
        if t is None:
            bad(f"{n}: missing")
            continue
        if t["type"] != tname or t["type_id"] != TYPE_IDS[tname] or t["shape"] != it[3]:
            bad(f"{n}: type or shape differs ({t['type']} {t['shape']} vs {tname} {it[3]})")
            continue
        if kind == "mem":
            n_mem += 1
            want = it[4]()
            if t["bytes"] != len(want) or t["offset"] % TENSOR_ALIGN or t["offset"] + len(want) > gsize:
                bad(f"{n}: bytes {t['bytes']} / offset {t['offset']} do not fit")
            elif bytes(gmap[goff + t["offset"]:goff + t["offset"] + len(want)]) != want:
                bad(f"{n}: the pack's bytes differ from the GGUF's")
        else:
            n_ext += 1
            if t.get("external") != it[4] or t["bytes"] != it[5]:
                bad(f"{n}: parts differ from the GGUF's")
            elif any(p["offset"] + p["bytes"] > srcs[p.get("shard", 0)].path.stat().st_size for p in t["external"]):
                bad(f"{n}: a part runs past the end of the GGUF")
    print(f"verify: {n_mem} tensors held in the pack match the GGUF, {n_ext} external ones name its bytes, "
          f"{len(plan.moe_blocks)} expert layers; {len(problems)} problem(s)")
    for p in problems[:20]:
        print("  " + p)
    return not problems
