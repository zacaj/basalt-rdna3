"""Weights for tools/mistral5_reference.py read straight from a NemoChonk GGUF (arch `nemochonk`), in their own quants.

The reference asks for tensors by Basalt pack name (`blk.7.gdp_in`, ...). This maps each to the GGUF's tensors and dequantizes
them to float32 with tools/ggufq.py (Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS, BF16, F32), so the oracle sees exactly the numbers a thin pack
would hand the engine. Nothing is requantized or re-expressed.

What differs between the two layouts:
  * the GGUF has one block per mixer (40); the pack has one sublayer per mixer, per dense MLP and per MoE (72). The pack's layer
    pattern is rebuilt from which tensors each GGUF block holds (ssm_* -> M, otherwise *; ffn_down_exps -> E; ffn_up -> -);
  * the GGUF orders the Householder steps before the heads ([step, head, dim]) in the key and value projections, the beta rows and
    the key / value channels of the convolution; the pack has [head, step, dim], which is what the reference reshapes. Reordered here;
  * ssm_a holds -exp(A_log); the pack's A_log is log(-ssm_a);
  * the projections are separate (attn_q / attn_k / attn_v / attn_gate; ssm_alpha / ssm_beta; indexer.attn_k / indexer.proj) and are
    concatenated here in the pack's order. indexer.proj (4 rows) is zero-padded to the pack's 16;
  * the residual ports are stored after their activation: read = sigmoid(read_logit), write = 2 sigmoid(write_logit), and
    hc_*_mix holds the retention on its diagonal (1 - max_forget sigmoid(-retain_logit)). The reference wants the logits, so they are
    inverted here (exactly: a stored 0 or 1 becomes -inf / +inf, whose sigmoid is that 0 or 1 again);
  * metadata the GGUF lacks is a constant of the architecture (max_forget 0.1, activation_clamp 16, householder count from the key
    projection's rows): CONSTANTS below, checked against the MXFP4 pack by tools/mistral5_gguf_check.py.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ggufq  # noqa: E402
from gguf_reader import GGUFFile  # noqa: E402

CONSTANTS = {"max_forget": 0.1, "activation_clamp": 16.0, "nextn_depth": 3}

_BLOCK = ggufq.GGML_QUANT_SIZES


def _logit(p: torch.Tensor) -> torch.Tensor:
    return torch.log(p) - torch.log1p(-p)


class GgufWeights:
    def __init__(self, path: str):
        self.g = GGUFFile(path)
        self.T = {t.name: t for t in self.g.tensors}
        self.map = np.memmap(self.g.path, dtype=np.uint8, mode="r")
        self._build_layout()

    # ---------------------------------------------------------------------------------------------- raw tensors
    def _bytes(self, t, lo: int = 0, hi: int | None = None) -> np.ndarray:
        n = t.expected_bytes()
        hi = n if hi is None else hi
        return np.asarray(self.map[self.g.data_start + t.offset + lo:self.g.data_start + t.offset + hi])

    def _dq(self, name: str, row0: int = 0, rows: int | None = None) -> torch.Tensor:
        """Rows [row0, row0 + rows) of a 2-D (or the first 2 dims of a 3-D) tensor as float32 [rows, ne0]."""
        t = self.T[name]
        qt = ggufq.GGMLQuantizationType(t.type_id)
        bs, ts = _BLOCK[qt]
        ne0 = t.shape[0]
        row_bytes = ne0 // bs * ts
        total = t.elements // ne0
        rows = total - row0 if rows is None else rows
        b = self._bytes(t, row0 * row_bytes, (row0 + rows) * row_bytes).reshape(rows, row_bytes)
        return torch.from_numpy(np.ascontiguousarray(ggufq.dequantize(b, qt), dtype=np.float32).reshape(rows, ne0))

    def _vec(self, name: str) -> torch.Tensor:
        return self._dq(name).reshape(-1)

    # ---------------------------------------------------------------------------------------------- layout
    def _build_layout(self) -> None:
        kv = self.g.metadata
        A = "nemochonk."
        self.names: dict[str, callable] = {}
        pattern = ""
        self.moe_block: list[int] = []   # moe layer index -> GGUF block
        sub = 0
        nb = kv[A + "block_count"]
        H = kv[A + "embedding_length"]
        gh = kv[A + "ssm.group_count"]
        gk = kv[A + "ssm.state_size"]
        gv = kv[A + "ssm.inner_size"] // gh
        n_kproj = self.T["blk.0.attn_k.weight"].shape[1]
        gn = n_kproj // (gh * gk)

        def reg(name, fn):
            self.names[name] = fn

        def ports(b, kind, gb, mix):
            reg(f"{b}{kind}_read", lambda: _logit(self._vec(f"blk.{gb}.hc_{mix}_read.weight")))
            reg(f"{b}{kind}_write", lambda: _logit(self._vec(f"blk.{gb}.hc_{mix}_write.weight") / 2.0))
            reg(f"{b}{kind}_retain", lambda: -_logit((1.0 - self._vec(f"blk.{gb}.hc_{mix}_mix.weight")[[0, 4, 8]]) /
                                                     CONSTANTS["max_forget"]))

        def steps_first_to_heads(x, d):
            """Rows [step, head, d] (the GGUF's) -> [head, step, d] (the pack's)."""
            return x.reshape(gn, gh, d, -1).permute(1, 0, 2, 3).reshape(gh * gn * d, -1)

        def gdp_in(p):
            def f():
                q, k, v, gate = (self._dq(p + f"attn_{n}.weight") for n in ("q", "k", "v", "gate"))
                return torch.cat([q, steps_first_to_heads(k, gk), steps_first_to_heads(v, gv), gate], 0)
            return f

        def gdp_ab(p):
            def f():
                a, beta = self._dq(p + "ssm_alpha.weight"), self._dq(p + "ssm_beta.weight")
                return torch.cat([a, steps_first_to_heads(beta, 1)], 0)
            return f

        def gdp_conv(p):
            def f():
                c = self._dq(p + "ssm_conv1d.weight")   # [channels, K]
                nq, nk = gh * gk, gh * gn * gk
                return torch.cat([c[:nq], steps_first_to_heads(c[nq:nq + nk], gk), steps_first_to_heads(c[nq + nk:], gv)], 0)
            return f

        def cat(*parts):
            return lambda: torch.cat([p() if callable(p) else p for p in parts], 0)

        def dq(n):
            return lambda: self._dq(n)

        for gb in range(nb):
            p = f"blk.{gb}."
            b = f"blk.{sub}."
            is_gdp = p + "ssm_a.weight" in self.T
            reg(b + "attn_norm", lambda p=p: self._vec(p + "attn_norm.weight"))
            ports(b, "attn", gb, "attn")
            if is_gdp:
                pattern += "M"
                reg(b + "gdp_in", gdp_in(p))
                reg(b + "gdp_ab", gdp_ab(p))
                reg(b + "gdp_conv", gdp_conv(p))
                reg(b + "gdp_a_log", lambda p=p: torch.log(-self._vec(p + "ssm_a.weight")))
                reg(b + "gdp_dt_bias", lambda p=p: self._vec(p + "ssm_dt.bias"))
                reg(b + "gdp_norm", lambda p=p: self._vec(p + "ssm_norm.weight"))
                reg(b + "gdp_out", dq(p + "attn_output.weight"))
            else:
                pattern += "*"
                reg(b + "attn_qkv", cat(dq(p + "attn_q.weight"), dq(p + "attn_k.weight"), dq(p + "attn_v.weight")))
                reg(b + "attn_out", dq(p + "attn_output.weight"))
                reg(b + "idx_q", dq(p + "indexer.attn_q_b.weight"))
                n_pad = 16 - kv[A + "attention.indexer.head_count"]   # the pack pads the weights projection to 16 rows
                reg(b + "idx_kw", cat(dq(p + "indexer.attn_k.weight"), dq(p + "indexer.proj.weight"),
                                      lambda n_pad=n_pad: torch.zeros(n_pad, H)))
                for n_, g_ in (("idx_q_norm", "q_norm"), ("idx_k_norm", "k_norm")):
                    reg(f"{b}{n_}", lambda p=p, g_=g_: self._vec(p + f"indexer.{g_}.weight"))
                    reg(f"{b}{n_}_b", lambda p=p, g_=g_: self._vec(p + f"indexer.{g_}.bias"))
            sub += 1
            if p + "ffn_down_exps.weight" in self.T:
                pattern += "E"
                self.moe_block.append(gb)
                reg(b + "moe_norm", lambda p=p: self._vec(p + "ffn_pre_exp_norm.weight"))
                reg(b + "moe_read", lambda gb=gb: _logit(self._vec(f"blk.{gb}.hc_moe_read.weight")))
                reg(b + "moe_router", dq(p + "ffn_gate_inp.weight"))
                reg(b + "moe_router_bias", lambda p=p: self._vec(p + "exp_probs_b.bias"))
                reg(b + "moe_lat_down", dq(p + "ffn_latent_down.weight"))
                reg(b + "moe_lat_norm", lambda p=p: self._vec(p + "ffn_routed_norm.weight"))
                reg(b + "moe_lat_up", dq(p + "ffn_latent_up.weight"))
                reg(b + "ffn_norm", lambda p=p: self._vec(p + "ffn_norm.weight"))
                ports(b, "ffn", gb, "ffn")
                reg(b + "shexp_up", dq(p + "ffn_up_shexp.weight"))
                reg(b + "shexp_down", dq(p + "ffn_down_shexp.weight"))
                sub += 1
            elif p + "ffn_up.weight" in self.T:
                pattern += "-"
                b = f"blk.{sub}."
                reg(b + "ffn_norm", lambda p=p: self._vec(p + "ffn_norm.weight"))
                ports(b, "ffn", gb, "ffn")
                reg(b + "ffn_up", dq(p + "ffn_up.weight"))
                reg(b + "ffn_down", dq(p + "ffn_down.weight"))
                sub += 1
        reg("readout", lambda: _logit(self._vec("hc_head_read.weight")))
        reg("output_norm", lambda: self._vec("output_norm.weight"))
        reg("output", dq("output.weight"))

        self.pattern = pattern
        self.kv = {
            "mistral5.layer_pattern": pattern,
            "mistral5.embedding_length": H,
            "mistral5.attention.layer_norm_rms_epsilon": kv[A + "attention.layer_norm_rms_epsilon"],
            "mistral5.attention.head_count": kv[A + "attention.head_count"],
            "mistral5.attention.key_length": kv[A + "attention.key_length"],
            "mistral5.attention.indexer.head_count": kv[A + "attention.indexer.head_count"],
            "mistral5.attention.indexer.key_length": kv[A + "attention.indexer.key_length"],
            "mistral5.attention.indexer.top_k": kv[A + "attention.indexer.top_k"],
            "mistral5.attention.indexer.layer_norm_epsilon": kv[A + "attention.layer_norm_epsilon"],
            "mistral5.gdp.head_count": gh,
            "mistral5.gdp.key_length": gk,
            "mistral5.gdp.value_length": gv,
            "mistral5.gdp.householder_count": gn,
            "mistral5.gdp.conv_kernel": kv[A + "ssm.conv_kernel"],
            "mistral5.residual.stream_count": kv[A + "hyper_connection.count"],
            "mistral5.residual.max_forget": CONSTANTS["max_forget"],
            "mistral5.expert_count": kv[A + "expert_count"],
            "mistral5.expert_used_count": kv[A + "expert_used_count"],
            "mistral5.expert_feed_forward_length": 4096,
            "mistral5.expert_latent_length": kv[A + "moe_latent_size"],
            "mistral5.expert_weights_scale": kv[A + "expert_weights_scale"],
            "mistral5.activation_clamp": CONSTANTS["activation_clamp"],
            "mistral5.vocab_size": kv[A + "vocab_size"],
            "mistral5.nextn_depth": CONSTANTS["nextn_depth"],
        }

    # ---------------------------------------------------------------------------------------------- the PackWeights interface
    def has(self, name: str) -> bool:
        return name in self.names

    def get(self, name: str) -> torch.Tensor:
        return self.names[name]()

    def embed_rows(self, ids) -> torch.Tensor:
        return torch.cat([self._dq("token_embd.weight", int(i), 1) for i in ids], 0)

    def expert(self, layer: int, e: int, latent: int, ff: int):
        """Expert e of MoE layer `layer`: up [ff, latent] and down [latent, ff] as float32."""
        gb = self.moe_block[layer]
        out = []
        for part, rows in (("up", ff), ("down", latent)):
            t = self.T[f"blk.{gb}.ffn_{part}_exps.weight"]
            qt = ggufq.GGMLQuantizationType(t.type_id)
            bs, ts = _BLOCK[qt]
            row_bytes = t.shape[0] // bs * ts
            lo = e * rows * row_bytes
            b = self._bytes(t, lo, lo + rows * row_bytes).reshape(rows, row_bytes)
            out.append(torch.from_numpy(np.ascontiguousarray(ggufq.dequantize(b, qt), dtype=np.float32).reshape(rows, t.shape[0])))
        return out[0], out[1]


class GgufTokenizer:
    """Byte-level BPE from the GGUF's tokens and merges (gpt2 model, tekken pre-tokenizer approximated by a regex split).
    Enough to turn a test prompt into ids and ids back into text; the engine's own tokenizer is the one to trust for serving."""

    def __init__(self, g: GGUFFile):
        import re
        m = g.metadata
        self.tokens = m["tokenizer.ggml.tokens"]
        self.ids = {t: i for i, t in enumerate(self.tokens)}
        self.rank = {tuple(x.split(" ", 1)): i for i, x in enumerate(m.get("tokenizer.ggml.merges", []))}
        self.bos = m.get("tokenizer.ggml.bos_token_id", 1)
        self.special = sorted((t for t in self.tokens[:1000] if t.startswith("[") and t.endswith("]") or t in ("<s>", "</s>")),
                              key=len, reverse=True)
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs, n = bs[:], 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.split = re.compile(r" ?[^\W\d_]+| ?\d| ?[^\s\w]+|\s+(?!\S)|\s+")
        self.special_re = re.compile("(" + "|".join(re.escape(t) for t in self.special) + ")")

    def _bpe(self, piece: str) -> list[str]:
        parts = list(piece)
        while len(parts) > 1:
            pairs = [(self.rank.get((parts[i], parts[i + 1]), 1 << 60), i) for i in range(len(parts) - 1)]
            r, i = min(pairs)
            if r == 1 << 60:
                break
            parts[i:i + 2] = [parts[i] + parts[i + 1]]
        return parts

    def encode(self, text: str, bos: bool = True) -> list[int]:
        out = [self.bos] if bos else []
        for chunk in self.special_re.split(text):
            if chunk in self.ids and chunk in self.special:
                out.append(self.ids[chunk])
                continue
            for w in self.split.findall(chunk):
                out += [self.ids[p] for p in self._bpe("".join(self.b2u[b] for b in w.encode("utf-8")))]
        return out

    def decode(self, ids) -> str:
        raw = bytearray()
        for i in ids:
            t = self.tokens[i]
            if t in self.special or i < 3:
                raw += t.encode("utf-8")
            else:
                raw += bytes(self.u2b.get(c, ord("?")) for c in t)
        return raw.decode("utf-8", "replace")
