"""A request's bookkeeping on the status page: its start, the engine passes it counts and the settling at its end."""
from __future__ import annotations

import threading
import time

from serve.service_core import done_line, prompt_tokens_seen, request_timings


_COUNTER_GROUPS = (("drafts_offered", "drafts_accepted"), ("hits", "lookups"), ("offloaded",), ("file_reads",))


# what the engine samples with for a key the GEN line does not carry (src/program/serve/request_parse.cpp)
ENGINE_SAMPLING = {"temperature": 0.0, "top_p": 1.0, "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0,
                   "frequency_penalty": 0.0, "presence_penalty": 0.0}
# echoed only when set: the engine has no fixed value for them
OPTIONAL_SAMPLING = ("penalty_last_n", "seed", "thinking_temperature")


def engine_settings(info: dict) -> dict:
    """drafting, draft_max, lookup, kv_k and kv_v from the engine's own INFO words; what it does not say is left out."""
    out = {}
    spec = info.get("spec")
    if isinstance(spec, int):
        if spec < 2:                                    # windows of one row: no speculation
            out["drafting"] = "off"
        else:
            out["draft_max"] = str(spec - 1)            # a window is the last accepted token plus spec-1 drafts
            if info.get("drafter") not in (None, "", "none"):
                out["drafting"] = str(info["drafter"])
    if isinstance(info.get("lookup"), int):
        out["lookup"] = info["lookup"]
    if info.get("kv"):                                  # one format names both halves (k8v4: int8 K, 4-bit V)
        out["kv_k"] = out["kv_v"] = str(info["kv"])
    return out


def engine_experts(info: dict, rates: dict | None) -> dict | None:
    """`basalt_effective`'s `experts`: where the routed experts live, from the engine's start-up INFO words, and how this
    request's lookups went (`rates`); None for a model that routes none."""
    total = info.get("spill_total")          # every routed (layer, expert) pair, wherever it lives
    if not isinstance(total, int) or total <= 0:
        return None
    out = {"total": total}
    slots, ram, ssd = info.get("expert_slots"), info.get("ram_experts_mib"), info.get("spill_experts")
    if isinstance(slots, int):
        out["vram_slots"] = slots
        out["vram_pct"] = round(100.0 * min(slots, total) / total, 2)
    if isinstance(ram, int):
        out["ram_gib"] = round(ram / 1024, 1)
    if isinstance(ssd, int):                 # held by the file alone
        out["ssd"] = ssd
        out["ssd_gib"] = round((info.get("spill_bytes") or 0) / 2 ** 30, 1)
    out.update({k: v for k, v in (rates or {}).items() if v is not None})
    return out


class ServiceFinish:
    """Service's request accounting: what a request writes to the status, the totals, the history and the log."""

    def effective_settings(self, req, sampling, *, max_new, prompt_tokens, completion_tokens, thinking,
                           reasoning_tokens=0, budget_asked=None, budget_armed=None) -> dict:
        """`basalt_effective`: what a request ran with. `req` is what the client sent, `sampling` the same with the
        server's defaults merged in."""
        req, s = req or {}, sampling or {}
        used = {k: default if s.get(k) is None else s[k] for k, default in ENGINE_SAMPLING.items()}
        used.update({k: s[k] for k in OPTIONAL_SAMPLING if s.get(k) is not None})
        asked_cap = next((req[k] for k in ("max_completion_tokens", "max_tokens", "max_output_tokens")
                          if req.get(k) is not None), None)
        if not budget_armed:
            source = None
        elif budget_armed != budget_asked:
            source = "answer_room"
        else:
            source = "request" if self.reasoning_budget(req, use_default=False) else "server"
        effort = getattr(self.request_ctx, "effort", None)
        out = {"sampling": used, "max_tokens": max_new, "max_tokens_requested": asked_cap,
               "thinking": bool(thinking), "reasoning_budget": budget_armed or None,
               "reasoning_budget_requested": budget_asked, "reasoning_budget_source": source,
               "reasoning_effort": "none" if not thinking else effort if effort is not None else "model default",
               "reasoning_tokens": reasoning_tokens, "answer_tokens": completion_tokens - reasoning_tokens,
               "prompt_tokens": prompt_tokens,
               "context": self.engine.max_context or getattr(self.engine, "known_ctx", 0),
               "answer_room": self.answer_room, "fit_max_tokens": self.fit_max_tokens,
               **engine_settings(getattr(self.engine, "info", None) or {})}
        experts = engine_experts(getattr(self.engine, "info", None) or {}, getattr(self.request_ctx, "expert_rates", None))
        if experts:
            out["experts"] = experts
        defaulted = sorted(k for k in self.sampling_defaults
                           if (k in ENGINE_SAMPLING or k in OPTIONAL_SAMPLING) and req.get(k) is None and s.get(k) is not None)
        if defaulted:
            out["defaulted"] = defaulted
        return out

    def _start_request(self, st, rate, par, wait_key, path, ids, max_new) -> None:
        """The request leaves the queue and the engine starts reading its prompt."""
        self.request_ctx.expert_rates = None     # (a connection's thread serves several requests)
        with self.status_lock:
            self.status["queued"] -= 1
            self.waiting.pop(id(wait_key), None)
            st.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids),
                      generated=0, started=time.time(), first_token=None, tool=None, tail="",
                      path=path, prompt_ms=None, decode_ms=None, decoded=None, passes=None, windows=None,
                      window_tokens=None, pass_counts={},
                      max_tokens=max_new, slot=None, reused=None, thread=threading.get_ident(),
                      api="anthropic" if path == "/v1/messages" else "openai",
                      model=getattr(self.request_ctx, "model", None) or self.model)
            if par:
                self.live_reqs[id(st)] = (st, rate)
                self.status.update(st)
            self.last_request_at = time.time()
            rate.clear()                    # drop the previous request's samples

    def _count_pass(self, st, run_last, pass_last0, pass_tokens):
        """Count this pass once after draining its generator, including a soft stop or disconnect."""
        with self.status_lock:
            st["run_windows"] = st["run_tokens"] = 0
            if not isinstance(run_last, dict) or run_last is pass_last0:
                return  # no new DONE
            # A partial numerator or denominator would give a misleading rate.
            # Keep a group unknown once any completed pass omits one of its counters.
            totals = st["pass_counts"]
            # Older engines report file reads against lookups alone. Don't mix the two denominators.
            if totals and (totals["offloaded"] is None) != (run_last.get("offloaded") is None):
                totals["file_reads"] = None
            for group in _COUNTER_GROUPS:
                complete = all(totals.get(key, 0) is not None and run_last.get(key) is not None for key in group)
                for key in group:
                    totals[key] = totals.get(key, 0) + run_last[key] if complete else None
            if run_last.get("windows"):
                # the pass's windows as the engine counted them over all its runs (solo and slot)
                st["windows"] = (st.get("windows") or 0) + run_last["windows"]
                st["window_tokens"] = (st.get("window_tokens") or 0) + pass_tokens
            if run_last.get("decode_ms") is not None:
                # a request that took several passes (a thinking budget closed, answer now) decoded in all
                # of them: its rate is every pass's tokens over every pass's time, not the last pass's
                st["decode_ms"] = (st.get("decode_ms") or 0.0) + float(run_last["decode_ms"])
                st["decoded"] = (st.get("decoded") or 0) + int(run_last.get("generated") or 0)
                st["passes"] = (st.get("passes") or 0) + 1

    def _settle_request(self, st, par, path, *, ids, n, finish, cancel, before, reused0, prompt_ms0,
                        arrived, admitted, kv_refused, cut_thinking, raw_ids):
        """Settle status and history under the fifo, before the next request sets its own; the request's timings (None
        when no DONE line arrived). `cut_thinking`: the cap ended the reply inside the thinking; `raw_ids`: the
        generated ids to print (--debug), else None."""
        timings = None
        with self.status_lock:
            if st.get("busy"):
                # Only a new DONE populates pass_counts. Leave the engine's own last pass intact.
                last = dict(getattr(self.engine, "last", None) or {}) if st["pass_counts"] else {}
                last.update(st["pass_counts"])
                if (st.get("passes") or 0) > 1 and last.get("decode_ms") is not None:
                    last["decode_ms"], last["generated"] = st["decode_ms"], st["decoded"]
                timings = self._finish_request(
                    st, path, ids=ids, n=n, finish=finish, cancel=cancel, last=last, before=before,
                    reused0=reused0, prompt_ms0=prompt_ms0, arrived=arrived,
                    admitted=admitted, kv_refused=kv_refused,
                )
                if cut_thinking:
                    print("[server] warning: max tokens reached while thinking, no answer "
                          "(set reasoning_budget_tokens, or start with --reasoning-budget-tokens)",
                          flush=True)
                if raw_ids:
                    print(f"[server] raw: {self.tok.decode(raw_ids)!r}", flush=True)
            st["busy"] = False
            st.pop("tail", None)                     # drop the tail once done
            st.pop("tool", None)
            if par:
                self.live_reqs.pop(id(st), None)
                if self.live_reqs:              # the newest request still running
                    self.status.update(list(self.live_reqs.values())[-1][0])
                else:
                    self.status.update(busy=False)
                    self.status.pop("tail", None)
                    self.status.pop("tool", None)
        return timings

    def _finish_request(self, st, path, *, ids, n, finish, cancel, last, before, reused0, prompt_ms0,
                        arrived: float, admitted: float | None = None, kv_refused: str | None = None):
        """Settle a finished request before the next one sets its status. Call with status_lock held. `admitted`: when
        the engine began reading its prompt (None: it never did); `kv_refused`: "admit" or "grow" when the KV pool had
        no room for it. An "admit" refusal never read its prompt, so it has no queue time."""
        if reused0 is not None and last.get("reused") is not None:
            last["reused"] = reused0
            if prompt_ms0 is not None:
                last["prompt_ms"] = prompt_ms0
        started = st.get("started", time.time())
        hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
        # experts read over PCIe or computed elsewhere are not in the hit rate's lookups
        routed = last["lookups"] + (last.get("offloaded") or 0) if last.get("lookups") is not None else 0
        pcie_share = round(last["offloaded"] / routed, 3) if last.get("offloaded") is not None and routed else None
        ssd_share = round(last["file_reads"] / routed, 3) if last.get("file_reads") and routed else None
        self.request_ctx.expert_rates = {"hit_rate": hit_rate, "pcie_share": pcie_share, "ssd_share": ssd_share}
        seen = prompt_tokens_seen(len(ids), last)   # less than len(ids) when cancelled mid-read
        account = self.accounting
        account.requests_done += 1
        for key, add in (("prompt", seen), ("reused", last.get("reused") or 0), ("written", n),
                         ("prompt_ms", last.get("prompt_ms") or 0.0), ("decode_ms", last.get("decode_ms") or 0.0)):
            account.totals[key] += add
        account._save_totals()
        if st.get("slot") is not None:
            self.slot_last[st["slot"]] = {"ctx": seen + n, "offered": last.get("drafts_offered"),
                                          "accepted": last.get("drafts_accepted"), "at": time.time()}
        ft = st.get("first_token")
        ttft = ft - st["started"] if ft and st.get("started") else None
        now_done = time.time()
        account.prom.record(
            finish=finish,
            ttft_s=(ft - arrived) if ft else None,
            duration_s=now_done - arrived,
            decode_ms=last.get("decode_ms"), output_tokens=n,
            drafts_offered=last.get("drafts_offered"), drafts_accepted=last.get("drafts_accepted"),
            queue_s=admitted - arrived if admitted is not None and kv_refused != "admit" else None,
            kv_refused=kv_refused,
        )
        windows, window_tokens = st.get("windows") or 0, st.get("window_tokens") or 0
        dl = window_tokens / windows if windows else None
        self.history.append({
            **({"gpu": self.pool_gpu} if self.pool_gpu is not None else {}),
            "id": f"r_{account.requests_done:04d}", "path": path, "slot": self._slot_of(st),
            "time": started, "duration_s": round(now_done - started, 1), "finish": finish,
            "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": n,
            "prompt_ms": last.get("prompt_ms"),
            "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
            if n and last.get("generated") and last.get("decode_ms") else None,
            "hit_rate": hit_rate, "pcie_share": pcie_share, "ssd_share": ssd_share,
            "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
            "ttft_s": round(ttft, 2) if ttft is not None else None,
            "draft_len": round(dl, 2) if dl is not None else None})
        self._note_best(self.history[-1])
        timings = None
        fresh = getattr(self.engine, "last", None)
        if fresh is not None and fresh is not before:      # a DONE line arrived for this request
            timings = request_timings(seen, n, last, windows=windows, window_tokens=window_tokens)
            self.last_timings = dict(timings, at=int(time.time())) if timings else None
        self.last_request_at = time.time()
        now = time.time()
        rate = n / max(1e-6, now - ft) if ft else 0.0
        print(done_line(self._slot_of(st), seen, n, finish, cancel.is_set(), timings, ttft, rate,
                        dl, hit_rate, pcie_share, ssd_share), flush=True)
        return timings
