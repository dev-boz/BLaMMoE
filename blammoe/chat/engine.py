"""Streaming dual-model chat engine for NemoQwen / Qwenotron (live demo of the 30B latent bridge).

Receiver = frozen Nemotron-3-Nano-30B-A3B (writes the reply), donor = frozen Qwen3-30B-A3B, bridge =
a trained activation-space ``LatentDecisionTransformer`` (``blammoe/pilot/latent_translator.py``)
reading the donor's routed-only cumulative MoE outputs (CLAUDE.md rule 8) and injecting them into
the receiver's 23 MoE layers. One generation step is exactly the step of
``live_gen.generate_latent_live`` (tested token-for-token): the donor reads only the longest valid
UTF-8 prefix of what the receiver has emitted (CLAUDE.md rule 7, ``live_gen.strict_utf8_prefix``),
and its features are cached while that prefix tokenizes the same. Around that step the engine adds
read-only telemetry (``blammoe/chat/telemetry.py``) and yields one JSON-serializable event per token.

Modes: ``solo`` (receiver alone), ``mean`` (constant fit-mean donor through the same translator),
``merged`` (live donor injected at the current token), ``persistent`` (live donor injected at every
generated position), ``compare`` (two lanes side by side: ``solo`` and ``merged``/``persistent``).
With ``shadow_donor`` the donor also runs in ``solo``/``mean`` so its experts can be watched; it
then influences nothing (``donor.used = false``).

``MockChatEngine`` streams the same event schema with full-size synthetic telemetry (48 x 128 top-8
donor, 23 x 128 top-6 receiver) for UI work and tests in seconds on CPU. ``build_tiny_engine``
runs the real ``DualModelChatEngine`` on tiny random HF models. ``load_translator_bundle`` /
``build_translator`` load the saved 30B checkpoints (``latent_dt_scale_*_ckpt.pt``,
``latent_dt_all_seeds_ckpt.pt``) with the ``strict=False`` check that only the folded WP4 ridge
buffers ``W_*`` / ``b_*`` (stored separately in ``ridges_moe_cum.pt``) are missing.
"""
from __future__ import annotations

import abc
import contextlib
import hashlib
import math
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import torch

from blammoe.chat.telemetry import BridgeTelemetryCollector, ExpertTelemetryCollector, ExpertUsage
from blammoe.pilot import live_gen

MODES = ("solo", "mean", "merged", "persistent")
ALL_MODES = MODES + ("compare",)
STOP_TOKEN_NAMES = ("</s>", "<|im_end|>", "<|endoftext|>")
DEFAULT_STOP_STRINGS = ("\nUser:", "</s>", "<|im_end|>", "<|endoftext|>")
SYSTEM_PROMPT = "The following is a conversation between a curious user and a helpful, knowledgeable assistant."
QWEN_NAME = "Qwen3-30B-A3B"
NEMOTRON_NAME = "Nemotron-3-Nano-30B-A3B"


class EngineBusy(RuntimeError):
    """A generation is already running on this engine."""


def eos_ids_for(tok: Any) -> set[int]:
    """The receiver's stop tokens: ``eos_token_id`` plus ``</s>``, ``<|im_end|>``, ``<|endoftext|>``
    where the vocabulary really has them. Nemotron-3-Nano-Base's ``eos_token_id`` is ``<|im_end|>``
    (11) but the base model emits ``</s>`` (2); a name missing from the vocabulary maps to the unk
    id, which is not added."""
    ids: set[int] = set()
    if isinstance(getattr(tok, "eos_token_id", None), int) and tok.eos_token_id >= 0:
        ids.add(int(tok.eos_token_id))
    for name in STOP_TOKEN_NAMES:
        i = tok.convert_tokens_to_ids(name)
        if isinstance(i, int) and i >= 0 and tok.convert_ids_to_tokens(i) == name:
            ids.add(int(i))
    return ids


def format_prompt(history: list[tuple[str, str]], message: str, system: str = SYSTEM_PROMPT) -> str:
    """Plain multi-turn transcript for base models: ``User: ...\\nAssistant: ...`` turns ending in
    ``Assistant:`` (generation stops at ``\\nUser:``)."""
    parts = [system.strip(), ""] if system.strip() else []
    for u, a in history:
        parts.append(f"User: {u.strip()}")
        parts.append(f"Assistant: {a.strip()}")
    parts.append(f"User: {message.strip()}")
    parts.append("Assistant:")
    return "\n".join(parts)


class StopStringBuffer:
    """Holds back token events while the text could still be the start of a stop string, so the
    stream never shows text that a stop string later removes. ``push`` returns the events that are
    safe to emit and whether a stop string was hit; the event straddling a stop string is emitted
    with its text cut (``truncated: true``), so the emitted texts concatenate to the final reply."""

    def __init__(self, stops: tuple[str, ...] | list[str]):
        self.stops = [s for s in stops if s]
        self.text = ""
        self.pending: list[dict] = []

    def _full(self) -> str:
        return self.text + "".join(e["text"] for e in self.pending)

    def _emit_until(self, cut: int) -> list[dict]:
        out, pos, keep = [], len(self.text), []
        for i, ev in enumerate(self.pending):
            end = pos + len(ev["text"])
            if end <= cut:
                out.append(ev)
                pos = end
            else:
                keep = self.pending[i:]
                break
        self.pending = keep
        self.text = self.text + "".join(e["text"] for e in out)
        return out

    def push(self, ev: dict) -> tuple[list[dict], bool]:
        self.pending.append(ev)
        full, start = self._full(), len(self.text)
        hit = None
        for s in self.stops:
            i = full.find(s, max(0, start - len(s) + 1))
            if i >= 0 and (hit is None or i < hit):
                hit = i
        if hit is not None:
            out = self._emit_until(hit)
            if self.pending and len(self.text) < hit:  # the event straddling the stop string
                ev0 = dict(self.pending[0])
                ev0["text"] = full[len(self.text):hit]
                ev0["truncated"] = True
                out.append(ev0)
                self.text += ev0["text"]
            self.pending = []
            self.text = full[:hit] if hit >= len(self.text) else self.text
            return out, True
        hold = len(full)
        for s in self.stops:
            for n in range(min(len(s) - 1, len(full)), 0, -1):
                if full.endswith(s[:n]):
                    hold = min(hold, len(full) - n)
                    break
        return self._emit_until(hold), False

    def flush(self) -> list[dict]:
        out, self.pending = self.pending, []
        self.text += "".join(e["text"] for e in out)
        return out


@dataclass
class DonorStats:
    """Fit-split donor statistics the translator was trained with (``latent_dt_all_seeds_ckpt.pt``):
    feature standardization, confidence standardization, and the constant-donor control inputs."""
    h_mu: torch.Tensor | None
    h_rms: torch.Tensor | None
    conf_mu: torch.Tensor | None
    conf_sd: torch.Tensor | None
    H_const: torch.Tensor
    H_const_raw: torch.Tensor | None
    C_const: torch.Tensor | None


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


class ChatEngineBase(abc.ABC):
    """Conversation state, prompt building, stop handling, lanes and cancellation shared by the real
    and mock engines. Subclasses provide ``_lane`` (an endless generator of sampled tokens with
    telemetry), ``_n_tokens`` and the model descriptions."""

    donor_spec: dict[str, Any]
    receiver_spec: dict[str, Any]
    bridge_spec: dict[str, Any]
    eos_ids: set[int]

    def __init__(self, *, system_prompt: str = SYSTEM_PROMPT, stop_strings: tuple[str, ...] = DEFAULT_STOP_STRINGS,
                 max_prompt_tokens: int = 1536, mock: bool = False):
        self.system_prompt = system_prompt
        self.stop_strings = tuple(stop_strings)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.mock = mock
        self.history: list[tuple[str, str]] = []
        self._cancel = threading.Event()
        self._clearing = threading.Event()
        self._lock = threading.Lock()
        self.usage_d = ExpertUsage(self.donor_spec["moe_layers"], self.donor_spec["n_experts"])
        self.usage_r = ExpertUsage(self.receiver_spec["moe_layers"], self.receiver_spec["n_experts"])

    # -- subclass hooks -------------------------------------------------------------------------
    @abc.abstractmethod
    def _lane(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int) -> Iterator[dict]:
        """Endless generator for one lane: per step, the sampled token and its telemetry
        ``{"token_id", "text", "donor", "receiver", "bridge"}``; the lane appends the token to its
        context when resumed (``stream`` decides about stopping)."""

    @abc.abstractmethod
    def _n_tokens(self, text: str) -> int:
        """Receiver tokens in ``text`` (prompt budget)."""

    # -- public API -----------------------------------------------------------------------------
    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def stop(self) -> None:
        """Ask a running generation to end after its current token."""
        self._cancel.set()

    def clear(self, timeout: float = 60.0) -> bool:
        """Forget the conversation and the cumulative expert usage (stops a running generation)."""
        self._clearing.set()
        self._cancel.set()
        try:
            if not self._lock.acquire(timeout=timeout):
                return False
            try:
                self.history.clear()
                self.usage_d.reset()
                self.usage_r.reset()
                self._cancel.clear()
            finally:
                self._lock.release()
            return True
        finally:
            self._clearing.clear()

    def info(self) -> dict[str, Any]:
        return {
            "donor": dict(self.donor_spec), "receiver": dict(self.receiver_spec), "bridge": dict(self.bridge_spec),
            "modes": list(ALL_MODES), "mock": self.mock, "n_turns": len(self.history),
            "stop_strings": list(self.stop_strings), "eos_ids": sorted(self.eos_ids),
        }

    def usage(self) -> dict[str, Any]:
        return {"donor": self.usage_d.to_dict(), "receiver": self.usage_r.to_dict()}

    def build_prompt(self, message: str) -> tuple[str, int]:
        """The prompt for ``message`` after the kept history; drops the oldest turns while it is
        longer than ``max_prompt_tokens`` (receiver tokens). Returns (prompt, turns dropped)."""
        hist = list(self.history)
        dropped = 0
        prompt = format_prompt(hist, message, self.system_prompt)
        while hist and self._n_tokens(prompt) > self.max_prompt_tokens:
            hist.pop(0)
            dropped += 1
            prompt = format_prompt(hist, message, self.system_prompt)
        return prompt, dropped

    def stream(self, message: str, *, mode: str = "merged", temperature: float = 0.7, top_p: float = 0.9,
               max_new_tokens: int = 128, seed: int = 0, compare_b: str = "merged") -> Iterator[dict]:
        """Generate a reply to ``message``: yields ``start``, one ``token`` event per emitted token,
        then ``done`` (reason per lane: ``eos``, ``stop_string``, ``length`` or ``stopped``)."""
        if mode not in ALL_MODES:
            raise ValueError(f"unknown mode {mode!r}; known: {ALL_MODES}")
        if mode == "compare" and compare_b not in ("merged", "persistent"):
            raise ValueError(f"compare_b must be 'merged' or 'persistent', not {compare_b!r}")
        if not message.strip():
            raise ValueError("empty message")
        max_new_tokens = max(1, int(max_new_tokens))
        if self._clearing.is_set() or not self._lock.acquire(blocking=False):
            raise EngineBusy("a generation or clear is already running")
        self._cancel.clear()
        if self._clearing.is_set():
            self._lock.release()
            raise EngineBusy("engine is clearing")
        lanes = [("a", "solo"), ("b", compare_b)] if mode == "compare" else [("main", mode)]
        gens: dict[str, Iterator[dict]] = {}
        t_start = time.perf_counter()
        try:
            prompt, dropped = self.build_prompt(message)
            yield {"type": "start", "mode": mode, "lanes": {n: m for n, m in lanes}, "prompt_chars": len(prompt),
                   "turns_dropped": dropped, "temperature": temperature, "top_p": top_p,
                   "max_new_tokens": max_new_tokens, "seed": seed}
            gens = {n: self._lane(prompt, m, float(temperature), float(top_p), int(seed)) for n, m in lanes}
            bufs = {n: StopStringBuffer(self.stop_strings) for n, _ in lanes}
            steps = {n: 0 for n, _ in lanes}
            reason: dict[str, str] = {}
            gate_sum, gate_n, n_emitted = 0.0, 0, 0
            while len(reason) < len(lanes):
                for name, lmode in lanes:
                    if name in reason:
                        continue
                    if self._cancel.is_set():
                        reason[name] = "stopped"
                        out = bufs[name].flush()
                    else:
                        t0 = time.perf_counter()
                        raw = next(gens[name])
                        ms = (time.perf_counter() - t0) * 1000.0
                        if raw["token_id"] in self.eos_ids:
                            reason[name] = "eos"
                            out = bufs[name].flush()
                        else:
                            ev = {"type": "token", "lane": name, "step": steps[name], "token_id": raw["token_id"],
                                  "text": raw["text"], "mode": lmode, "ms": round(ms, 2),
                                  "donor": raw.get("donor"), "receiver": raw.get("receiver"),
                                  "bridge": raw.get("bridge")}
                            steps[name] += 1
                            out, hit = bufs[name].push(ev)
                            if hit:
                                reason[name] = "stop_string"
                            elif steps[name] >= max_new_tokens:
                                reason[name] = "length"
                                out += bufs[name].flush()
                    for ev in out:
                        self._account(ev)
                        if ev.get("bridge"):
                            gate_sum += ev["bridge"]["mean_gate"]
                            gate_n += 1
                        n_emitted += 1
                        yield ev
            fused = lanes[-1][0]
            reply = bufs[fused].text.strip()
            if reply:
                self.history.append((message.strip(), reply))
            elapsed = time.perf_counter() - t_start
            yield {"type": "done", "lanes": {n: {"mode": m, "text": bufs[n].text, "reason": reason[n],
                                                 "n_tokens": steps[n]} for n, m in lanes},
                   "elapsed_s": round(elapsed, 3), "tok_per_s": round(n_emitted / max(elapsed, 1e-9), 3),
                   "mean_gate": round(gate_sum / gate_n, 4) if gate_n else None, "n_turns": len(self.history)}
        finally:
            for g in gens.values():
                g.close()
            self._cancel.clear()
            self._lock.release()

    def _account(self, ev: dict) -> None:
        """Cumulative usage: receiver routing per emitted token; donor routing per fresh donor
        forward (a cached donor step repeats the same routing and is not counted twice)."""
        rec = ev.get("receiver")
        if rec and rec.get("layers"):
            self.usage_r.add(rec["layers"])
            rec.setdefault("summary", {})["cum_top"] = self.usage_r.top(8)
        don = ev.get("donor")
        if don and don.get("layers"):
            if don.get("prefix_changed"):
                self.usage_d.add(don["layers"])
            don.setdefault("summary", {})["cum_top"] = self.usage_d.top(8)


def _layers_json(layers: dict[int, dict[str, list]]) -> dict[str, dict[str, list]]:
    return {str(k): v for k, v in layers.items()}


class DualModelChatEngine(ChatEngineBase):
    """The live engine on two ``HFStack`` s (``blammoe/models/hf_pair.py``) and a latent translator.

    ``receiver`` / ``donor``: frozen stacks (any devices; each forward runs under its own
    ``torch.cuda.device`` context inside ``live_gen``). ``tok_r`` / ``tok_d``: their tokenizers;
    ``spell_r``: bytes per receiver token id (``vocab_bridge.vocab_bytes``). ``translator``:
    begin_pass / step_layer translator (``LatentDecisionTransformer``), or None for solo only."""

    def __init__(self, receiver: Any, donor: Any, tok_r: Any, tok_d: Any, spell_r: list[bytes], translator: Any,
                 donor_layers: list[int], stats: DonorStats | None, *, arm: str = "latent_dt",
                 receiver_name: str = NEMOTRON_NAME, donor_name: str = QWEN_NAME, eos_ids: set[int] | None = None,
                 shadow_donor: bool = True, **kw: Any):
        self.receiver, self.donor, self.tok_r, self.tok_d, self.spell_r = receiver, donor, tok_r, tok_d, spell_r
        self.translator, self.donor_layers, self.stats = translator, list(donor_layers), stats
        self.shadow_donor = shadow_donor and donor is not None
        self.eos_ids = set(eos_ids) if eos_ids is not None else eos_ids_for(tok_r)
        self.use_conf = translator is not None and getattr(translator, "conf_dim", 0) > 0
        self.receiver_spec = {"model": receiver_name, "kind": receiver.kind, "moe_layers": sorted(receiver.moe),
                              "n_blocks": receiver.n_blocks, "n_experts": receiver.n_experts, "top_k": receiver.top_k}
        self.donor_spec = ({"model": donor_name, "kind": donor.kind, "moe_layers": sorted(donor.moe),
                            "n_blocks": donor.n_blocks, "n_experts": donor.n_experts, "top_k": donor.top_k}
                           if donor is not None else
                           {"model": donor_name, "kind": "none", "moe_layers": [], "n_blocks": 0, "n_experts": 0, "top_k": 0})
        self.bridge_spec = {"arm": arm, "layers": list(getattr(translator, "layers", [])),
                            "donor_layers": self.donor_layers, "n_slots": len(self.donor_layers),
                            "translator": type(translator).__name__ if translator is not None else None,
                            "n_params": (sum(p.numel() for p in translator.parameters()) if translator is not None else 0)}
        self.arm = arm
        super().__init__(**kw)

    def _n_tokens(self, text: str) -> int:
        return len(self.tok_r.encode(text, add_special_tokens=False))

    @torch.no_grad()
    def _donor_forward(self, q_ids: list[int]) -> dict[str, Any]:
        """One causal donor forward on ``q_ids`` (rule 7 prefix) with routing telemetry; the
        translator inputs are formed exactly as in ``live_gen.generate_latent_live``."""
        st = self.stats
        with ExpertTelemetryCollector(self.donor) as col:
            H_raw, c_raw = live_gen.donor_live_features(self.donor, q_ids, self.donor_layers, family="moe_cum",
                                                        return_conf=True)
        if self.use_conf:
            C = ((c_raw.cpu() - st.conf_mu) / st.conf_sd) if (st.conf_mu is not None and st.conf_sd is not None) \
                else c_raw.cpu()
        else:
            C = None
        Hr = H_raw.cpu().to(torch.bfloat16)
        H = ((H_raw.cpu().float() - st.h_mu) / st.h_rms) if (st is not None and st.h_mu is not None and st.h_rms is not None) \
            else H_raw.cpu().float()
        layers = col.layers()
        cr = c_raw.reshape(-1).tolist()
        return {"H": H, "Hr": Hr, "C": C, "layers": layers, "summary": col.summary(layers),
                "conf": {"entropy_bits": _r(cr[0]), "max_prob": _r(cr[1]), "margin": _r(cr[2])}}

    @torch.no_grad()
    def _lane(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int) -> Iterator[dict]:
        if mode not in MODES:
            raise ValueError(f"unknown lane mode {mode!r}")
        tr = self.translator
        if mode != "solo" and (tr is None or self.stats is None):
            raise ValueError(f"mode {mode!r} needs a translator and donor stats")
        if mode in ("merged", "persistent") and self.donor is None:
            raise ValueError(f"mode {mode!r} needs a donor")
        st = self.stats
        r_ids = self.tok_r.encode(prompt, add_special_tokens=False)
        if not r_ids:
            raise ValueError("empty prompt tokenization")
        buf = b"".join(self.spell_r[t] for t in r_ids)
        n0 = len(buf)
        needs_raw = st is not None and st.H_const_raw is not None
        gen = torch.Generator().manual_seed(seed)
        hist_H: dict[int, torch.Tensor] = {}
        hist_Hr: dict[int, torch.Tensor] = {}
        hist_C: dict[int, torch.Tensor | None] = {}
        last_q: list[int] | None = None
        last: dict[str, Any] | None = None
        shown = ""
        run_donor = mode in ("merged", "persistent") or self.shadow_donor
        while True:
            cur = len(r_ids) - 1
            donor_ev, changed, d = None, False, None
            if run_donor:
                prefix = live_gen.strict_utf8_prefix(buf)  # rule 7: complete UTF-8 chars only
                q_ids = self.tok_d.encode(prefix, add_special_tokens=False)
                if q_ids and q_ids == last_q and last is not None:
                    d = last
                elif q_ids:
                    d = self._donor_forward(q_ids)
                    last_q, last, changed = q_ids, d, True
                donor_ev = {"model": self.donor_spec["model"], "n_experts": self.donor_spec["n_experts"],
                            "top_k": self.donor_spec["top_k"], "layers": _layers_json(d["layers"]) if d else {},
                            "donor_layers": self.donor_layers, "conf": d["conf"] if d else None,
                            "summary": dict(d["summary"]) if d else {}, "prefix_changed": changed,
                            "prefix_chars": len(prefix), "used": mode in ("merged", "persistent")}
            kw: dict[str, Any] = {}
            if mode == "mean":
                kw = {"translator": tr, "donor_H_by_pos": {cur: st.H_const},
                      "donor_H_raw_by_pos": {cur: st.H_const_raw} if needs_raw else None,
                      "conf_by_pos": {cur: st.C_const} if self.use_conf else None}
            elif mode in ("merged", "persistent"):
                if d is None:  # no complete donor token yet: the constant donor, as live_gen does
                    H_cur, Hr_cur, C_cur = st.H_const, st.H_const_raw, (st.C_const if self.use_conf else None)
                else:
                    H_cur, Hr_cur, C_cur = d["H"], d["Hr"], d["C"]
                hist_H[cur] = H_cur
                if needs_raw:
                    hist_Hr[cur] = Hr_cur
                hist_C[cur] = C_cur
                if mode == "merged":
                    kw = {"translator": tr, "donor_H_by_pos": {cur: H_cur},
                          "donor_H_raw_by_pos": {cur: Hr_cur} if needs_raw else None,
                          "conf_by_pos": {cur: C_cur} if self.use_conf else None}
                else:
                    kw = {"translator": tr, "donor_H_by_pos": hist_H, "donor_H_raw_by_pos": hist_Hr if needs_raw else None,
                          "conf_by_pos": hist_C if self.use_conf else None}
            bridge_cm = BridgeTelemetryCollector(tr) if (mode != "solo") else contextlib.nullcontext()
            with ExpertTelemetryCollector(self.receiver) as rcol, bridge_cm as bcol:
                logits, _ = live_gen.receiver_step_latent_logits(self.receiver, r_ids, **kw)
            r_layers = rcol.layers()
            bridge_ev = None
            if bcol is not None:
                g = bcol.gates
                bridge_ev = {"arm": self.arm, "source": {"mean": "const", "merged": "live"}.get(mode, "live_history"),
                             "mean_gate": _r(sum(g.values()) / max(1, len(g))),
                             "gates_by_layer": {str(k): _r(v) for k, v in g.items()},
                             "slot_weights_by_layer": {str(k): [_r(x) for x in v] for k, v in bcol.slots.items()},
                             "slot_layers": self.donor_layers}
            nxt = live_gen._sample_next_token(logits, temperature=temperature, top_p=top_p, gen=gen)
            text_now = live_gen.strict_utf8_prefix(buf[n0:] + self.spell_r[nxt])
            piece = text_now[len(shown):] if text_now.startswith(shown) else text_now
            yield {"token_id": int(nxt), "text": piece, "donor": donor_ev,
                   "receiver": {"model": self.receiver_spec["model"], "n_experts": self.receiver_spec["n_experts"],
                                "top_k": self.receiver_spec["top_k"], "layers": _layers_json(r_layers),
                                "summary": rcol.summary(r_layers)},
                   "bridge": bridge_ev}
            r_ids.append(nxt)
            buf += self.spell_r[nxt]
            shown = text_now


# --------------------------------------------------------------------------------------------
# Mock engine: same events, synthetic full-size telemetry, no torch models.
# --------------------------------------------------------------------------------------------

MOCK_DONOR_LAYERS = [1, 7, 11, 17, 23, 29, 35, 41, 47]  # latent_dt_all_seeds_ckpt.pt donor_layers
MOCK_READER_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
_MOCK_REPLIES = (
    "Drive. The car has to be at the carwash to get washed, so walking 100 m would leave it at home.",
    "Mixture-of-experts layers route each token to a few specialist feed-forward experts, so only a small "
    "slice of the network runs per token.",
    "The latent translator reads Qwen's routed expert outputs and nudges Nemotron's residual stream at each "
    "MoE layer through a learned gate.",
    "Here is a quick sketch:\n\n1. Encode the prompt.\n2. Route every token through the top experts.\n"
    "3. Mix the donor signal in where the gate opens.",
)


class MockChatEngine(ChatEngineBase):
    """Deterministic stand-in with real-sized telemetry (no models). ``replies`` overrides the
    canned answers (the text each lane streams before ``</s>``); ``delay_s`` paces tokens."""

    MOCK_EOS = 2

    def __init__(self, *, delay_s: float = 0.0, replies: tuple[str, ...] | None = None, **kw: Any):
        self.delay_s = float(delay_s)
        self.replies = tuple(replies) if replies else _MOCK_REPLIES
        self.eos_ids = {self.MOCK_EOS}
        self.donor_spec = {"model": QWEN_NAME + " (mock)", "kind": "qwen3_moe", "moe_layers": list(range(48)),
                           "n_blocks": 48, "n_experts": 128, "top_k": 8}
        self.receiver_spec = {"model": NEMOTRON_NAME + " (mock)", "kind": "nemotron_h",
                              "moe_layers": list(MOCK_READER_LAYERS), "n_blocks": 52, "n_experts": 128, "top_k": 6}
        self.bridge_spec = {"arm": "mock_XXS_geom", "layers": list(MOCK_READER_LAYERS),
                            "donor_layers": list(MOCK_DONOR_LAYERS), "n_slots": len(MOCK_DONOR_LAYERS),
                            "translator": "MockLatentDecisionTransformer", "n_params": 28776}
        kw.setdefault("mock", True)
        super().__init__(**kw)

    def _n_tokens(self, text: str) -> int:
        return len(text) // 4 + 1

    @staticmethod
    def _seed(*parts: Any) -> int:
        return int.from_bytes(hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little")

    def _route(self, rng: random.Random, layers: list[int], n_exp: int, k: int, topic: int) -> dict[str, dict]:
        out = {}
        for j, li in enumerate(layers):
            centre = (topic * 37 + j * 11) % n_exp
            ids: list[int] = []
            while len(ids) < k:
                e = int(rng.gauss(centre, n_exp / 10)) % n_exp if rng.random() < 0.75 else rng.randrange(n_exp)
                if e not in ids:
                    ids.append(e)
            w = sorted((rng.random() ** 2 + 0.02 for _ in ids), reverse=True)
            s = sum(w)
            out[str(li)] = {"ids": ids, "weights": [_r(x / s) for x in w], "raw_weights": [_r(x / s) for x in w]}
        return out

    @staticmethod
    def _summary(layers: dict[str, dict]) -> dict[str, Any]:
        counts: dict[int, int] = {}
        ent = []
        for rec in layers.values():
            for e in rec["ids"]:
                counts[e] = counts.get(e, 0) + 1
            ent.append(-sum(p * math.log2(p) for p in rec["weights"] if p > 0))
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        return {"n_active": sum(len(r["ids"]) for r in layers.values()), "n_unique": len(counts),
                "router_entropy_bits": _r(sum(ent) / max(1, len(ent)) + 3.0), "topk_entropy_bits": _r(sum(ent) / max(1, len(ent))),
                "top_ids": [[e, c] for e, c in top]}

    def _lane(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int) -> Iterator[dict]:
        user = prompt.rsplit("User:", 1)[-1]
        pick = self._seed(user, seed) % len(self.replies)
        if self.replies is _MOCK_REPLIES and re.search(r"car ?wash", user, re.I):
            pick = 0
        text = self.replies[pick]
        if mode in ("merged", "persistent") and len(self.replies) == len(_MOCK_REPLIES) and pick == 0:
            text = text.replace("Drive.", "Drive it there.")
        pieces = re.findall(r"\s*\S+|\s+", " " + text)
        step = 0
        prefix_chars = len(prompt)
        while True:
            if self.delay_s:
                time.sleep(self.delay_s)
            rng = random.Random(self._seed(prompt, mode, seed, step))
            if step < len(pieces):
                piece = pieces[step]
                tid = 1000 + self._seed(piece) % 130000
            else:
                piece, tid = "", self.MOCK_EOS
            topic = self._seed(piece.strip().lower()) % 97
            d_layers = self._route(rng, self.donor_spec["moe_layers"], 128, 8, topic)
            r_layers = self._route(rng, self.receiver_spec["moe_layers"], 128, 6, topic + 5)
            changed = step == 0 or not piece.startswith(" ") or rng.random() < 0.85
            ent = 0.3 + 3.5 * rng.random()
            donor = {"model": self.donor_spec["model"], "n_experts": 128, "top_k": 8, "layers": d_layers,
                     "donor_layers": list(MOCK_DONOR_LAYERS),
                     "conf": {"entropy_bits": _r(ent), "max_prob": _r(max(0.05, 1 - ent / 4.5)),
                              "margin": _r(max(0.0, 0.8 - ent / 4.0))},
                     "summary": self._summary(d_layers), "prefix_changed": changed, "prefix_chars": prefix_chars,
                     "used": mode in ("merged", "persistent")}
            bridge = None
            if mode != "solo":
                live = mode != "mean"
                gates, slots = {}, {}
                for j, li in enumerate(MOCK_READER_LAYERS):
                    z = -2.2 + (1.4 * math.sin(step * 0.45 + j * 0.6) + rng.gauss(0, 0.35) if live else 0.25 * math.sin(j))
                    gates[str(li)] = _r(1 / (1 + math.exp(-z)))
                    rel = (j + 0.5) / len(MOCK_READER_LAYERS) * (len(MOCK_DONOR_LAYERS) - 1)
                    sc = [-(k - rel) ** 2 / 3.0 + (rng.gauss(0, 0.6) if live else 0.0) for k in range(len(MOCK_DONOR_LAYERS))]
                    m = max(sc)
                    ex = [math.exp(s - m) for s in sc]
                    slots[str(li)] = [_r(e / sum(ex)) for e in ex]
                bridge = {"arm": self.bridge_spec["arm"], "source": {"mean": "const", "merged": "live"}.get(mode, "live_history"),
                          "mean_gate": _r(sum(gates.values()) / len(gates)), "gates_by_layer": gates,
                          "slot_weights_by_layer": slots, "slot_layers": list(MOCK_DONOR_LAYERS)}
            yield {"token_id": tid, "text": piece, "donor": donor,
                   "receiver": {"model": self.receiver_spec["model"], "n_experts": 128, "top_k": 6, "layers": r_layers,
                                "summary": self._summary(r_layers)},
                   "bridge": bridge}
            prefix_chars += len(piece)
            step += 1


# --------------------------------------------------------------------------------------------
# Checkpoints: the saved 30B LatentDecisionTransformer arms.
# --------------------------------------------------------------------------------------------

ALL_SEEDS_CKPT = "latent_dt_all_seeds_ckpt.pt"
RIDGES = "ridges_moe_cum.pt"
ARM_FILES = {
    "XXS": "latent_dt_scale_low_ckpt.pt", "XXS_reset": "latent_dt_scale_geom3s_ckpt.pt",
    "M_geom": "latent_dt_scale_geom3s_ckpt.pt", "L_geom": "latent_dt_scale_geom3s_ckpt.pt",
    "XS": "latent_dt_scale_low_ckpt.pt", "S": "latent_dt_scale_low_ckpt.pt",
    "M": "latent_dt_scale_low_ckpt.pt", "L": "latent_dt_scale_high_ckpt.pt", "XL": "latent_dt_scale_high_ckpt.pt",
    "XL_const": "latent_dt_scale_high_ckpt.pt", "latent_dt_4L": ALL_SEEDS_CKPT, "latent_dt_4L_reset": ALL_SEEDS_CKPT,
    "latent_dt_4L_const": ALL_SEEDS_CKPT,
}
# n_heads is the one hyper-parameter the state dict cannot show (scripts/pilot_latent_dt_scale.py TIER_SPECS,
# scripts/pilot_latent_dt.py: 4 heads unless listed here)
ARM_HEADS = {"XS": 2, "XL": 8, "XL_const": 8}
ARM_LABELS = {"XXS": "XXS_geom"}


@dataclass
class TranslatorBundle:
    arm: str
    seed: str
    state_dict: dict[str, torch.Tensor]
    spec: dict[str, Any]
    reader_layers: list[int]
    donor_layers: list[int]
    d_reader: int
    d_donor: int
    n_slots: int
    conf_dim: int
    stats: DonorStats
    files: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return ARM_LABELS.get(self.arm, self.arm)


def infer_dt_spec(sd: dict[str, torch.Tensor], arm: str) -> dict[str, Any]:
    """``LatentDecisionTransformer`` hyper-parameters read off a saved state dict's shapes."""
    n_enc = len({k.split(".")[1] for k in sd if k.startswith("donor_enc.")})
    n_dec = len({k.split(".")[1] for k in sd if k.startswith("dec_blocks.")})
    return {
        "d_lat": int(sd["donor_depth_emb"].shape[1]),
        "n_heads": ARM_HEADS.get(arm, 4),
        "n_enc": n_enc,
        "n_dec": n_dec,
        "d_ff": int(sd["donor_enc.0.ffn.w1.weight"].shape[0]),
        "d_recv_proj": int(sd["recv_proj.weight"].shape[0]) if "recv_proj.weight" in sd else 0,
        "geom_only": int(sd["donor_proj.weight"].shape[1]) == 2,
        "reset_vertical": arm.endswith("_reset"),
    }


def load_translator_bundle(ckpt_dir: str | Path, arm: str = "XXS", seed: str | int = "0",
                           ckpt_file: str | None = None) -> TranslatorBundle:
    """Read one trained arm (CPU) from ``ckpt_file`` (default: the file ``ARM_FILES`` lists for
    ``arm``; any ``ckpts_by_seed`` file of the same sweep works, e.g. a new scale tier). Layer lists,
    sizes and fit-split donor statistics come from ``latent_dt_all_seeds_ckpt.pt`` (the scale sweeps
    trained on the same multidomain_v2 fit split)."""
    fname = ckpt_file or ARM_FILES.get(arm)
    if fname is None:
        raise ValueError(f"unknown arm {arm!r}; known: {sorted(ARM_FILES)} (or pass ckpt_file)")
    d = Path(ckpt_dir)
    base = torch.load(d / ALL_SEEDS_CKPT, map_location="cpu", weights_only=False)
    ck = base if fname == ALL_SEEDS_CKPT else torch.load(d / fname, map_location="cpu", weights_only=False)
    by_seed = ck["ckpts_by_seed"]
    if str(seed) not in by_seed:
        raise ValueError(f"seed {seed!r} not in {fname} (has {sorted(by_seed)})")
    if arm not in by_seed[str(seed)]:
        raise ValueError(f"arm {arm!r} not in {fname} seed {seed} (has {sorted(by_seed[str(seed)])})")
    sd = dict(by_seed[str(seed)][arm])
    stats = DonorStats(h_mu=base["h_mu"], h_rms=base["h_rms"], conf_mu=base["conf_mu"], conf_sd=base["conf_sd"],
                       H_const=base["H_const_n1"], H_const_raw=base["H_const_r1"], C_const=base["C_const_1"])
    return TranslatorBundle(arm=arm, seed=str(seed), state_dict=sd, spec=infer_dt_spec(sd, arm),
                            reader_layers=list(base["reader_layers"]), donor_layers=list(base["donor_layers"]),
                            d_reader=int(base["d_reader"]), d_donor=int(base["d_donor"]), n_slots=int(base["n_slots"]),
                            conf_dim=int(base["conf_dim"]), stats=stats,
                            files=sorted({str(d / ALL_SEEDS_CKPT), str(d / fname)}))


def load_ridges(ckpt_dir: str | Path, layers: list[int], dtype: torch.dtype = torch.bfloat16
                ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """The folded WP4 ridge maps ``W_eff[l] [K, d_donor, d_reader]``, ``b_eff[l] [K, d_reader]`` for
    ``layers``, memory-mapped (the file is ~2.3 GB; only the selected layers are read)."""
    rg = torch.load(Path(ckpt_dir) / RIDGES, map_location="cpu", weights_only=False, mmap=True)
    W = {l: rg["W_eff"][l].to(dtype) for l in layers}
    b = {l: rg["b_eff"][l].to(dtype) for l in layers}
    return W, b


def build_translator(bundle: TranslatorBundle, W_eff: dict[int, torch.Tensor] | None = None,
                     b_eff: dict[int, torch.Tensor] | None = None, device: str | torch.device = "cpu"
                     ) -> tuple[torch.nn.Module, list[str]]:
    """The ``LatentDecisionTransformer`` for ``bundle`` in eval mode. Without ``W_eff`` / ``b_eff`` it
    is built on the meta device with real loaded weights (schema check only, not runnable).
    Raises unless the ``strict=False`` load misses only ``W_*`` / ``b_*`` and has no unexpected keys."""
    from blammoe.pilot import latent_translator as lt
    sp = bundle.spec
    meta = W_eff is None or b_eff is None
    K, Dd, Dr = bundle.n_slots, bundle.d_donor, bundle.d_reader
    kwargs = dict(d_lat=sp["d_lat"], n_heads=sp["n_heads"], n_enc=sp["n_enc"], n_dec=sp["n_dec"], d_ff=sp["d_ff"],
                  d_recv_proj=sp["d_recv_proj"], conf_dim=bundle.conf_dim, dropout=0.0,
                  reset_vertical=sp["reset_vertical"], geom_only=sp["geom_only"])
    if meta:
        with torch.device("meta"):
            W = {l: torch.empty(K, Dd, Dr) for l in bundle.reader_layers}
            b = {l: torch.empty(K, Dr) for l in bundle.reader_layers}
            tr = lt.LatentDecisionTransformer(bundle.reader_layers, Dr, Dd, K, W, b, **kwargs)
        missing, unexpected = tr.load_state_dict(bundle.state_dict, strict=False, assign=True)
    else:
        tr = lt.LatentDecisionTransformer(bundle.reader_layers, Dr, Dd, K, W_eff, b_eff, **kwargs)
        missing, unexpected = tr.load_state_dict(bundle.state_dict, strict=False)
        tr = tr.to(device)
    bad = [k for k in missing if not k.startswith(("W_", "b_"))]
    if bad or unexpected:
        raise RuntimeError(f"checkpoint mismatch for arm {bundle.arm}: missing={bad}, unexpected={list(unexpected)}")
    return tr.eval(), list(missing)


# --------------------------------------------------------------------------------------------
# Tiny real engine: random HF MoEs + an untrained LatentDecisionTransformer, CPU in seconds.
# --------------------------------------------------------------------------------------------

class ByteTokenizer:
    """Byte-level tokenizer for the tiny engine: ids 0-2 are specials, byte ``b`` is ``b + 3 + shift``
    (``shift`` gives the donor a different id space from the receiver)."""

    SPECIALS = ("<|pad|>", "</s>", "<|im_end|>")

    def __init__(self, shift: int = 0):
        self.shift = int(shift)
        self.eos_token_id = 2  # like Nemotron-Base: eos is <|im_end|> but the model may emit </s>
        self.all_special_ids = [0, 1, 2]
        self.vocab_size = 3 + 256 + self.shift

    def __len__(self) -> int:
        return self.vocab_size

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [b + 3 + self.shift for b in text.encode("utf-8")]

    def convert_tokens_to_ids(self, name: str) -> int:
        return self.SPECIALS.index(name) if name in self.SPECIALS else -1

    def convert_ids_to_tokens(self, i: int) -> str | None:
        return self.SPECIALS[i] if 0 <= i < 3 else None

    def spell(self) -> list[bytes]:
        return [b""] * (3 + self.shift) + [bytes([b]) for b in range(256)]


@torch.no_grad()
def calibrate_donor_stats(donor: Any, tok_d: Any, donor_layers: list[int], texts: list[str]) -> DonorStats:
    """Donor statistics like the training scripts' fit split, from ``texts`` (every prefix end)."""
    Hs, Cs = [], []
    for t in texts:
        ids = tok_d.encode(t, add_special_tokens=False)
        for n in range(1, len(ids) + 1, max(1, len(ids) // 6)):
            H, c = live_gen.donor_live_features(donor, ids[:n], donor_layers, family="moe_cum", return_conf=True)
            Hs.append(H.cpu().float())
            Cs.append(c.cpu().float())
    H = torch.cat(Hs)
    C = torch.cat(Cs)
    h_mu = H.mean(0, keepdim=True)
    h_rms = H.sub(h_mu).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
    conf_mu, conf_sd = C.mean(0, keepdim=True), C.std(0, keepdim=True).clamp_min(1e-5)
    Hn = (H - h_mu) / h_rms
    return DonorStats(h_mu=h_mu, h_rms=h_rms, conf_mu=conf_mu, conf_sd=conf_sd,
                      H_const=Hn.mean(0, keepdim=True).to(torch.bfloat16), H_const_raw=H.mean(0, keepdim=True).to(torch.bfloat16),
                      C_const=((C - conf_mu) / conf_sd).mean(0, keepdim=True))


def tiny_stacks(seed: int = 0, dtype: torch.dtype = torch.float64) -> tuple[Any, Any, ByteTokenizer, ByteTokenizer]:
    """(receiver nemotron_h, donor qwen3_moe, receiver tokenizer, donor tokenizer), random weights."""
    from transformers import NemotronHConfig, NemotronHForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

    from blammoe.models.hf_pair import HFStack
    from blammoe.models.kernels import route_mamba_kernels

    route_mamba_kernels()
    tok_r, tok_d = ByteTokenizer(0), ByteTokenizer(5)
    torch.manual_seed(seed)
    ncfg = NemotronHConfig(
        vocab_size=len(tok_r), hidden_size=32,
        layers_block_type=["linear_attention", "moe", "full_attention", "moe", "linear_attention", "moe",
                           "full_attention", "moe"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64, mamba_num_heads=4,
        mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8, n_routed_experts=16, num_experts_per_tok=3,
        moe_intermediate_size=16, moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
        max_position_embeddings=4096, experts_implementation="eager")
    qcfg = Qwen3MoeConfig(
        vocab_size=len(tok_d), hidden_size=24, intermediate_size=48, moe_intermediate_size=16, num_hidden_layers=6,
        num_attention_heads=4, num_key_value_heads=2, head_dim=6, num_experts=16, num_experts_per_tok=4,
        decoder_sparse_step=1, norm_topk_prob=True, max_position_embeddings=4096, experts_implementation="eager")
    nm = NemotronHForCausalLM(ncfg).to(dtype).eval()
    qm = Qwen3MoeForCausalLM(qcfg).to(dtype).eval()
    for mod in nm.modules():  # random correction bias so routing isn't degenerate (as tests/tiny_hf.py)
        if hasattr(mod, "e_score_correction_bias"):
            mod.e_score_correction_bias.normal_(0, 0.1)
    return HFStack(nm), HFStack(qm), tok_r, tok_d


def build_tiny_engine(seed: int = 0, dtype: torch.dtype = torch.float64, **kw: Any) -> DualModelChatEngine:
    """The real engine on tiny random models with an untrained (but runnable) translator."""
    from blammoe.pilot import latent_translator as lt

    rstack, dstack, tok_r, tok_d = tiny_stacks(seed, dtype)
    d_layers = [0, 2, 3, 5]
    r_layers = sorted(rstack.moe)
    g = torch.Generator().manual_seed(seed + 1)
    W = {l: torch.randn(len(d_layers), dstack.d_model, rstack.d_model, generator=g, dtype=dtype) * 0.2 for l in r_layers}
    b = {l: torch.randn(len(d_layers), rstack.d_model, generator=g, dtype=dtype) * 0.05 for l in r_layers}
    torch.manual_seed(seed + 2)
    tr = lt.LatentDecisionTransformer(r_layers, rstack.d_model, dstack.d_model, len(d_layers), W, b, d_lat=16,
                                      n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=8, conf_dim=3,
                                      dropout=0.0, null_bias_init=1.0).eval()
    stats = calibrate_donor_stats(dstack, tok_d, d_layers, ["Hello there, how are you?", "MoE experts route tokens."])
    kw.setdefault("system_prompt", "A chat.")
    return DualModelChatEngine(rstack, dstack, tok_r, tok_d, tok_r.spell(), tr, d_layers, stats, arm="tiny_untrained",
                               receiver_name="tiny-nemotron_h (random)", donor_name="tiny-qwen3_moe (random)", **kw)
