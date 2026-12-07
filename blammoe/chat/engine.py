"""Streaming dual-model chat engine for NemoQwen / Qwenotron (live demo of the 30B latent bridges).

Two frozen models, Qwen3-30B-A3B (key ``q``) and Nemotron-3-Nano-30B-A3B (key ``n``), and up to two
trained bridges, named like the checkpoint directories (receiver first, donor second):

- ``nq`` (NemoQwen, Q -> N): Nemotron writes the reply, reading Qwen3's routed-only cumulative MoE
  outputs (CLAUDE.md rule 8) through a bridge injected into its 23 MoE layers;
- ``qn`` (Qwenotron, N -> Q): Qwen3 writes the reply, reading Nemotron's routed-only outputs through a
  bridge injected into its 24 MoE layers;
- ``bi`` (Q <-> N, both bridges loaded): both fused models score every step on the same shared text
  and a speaker policy (``choose_speaker``) picks which one emits the next token.

A bridge (``BridgeSide``) is either a trained activation-space ``LatentDecisionTransformer``
(``blammoe/pilot/latent_translator.py``, run by ``live_gen.receiver_step_latent_logits``) or a
multidomain slot router (``latent_controller.VerticalGRURouter`` / ``midrouter.MultiLayerMidRouter``
on the folded WP4 ridge predictions, run by ``live_gen.receiver_step_logits``). One 1-way step is
exactly the step of ``live_gen.generate_latent_live`` / ``generate_fused_greedy`` (tested token for
token): the donor reads only the longest valid UTF-8 prefix of what has been emitted (CLAUDE.md rule
7, ``live_gen.strict_utf8_prefix``) and its features are cached while that prefix tokenizes the same.

The bidirectional step keeps one shared byte buffer. Each model's clean donor pass reads the strict
UTF-8 prefix; each fused receiver pass reads the strict prefix too, except that the model which
emitted the last token keeps its own token ids (so it can finish a multi-byte character it started,
as in the 1-way engine). While the buffer ends inside a character only that model may speak. With
the speaker forced to one model the ``bi`` lane is the 1-way lane of that model (tested).

Around each step the engine adds read-only telemetry (``blammoe/chat/telemetry.py``) and yields one
JSON-serializable event per token. Modes: ``solo`` (receivers alone), ``mean`` (constant fit-mean
donor through the same bridge), ``merged`` (live donor injected at the current token),
``persistent`` (live donor injected at every generated position), ``compare`` (``solo`` lane next
to a ``merged`` / ``persistent`` lane). With ``shadow_donor`` the donor also runs in
``solo``/``mean`` so its experts can be watched; it then influences nothing (``used = false``).

``MockChatEngine`` streams the same event schema with full-size synthetic telemetry for UI work and
tests in seconds on CPU; ``build_tiny_engine`` runs the real ``DualModelChatEngine`` on tiny random
HF models in any direction. ``load_translator_bundle`` / ``build_translator`` load the saved 30B
``LatentDecisionTransformer`` arms (stats from ``latent_dt_all_seeds_ckpt.pt`` or
``donor_stats_moe_cum.pt``) with the ``strict=False`` check that only the folded ridge buffers are
missing; ``load_router_bundle`` / ``build_router`` load the multidomain routers strictly;
``load_bridge_side`` assembles either kind with its ridges for one direction.
"""
from __future__ import annotations

import abc
import codecs
import contextlib
import hashlib
import itertools
import math
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
import torch.nn.functional as F

from blammoe.chat.telemetry import BridgeTelemetryCollector, ExpertTelemetryCollector, ExpertUsage, bridge_kind
from blammoe.pilot import live_gen

MODES = ("solo", "mean", "merged", "persistent")
ALL_MODES = MODES + ("compare",)
DIRECTIONS = ("nq", "qn")  # 1-way: receiver = first letter, donor = second (as multidomain_v2_<dir>)
ALL_DIRECTIONS = DIRECTIONS + ("bi",)
ARBITER_DIRECTION = "arbiter"
COUPLED_DIRECTION = "coupled"
COUPLED23_DIRECTION = "coupled23"
FREEFORM_DIRECTION = "freeform"
BI_FAMILY_DIRECTIONS = ("bi", ARBITER_DIRECTION, COUPLED_DIRECTION, COUPLED23_DIRECTION, FREEFORM_DIRECTION)
VALID_DIRECTIONS = ALL_DIRECTIONS + (ARBITER_DIRECTION, COUPLED_DIRECTION, COUPLED23_DIRECTION, FREEFORM_DIRECTION)
BI_POLICIES = ("confidence", "alternate")
BI_SWITCH_MARGIN_BITS = 0.5  # mid-word, the other model takes over only when this much more confident
BI_ALTERNATE_MAX_RUN = 4  # "alternate": switch after this many tokens without a word boundary
MODEL_KEYS = ("q", "n")
MODEL_FIELDS = {"q": "qwen", "n": "nemotron"}
EVENT_EXTRA_KEYS = ("direction", "speaker", "speaker_info", "qwen", "nemotron", "bridge_nq", "bridge_qn",
                    "arbiter_info", "conductor_info")
STOP_TOKEN_NAMES = ("</s>", "<|im_end|>", "<|endoftext|>")
DEFAULT_STOP_STRINGS = ("\nUser:", "</s>", "<|im_end|>", "<|endoftext|>")
SYSTEM_PROMPT = "The following is a conversation between a curious user and a helpful, knowledgeable assistant."
QWEN_NAME = "Qwen3-30B-A3B"
NEMOTRON_NAME = "Nemotron-3-Nano-30B-A3B"
MODEL_NAMES = {"q": QWEN_NAME, "n": NEMOTRON_NAME}


class EngineBusy(RuntimeError):
    """A generation is already running on this engine."""


def other_model(key: str) -> str:
    return "n" if key == "q" else "q"


def other_direction(direction: str) -> str:
    return direction[::-1]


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


def entropy_bits(logits: torch.Tensor) -> float:
    """Shannon entropy (bits) of ``softmax(logits)`` in float32."""
    lp = F.log_softmax(logits.detach().reshape(-1).float(), dim=-1)
    return float(-(lp.exp() * lp).sum() / math.log(2.0))


class Utf8Tail:
    """Incremental twin of ``live_gen.strict_utf8_prefix``'s decoder: fed the shared buffer as it
    grows, ``pending`` says whether the buffer ends inside a multi-byte character that may still
    complete (exactly the bytes ``strict_utf8_prefix`` holds back; a malformed byte resets the
    decoder and is skipped, as there)."""

    def __init__(self) -> None:
        self._dec = codecs.getincrementaldecoder("utf-8")("strict")

    def feed(self, raw: bytes) -> None:
        for i in range(len(raw)):
            try:
                self._dec.decode(raw[i:i + 1], final=False)
            except UnicodeDecodeError:
                self._dec = codecs.getincrementaldecoder("utf-8")("strict")

    @property
    def pending(self) -> bool:
        return bool(self._dec.getstate()[0])


def starts_word(piece: bytes) -> bool:
    """True when a token's bytes begin with whitespace or ASCII punctuation (a new word starts)."""
    return bool(piece) and piece[0] < 128 and not chr(piece[0]).isalnum()


def choose_speaker(policy: str, last: str | None, run: int, H: dict[str, float], eligible: set[str],
                   boundary: bool, *, margin: float = BI_SWITCH_MARGIN_BITS,
                   max_run: int = BI_ALTERNATE_MAX_RUN) -> tuple[str, str]:
    """Pick the model (``"q"`` / ``"n"``) that emits the next token of a bidirectional reply.

    ``last``: who emitted the previous token (None at the start), ``run``: its consecutive tokens,
    ``H``: next-token entropy (bits) of each fused model on the shared prefix, ``eligible``: models
    whose token ids spell the whole buffer (the other one cannot continue a half-written UTF-8
    character), ``boundary``: the next token starts a new word. Returns ``(speaker, reason)``.

    ``confidence``: the lower-entropy model, re-decided at word boundaries; mid-word the speaker
    keeps going unless the other model is at least ``margin`` bits more confident.
    ``alternate``: hand over at every word boundary, or after ``max_run`` tokens without one."""
    if policy not in BI_POLICIES:
        raise ValueError(f"unknown bi_policy {policy!r}; known: {BI_POLICIES}")
    cand = [k for k in ("n", "q") if k in eligible] or ([last] if last else ["n"])
    best = min(cand, key=lambda k: (H[k], k != (last or "n")))  # ties keep the current speaker
    if last is None:
        return best, "start"
    other = other_model(last)
    if other not in eligible:
        return last, "locked"
    if policy == "confidence":
        if boundary:
            return best, "boundary"
        if H[other] < H[last] - margin:
            return other, "decisive"
        return last, "hold"
    if boundary:
        return other, "boundary"
    if run >= max_run:
        return other, "max_run"
    return last, "hold"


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
    """Fit-split donor statistics a bridge was trained with: feature standardization (latent
    translators; None for routers, which read raw ``moe_cum``), confidence standardization, and the
    constant-donor control inputs (``H_const``: normalized fit mean for translators, the raw ridge
    ``H_mean`` for routers; ``C_const``: standardized mean confidence)."""
    h_mu: torch.Tensor | None
    h_rms: torch.Tensor | None
    conf_mu: torch.Tensor | None
    conf_sd: torch.Tensor | None
    H_const: torch.Tensor | None
    H_const_raw: torch.Tensor | None
    C_const: torch.Tensor | None


def _r(x: float, nd: int = 4) -> float:
    return round(float(x), nd)


@dataclass
class BridgeSide:
    """One trained bridge: ``module`` (latent translator or slot router, None = solo only) injecting
    donor ``direction[1]``'s routed-only ``moe_cum`` features at ``donor_layers`` into receiver
    ``direction[0]``. Routers also need the folded WP4 ridge maps ``W_eff`` / ``b_eff`` (on the
    receiver's device); translators carry them as buffers."""
    direction: str
    module: Any
    donor_layers: list[int]
    stats: DonorStats | None
    arm: str = "latent_dt"
    W_eff: dict[int, torch.Tensor] | None = None
    b_eff: dict[int, torch.Tensor] | None = None
    family: str = "moe_cum"
    kind: str = field(init=False)

    def __post_init__(self) -> None:
        if self.direction not in DIRECTIONS:
            raise ValueError(f"bridge direction must be one of {DIRECTIONS}, not {self.direction!r}")
        self.donor_layers = [int(x) for x in self.donor_layers]
        self.kind = bridge_kind(self.module)
        if self.kind == "router" and (self.W_eff is None or self.b_eff is None):
            raise ValueError(f"router bridge {self.arm!r} needs the WP4 ridge maps W_eff / b_eff")

    @property
    def use_conf(self) -> bool:
        if self.kind == "latent":
            return getattr(self.module, "conf_dim", 0) > 0
        if self.kind == "router":
            return getattr(self.module, "extra_gate_dim", 0) > 0
        return False

    @property
    def needs_raw(self) -> bool:
        return self.kind == "latent" and self.stats is not None and self.stats.H_const_raw is not None

    @property
    def layers(self) -> list[int]:
        return [int(x) for x in getattr(self.module, "layers", [])]

    def spec(self) -> dict[str, Any]:
        m = self.module
        return {"arm": self.arm, "layers": self.layers, "donor_layers": list(self.donor_layers),
                "n_slots": len(self.donor_layers), "translator": type(m).__name__ if m is not None else None,
                "n_params": sum(p.numel() for p in m.parameters()) if m is not None else 0,
                "kind": self.kind, "direction": self.direction, "family": self.family}


class ChatEngineBase(abc.ABC):
    """Conversation state, prompt building, stop handling, lanes and cancellation shared by the real
    and mock engines. Subclasses set ``model_specs`` (``q``, ``n``), ``bridge_specs`` (``nq``,
    ``qn``; None if not loaded), ``directions``, ``default_direction`` and ``primary`` (the 1-way
    direction behind the legacy ``donor`` / ``receiver`` / ``bridge`` fields), and provide
    ``_lane`` (an endless generator of sampled tokens with telemetry) and ``_n_tokens``."""

    model_specs: dict[str, dict[str, Any]]
    bridge_specs: dict[str, dict[str, Any] | None]
    directions: list[str]
    default_direction: str
    primary: str
    eos_ids: set[int]

    def __init__(self, *, system_prompt: str = SYSTEM_PROMPT, stop_strings: tuple[str, ...] = DEFAULT_STOP_STRINGS,
                 max_prompt_tokens: int = 1536, mock: bool = False):
        self.system_prompt = system_prompt
        self.stop_strings = tuple(stop_strings)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.mock = mock
        self.history: list[tuple[str, str]] = []
        self._hist_lock = threading.Lock()
        self._cancel = threading.Event()
        self._clearing = threading.Event()
        self._lock = threading.Lock()
        self.usage_by = {k: ExpertUsage(s["moe_layers"], s["n_experts"]) for k, s in self.model_specs.items()}

    # -- roles of the legacy 1-way fields ---------------------------------------------------------
    @property
    def legacy_direction(self) -> str:
        """The 1-way direction the legacy ``donor`` / ``receiver`` / ``bridge`` fields describe."""
        return self.default_direction if self.default_direction in DIRECTIONS else self.primary

    @property
    def receiver_spec(self) -> dict[str, Any]:
        return self.model_specs[self.legacy_direction[0]]

    @property
    def donor_spec(self) -> dict[str, Any]:
        return self.model_specs[self.legacy_direction[1]]

    @property
    def bridge_spec(self) -> dict[str, Any]:
        return self.bridge_specs.get(self.legacy_direction) or {}

    @property
    def usage_r(self) -> ExpertUsage:
        return self.usage_by[self.legacy_direction[0]]

    @property
    def usage_d(self) -> ExpertUsage:
        return self.usage_by[self.legacy_direction[1]]

    def _eos_ids_of(self, key: str) -> set[int]:
        """Stop tokens of model ``key`` when it speaks."""
        return self.eos_ids

    # -- subclass hooks -------------------------------------------------------------------------
    @abc.abstractmethod
    def _lane(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
              direction: str = "nq", bi_policy: str = "confidence") -> Iterator[dict]:
        """Endless generator for one lane: per step, the sampled token and its telemetry
        ``{"token_id", "text", "donor", "receiver", "bridge", "direction", "speaker", "qwen",
        "nemotron", "bridge_nq", "bridge_qn"}``; the lane appends the token to its context when
        resumed (``stream`` decides about stopping)."""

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
                with self._hist_lock:
                    self.history.clear()
                for u in self.usage_by.values():
                    u.reset()
                self._cancel.clear()
            finally:
                self._lock.release()
            return True
        finally:
            self._clearing.clear()

    def history_snapshot(self) -> list[tuple[str, str]]:
        """Thread-safe copy of the conversation turns."""
        with self._hist_lock:
            return list(self.history)

    def info(self) -> dict[str, Any]:
        ld = self.legacy_direction
        return {
            "donor": dict(self.donor_spec), "receiver": dict(self.receiver_spec), "bridge": dict(self.bridge_spec),
            "modes": list(ALL_MODES), "mock": self.mock, "n_turns": len(self.history),
            "stop_strings": list(self.stop_strings), "eos_ids": sorted(self._eos_ids_of(ld[0])),
            "directions": list(self.directions), "default_direction": self.default_direction,
            "bi_policies": list(BI_POLICIES), "qwen": dict(self.model_specs["q"]),
            "nemotron": dict(self.model_specs["n"]),
            "bridges": {d: (dict(self.bridge_specs[d]) if self.bridge_specs.get(d) else None) for d in DIRECTIONS},
            "eos_ids_by_model": {k: sorted(self._eos_ids_of(k)) for k in MODEL_KEYS},
        }

    def usage(self) -> dict[str, Any]:
        return {"donor": self.usage_d.to_dict(), "receiver": self.usage_r.to_dict(),
                "qwen": self.usage_by["q"].to_dict(), "nemotron": self.usage_by["n"].to_dict()}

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
               max_new_tokens: int = 128, seed: int = 0, compare_b: str = "merged", direction: str | None = None,
               bi_policy: str = "confidence") -> Iterator[dict]:
        """Generate a reply to ``message``: yields ``start``, one ``token`` event per emitted token,
        then ``done`` (reason per lane: ``eos``, ``stop_string``, ``length`` or ``stopped``).
        ``direction`` (default: the engine's ``default_direction``) is ``nq``, ``qn`` or ``bi``;
        ``bi_policy`` picks the speaker in ``bi``."""
        if mode not in ALL_MODES:
            raise ValueError(f"unknown mode {mode!r}; known: {ALL_MODES}")
        if mode == "compare" and compare_b not in ("merged", "persistent"):
            raise ValueError(f"compare_b must be 'merged' or 'persistent', not {compare_b!r}")
        direction = self.default_direction if direction is None else direction
        if direction not in self.directions:
            raise ValueError(f"direction {direction!r} is not loaded; this engine has {self.directions}")
        if mode == "mean" and direction in (ARBITER_DIRECTION, COUPLED_DIRECTION, COUPLED23_DIRECTION, FREEFORM_DIRECTION):
            raise ValueError(
                f"mode 'mean' is not supported for direction {direction!r}; use 'merged', 'solo', or 'compare'"
            )
        if bi_policy not in BI_POLICIES:
            raise ValueError(f"bi_policy must be one of {BI_POLICIES}, not {bi_policy!r}")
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
        default_speaker = direction[0] if direction in DIRECTIONS else self.primary[0]
        gens: dict[str, Iterator[dict]] = {}
        t_start = time.perf_counter()
        try:
            prompt, dropped = self.build_prompt(message)
            yield {"type": "start", "mode": mode, "lanes": {n: m for n, m in lanes}, "prompt_chars": len(prompt),
                   "turns_dropped": dropped, "temperature": temperature, "top_p": top_p,
                   "max_new_tokens": max_new_tokens, "seed": seed, "direction": direction,
                   "bi_policy": bi_policy if direction in BI_FAMILY_DIRECTIONS else None}
            gens = {n: self._lane(prompt, m, float(temperature), float(top_p), int(seed), direction=direction,
                                  bi_policy=bi_policy) for n, m in lanes}
            bufs = {n: StopStringBuffer(self.stop_strings) for n, _ in lanes}
            steps = {n: 0 for n, _ in lanes}
            speakers: dict[str, dict[str, int]] = {n: {} for n, _ in lanes}
            reason: dict[str, str] = {}
            gate_sum, gate_n, n_emitted = 0.0, 0, 0
            gate_dir = {d: [0.0, 0] for d in DIRECTIONS}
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
                        if raw["token_id"] in self._eos_ids_of(raw.get("speaker") or default_speaker):
                            reason[name] = "eos"
                            out = bufs[name].flush()
                        else:
                            ev = {"type": "token", "lane": name, "step": steps[name], "token_id": raw["token_id"],
                                  "text": raw["text"], "mode": lmode, "ms": round(ms, 2),
                                  "donor": raw.get("donor"), "receiver": raw.get("receiver"),
                                  "bridge": raw.get("bridge")}
                            for k in EVENT_EXTRA_KEYS:
                                if k in raw:
                                    ev[k] = raw[k]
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
                        for d in DIRECTIONS:
                            if ev.get("bridge_" + d):
                                gate_dir[d][0] += ev["bridge_" + d]["mean_gate"]
                                gate_dir[d][1] += 1
                        if ev.get("speaker"):
                            sp = speakers[ev["lane"]]
                            sp[ev["speaker"]] = sp.get(ev["speaker"], 0) + 1
                        n_emitted += 1
                        yield ev
            fused = lanes[-1][0]
            reply = bufs[fused].text.strip()
            if reply:
                with self._hist_lock:
                    self.history.append((message.strip(), reply))
            elapsed = time.perf_counter() - t_start
            yield {"type": "done", "lanes": {n: {"mode": m, "text": bufs[n].text, "reason": reason[n],
                                                 "n_tokens": steps[n]} for n, m in lanes},
                   "elapsed_s": round(elapsed, 3), "tok_per_s": round(n_emitted / max(elapsed, 1e-9), 3),
                   "mean_gate": round(gate_sum / gate_n, 4) if gate_n else None, "n_turns": len(self.history),
                   "direction": direction, "speakers": speakers,
                   "mean_gate_by_direction": {d: (round(s / n, 4) if n else None) for d, (s, n) in gate_dir.items()}}
        finally:
            for g in gens.values():
                g.close()
            self._cancel.clear()
            self._lock.release()

    def _account(self, ev: dict) -> None:
        """Cumulative usage, once per model per emitted token: a model's routing as receiver (the
        forward that produced its logits) counts every token; as a donor only on a fresh forward
        (a cached donor step repeats the same routing and is not counted twice)."""
        if any(f in ev for f in MODEL_FIELDS.values()):
            for k, f in MODEL_FIELDS.items():
                p = ev.get(f)
                if not p or not p.get("layers"):
                    continue
                u = self.usage_by[k]
                if p.get("role") != "donor" or p.get("prefix_changed"):
                    u.add(p["layers"])
                p.setdefault("summary", {})["cum_top"] = u.top(8)
            return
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


@torch.no_grad()
def router_step_logits_by_pos(reader_stack: Any, r_ids: list[int], router: Any, H_by_pos: dict[int, torch.Tensor],
                              C_by_pos: dict[int, torch.Tensor | None] | None, W_eff: dict[int, torch.Tensor],
                              b_eff: dict[int, torch.Tensor]) -> torch.Tensor:
    """``live_gen.receiver_step_logits`` with the router injected at every position in ``H_by_pos``
    (the ``persistent`` mode for slot routers): each position ``p`` reads only donor features of the
    strict prefix up to ``p``; positions are independent rows of the router (and of the vertical
    GRU state). For ``{len(r_ids) - 1}`` alone it is ``receiver_step_logits``. Returns the
    next-token logits (fp32)."""
    dev = next(reader_stack.lm.parameters()).device
    with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        x = torch.tensor([r_ids], dtype=torch.long, device=dev)
        h, ctx = reader_stack.start(x, torch.ones_like(x, dtype=torch.bool))
        pos = sorted(H_by_pos)
        pos_t = torch.tensor(pos, dtype=torch.long, device=dev)
        H_d = torch.cat([H_by_pos[p].to(device=dev, dtype=h.dtype) for p in pos], dim=0)  # [P, K, D_d]
        eg = None
        if getattr(router, "extra_gate_dim", 0) > 0 and C_by_pos is not None:
            eg = torch.cat([C_by_pos[p].reshape(1, -1).to(device=dev, dtype=torch.float32) for p in pos], dim=0)
        vstate = router.init_vertical_state(len(pos), dev) if hasattr(router, "init_vertical_state") else None
        for li in range(reader_stack.n_blocks):
            h = reader_stack.block(li, h, ctx)
            if router.is_layer_active(li):
                Wl = W_eff[li].to(device=dev, dtype=h.dtype)
                bl = b_eff[li].to(device=dev, dtype=h.dtype)
                preds = torch.einsum("mkd,kdo->mko", H_d, Wl) + bl[None, :, :]
                h_sel = h[0, pos_t, :]
                if hasattr(router, "step_layer_stateful"):
                    h_new, _, vstate = router.step_layer_stateful(li, h_sel, preds, extra_gate=eg, vstate=vstate)
                else:
                    h_new, _ = router.step_layer(li, h_sel, preds, extra_gate=eg)
                h = h.clone()
                h[0, pos_t, :] = h_new.to(h.dtype)
        logits = reader_stack.head(h[0, -1]).float()
    return logits


@dataclass
class ModelSide:
    """One frozen model: ``key`` (``q`` / ``n``), stack, tokenizer, bytes per token id (None if it
    never speaks), stop tokens, and its public description."""
    key: str
    stack: Any
    tok: Any
    spell: list[bytes] | None
    eos_ids: set[int]
    spec: dict[str, Any]


def _model_spec(stack: Any, name: str) -> dict[str, Any]:
    if stack is None:
        return {"model": name, "kind": "none", "moe_layers": [], "n_blocks": 0, "n_experts": 0, "top_k": 0}
    return {"model": name, "kind": stack.kind, "moe_layers": sorted(stack.moe), "n_blocks": stack.n_blocks,
            "n_experts": stack.n_experts, "top_k": stack.top_k}


def _no_grad(fn: Callable[[], Any]) -> Callable[[], Any]:
    def run() -> Any:  # grad mode is thread-local: worker threads need their own no_grad
        with torch.no_grad():
            return fn()
    return run


class DualModelChatEngine(ChatEngineBase):
    """The live engine on two ``HFStack`` s (``blammoe/models/hf_pair.py``) and one or two bridges.

    Positional arguments describe the 1-way ``direction`` (default ``nq``): ``receiver`` / ``donor``
    frozen stacks (any devices; each forward runs under its own ``torch.cuda.device`` context inside
    ``live_gen``), ``tok_r`` / ``tok_d`` their tokenizers, ``spell_r`` bytes per receiver token id
    (``vocab_bridge.vocab_bytes``), ``translator`` the bridge module (a ``LatentDecisionTransformer``
    or, with ``W_eff`` / ``b_eff``, a slot router; None for solo only). ``reverse`` (a
    ``BridgeSide`` for the other direction) with ``spell_d`` (the donor's spelling, since it then
    speaks too) enables the reverse direction and ``bi``. With ``parallel`` (default: when the two
    models sit on distinct CUDA devices) the two donor passes, then the two fused passes, of a
    ``bi`` step run concurrently in two threads."""

    def __init__(self, receiver: Any, donor: Any, tok_r: Any, tok_d: Any, spell_r: list[bytes], translator: Any,
                 donor_layers: list[int], stats: DonorStats | None, *, arm: str = "latent_dt",
                 receiver_name: str | None = None, donor_name: str | None = None, eos_ids: set[int] | None = None,
                 shadow_donor: bool = True, direction: str = "nq", W_eff: dict[int, torch.Tensor] | None = None,
                 b_eff: dict[int, torch.Tensor] | None = None, family: str = "moe_cum",
                 reverse: BridgeSide | None = None,
                 spell_d: list[bytes] | None = None, eos_ids_d: set[int] | None = None,
                 default_direction: str | None = None, parallel: bool | None = None,
                 coupled_lam: Any = None, arbiter_lam: Any = None, coupled23_lam: Any = None, **kw: Any):
        if direction not in DIRECTIONS:
            raise ValueError(f"direction must be one of {DIRECTIONS}, not {direction!r}")
        rk, dk = direction[0], direction[1]
        other = other_direction(direction)
        self.primary = direction
        eos_r = set(eos_ids) if eos_ids is not None else eos_ids_for(tok_r)
        eos_d = set(eos_ids_d) if eos_ids_d is not None else (
            eos_ids_for(tok_d) if (spell_d is not None and tok_d is not None) else set())
        self.models = {
            rk: ModelSide(rk, receiver, tok_r, spell_r, eos_r, _model_spec(receiver, receiver_name or MODEL_NAMES[rk])),
            dk: ModelSide(dk, donor, tok_d, spell_d, eos_d, _model_spec(donor, donor_name or MODEL_NAMES[dk])),
        }
        self.bridges: dict[str, BridgeSide | None] = {
            direction: BridgeSide(direction, translator, donor_layers, stats, arm=arm, W_eff=W_eff, b_eff=b_eff,
                                  family=family),
            other: None}
        if reverse is not None:
            if reverse.direction != other:
                raise ValueError(f"reverse bridge must be {other!r}, not {reverse.direction!r}")
            if donor is None or spell_d is None or reverse.module is None:
                raise ValueError("the reverse bridge needs the donor model, its spelling spell_d and a bridge module")
            self.bridges[other] = reverse
        self.coupled_lam = coupled_lam
        self.arbiter_lam = arbiter_lam
        self.coupled23_lam = coupled23_lam
        if (coupled_lam is not None or coupled23_lam is not None) and (donor is None or spell_d is None):
            raise ValueError("coupled_lam / coupled23_lam requires both models and both spellings")
        if arbiter_lam is not None and (reverse is None or translator is None):
            raise ValueError("arbiter_lam requires both nq and qn bridges")
        if (coupled_lam is not None or coupled23_lam is not None) and translator is None and reverse is None:
            self.directions = []
        else:
            self.directions = [d for d in ALL_DIRECTIONS if d == direction or (reverse is not None and d in (other, "bi"))]
        if arbiter_lam is not None:
            self.directions.append(ARBITER_DIRECTION)
        if coupled_lam is not None:
            self.directions.append(COUPLED_DIRECTION)
        if coupled23_lam is not None:
            self.directions.extend([COUPLED23_DIRECTION, FREEFORM_DIRECTION])
        if not self.directions:
            self.directions = [direction]
        self.default_direction = default_direction or (self.directions[0] if translator is None and reverse is None else direction)
        if self.default_direction not in self.directions:
            raise ValueError(f"default_direction {self.default_direction!r} not in {self.directions}")
        self.shadow_donor = shadow_donor and donor is not None
        self.parallel = self._auto_parallel() if parallel is None else bool(parallel)
        self.model_specs = {k: self.models[k].spec for k in MODEL_KEYS}
        self.bridge_specs = {d: (b.spec() if b is not None else None) for d, b in self.bridges.items()}
        if coupled23_lam is not None:
            q_be = list(coupled23_lam.q_band_ends)
            n_be = list(coupled23_lam.n_band_ends)
            q_il = list(coupled23_lam.q_inj_layers)
            n_il = list(coupled23_lam.n_inj_layers)
            n_par23 = sum(p.numel() for p in coupled23_lam.parameters())
            if self.bridge_specs.get("nq") is None or self.bridge_specs["nq"].get("kind") == "none":
                self.bridge_specs["nq"] = {"arm": "Coupled23FreeformLaM", "layers": n_il, "donor_layers": q_be,
                                           "n_slots": len(q_be), "translator": type(coupled23_lam).__name__,
                                           "n_params": n_par23, "kind": "coupled23", "direction": "nq", "family": "moe_band"}
            if self.bridge_specs.get("qn") is None or self.bridge_specs["qn"].get("kind") == "none":
                self.bridge_specs["qn"] = {"arm": "Coupled23FreeformLaM", "layers": q_il, "donor_layers": n_be,
                                           "n_slots": len(n_be), "translator": type(coupled23_lam).__name__,
                                           "n_params": n_par23, "kind": "coupled23", "direction": "qn", "family": "moe_band"}
        if coupled_lam is not None:
            q_st = [ql for ql, _ in coupled_lam.stages]
            n_st = [nl for _, nl in coupled_lam.stages]
            n_par = sum(p.numel() for p in coupled_lam.parameters())
            if self.bridge_specs.get("nq") is None or self.bridge_specs["nq"].get("kind") == "none":
                self.bridge_specs["nq"] = {"arm": "CoupledStageLaM", "layers": n_st, "donor_layers": q_st,
                                           "n_slots": len(q_st), "translator": type(coupled_lam).__name__,
                                           "n_params": n_par, "kind": "coupled", "direction": "nq", "family": "moe_band"}
            if self.bridge_specs.get("qn") is None or self.bridge_specs["qn"].get("kind") == "none":
                self.bridge_specs["qn"] = {"arm": "CoupledStageLaM", "layers": q_st, "donor_layers": n_st,
                                           "n_slots": len(n_st), "translator": type(coupled_lam).__name__,
                                           "n_params": n_par, "kind": "coupled", "direction": "qn", "family": "moe_band"}
        super().__init__(**kw)

    # -- legacy 1-way attributes (the primary direction) ------------------------------------------
    @property
    def receiver(self) -> Any:
        return self.models[self.primary[0]].stack

    @property
    def donor(self) -> Any:
        return self.models[self.primary[1]].stack

    @property
    def tok_r(self) -> Any:
        return self.models[self.primary[0]].tok

    @property
    def tok_d(self) -> Any:
        return self.models[self.primary[1]].tok

    @property
    def spell_r(self) -> list[bytes]:
        return self.models[self.primary[0]].spell

    @property
    def translator(self) -> Any:
        return self.bridges[self.primary].module

    @property
    def donor_layers(self) -> list[int]:
        return self.bridges[self.primary].donor_layers

    @property
    def stats(self) -> DonorStats | None:
        return self.bridges[self.primary].stats

    @property
    def arm(self) -> str:
        return self.bridges[self.primary].arm

    @property
    def use_conf(self) -> bool:
        return self.bridges[self.primary].use_conf

    @property
    def eos_ids(self) -> set[int]:  # type: ignore[override]
        return self.models[self.primary[0]].eos_ids

    @eos_ids.setter
    def eos_ids(self, ids: set[int]) -> None:
        self.models[self.primary[0]].eos_ids = set(ids)

    def _eos_ids_of(self, key: str) -> set[int]:
        return self.models[key].eos_ids

    def _auto_parallel(self) -> bool:
        devs = []
        for m in self.models.values():
            if m.stack is None:
                return False
            devs.append(next(m.stack.lm.parameters()).device)
        return all(d.type == "cuda" for d in devs) and len({str(d) for d in devs}) == 2

    def _n_tokens(self, text: str) -> int:
        keys = {d[0] for d in self.directions if d in DIRECTIONS} or {k for k in MODEL_KEYS if self.models[k].tok is not None}
        return max(len(self.models[k].tok.encode(text, add_special_tokens=False)) for k in keys)

    # -- one forward each ---------------------------------------------------------------------------
    @torch.no_grad()
    def _donor_forward(self, q_ids: list[int], bridge: BridgeSide | None = None, *, collect: bool = True
                       ) -> dict[str, Any]:
        """One clean causal donor forward on ``q_ids`` (rule 7 prefix) for ``bridge`` (default: the
        primary one) with routing telemetry; the bridge inputs are formed exactly as in
        ``live_gen.generate_latent_live`` / ``generate_fused_greedy``."""
        B = bridge or self.bridges[self.primary]
        D = self.models[B.direction[1]]
        st = B.stats
        with (ExpertTelemetryCollector(D.stack) if collect else contextlib.nullcontext()) as col:
            H_raw, c_raw = live_gen.donor_live_features(D.stack, q_ids, B.donor_layers, family=B.family,
                                                        return_conf=True)
        if B.use_conf:
            C = ((c_raw.cpu() - st.conf_mu) / st.conf_sd) if (st.conf_mu is not None and st.conf_sd is not None) \
                else c_raw.cpu()
        else:
            C = None
        Hr = H_raw.cpu().to(torch.bfloat16)
        if B.kind == "router":  # raw moe_cum at the donor's precision, as generate_fused_greedy feeds it
            H = H_raw.cpu()
        elif st is not None and st.h_mu is not None and st.h_rms is not None:
            H = (H_raw.cpu().float() - st.h_mu) / st.h_rms
        else:
            H = H_raw.cpu().float()
        layers = col.layers() if col is not None else {}
        cr = c_raw.reshape(-1).tolist()
        return {"H": H, "Hr": Hr, "C": C, "layers": layers, "summary": col.summary(layers) if col is not None else {},
                "conf": {"entropy_bits": _r(cr[0]), "max_prob": _r(cr[1]), "margin": _r(cr[2])}}

    @torch.no_grad()
    def _receiver_pass(self, R: ModelSide, ids: list[int], B: BridgeSide | None, mode: str,
                       feats: dict[int, tuple] | None) -> tuple[torch.Tensor, dict | None, dict, dict]:
        """One receiver forward on ``ids`` with ``B`` injecting ``feats`` (``{position: (H, H_raw,
        C)}``; None / empty or ``solo`` = unfused). Returns (logits, bridge event, routing, summary)."""
        fused = B is not None and B.module is not None and mode != "solo" and bool(feats)
        with ExpertTelemetryCollector(R.stack) as rcol, \
                (BridgeTelemetryCollector(B.module) if fused else contextlib.nullcontext()) as bcol:
            if not fused:
                logits, _ = live_gen.receiver_step_latent_logits(R.stack, ids)
            elif B.kind == "latent":
                logits, _ = live_gen.receiver_step_latent_logits(
                    R.stack, ids, translator=B.module, donor_H_by_pos={p: f[0] for p, f in feats.items()},
                    donor_H_raw_by_pos={p: f[1] for p, f in feats.items()} if B.needs_raw else None,
                    conf_by_pos={p: f[2] for p, f in feats.items()} if B.use_conf else None)
            elif list(feats) == [len(ids) - 1]:
                H, _, C = feats[len(ids) - 1]
                logits, _ = live_gen.receiver_step_logits(R.stack, ids, router=B.module, donor_H=H, W_eff=B.W_eff,
                                                          b_eff=B.b_eff, extra_gate=C if B.use_conf else None)
            else:
                logits = router_step_logits_by_pos(R.stack, ids, B.module, {p: f[0] for p, f in feats.items()},
                                                   {p: f[2] for p, f in feats.items()} if B.use_conf else None,
                                                   B.W_eff, B.b_eff)
        layers = rcol.layers()
        bridge_ev = None
        if bcol is not None:
            g = bcol.gates
            bridge_ev = {"arm": B.arm, "source": {"mean": "const", "merged": "live"}.get(mode, "live_history"),
                         "mean_gate": _r(sum(g.values()) / max(1, len(g))),
                         "gates_by_layer": {str(k): _r(v) for k, v in g.items()},
                         "slot_weights_by_layer": {str(k): [_r(x) for x in v] for k, v in bcol.slots.items()},
                         "slot_layers": list(B.donor_layers), "direction": B.direction, "kind": B.kind,
                         "family": B.family}
        return logits, bridge_ev, layers, rcol.summary(layers)

    def _payload(self, key: str, *, role: str, layers: dict, summary: dict, conf: dict | None = None,
                 entropy: float | None = None, used: bool = False, donor_layers: list[int] | None = None,
                 prefix_changed: bool = False, prefix_chars: int | None = None, speaker: bool = False) -> dict:
        spec = self.models[key].spec
        return {"model": spec["model"], "n_experts": spec["n_experts"], "top_k": spec["top_k"],
                "layers": _layers_json(layers), "donor_layers": donor_layers, "conf": conf, "summary": dict(summary),
                "prefix_changed": prefix_changed, "prefix_chars": prefix_chars, "used": used, "role": role,
                "key": key, "speaker": speaker, "entropy_bits": None if entropy is None else _r(entropy)}

    @staticmethod
    def _check_bridge(B: BridgeSide | None, mode: str, donor: Any) -> None:
        if mode != "solo" and (B is None or B.module is None or B.stats is None):
            raise ValueError(f"mode {mode!r} needs a translator and donor stats")
        if mode in ("merged", "persistent") and donor is None:
            raise ValueError(f"mode {mode!r} needs a donor")
        if mode == "mean" and B.stats.H_const is None:
            raise ValueError("mode 'mean' needs the constant donor input (stats.H_const)")

    @staticmethod
    def _const(B: BridgeSide) -> tuple | None:
        st = B.stats
        if st is None:
            return None
        return st.H_const, st.H_const_raw, (st.C_const if B.use_conf else None)

    # -- lanes ----------------------------------------------------------------------------------------
    def _lane(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
              direction: str = "nq", bi_policy: str = "confidence") -> Iterator[dict]:
        if mode not in MODES:
            raise ValueError(f"unknown lane mode {mode!r}")
        if direction == "bi":
            return self._lane_bi(prompt, mode, temperature, top_p, seed, bi_policy)
        if direction == ARBITER_DIRECTION:
            return self._lane_arbiter(prompt, mode, temperature, top_p, seed, bi_policy)
        if direction == COUPLED_DIRECTION:
            return self._lane_coupled(prompt, mode, temperature, top_p, seed, bi_policy)
        if direction in (COUPLED23_DIRECTION, FREEFORM_DIRECTION):
            return self._lane_coupled23(prompt, mode, temperature, top_p, seed, bi_policy, direction=direction)
        if self.bridges.get(direction) is None:
            raise ValueError(f"direction {direction!r} is not loaded")
        return self._lane_oneway(prompt, mode, temperature, top_p, seed, direction)

    @torch.no_grad()
    def _lane_oneway(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
                     direction: str) -> Iterator[dict]:
        B = self.bridges[direction]
        R, D = self.models[direction[0]], self.models[direction[1]]
        self._check_bridge(B, mode, D.stack)
        r_ids = R.tok.encode(prompt, add_special_tokens=False)
        if not r_ids:
            raise ValueError("empty prompt tokenization")
        buf = b"".join(R.spell[t] for t in r_ids)
        if buf != prompt.encode("utf-8"):
            raise ValueError(f"the {MODEL_FIELDS[R.key]} tokenizer does not spell the prompt back byte for byte")
        n0 = len(buf)
        const = self._const(B)
        gen = torch.Generator().manual_seed(seed)
        hist: dict[int, tuple] = {}
        last_q: list[int] | None = None
        last: dict[str, Any] | None = None
        shown = ""
        live = mode in ("merged", "persistent")
        run_donor = (live or self.shadow_donor) and D.stack is not None
        while True:
            cur = len(r_ids) - 1
            changed, d, prefix = False, None, ""
            if run_donor:
                prefix = live_gen.strict_utf8_prefix(buf)  # rule 7: complete UTF-8 chars only
                q_ids = D.tok.encode(prefix, add_special_tokens=False)
                if q_ids and q_ids == last_q and last is not None:
                    d = last
                elif q_ids:
                    d = self._donor_forward(q_ids, B)
                    last_q, last, changed = q_ids, d, True
            feats = None
            if mode == "mean":
                feats = {cur: const}
            elif live:
                hist[cur] = const if d is None else (d["H"], d["Hr"], d["C"])  # no donor token yet: constant
                feats = {cur: hist[cur]} if mode == "merged" else dict(hist)
            logits, bridge_ev, r_layers, r_summary = self._receiver_pass(R, r_ids, B, mode, feats)
            nxt = live_gen._sample_next_token(logits, temperature=temperature, top_p=top_p, gen=gen)
            text_now = live_gen.strict_utf8_prefix(buf[n0:] + R.spell[nxt])
            piece = text_now[len(shown):] if text_now.startswith(shown) else text_now
            donor_ev = None
            if run_donor:
                donor_ev = self._payload(D.key, role="donor", layers=d["layers"] if d else {},
                                         summary=d["summary"] if d else {}, conf=d["conf"] if d else None,
                                         entropy=d["conf"]["entropy_bits"] if d else None, used=live,
                                         donor_layers=B.donor_layers, prefix_changed=changed, prefix_chars=len(prefix))
            rec_ev = self._payload(R.key, role="receiver", layers=r_layers, summary=r_summary,
                                   entropy=entropy_bits(logits), used=bridge_ev is not None, speaker=True)
            yield {"token_id": int(nxt), "text": piece, "donor": donor_ev, "receiver": rec_ev, "bridge": bridge_ev,
                   "direction": direction, "speaker": R.key, MODEL_FIELDS[R.key]: rec_ev, MODEL_FIELDS[D.key]: donor_ev,
                   "bridge_" + direction: bridge_ev, "bridge_" + other_direction(direction): None}
            r_ids.append(nxt)
            buf += R.spell[nxt]
            shown = text_now

    def _pair(self, pool: ThreadPoolExecutor | None, fq: Callable[[], Any], fn: Callable[[], Any]) -> dict[str, Any]:
        """Run the Qwen and Nemotron halves of a bi step, concurrently when ``pool`` is set."""
        if pool is None:
            return {"q": fq(), "n": fn()}
        futs = {"q": pool.submit(_no_grad(fq)), "n": pool.submit(_no_grad(fn))}
        return {k: f.result() for k, f in futs.items()}

    @torch.no_grad()
    def _lane_bi(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
                 bi_policy: str) -> Iterator[dict]:
        M = self.models
        Bin = {"n": self.bridges["nq"], "q": self.bridges["qn"]}  # receiver key -> its incoming bridge
        for k, B in Bin.items():
            self._check_bridge(B, mode, M[other_model(k)].stack)
        buf = prompt.encode("utf-8")
        ids: dict[str, list[int]] = {}
        for k in MODEL_KEYS:
            ids[k] = M[k].tok.encode(prompt, add_special_tokens=False)
            if not ids[k]:
                raise ValueError("empty prompt tokenization")
            if b"".join(M[k].spell[t] for t in ids[k]) != buf:
                raise ValueError(f"the {MODEL_FIELDS[k]} tokenizer does not spell the prompt back byte for byte")
        n0 = len(buf)
        tail = Utf8Tail()
        tail.feed(buf)
        gen = torch.Generator().manual_seed(seed)
        live = mode in ("merged", "persistent")
        run_donor = live or self.shadow_donor
        const = {k: self._const(Bin[k]) for k in MODEL_KEYS}
        hist: dict[str, dict[int, tuple]] = {"q": {}, "n": {}}  # receiver -> {offset in its own bytes: feats}
        donor_cache: dict[str, tuple[list[int] | None, dict | None]] = {"q": (None, None), "n": (None, None)}
        enc_cache: dict[str, tuple[str | None, list[int]]] = {"q": (None, []), "n": (None, [])}
        last: str | None = None
        run = 0
        shown = ""
        pool = ThreadPoolExecutor(2, thread_name_prefix="nemoqwen-bi") if self.parallel else None

        def enc(k: str, text: str) -> list[int]:
            if enc_cache[k][0] != text:
                enc_cache[k] = (text, M[k].tok.encode(text, add_special_tokens=False))
            return enc_cache[k][1]

        try:
            while True:
                prefix = live_gen.strict_utf8_prefix(buf)  # rule 7: complete UTF-8 chars only
                pending = tail.pending
                for k in MODEL_KEYS:  # the last speaker keeps its own ids; the other reads the prefix
                    if k != last:
                        ids[k] = enc(k, prefix)
                synced = {k: k == last or not pending for k in MODEL_KEYS}

                def donor_job(k: str) -> tuple[dict | None, bool]:  # model k as the donor of other_model(k)
                    if not run_donor:
                        return None, False
                    qi = enc(k, prefix)
                    c_ids, c_d = donor_cache[k]
                    if qi and qi == c_ids and c_d is not None:
                        return c_d, False
                    if not qi:
                        return None, False
                    d = self._donor_forward(qi, Bin[other_model(k)], collect=False)
                    donor_cache[k] = (list(qi), d)
                    return d, True

                dres = self._pair(pool, lambda: donor_job("q"), lambda: donor_job("n"))

                def recv_job(k: str) -> tuple:  # model k as the receiver of other_model(k)
                    B, R = Bin[k], M[k]
                    d = dres[other_model(k)][0]
                    cur = len(ids[k]) - 1
                    feats = None
                    if mode == "mean":
                        feats = {cur: const[k]}
                    elif live:
                        fc = const[k] if d is None else (d["H"], d["Hr"], d["C"])
                        offs = list(itertools.accumulate(len(R.spell[t]) for t in ids[k]))
                        hist[k][offs[-1]] = fc
                        feats = {cur: fc} if mode == "merged" else \
                            {p: hist[k][o] for p, o in enumerate(offs) if o in hist[k]}
                    return self._receiver_pass(R, ids[k], B, mode, feats)

                rres = self._pair(pool, lambda: recv_job("q"), lambda: recv_job("n"))
                H = {k: entropy_bits(rres[k][0]) for k in MODEL_KEYS}
                if last is None or not shown or not shown[-1].isalnum():
                    boundary = True
                else:
                    boundary = starts_word(M[last].spell[int(rres[last][0].argmax())])
                spk, why = choose_speaker(bi_policy, last, run, H, {k for k in MODEL_KEYS if synced[k]}, boundary)
                if not synced[spk]:
                    raise RuntimeError(f"speaker {spk!r} cannot continue a half-written UTF-8 character")
                nxt = live_gen._sample_next_token(rres[spk][0], temperature=temperature, top_p=top_p, gen=gen)
                piece_b = M[spk].spell[nxt]
                text_now = live_gen.strict_utf8_prefix(buf[n0:] + piece_b)
                piece = text_now[len(shown):] if text_now.startswith(shown) else text_now
                P = {}
                for k in MODEL_KEYS:
                    d, changed = dres[k]
                    P[k] = self._payload(k, role="receiver", layers=rres[k][2], summary=rres[k][3],
                                         conf=d["conf"] if d else None, entropy=H[k], used=live,
                                         donor_layers=Bin[other_model(k)].donor_layers, prefix_changed=changed,
                                         prefix_chars=len(prefix) if run_donor else None, speaker=k == spk)
                    P[k]["synced"] = synced[k]
                yield {"token_id": int(nxt), "text": piece, "direction": "bi", "speaker": spk,
                       "speaker_info": {"policy": bi_policy, "reason": why, "H_q": _r(H["q"]), "H_n": _r(H["n"]),
                                        "boundary": boundary, "switched": last is not None and spk != last,
                                        "eligible": [k for k in MODEL_KEYS if synced[k]]},
                       "qwen": P["q"], "nemotron": P["n"], "bridge_nq": rres["n"][1], "bridge_qn": rres["q"][1],
                       "donor": P[other_model(spk)], "receiver": P[spk], "bridge": rres[spk][1]}
                if spk != last:
                    ids[spk] = list(ids[spk])  # its view was the prefix encoding; it now continues from it
                    run = 0
                ids[spk].append(nxt)
                run += 1
                buf += piece_b
                tail.feed(piece_b)
                last = spk
                shown = text_now
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    @torch.no_grad()
    def _lane_coupled(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
                      bi_policy: str) -> Iterator[dict]:
        """True single-pass simultaneous closed-loop ``Q ⇄ LaM ⇄ N`` co-evolution lane."""
        from blammoe.pilot import coupled_lam_30b as cl
        if self.coupled_lam is None:
            raise ValueError("direction 'coupled' requires coupled_lam to be loaded")
        if mode == "mean":
            raise ValueError("mode 'mean' is not supported for direction 'coupled'; use 'merged', 'solo', or 'compare'")
        M = self.models
        buf = prompt.encode("utf-8")
        ids: dict[str, list[int]] = {}
        for k in MODEL_KEYS:
            ids[k] = M[k].tok.encode(prompt, add_special_tokens=False)
            if not ids[k]:
                raise ValueError("empty prompt tokenization")
            if b"".join(M[k].spell[t] for t in ids[k]) != buf:
                raise ValueError(f"the {MODEL_FIELDS[k]} tokenizer does not spell the prompt back byte for byte")
        n0 = len(buf)
        tail = Utf8Tail()
        tail.feed(buf)
        gen = torch.Generator().manual_seed(seed)
        inject = mode != "solo"
        stages = self.coupled_lam.stages
        q_st = [ql for ql, _ in stages]
        n_st = [nl for _, nl in stages]
        enc_cache: dict[str, tuple[str | None, list[int]]] = {"q": (None, []), "n": (None, [])}
        last: str | None = None
        run = 0
        shown = ""
        pool = ThreadPoolExecutor(2, thread_name_prefix="nemoqwen-coupled") if self.parallel else None

        def enc(k: str, text: str) -> list[int]:
            if enc_cache[k][0] != text:
                enc_cache[k] = (text, M[k].tok.encode(text, add_special_tokens=False))
            return enc_cache[k][1]

        try:
            while True:
                prefix = live_gen.strict_utf8_prefix(buf)
                pending = tail.pending
                for k in MODEL_KEYS:
                    if k != last:
                        ids[k] = enc(k, prefix)
                synced = {k: k == last or not pending for k in MODEL_KEYS}

                step_inject = inject and (not pending)  # Rule 7: never share activations from a partial UTF-8 byte
                with ExpertTelemetryCollector(M["q"].stack) as qcol, ExpertTelemetryCollector(M["n"].stack) as ncol:
                    lg_q, lg_n, s_gates = cl.coupled_live_step_logits(
                        M["q"].stack, M["n"].stack, ids["q"], ids["n"], self.coupled_lam,
                        inject=step_inject, pool=pool,
                    )
                layers_by = {"q": qcol.layers(), "n": ncol.layers()}
                sum_by = {"q": qcol.summary(layers_by["q"]), "n": ncol.summary(layers_by["n"])}
                logits_by = {"q": lg_q, "n": lg_n}
                H = {k: entropy_bits(logits_by[k]) for k in MODEL_KEYS}

                if last is None or not shown or not shown[-1].isalnum():
                    boundary = True
                else:
                    boundary = starts_word(M[last].spell[int(logits_by[last].argmax())])
                spk, why = choose_speaker(bi_policy, last, run, H, {k for k in MODEL_KEYS if synced[k]}, boundary)
                if not synced[spk]:
                    raise RuntimeError(f"speaker {spk!r} cannot continue a half-written UTF-8 character")
                nxt = live_gen._sample_next_token(logits_by[spk], temperature=temperature, top_p=top_p, gen=gen)
                piece_b = M[spk].spell[nxt]
                text_now = live_gen.strict_utf8_prefix(buf[n0:] + piece_b)
                piece = text_now[len(shown):] if text_now.startswith(shown) else text_now

                S_n = len(stages)
                g_qn_vals = [sg["g_qn"] for sg in s_gates]
                g_nq_vals = [sg["g_nq"] for sg in s_gates]
                br_nq = {
                    "arm": "CoupledStageLaM", "source": "coupled_1pass" if step_inject else "solo",
                    "mean_gate": _r(sum(g_qn_vals) / max(1, S_n)),
                    "gates_by_layer": {str(nl): _r(g_qn_vals[s]) for s, (_, nl) in enumerate(stages)},
                    "slot_weights_by_layer": {str(nl): [1.0 if j == s else 0.0 for j in range(S_n)] for s, (_, nl) in enumerate(stages)},
                    "slot_layers": list(q_st), "direction": "nq", "kind": "coupled", "family": "moe_band",
                } if step_inject else None
                br_qn = {
                    "arm": "CoupledStageLaM", "source": "coupled_1pass" if step_inject else "solo",
                    "mean_gate": _r(sum(g_nq_vals) / max(1, S_n)),
                    "gates_by_layer": {str(ql): _r(g_nq_vals[s]) for s, (ql, _) in enumerate(stages)},
                    "slot_weights_by_layer": {str(ql): [1.0 if j == s else 0.0 for j in range(S_n)] for s, (ql, _) in enumerate(stages)},
                    "slot_layers": list(n_st), "direction": "qn", "kind": "coupled", "family": "moe_band",
                } if step_inject else None
                P = {
                    "q": self._payload("q", role="receiver", layers=layers_by["q"], summary=sum_by["q"],
                                       entropy=H["q"], used=step_inject, donor_layers=n_st,
                                       prefix_changed=True, prefix_chars=len(prefix), speaker=(spk == "q")),
                    "n": self._payload("n", role="receiver", layers=layers_by["n"], summary=sum_by["n"],
                                       entropy=H["n"], used=step_inject, donor_layers=q_st,
                                       prefix_changed=True, prefix_chars=len(prefix), speaker=(spk == "n")),
                }
                P["q"]["synced"] = synced["q"]
                P["n"]["synced"] = synced["n"]
                br_spk = br_nq if spk == "n" else br_qn
                yield {"token_id": int(nxt), "text": piece, "direction": COUPLED_DIRECTION, "speaker": spk,
                       "speaker_info": {"policy": bi_policy, "reason": why, "H_q": _r(H["q"]), "H_n": _r(H["n"]),
                                        "boundary": boundary, "switched": last is not None and spk != last,
                                        "eligible": [k for k in MODEL_KEYS if synced[k]]},
                       "qwen": P["q"], "nemotron": P["n"], "bridge_nq": br_nq, "bridge_qn": br_qn,
                       "donor": P[other_model(spk)], "receiver": P[spk], "bridge": br_spk}
                if spk != last:
                    ids[spk] = list(ids[spk])
                    run = 0
                ids[spk].append(nxt)
                run += 1
                buf += piece_b
                tail.feed(piece_b)
                last = spk
                shown = text_now
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    @torch.no_grad()
    def _lane_arbiter(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
                      bi_policy: str) -> Iterator[dict]:
        """47-layer bidirectional Meta-Arbiter switchboard lane (``Q ⇄ Arbiter ⇄ N``)."""
        from blammoe.pilot import arbiter_lam_30b as arb
        if self.arbiter_lam is None or self.bridges.get("nq") is None or self.bridges.get("qn") is None:
            raise ValueError("direction 'arbiter' requires arbiter_lam and both nq/qn bridges")
        if mode == "mean":
            raise ValueError("mode 'mean' is not supported for direction 'arbiter'; use 'merged', 'solo', or 'compare'")
        M = self.models
        B_nq, B_qn = self.bridges["nq"], self.bridges["qn"]
        buf = prompt.encode("utf-8")
        ids: dict[str, list[int]] = {}
        for k in MODEL_KEYS:
            ids[k] = M[k].tok.encode(prompt, add_special_tokens=False)
            if not ids[k]:
                raise ValueError("empty prompt tokenization")
            if b"".join(M[k].spell[t] for t in ids[k]) != buf:
                raise ValueError(f"the {MODEL_FIELDS[k]} tokenizer does not spell the prompt back byte for byte")
        n0 = len(buf)
        tail = Utf8Tail()
        tail.feed(buf)
        gen = torch.Generator().manual_seed(seed)
        inject = mode != "solo"
        enc_cache: dict[str, tuple[str | None, list[int]]] = {"q": (None, []), "n": (None, [])}
        last: str | None = None
        run = 0
        shown = ""
        pool = ThreadPoolExecutor(2, thread_name_prefix="nemoqwen-arbiter") if self.parallel else None

        def enc(k: str, text: str) -> list[int]:
            if enc_cache[k][0] != text:
                enc_cache[k] = (text, M[k].tok.encode(text, add_special_tokens=False))
            return enc_cache[k][1]

        try:
            while True:
                prefix = live_gen.strict_utf8_prefix(buf)
                pending = tail.pending
                for k in MODEL_KEYS:
                    if k != last:
                        ids[k] = enc(k, prefix)
                synced = {k: k == last or not pending for k in MODEL_KEYS}

                step_inject = inject and (not pending)  # Rule 7: never share activations from a partial UTF-8 byte
                with ExpertTelemetryCollector(M["q"].stack) as qcol, ExpertTelemetryCollector(M["n"].stack) as ncol:
                    lg_q, lg_n, tel = arb.arbiter_live_step_logits(
                        M["q"].stack, M["n"].stack, ids["q"], ids["n"], B_nq, B_qn, self.arbiter_lam,
                        inject=step_inject, pool=pool,
                    )
                layers_by = {"q": qcol.layers(), "n": ncol.layers()}
                sum_by = {"q": qcol.summary(layers_by["q"]), "n": ncol.summary(layers_by["n"])}
                logits_by = {"q": lg_q, "n": lg_n}
                H = {k: entropy_bits(logits_by[k]) for k in MODEL_KEYS}

                if last is None or not shown or not shown[-1].isalnum():
                    boundary = True
                else:
                    boundary = starts_word(M[last].spell[int(logits_by[last].argmax())])
                spk, why = choose_speaker(bi_policy, last, run, H, {k for k in MODEL_KEYS if synced[k]}, boundary)
                if not synced[spk]:
                    raise RuntimeError(f"speaker {spk!r} cannot continue a half-written UTF-8 character")
                nxt = live_gen._sample_next_token(logits_by[spk], temperature=temperature, top_p=top_p, gen=gen)
                piece_b = M[spk].spell[nxt]
                text_now = live_gen.strict_utf8_prefix(buf[n0:] + piece_b)
                piece = text_now[len(shown):] if text_now.startswith(shown) else text_now

                probs = tel["probs"]
                n_d = max(1, len(probs))
                mean_p_qn = sum(r[0] for r in probs) / n_d
                mean_p_nq = sum(r[1] for r in probs) / n_d
                mean_p_off = sum(r[2] for r in probs) / n_d
                g_nq = tel["gates_nq"]
                g_qn = tel["gates_qn"]
                br_nq = {
                    "arm": "ArbiterBiLaM", "source": "arbiter" if step_inject else "solo",
                    "mean_gate": _r(sum(g_nq.values()) / max(1, len(g_nq))),
                    "gates_by_layer": {str(k): _r(v) for k, v in g_nq.items()},
                    "slot_weights_by_layer": tel["slots_nq"],
                    "slot_layers": list(B_nq.donor_layers), "direction": "nq", "kind": "arbiter",
                    "family": B_nq.family,
                } if step_inject else None
                br_qn = {
                    "arm": "ArbiterBiLaM", "source": "arbiter" if step_inject else "solo",
                    "mean_gate": _r(sum(g_qn.values()) / max(1, len(g_qn))),
                    "gates_by_layer": {str(k): _r(v) for k, v in g_qn.items()},
                    "slot_weights_by_layer": tel["slots_qn"],
                    "slot_layers": list(B_qn.donor_layers), "direction": "qn", "kind": "arbiter",
                    "family": B_qn.family,
                } if step_inject else None
                P = {
                    "q": self._payload("q", role="receiver", layers=layers_by["q"], summary=sum_by["q"],
                                       entropy=H["q"], used=step_inject, donor_layers=B_nq.donor_layers,
                                       prefix_changed=True, prefix_chars=len(prefix), speaker=(spk == "q")),
                    "n": self._payload("n", role="receiver", layers=layers_by["n"], summary=sum_by["n"],
                                       entropy=H["n"], used=step_inject, donor_layers=B_qn.donor_layers,
                                       prefix_changed=True, prefix_chars=len(prefix), speaker=(spk == "n")),
                }
                P["q"]["synced"] = synced["q"]
                P["n"]["synced"] = synced["n"]
                br_spk = br_nq if spk == "n" else br_qn
                yield {"token_id": int(nxt), "text": piece, "direction": ARBITER_DIRECTION, "speaker": spk,
                       "speaker_info": {"policy": bi_policy, "reason": why, "H_q": _r(H["q"]), "H_n": _r(H["n"]),
                                        "boundary": boundary, "switched": last is not None and spk != last,
                                        "eligible": [k for k in MODEL_KEYS if synced[k]]},
                       "arbiter_info": {"mean_p_qn": _r(mean_p_qn), "mean_p_nq": _r(mean_p_nq),
                                        "mean_p_off": _r(mean_p_off), "p_speak_q": _r(tel["p_speak_q"]),
                                        "probs": probs},
                       "qwen": P["q"], "nemotron": P["n"], "bridge_nq": br_nq, "bridge_qn": br_qn,
                       "donor": P[other_model(spk)], "receiver": P[spk], "bridge": br_spk}
                if spk != last:
                    ids[spk] = list(ids[spk])
                    run = 0
                ids[spk].append(nxt)
                run += 1
                buf += piece_b
                tail.feed(piece_b)
                last = spk
                shown = text_now
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    @torch.no_grad()
    def _lane_coupled23(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
                        bi_policy: str, *, direction: str = COUPLED23_DIRECTION) -> Iterator[dict]:
        """Full 23-stage (47-layer) 1-pass coupled + prev-token carryover / Freeform Conductor lane."""
        from blammoe.pilot import coupled23_lam_30b as c23
        if self.coupled23_lam is None:
            raise ValueError(f"direction {direction!r} requires coupled23_lam to be loaded")
        if mode == "mean":
            raise ValueError(f"mode 'mean' is not supported for direction {direction!r}; use 'merged', 'solo', or 'compare'")
        M = self.models
        buf = prompt.encode("utf-8")
        ids: dict[str, list[int]] = {}
        for k in MODEL_KEYS:
            ids[k] = M[k].tok.encode(prompt, add_special_tokens=False)
            if not ids[k]:
                raise ValueError("empty prompt tokenization")
            if b"".join(M[k].spell[t] for t in ids[k]) != buf:
                raise ValueError(f"the {MODEL_FIELDS[k]} tokenizer does not spell the prompt back byte for byte")
        n0 = len(buf)
        tail = Utf8Tail()
        tail.feed(buf)
        gen = torch.Generator().manual_seed(seed)
        inject = mode != "solo"
        sched_name = "freeform" if direction == FREEFORM_DIRECTION else "lockstep"
        q_be = list(self.coupled23_lam.q_band_ends)
        n_be = list(self.coupled23_lam.n_band_ends)
        prev_bands_q: list[torch.Tensor | None] | None = None
        prev_bands_n: list[torch.Tensor | None] | None = None
        enc_cache: dict[str, tuple[str | None, list[int]]] = {"q": (None, []), "n": (None, [])}
        last: str | None = None
        run = 0
        shown = ""
        pool = ThreadPoolExecutor(2, thread_name_prefix="nemoqwen-c23") if self.parallel else None

        def enc(k: str, text: str) -> list[int]:
            if enc_cache[k][0] != text:
                enc_cache[k] = (text, M[k].tok.encode(text, add_special_tokens=False))
            return enc_cache[k][1]

        try:
            while True:
                prefix = live_gen.strict_utf8_prefix(buf)
                pending = tail.pending
                for k in MODEL_KEYS:
                    if k != last:
                        ids[k] = enc(k, prefix)
                synced = {k: k == last or not pending for k in MODEL_KEYS}

                step_inject = inject and (not pending)  # Rule 7: never share activations from a partial UTF-8 byte
                with ExpertTelemetryCollector(M["q"].stack) as qcol, ExpertTelemetryCollector(M["n"].stack) as ncol:
                    lg_q, lg_n, tel = c23.coupled23_live_step_logits(
                        M["q"].stack, M["n"].stack, ids["q"], ids["n"], self.coupled23_lam,
                        schedule=sched_name,
                        prev_bands_q=prev_bands_q if step_inject else None,
                        prev_bands_n=prev_bands_n if step_inject else None,
                        inject=step_inject, pool=pool,
                    )
                if not pending:
                    prev_bands_q = tel["bands_q"]
                    prev_bands_n = tel["bands_n"]
                layers_by = {"q": qcol.layers(), "n": ncol.layers()}
                sum_by = {"q": qcol.summary(layers_by["q"]), "n": ncol.summary(layers_by["n"])}
                logits_by = {"q": lg_q, "n": lg_n}
                H = {k: entropy_bits(logits_by[k]) for k in MODEL_KEYS}

                if last is None or not shown or not shown[-1].isalnum():
                    boundary = True
                else:
                    boundary = starts_word(M[last].spell[int(logits_by[last].argmax())])
                spk, why = choose_speaker(bi_policy, last, run, H, {k for k in MODEL_KEYS if synced[k]}, boundary)
                if not synced[spk]:
                    raise RuntimeError(f"speaker {spk!r} cannot continue a half-written UTF-8 character")
                nxt = live_gen._sample_next_token(logits_by[spk], temperature=temperature, top_p=top_p, gen=gen)
                piece_b = M[spk].spell[nxt]
                text_now = live_gen.strict_utf8_prefix(buf[n0:] + piece_b)
                piece = text_now[len(shown):] if text_now.startswith(shown) else text_now

                g_nq = tel["gates_nq"]
                g_qn = tel["gates_qn"]
                src_lbl = ("freeform_47L" if direction == FREEFORM_DIRECTION else "coupled23_47L") if step_inject else "solo"
                br_nq = {
                    "arm": "Coupled23FreeformLaM", "source": src_lbl,
                    "mean_gate": _r(sum(g_nq.values()) / max(1, len(g_nq))),
                    "gates_by_layer": {str(k): _r(v) for k, v in g_nq.items()},
                    "slot_weights_by_layer": tel["slots_nq"],
                    "slot_layers": list(q_be), "direction": "nq", "kind": "coupled23", "family": "moe_band",
                } if step_inject else None
                br_qn = {
                    "arm": "Coupled23FreeformLaM", "source": src_lbl,
                    "mean_gate": _r(sum(g_qn.values()) / max(1, len(g_qn))),
                    "gates_by_layer": {str(k): _r(v) for k, v in g_qn.items()},
                    "slot_weights_by_layer": tel["slots_qn"],
                    "slot_layers": list(n_be), "direction": "qn", "kind": "coupled23", "family": "moe_band",
                } if step_inject else None
                P = {
                    "q": self._payload("q", role="receiver", layers=layers_by["q"], summary=sum_by["q"],
                                       entropy=H["q"], used=step_inject, donor_layers=n_be,
                                       prefix_changed=True, prefix_chars=len(prefix), speaker=(spk == "q")),
                    "n": self._payload("n", role="receiver", layers=layers_by["n"], summary=sum_by["n"],
                                       entropy=H["n"], used=step_inject, donor_layers=q_be,
                                       prefix_changed=True, prefix_chars=len(prefix), speaker=(spk == "n")),
                }
                P["q"]["synced"] = synced["q"]
                P["n"]["synced"] = synced["n"]
                br_spk = br_nq if spk == "n" else br_qn
                yield {"token_id": int(nxt), "text": piece, "direction": direction, "speaker": spk,
                       "speaker_info": {"policy": bi_policy, "reason": why, "H_q": _r(H["q"]), "H_n": _r(H["n"]),
                                        "boundary": boundary, "switched": last is not None and spk != last,
                                        "eligible": [k for k in MODEL_KEYS if synced[k]]},
                       "conductor_info": {"schedule": "".join(s.upper() for s in tel["schedule"]),
                                          "did_loopback": bool(tel["did_loopback"])},
                       "qwen": P["q"], "nemotron": P["n"], "bridge_nq": br_nq, "bridge_qn": br_qn,
                       "donor": P[other_model(spk)], "receiver": P[spk], "bridge": br_spk}
                if spk != last:
                    ids[spk] = list(ids[spk])
                    run = 0
                ids[spk].append(nxt)
                run += 1
                buf += piece_b
                tail.feed(piece_b)
                last = spk
                shown = text_now
        finally:
            if pool is not None:
                pool.shutdown(wait=True)

    @classmethod
    def from_bridges(cls, stacks: dict[str, Any], toks: dict[str, Any], spells: dict[str, list[bytes] | None],
                     bridges: dict[str, BridgeSide], *, default_direction: str | None = None,
                     eos: dict[str, set[int]] | None = None, names: dict[str, str] | None = None,
                     coupled_lam: Any = None, arbiter_lam: Any = None, coupled23_lam: Any = None,
                     **kw: Any) -> "DualModelChatEngine":
        """Engine from per-model dicts (keys ``q``, ``n``) and the loaded bridges (``nq`` and/or
        ``qn``): the first loaded of ``nq``, ``qn`` is the primary direction, the other the reverse."""
        loaded = [d for d in DIRECTIONS if bridges.get(d) is not None]
        if not loaded and coupled_lam is None and coupled23_lam is None:
            raise ValueError("need at least one bridge, coupled_lam, or coupled23_lam")
        orig_loaded = list(loaded)
        if not loaded:
            if coupled23_lam is not None:
                q_st = list(coupled23_lam.q_band_ends)
                bridges = {"nq": BridgeSide("nq", None, q_st, None, arm="Coupled23FreeformLaM", family="moe_band")}
            else:
                q_st = [ql for ql, _ in coupled_lam.stages]
                bridges = {"nq": BridgeSide("nq", None, q_st, None, arm="CoupledStageLaM", family="moe_band")}
            loaded = ["nq"]
        p = loaded[0]
        rk, dk = p[0], p[1]
        B = bridges[p]
        rev = bridges.get(other_direction(p))
        eos, names = eos or {}, names or {}
        if default_direction is not None:
            d_def = default_direction
        elif not orig_loaded:
            d_def = COUPLED23_DIRECTION if coupled23_lam is not None else COUPLED_DIRECTION
        elif arbiter_lam is not None:
            d_def = ARBITER_DIRECTION
        elif rev is not None:
            d_def = "bi"
        else:
            d_def = p
        return cls(stacks[rk], stacks[dk], toks[rk], toks[dk], spells[rk], B.module, B.donor_layers, B.stats,
                   arm=B.arm, W_eff=B.W_eff, b_eff=B.b_eff, family=B.family, direction=p, reverse=rev,
                   spell_d=spells.get(dk), eos_ids=eos.get(rk), eos_ids_d=eos.get(dk),
                   receiver_name=names.get(rk), donor_name=names.get(dk),
                   default_direction=d_def, coupled_lam=coupled_lam, arbiter_lam=arbiter_lam,
                   coupled23_lam=coupled23_lam, **kw)


# --------------------------------------------------------------------------------------------
# Mock engine: same events, synthetic full-size telemetry, no torch models.
# --------------------------------------------------------------------------------------------

MOCK_DONOR_LAYERS = [1, 7, 11, 17, 23, 29, 35, 41, 47]  # latent_dt_all_seeds_ckpt.pt donor_layers (Q, nq)
MOCK_READER_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
MOCK_QN_DONOR_LAYERS = [1, 6, 13, 20, 27, 34, 40, 45, 51]  # donor_stats_moe_cum.pt donor_layers (N, qn)
MOCK_QN_READER_LAYERS = list(range(1, 48, 2))  # Qwen3's 24 receiving MoE layers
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
    """Deterministic stand-in with real-sized telemetry (no models) for all three directions.
    ``replies`` overrides the canned answers (the text each lane streams before ``</s>``);
    ``delay_s`` paces tokens; ``direction`` is the default direction."""

    MOCK_EOS = 2

    def __init__(self, *, delay_s: float = 0.0, replies: tuple[str, ...] | None = None, direction: str = "nq",
                 **kw: Any):
        self.delay_s = float(delay_s)
        self.replies = tuple(replies) if replies else _MOCK_REPLIES
        self.eos_ids = {self.MOCK_EOS}
        self.model_specs = {
            "q": {"model": QWEN_NAME + " (mock)", "kind": "qwen3_moe", "moe_layers": list(range(48)),
                  "n_blocks": 48, "n_experts": 128, "top_k": 8},
            "n": {"model": NEMOTRON_NAME + " (mock)", "kind": "nemotron_h", "moe_layers": list(MOCK_READER_LAYERS),
                  "n_blocks": 52, "n_experts": 128, "top_k": 6},
        }
        self.bridge_specs = {
            "nq": {"arm": "mock_XXS_geom", "layers": list(MOCK_READER_LAYERS), "donor_layers": list(MOCK_DONOR_LAYERS),
                   "n_slots": len(MOCK_DONOR_LAYERS), "translator": "MockLatentDecisionTransformer",
                   "n_params": 28776, "kind": "latent", "direction": "nq"},
            "qn": {"arm": "mock_vgru_vertical", "layers": list(MOCK_QN_READER_LAYERS),
                   "donor_layers": list(MOCK_QN_DONOR_LAYERS), "n_slots": len(MOCK_QN_DONOR_LAYERS),
                   "translator": "MockVerticalGRURouter", "n_params": 1_789_674, "kind": "router", "direction": "qn"},
        }
        self.primary = "nq"
        if direction in ALL_DIRECTIONS:
            self.directions = list(ALL_DIRECTIONS)
        elif direction in VALID_DIRECTIONS:
            self.directions = list(VALID_DIRECTIONS)
        else:
            raise ValueError(f"direction must be one of {list(VALID_DIRECTIONS)}, not {direction!r}")
        self.default_direction = direction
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

    def _bridge(self, rng: random.Random, step: int, mode: str, direction: str) -> dict[str, Any]:
        spec = self.bridge_specs[direction]
        live = mode != "mean"
        layers, slots_l = spec["layers"], spec["donor_layers"]
        gates, slots = {}, {}
        for j, li in enumerate(layers):
            z = -2.2 + (1.4 * math.sin(step * 0.45 + j * 0.6) + rng.gauss(0, 0.35) if live else 0.25 * math.sin(j))
            gates[str(li)] = _r(1 / (1 + math.exp(-z)))
            rel = (j + 0.5) / len(layers) * (len(slots_l) - 1)
            sc = [-(k - rel) ** 2 / 3.0 + (rng.gauss(0, 0.6) if live else 0.0) for k in range(len(slots_l))]
            m = max(sc)
            ex = [math.exp(s - m) for s in sc]
            slots[str(li)] = [_r(e / sum(ex)) for e in ex]
        return {"arm": spec["arm"], "source": {"mean": "const", "merged": "live"}.get(mode, "live_history"),
                "mean_gate": _r(sum(gates.values()) / len(gates)), "gates_by_layer": gates,
                "slot_weights_by_layer": slots, "slot_layers": list(slots_l), "direction": direction,
                "kind": spec["kind"], "family": spec.get("family", "moe_cum")}

    def _payload(self, key: str, layers: dict, *, role: str, conf: dict | None, entropy: float, used: bool,
                 changed: bool, prefix_chars: int, speaker: bool, donor_layers: list[int]) -> dict[str, Any]:
        spec = self.model_specs[key]
        return {"model": spec["model"], "n_experts": spec["n_experts"], "top_k": spec["top_k"], "layers": layers,
                "donor_layers": list(donor_layers), "conf": conf, "summary": self._summary(layers),
                "prefix_changed": changed, "prefix_chars": prefix_chars, "used": used, "role": role, "key": key,
                "speaker": speaker, "entropy_bits": _r(entropy)}

    def _lane(self, prompt: str, mode: str, temperature: float, top_p: float, seed: int,
              direction: str = "nq", bi_policy: str = "confidence") -> Iterator[dict]:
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
        last: str | None = None
        run = 0
        donor_slots = {"q": MOCK_DONOR_LAYERS, "n": MOCK_QN_DONOR_LAYERS}  # model as donor -> its taps
        while True:
            if self.delay_s:
                time.sleep(self.delay_s)
            rng = random.Random(self._seed(prompt, mode, seed, step) if direction == "nq"
                                else self._seed(prompt, mode, seed, step, direction))
            if step < len(pieces):
                piece = pieces[step]
                tid = 1000 + self._seed(piece) % 130000
            else:
                piece, tid = "", self.MOCK_EOS
            topic = self._seed(piece.strip().lower()) % 97
            q_layers = self._route(rng, self.model_specs["q"]["moe_layers"], 128, 8, topic)
            n_layers = self._route(rng, self.model_specs["n"]["moe_layers"], 128, 6, topic + 5)
            changed = step == 0 or not piece.startswith(" ") or rng.random() < 0.85
            ent = 0.3 + 3.5 * rng.random()
            conf = {"entropy_bits": _r(ent), "max_prob": _r(max(0.05, 1 - ent / 4.5)), "margin": _r(max(0.0, 0.8 - ent / 4.0))}
            live = mode in ("merged", "persistent")
            layers = {"q": q_layers, "n": n_layers}
            if direction in DIRECTIONS:
                rk, dk = direction[0], direction[1]
                bridge = self._bridge(rng, step, mode, direction) if mode != "solo" else None
                ent_r = 0.2 + 3.0 * rng.random()
                P = {dk: self._payload(dk, layers[dk], role="donor", conf=conf, entropy=ent, used=live, changed=changed,
                                       prefix_chars=prefix_chars, speaker=False, donor_layers=donor_slots[dk]),
                     rk: self._payload(rk, layers[rk], role="receiver", conf=None, entropy=ent_r, used=bridge is not None,
                                       changed=True, prefix_chars=prefix_chars, speaker=True, donor_layers=donor_slots[rk])}
                spk, info = rk, None
                bridges = {direction: bridge, other_direction(direction): None}
            else:
                bridges = {d: (self._bridge(rng, step, mode, d) if mode != "solo" else None) for d in DIRECTIONS}
                H = {"q": 0.3 + 3.5 * rng.random(), "n": 0.3 + 3.5 * rng.random()}
                boundary = step == 0 or piece[:1].isspace() or not piece
                spk, why = choose_speaker(bi_policy, last, run, H, {"q", "n"}, boundary)
                info = {"policy": bi_policy, "reason": why, "H_q": _r(H["q"]), "H_n": _r(H["n"]), "boundary": boundary,
                        "switched": last is not None and spk != last, "eligible": ["q", "n"]}
                P = {k: self._payload(k, layers[k], role="receiver", conf=conf if k != spk else None, entropy=H[k],
                                      used=live, changed=changed, prefix_chars=prefix_chars, speaker=k == spk,
                                      donor_layers=donor_slots[k]) for k in MODEL_KEYS}
                P[spk]["synced"] = P[other_model(spk)]["synced"] = True
            ev = {"token_id": tid, "text": piece, "donor": P[other_model(spk)], "receiver": P[spk],
                  "bridge": bridges[spk + other_model(spk)], "direction": direction, "speaker": spk,
                  "qwen": P["q"], "nemotron": P["n"], "bridge_nq": bridges["nq"], "bridge_qn": bridges["qn"]}
            if info is not None:
                ev["speaker_info"] = info
            if direction == ARBITER_DIRECTION:
                pqn = 0.25 + 0.5 * rng.random()
                pnq = (1.0 - pqn) * 0.85
                poff = max(0.0, 1.0 - pqn - pnq)
                ev["arbiter_info"] = {"mean_p_qn": _r(pqn), "mean_p_nq": _r(pnq), "mean_p_off": _r(poff),
                                      "p_speak_q": _r(0.5), "probs": [[_r(pqn), _r(pnq), _r(poff)]]}
            elif direction in (COUPLED23_DIRECTION, FREEFORM_DIRECTION):
                for dk_b in DIRECTIONS:
                    if bridges[dk_b] is not None:
                        bridges[dk_b]["family"] = "moe_band"
                ev["conductor_info"] = {
                    "schedule": "QQNNQQNNQQNNQQNNQN" if direction == FREEFORM_DIRECTION else "QNQNQNQNQNQNQNQNQN",
                    "did_loopback": False,
                }
            yield ev
            run = run + 1 if spk == last else 1
            last = spk
            prefix_chars += len(piece)
            step += 1


# --------------------------------------------------------------------------------------------
# Checkpoints: the saved 30B LatentDecisionTransformer arms and multidomain routers.
# --------------------------------------------------------------------------------------------

ALL_SEEDS_CKPT = "latent_dt_all_seeds_ckpt.pt"
DONOR_STATS = "donor_stats_moe_cum.pt"  # the same stats schema, written for directions without the 4L run
STATS_FILES = (ALL_SEEDS_CKPT, DONOR_STATS)
RIDGES = "ridges_moe_cum.pt"
ROUTER_CKPT = "multidomain_all_seeds_ckpt.pt"
ROUTER_ARMS = ("vgru_vertical", "vgru_reset", "indep_conf_fixed", "indep_noconf")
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
    family: str = "moe_cum"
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


def _load_stats_base(d: Path, family: str = "moe_cum") -> tuple[dict[str, Any], Path]:
    """Layer lists, sizes and fit-split donor statistics: for ``moe_cum`` checks
    ``latent_dt_all_seeds_ckpt.pt`` or ``donor_stats_moe_cum.pt``; for other families (e.g.
    ``moe_band``) loads ``donor_stats_<family>.pt``."""
    candidates = STATS_FILES if family == "moe_cum" else (f"donor_stats_{family}.pt",)
    for name in candidates:
        if (d / name).exists():
            return torch.load(d / name, map_location="cpu", weights_only=False), d / name
    raise FileNotFoundError(f"no donor statistics for family {family!r} in {d}: need {' or '.join(candidates)}")


def _find_arm_file(d: Path, arm: str, seed: str, *, prefer_family: str = "moe_cum") -> tuple[str, dict[str, Any]]:
    """The scale-sweep checkpoint in ``d`` holding ``arm`` for ``seed`` (when ``ARM_FILES`` does not
    name a file that exists there, e.g. ``latent_dt_scale_geom_qn_ckpt.pt``). Prefers
    ``prefer_family`` (default ``moe_cum``) when multiple families contain the same arm name."""
    names = sorted(p.name for p in d.glob("latent_dt_scale_*_ckpt.pt"))
    if (d / ALL_SEEDS_CKPT).exists():
        names.append(ALL_SEEDS_CKPT)
    other_seed, known, fallback = None, set(), None
    for name in names:
        ck = torch.load(d / name, map_location="cpu", weights_only=False)
        by_seed = ck.get("ckpts_by_seed", {})
        if arm in by_seed.get(seed, {}):
            fam = str(ck.get("family") or ck.get("train_args", {}).get("family") or "moe_cum")
            if fam == prefer_family:
                return name, ck
            if fallback is None:
                fallback = (name, ck)
        for v in by_seed.values():
            known |= set(v)
        if other_seed is None and any(arm in v for v in by_seed.values()):
            other_seed = (name, sorted(by_seed))
    if fallback is not None:
        return fallback
    if other_seed is not None:
        raise ValueError(f"seed {seed!r} of arm {arm!r} not in {other_seed[0]} (has {other_seed[1]})")
    raise ValueError(f"unknown arm {arm!r}; {d} holds {sorted(known)} (or pass ckpt_file)")


def load_translator_bundle(ckpt_dir: str | Path, arm: str = "XXS", seed: str | int = "0",
                           ckpt_file: str | None = None) -> TranslatorBundle:
    """Read one trained arm (CPU) from ``ckpt_file`` (default: the file ``ARM_FILES`` lists for
    ``arm`` if it exists in ``ckpt_dir``, else the scale-sweep checkpoint there that holds it). Layer
    lists, sizes and fit-split donor statistics come from ``latent_dt_all_seeds_ckpt.pt`` or
    ``donor_stats_<family>.pt`` (the scale sweeps trained on the same multidomain_v2 fit split)."""
    d = Path(ckpt_dir)
    seed = str(seed)
    fname = ckpt_file or ARM_FILES.get(arm)
    if ckpt_file is None and (fname is None or not (d / fname).exists()):
        fname, ck = _find_arm_file(d, arm, seed)
    else:
        ck = torch.load(d / fname, map_location="cpu", weights_only=False)
    family = str(ck.get("family") or ck.get("train_args", {}).get("family") or "moe_cum")
    base, base_p = (ck, d / fname) if fname == ALL_SEEDS_CKPT else _load_stats_base(d, family=family)
    by_seed = ck["ckpts_by_seed"]
    if seed not in by_seed:
        raise ValueError(f"seed {seed!r} not in {fname} (has {sorted(by_seed)})")
    if arm not in by_seed[seed]:
        raise ValueError(f"arm {arm!r} not in {fname} seed {seed} (has {sorted(by_seed[seed])})")
    sd = dict(by_seed[seed][arm])
    stats = DonorStats(h_mu=base["h_mu"], h_rms=base["h_rms"], conf_mu=base["conf_mu"], conf_sd=base["conf_sd"],
                       H_const=base["H_const_n1"], H_const_raw=base["H_const_r1"], C_const=base["C_const_1"])
    return TranslatorBundle(arm=arm, seed=seed, state_dict=sd, spec=infer_dt_spec(sd, arm),
                            reader_layers=list(base["reader_layers"]), donor_layers=list(base["donor_layers"]),
                            d_reader=int(base["d_reader"]), d_donor=int(base["d_donor"]), n_slots=int(base["n_slots"]),
                            conf_dim=int(base["conf_dim"]), stats=stats, family=family,
                            files=sorted({str(base_p), str(d / fname)}))


def load_ridges(ckpt_dir: str | Path, layers: list[int], dtype: torch.dtype = torch.bfloat16, *,
                ridges_file: str | Path | None = None, expected_family: str | None = None
                ) -> tuple[dict[int, torch.Tensor], dict[int, torch.Tensor]]:
    """The folded WP4 ridge maps ``W_eff[l] [K, d_donor, d_reader]``, ``b_eff[l] [K, d_reader]`` for
    ``layers``, memory-mapped (the file is ~2.3 GB; only the selected layers are read).
    ``ridges_file``: another file (absolute, or relative to ``ckpt_dir``) than ``ridges_moe_cum.pt``.
    When ``expected_family`` is given, verifies ``rg.get('family', 'moe_cum') == expected_family``."""
    rg_path = Path(ckpt_dir) / (ridges_file or RIDGES)
    rg = torch.load(rg_path, map_location="cpu", weights_only=False, mmap=True)
    if expected_family is not None:
        rg_fam = str(rg.get("family") or "moe_cum")
        if rg_fam != expected_family:
            raise ValueError(f"{rg_path} has ridge family {rg_fam!r}, expected {expected_family!r}")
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


@dataclass
class RouterBundle:
    """One trained multidomain router (``scripts/pilot_multidomain.py --mode vertical``)."""
    arm: str
    seed: str
    state_dict: dict[str, torch.Tensor]
    arch: str
    family: str
    extra_gate_dim: int
    reader_layers: list[int]
    donor_layers: list[int]
    d_reader: int
    d_donor: int
    train_args: dict[str, Any]
    stats: DonorStats
    files: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return self.arm


def load_router_bundle(ckpt_dir: str | Path, arm: str = "vgru_vertical", seed: str | int = "0",
                       ckpt_file: str | None = None, *, ridges_file: str | Path | None = None,
                       check_ridges: bool = True) -> RouterBundle:
    """Read one router variant (CPU) from ``multidomain_all_seeds_ckpt.pt`` (or ``ckpt_file``).

    The routers were trained on the domain-balanced 5-domain ridges, which the live scripts cache
    with their fit mean ``H_mean`` (``pilot_live_twoway.py`` / ``pilot_poe_stage1b.py``). A ridge
    file without ``H_mean`` was fit differently (``pilot_latent_dt_scale.py``: unbalanced ridge with
    its own lambda search) and would feed the router predictions it never saw, so with
    ``check_ridges`` it is refused; ``ridges_file`` names the balanced file if it lives elsewhere.
    ``check_ridges=False`` loads only the router (schema checks; no constant donor)."""
    d = Path(ckpt_dir)
    seed = str(seed)
    fname = ckpt_file or ROUTER_CKPT
    ck = torch.load(d / fname, map_location="cpu", weights_only=False)
    by_seed = ck["routers_by_seed"] if "routers_by_seed" in ck else {"0": ck["routers"]}
    if seed not in by_seed:
        raise ValueError(f"seed {seed!r} not in {fname} (has {sorted(by_seed)})")
    specs = {v[0]: (v if len(v) == 5 else (*v, "indep")) for v in ck["variant_specs"]}
    if arm not in specs or arm not in by_seed[seed]:
        raise ValueError(f"unknown router arm {arm!r}; {fname} holds {sorted(by_seed[seed])}")
    _, fam, eg_dim, _, arch = specs[arm]
    if fam != "moe_cum":
        raise ValueError(f"router arm {arm!r} reads {fam!r}; the chat engine feeds routed-only moe_cum features")
    r_layers, d_layers = [int(x) for x in ck["reader_layers"]], [int(x) for x in ck["donor_layers"]]
    rg_path = d / (ridges_file or RIDGES)
    rg = torch.load(rg_path, map_location="cpu", weights_only=False, mmap=True)
    if sorted(int(x) for x in rg["W_eff"]) != r_layers:
        raise ValueError(f"{rg_path} ridges cover layers {sorted(rg['W_eff'])}, the router {r_layers}")
    K, d_donor, d_reader = (int(x) for x in rg["W_eff"][r_layers[0]].shape)
    if (K, d_reader) != (len(d_layers), int(ck["d_model"])):
        raise ValueError(f"{rg_path} ridge shape {(K, d_donor, d_reader)} does not fit the router "
                         f"({len(d_layers)} slots, d={ck['d_model']})")
    H_mean = rg.get("H_mean")
    if H_mean is None and check_ridges:
        raise ValueError(
            f"{rg_path} has no H_mean: it is not the domain-balanced multidomain ridge cache the {arm!r} router was "
            f"trained with (pilot_latent_dt_scale.py writes an unbalanced ridge without H_mean). Pass ridges_file= "
            f"the balanced ridges (written by pilot_live_twoway.py / pilot_poe_stage1b.py), or use a "
            f"LatentDecisionTransformer arm for this direction.")
    stats = DonorStats(h_mu=None, h_rms=None, conf_mu=ck["conf_mu"], conf_sd=ck["conf_sd"],
                       H_const=None if H_mean is None else H_mean.clone(), H_const_raw=None,
                       C_const=torch.zeros(1, int(eg_dim), dtype=torch.float32) if eg_dim else None)
    return RouterBundle(arm=arm, seed=seed, state_dict=dict(by_seed[seed][arm]), arch=arch, family=fam,
                        extra_gate_dim=int(eg_dim), reader_layers=r_layers, donor_layers=d_layers,
                        d_reader=d_reader, d_donor=d_donor, train_args=dict(ck["train_args"]), stats=stats,
                        files=sorted({str(d / fname), str(rg_path)}))


def build_router(bundle: RouterBundle, device: str | torch.device = "cpu") -> torch.nn.Module:
    """The ``VerticalGRURouter`` / ``MultiLayerMidRouter`` for ``bundle`` in eval mode, constructed as
    ``scripts/pilot_live_twoway.py`` does and loaded with ``strict=True``."""
    from blammoe.pilot import latent_controller as lc
    from blammoe.pilot import midrouter

    ta = bundle.train_args
    common = dict(geom_only=False, d_proj=ta["d_proj"], dropout=ta["dropout"], null_bias_init=ta["null_bias_init"],
                  extra_gate_dim=bundle.extra_gate_dim)
    if bundle.arch in ("vgru_vertical", "vgru_reset"):
        rtr = lc.VerticalGRURouter(bundle.reader_layers, bundle.d_reader, n_slots=len(bundle.donor_layers),
                                   d_ctrl=ta.get("d_ctrl", 24), d_layer_emb=ta.get("d_layer_emb", 16),
                                   reset_state=bundle.arch == "vgru_reset", **common)
    elif bundle.arch == "indep":
        rtr = midrouter.MultiLayerMidRouter(bundle.reader_layers, bundle.d_reader, n_slots=len(bundle.donor_layers),
                                            **common)
    else:
        raise ValueError(f"unknown router architecture {bundle.arch!r}")
    rtr.load_state_dict(bundle.state_dict, strict=True)
    return rtr.to(device).eval()


def load_bridge_side(direction: str, ckpt_dir: str | Path, arm: str, seed: str | int = "0", *,
                     ckpt_file: str | None = None, ridges_file: str | Path | None = None,
                     device: str | torch.device = "cpu") -> BridgeSide:
    """One direction's runnable bridge on ``device`` (the receiver's): a multidomain router for
    ``arm`` in ``ROUTER_ARMS``, else a ``LatentDecisionTransformer`` arm, with its ridges."""
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, not {direction!r}")
    if arm in ROUTER_ARMS:
        rb = load_router_bundle(ckpt_dir, arm, seed, ckpt_file=ckpt_file, ridges_file=ridges_file)
        W, b = load_ridges(ckpt_dir, rb.reader_layers, ridges_file=ridges_file)
        W = {l: t.to(device) for l, t in W.items()}
        b = {l: t.to(device) for l, t in b.items()}
        return BridgeSide(direction, build_router(rb, device), rb.donor_layers, rb.stats, arm=rb.label,
                          W_eff=W, b_eff=b, family=rb.family)
    bundle = load_translator_bundle(ckpt_dir, arm, seed, ckpt_file=ckpt_file)
    rf = ridges_file or (RIDGES if bundle.family == "moe_cum" else f"ridges_{bundle.family}.pt")
    W, b = load_ridges(ckpt_dir, bundle.reader_layers, ridges_file=rf, expected_family=bundle.family)
    tr, _ = build_translator(bundle, W, b, device=device)
    return BridgeSide(direction, tr, bundle.donor_layers, bundle.stats, arm=bundle.label, family=bundle.family)


# --------------------------------------------------------------------------------------------
# Tiny real engine: random HF MoEs + untrained bridges, CPU in seconds.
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


def router_stats(cal: DonorStats, extra_gate_dim: int) -> DonorStats:
    """Router-side statistics from calibrated ones: raw features (no standardization), the raw fit
    mean as the constant donor, zero standardized confidence for the constant control."""
    return DonorStats(h_mu=None, h_rms=None, conf_mu=cal.conf_mu, conf_sd=cal.conf_sd, H_const=cal.H_const_raw,
                      H_const_raw=None, C_const=torch.zeros(1, extra_gate_dim) if extra_gate_dim else None)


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


TINY_CAL_TEXTS = ["Hello there, how are you?", "MoE experts route tokens."]


def _tiny_bridge(direction: str, recv: Any, donor: Any, tok_donor: Any, d_layers: list[int], kind: str, seed: int,
                 dtype: torch.dtype) -> BridgeSide:
    """An untrained but runnable bridge for the tiny stacks: a ``LatentDecisionTransformer`` or a
    ``VerticalGRURouter`` with its zero-initialized vertical deltas randomized (so they matter)."""
    from blammoe.pilot import latent_controller as lc
    from blammoe.pilot import latent_translator as lt

    r_layers = sorted(recv.moe)
    g = torch.Generator().manual_seed(seed + 1)
    W = {l: torch.randn(len(d_layers), donor.d_model, recv.d_model, generator=g, dtype=dtype) * 0.2 for l in r_layers}
    b = {l: torch.randn(len(d_layers), recv.d_model, generator=g, dtype=dtype) * 0.05 for l in r_layers}
    torch.manual_seed(seed + 2)
    if kind == "latent":
        tr = lt.LatentDecisionTransformer(r_layers, recv.d_model, donor.d_model, len(d_layers), W, b, d_lat=16,
                                          n_heads=2, n_enc=1, n_dec=1, d_ff=32, d_recv_proj=8, conf_dim=3,
                                          dropout=0.0, null_bias_init=1.0).eval()
        cal = calibrate_donor_stats(donor, tok_donor, d_layers, TINY_CAL_TEXTS)
        return BridgeSide(direction, tr, d_layers, cal, arm="tiny_untrained")
    if kind == "router":
        rtr = lc.VerticalGRURouter(r_layers, recv.d_model, n_slots=len(d_layers), d_proj=8, dropout=0.0,
                                   null_bias_init=1.0, extra_gate_dim=3, d_ctrl=8, d_layer_emb=4)
        with torch.no_grad():
            for lin in (rtr.delta_slots, rtr.delta_gate):
                lin.weight.normal_(0, 0.5)
                lin.bias.normal_(0, 0.2)
        cal = calibrate_donor_stats(donor, tok_donor, d_layers, TINY_CAL_TEXTS)
        return BridgeSide(direction, rtr.eval(), d_layers, router_stats(cal, 3), arm="tiny_vgru_untrained",
                          W_eff=W, b_eff=b)
    raise ValueError(f"bridge kind must be 'latent' or 'router', not {kind!r}")


def build_tiny_engine(seed: int = 0, dtype: torch.dtype = torch.float64, *, direction: str = "nq",
                      nq_kind: str = "latent", qn_kind: str = "latent", **kw: Any) -> DualModelChatEngine:
    """The real engine on tiny random models with untrained (but runnable) bridges: ``direction``
    ``nq`` (tiny Nemotron reads tiny Qwen), ``qn`` (the reverse) or ``bi`` (both bridges)."""
    if direction not in ALL_DIRECTIONS:
        raise ValueError(f"direction must be one of {ALL_DIRECTIONS}, not {direction!r}")
    nstack, qstack, tok_n, tok_q = tiny_stacks(seed, dtype)
    bridges: dict[str, BridgeSide] = {}
    if direction in ("nq", "bi"):
        bridges["nq"] = _tiny_bridge("nq", nstack, qstack, tok_q, [0, 2, 3, 5], nq_kind, seed, dtype)
    if direction in ("qn", "bi"):
        bridges["qn"] = _tiny_bridge("qn", qstack, nstack, tok_n, [1, 3, 7], qn_kind, seed + 10, dtype)
    kw.setdefault("system_prompt", "A chat.")
    return DualModelChatEngine.from_bridges(
        {"q": qstack, "n": nstack}, {"q": tok_q, "n": tok_n}, {"q": tok_q.spell(), "n": tok_n.spell()}, bridges,
        default_direction=direction, names={"q": "tiny-qwen3_moe (random)", "n": "tiny-nemotron_h (random)"}, **kw)
