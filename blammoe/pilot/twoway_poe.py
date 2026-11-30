"""Exact Byte-Synchronized Two-Way Product-of-Experts (PoE) Engine for Cross-Tokenizer MoEs.

Allows two frozen models with incompatible BPE tokenizers (e.g. ``Qwen3-30B-A3B`` and
``Nemotron-3-Nano-30B-A3B``) to jointly steer ONE single shared UTF-8 text stream — either
as a plain output ensemble (``solo_poe``) or with simultaneous bidirectional all-layer
routed-only MoE sharing (``fused_poe``: ``N <- Q_moe`` AND ``Q <- N_moe`` at every step).

Key mathematical property (verified to ``< 1e-12`` against brute-force enumeration in
``tests/test_twoway_poe.py``):
- For any emitted byte stream ``buf``, each model maintains active prefix-consistent token
  beams ``(ids, log_w, rem)`` where ``bytes(ids) + rem == buf``.
- Exact next-byte probability sums both (a) tokens continuing past ``rem`` AND (b) committing
  any exact-match token ``spell[v] == rem`` followed by the first byte of the next token.
- Invalid UTF-8 byte transitions are masked strictly via an incremental UTF-8 state machine,
  guaranteeing 100% valid UTF-8 across English, German, math, code, and 3-byte Chinese.
- Supports both free-running generation (``generate_twoway_poe``) and exact teacher-forced
  byte-level cross-entropy scoring (``score_twoway_poe_bpb``) to test whether internal
  routed-MoE fusion (``fused_poe``) beats a plain output ensemble (``solo_poe``).
"""
from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn.functional as F

LN2 = math.log(2.0)


def valid_next_utf8_mask(pending_utf8: bytes) -> torch.Tensor:
    """Return a bool mask ``[256]`` of bytes that validly continue an incremental UTF-8 stream
    given the incomplete trailing UTF-8 sequence ``pending_utf8`` (0..3 bytes)."""
    mask = torch.zeros(256, dtype=torch.bool)
    n = len(pending_utf8)
    if n == 0:
        # ASCII 0x00..0x7F, or valid UTF-8 lead bytes 0xC2..0xF4 (excluding overlong C0/C1 and >U+10FFFF F5..FF)
        mask[0x00:0x80] = True
        mask[0xC2:0xF5] = True
        return mask
    b0 = pending_utf8[0]
    if n == 1:
        if 0xC2 <= b0 <= 0xDF:
            mask[0x80:0xC0] = True
        elif b0 == 0xE0:
            mask[0xA0:0xC0] = True  # avoid overlong 3-byte
        elif b0 == 0xED:
            mask[0x80:0xA0] = True  # avoid UTF-16 surrogates U+D800..U+DFFF
        elif 0xE1 <= b0 <= 0xEF:
            mask[0x80:0xC0] = True
        elif b0 == 0xF0:
            mask[0x90:0xC0] = True  # avoid overlong 4-byte
        elif 0xF1 <= b0 <= 0xF3:
            mask[0x80:0xC0] = True
        elif b0 == 0xF4:
            mask[0x80:0x90] = True  # cap at U+10FFFF
        return mask
    # n == 2 or n == 3: continuation bytes are strictly 0x80..0xBF
    mask[0x80:0xC0] = True
    return mask


def update_pending_utf8(pending: bytes, b: int) -> bytes:
    """Advance the incomplete UTF-8 byte buffer by one valid byte ``b``."""
    nxt = pending + bytes([b])
    b0 = nxt[0]
    if b0 < 0x80:
        need = 1
    elif b0 <= 0xDF:
        need = 2
    elif b0 <= 0xEF:
        need = 3
    else:
        need = 4
    return b"" if len(nxt) >= need else nxt


class VocabByteIndex:
    """Fast exact byte-prefix lookup index over a tokenizer's vocabulary spellings."""

    def __init__(self, spell: list[bytes], eos_ids: set[int] | None = None):
        self.spell = spell
        self.vocab_size = len(spell)
        self.eos_ids = eos_ids or set()

        # First-byte lookup (used for O(V) scatter_add when rem == b"")
        first_b = torch.zeros(self.vocab_size, dtype=torch.long)
        has_b = torch.zeros(self.vocab_size, dtype=torch.bool)
        # Exact token lookup: bytes -> list[token_id] (rare duplicates allowed)
        self.exact: dict[bytes, list[int]] = {}
        # Prefix lookup: prefix_bytes (len >= 1) -> dict[next_byte, list[token_id]]
        self.prefix_next: dict[bytes, dict[int, list[int]]] = {}
        # All tokens starting with each first byte (len >= 1)
        self.by_first: list[list[int]] = [[] for _ in range(256)]

        for tid, b in enumerate(spell):
            if not b or tid in self.eos_ids:
                continue
            b0 = b[0]
            first_b[tid] = b0
            has_b[tid] = True
            self.by_first[b0].append(tid)
            self.exact.setdefault(b, []).append(tid)
            # Register every strict non-empty prefix pre = b[:k] -> next byte b[k]
            for k in range(1, len(b)):
                pre = b[:k]
                nb = b[k]
                d = self.prefix_next.get(pre)
                if d is None:
                    d = {}
                    self.prefix_next[pre] = d
                lst = d.get(nb)
                if lst is None:
                    d[nb] = [tid]
                else:
                    lst.append(tid)

        self.first_b = first_b
        self.has_b = has_b
        # Pre-tensorize index lists for fast vectorized gather
        self._first_idx = torch.nonzero(has_b, as_tuple=False).squeeze(-1)
        self._first_byte_of_idx = first_b[self._first_idx]

    def first_byte_probs(self, probs: torch.Tensor) -> torch.Tensor:
        """Exact 256-way first-byte probability vector from full vocab ``probs [V]``."""
        out = torch.zeros(256, dtype=torch.float64)
        p = probs.double().cpu()
        out.index_add_(0, self._first_byte_of_idx, p[self._first_idx])
        return out

    def continuation_byte_probs(self, probs: torch.Tensor, rem: bytes) -> torch.Tensor:
        """Exact unnormalized 256-way probability mass of tokens strictly extending ``rem``."""
        if not rem:
            return self.first_byte_probs(probs)
        d = self.prefix_next.get(rem)
        out = torch.zeros(256, dtype=torch.float64)
        if not d:
            return out
        p = probs.double().cpu()
        for nb, tids in d.items():
            out[nb] = float(p[tids].sum())
        return out

    def has_continuation(self, rem: bytes) -> bool:
        return (not rem) or (rem in self.prefix_next) or (rem in self.exact)


class ByteModelCursor:
    """Exact prefix-beam byte cursor for one language model over a shared byte stream.

    Maintains up to ``max_beams`` active tokenizations ``(ids, log_w, rem)`` where
    ``bytes(ids) + rem == emitted_bytes``. Caches ``step_fn(ids)`` by ``tuple(ids)`` so each
    unique token prefix is evaluated at most once."""

    def __init__(
        self,
        vocab_index: VocabByteIndex,
        step_fn: Callable[[list[int]], torch.Tensor],
        init_ids: list[int],
        *,
        max_beams: int = 4,
        min_exact_prob: float = 1e-12,
    ):
        self.vidx = vocab_index
        self.step_fn = step_fn
        self.max_beams = max_beams
        self.min_exact_prob = min_exact_prob
        self._prob_cache: dict[tuple[int, ...], torch.Tensor] = {}
        self._fb_cache: dict[tuple[int, ...], torch.Tensor] = {}
        # Active beams: list of (ids_tuple, log_weight, rem_bytes)
        self.beams: list[tuple[tuple[int, ...], float, bytes]] = [(tuple(init_ids), 0.0, b"")]
        self.n_model_calls = 0

    def _get_probs(self, ids_t: tuple[int, ...]) -> torch.Tensor:
        p = self._prob_cache.get(ids_t)
        if p is None:
            p = self.step_fn(list(ids_t)).double().cpu()
            self._prob_cache[ids_t] = p
            self._fb_cache[ids_t] = self.vidx.first_byte_probs(p)
            self.n_model_calls += 1
        return p

    def _get_first_byte(self, ids_t: tuple[int, ...]) -> torch.Tensor:
        self._get_probs(ids_t)
        return self._fb_cache[ids_t]

    def _expand_exact(self) -> list[tuple[tuple[int, ...], float, bytes]]:
        """Return current beams PLUS any newly committed exact-token beams where ``rem == spell[v]``."""
        merged: dict[tuple[tuple[int, ...], bytes], float] = {}

        def _add(key: tuple[tuple[int, ...], bytes], lw: float) -> None:
            prev = merged.get(key)
            if prev is None:
                merged[key] = lw
            else:
                m = max(prev, lw)
                merged[key] = m + math.log(math.exp(prev - m) + math.exp(lw - m))

        for ids_t, lw, rem in self.beams:
            # Keep continuing beam if longer tokens exist (or rem is empty)
            if (not rem) or (rem in self.vidx.prefix_next):
                _add((ids_t, rem), lw)
            # Also expand exact token matches: rem == spell[v] -> (ids + (v,), lw + log p(v), b"")
            if rem:
                exact_tids = self.vidx.exact.get(rem)
                if exact_tids:
                    probs = self._get_probs(ids_t)
                    for tid in exact_tids:
                        pt = float(probs[tid])
                        if pt > self.min_exact_prob:
                            _add((ids_t + (tid,), b""), lw + math.log(pt))

        items = [(k[0], v, k[1]) for k, v in merged.items()]
        items.sort(key=lambda x: x[1], reverse=True)
        return items[: self.max_beams]

    def next_byte_probs(self) -> torch.Tensor:
        """Exact normalized 256-way next-byte distribution ``P(next_byte = b | emitted_bytes)``."""
        expanded = self._expand_exact()
        self._last_expanded = expanded
        if not expanded:
            return torch.full((256,), 1.0 / 256.0, dtype=torch.float64)
        max_lw = max(lw for _, lw, _ in expanded)
        mass = torch.zeros(256, dtype=torch.float64)
        for ids_t, lw, rem in expanded:
            w = math.exp(lw - max_lw)
            if not rem:
                mass += w * self._get_first_byte(ids_t)
            else:
                probs = self._get_probs(ids_t)
                mass += w * self.vidx.continuation_byte_probs(probs, rem)
        total = float(mass.sum())
        if total <= 0.0:
            return torch.full((256,), 1.0 / 256.0, dtype=torch.float64)
        return mass / total

    def advance(self, byte_val: int) -> None:
        """Commit one emitted byte ``byte_val`` and update active prefix-consistent beams."""
        expanded = getattr(self, "_last_expanded", None)
        if expanded is None:
            expanded = self._expand_exact()
        b_ch = bytes([byte_val])
        next_beams: list[tuple[tuple[int, ...], float, bytes]] = []
        for ids_t, lw, rem in expanded:
            rem_new = rem + b_ch
            if self.vidx.has_continuation(rem_new):
                # Check total remaining mass under rem_new to prune zero-prob dead beams
                probs = self._get_probs(ids_t)
                m_cont = float(self.vidx.continuation_byte_probs(probs, rem_new).sum())
                m_exact = sum(float(probs[tid]) for tid in self.vidx.exact.get(rem_new, ()))
                if m_cont + m_exact > 0.0:
                    next_beams.append((ids_t, lw, rem_new))
        # Immediately collapse beams that have NO longer prefix (only exact match) so ids stay fresh!
        cleaned: list[tuple[tuple[int, ...], float, bytes]] = []
        for ids_t, lw, rem in next_beams:
            if rem in self.vidx.prefix_next:
                cleaned.append((ids_t, lw, rem))
            else:
                exact_tids = self.vidx.exact.get(rem, ())
                probs = self._get_probs(ids_t)
                for tid in exact_tids:
                    pt = float(probs[tid])
                    if pt > self.min_exact_prob:
                        cleaned.append((ids_t + (tid,), lw + math.log(pt), b""))
        if not cleaned:
            cleaned = next_beams
        # Sort by total mass under current beam (lw + log_mass_surviving) for clean pruning
        scored = []
        for ids_t, lw, rem in cleaned:
            if not rem:
                sc = lw
            else:
                probs = self._get_probs(ids_t)
                m = float(self.vidx.continuation_byte_probs(probs, rem).sum()) + sum(
                    float(probs[tid]) for tid in self.vidx.exact.get(rem, ())
                )
                sc = lw + math.log(max(m, 1e-300))
            scored.append((sc, ids_t, lw, rem))
        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[: self.max_beams]
        if top:
            # Re-center log weights to prevent underflow over long streams
            max_lw = max(x[2] for x in top)
            self.beams = [(ids_t, lw - max_lw, rem) for _, ids_t, lw, rem in top]
        self._last_expanded = None


def combine_byte_poe(
    p_a: torch.Tensor,
    p_b: torch.Tensor,
    *,
    alpha: float = 0.5,
    valid_mask: torch.Tensor | None = None,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Exact 256-way Product-of-Experts: ``P_PoE(b) ∝ P_a(b)^alpha * P_b(b)^(1 - alpha)``."""
    log_p = alpha * torch.log(p_a.double().clamp_min(eps)) + (1.0 - alpha) * torch.log(p_b.double().clamp_min(eps))
    if valid_mask is not None:
        log_p = log_p.masked_fill(~valid_mask, -1e30)
    return F.softmax(log_p, dim=-1)


def generate_twoway_poe(
    cursor_a: ByteModelCursor,
    cursor_b: ByteModelCursor,
    *,
    max_new_bytes: int = 96,
    alpha: float = 0.5,
    temp: float = 0.0,
    top_p: float = 0.9,
    seed: int = 0,
    stop_strings: tuple[str, ...] = ("\n\n",),
) -> dict:
    """Generate one single shared UTF-8 byte stream steered jointly by ``cursor_a`` and ``cursor_b``."""
    gen = torch.Generator().manual_seed(seed)
    pending = b""
    emitted = bytearray()
    for _ in range(max_new_bytes):
        pa = cursor_a.next_byte_probs()
        pb = cursor_b.next_byte_probs()
        vmask = valid_next_utf8_mask(pending)
        p_poe = combine_byte_poe(pa, pb, alpha=alpha, valid_mask=vmask)
        if temp <= 0.0:
            b_val = int(p_poe.argmax().item())
        else:
            log_p = torch.log(p_poe.clamp_min(1e-30)) / temp
            log_p = log_p.masked_fill(~vmask, -1e30)
            probs = F.softmax(log_p, dim=-1)
            sp, si = torch.sort(probs, descending=True)
            cum = torch.cumsum(sp, dim=-1)
            sp = sp.masked_fill(cum - sp > top_p, 0.0)
            sp = sp / sp.sum()
            b_val = int(si[int(torch.multinomial(sp, 1, generator=gen).item())].item())
        emitted.append(b_val)
        pending = update_pending_utf8(pending, b_val)
        cursor_a.advance(b_val)
        cursor_b.advance(b_val)
        if not pending and stop_strings and len(emitted) >= 24:
            txt_now = bytes(emitted).decode("utf-8", errors="ignore")
            if any(st in txt_now for st in stop_strings):
                break
    # Trim any incomplete trailing multi-byte UTF-8 sequence
    valid_bytes = bytes(emitted[: len(emitted) - len(pending)])
    return {
        "text": valid_bytes.decode("utf-8"),
        "n_bytes": len(valid_bytes),
        "calls_a": cursor_a.n_model_calls,
        "calls_b": cursor_b.n_model_calls,
    }


def score_twoway_poe_bpb(
    cursor_a: ByteModelCursor,
    cursor_b: ByteModelCursor,
    target_bytes: bytes,
    *,
    alpha: float = 0.5,
) -> dict:
    """Exact teacher-forced byte-level cross-entropy (bits/byte) for model A alone, model B alone,
    and their symmetric byte-space Product-of-Experts over ``target_bytes``."""
    pending = b""
    bits_a, bits_b, bits_poe = [], [], []
    for b_val in target_bytes:
        pa = cursor_a.next_byte_probs()
        pb = cursor_b.next_byte_probs()
        vmask = valid_next_utf8_mask(pending)
        # Re-normalize each model strictly over valid UTF-8 continuations for apples-to-apples scoring
        pa_v = (pa * vmask.double())
        pa_v = pa_v / pa_v.sum().clamp_min(1e-30)
        pb_v = (pb * vmask.double())
        pb_v = pb_v / pb_v.sum().clamp_min(1e-30)
        p_poe = combine_byte_poe(pa_v, pb_v, alpha=alpha, valid_mask=vmask)

        bits_a.append(-math.log(max(float(pa_v[b_val]), 1e-30)) / LN2)
        bits_b.append(-math.log(max(float(pb_v[b_val]), 1e-30)) / LN2)
        bits_poe.append(-math.log(max(float(p_poe[b_val]), 1e-30)) / LN2)

        pending = update_pending_utf8(pending, b_val)
        cursor_a.advance(b_val)
        cursor_b.advance(b_val)
    n = max(1, len(target_bytes))
    return {
        "n_bytes": len(target_bytes),
        "bpb_a": sum(bits_a) / n,
        "bpb_b": sum(bits_b) / n,
        "bpb_poe": sum(bits_poe) / n,
        "per_byte_a": bits_a,
        "per_byte_b": bits_b,
        "per_byte_poe": bits_poe,
        "calls_a": cursor_a.n_model_calls,
        "calls_b": cursor_b.n_model_calls,
    }
