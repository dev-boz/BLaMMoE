"""Pilot text windows as batches for an ``HFFusedPair`` (docs/pilot-plan.md, P4-P5).

Each window of text is tokenized by each model's own tokenizer (``TokView``), with the measured
closed ends from ``blammoe/data/closed_ends.py`` (CLAUDE.md rule 7: a partner may read a token
only once its boundaries are final). Closed ends cost one tokenizer call over every prefix, so
they are computed once per data file (``scripts/pilot_tokenize.py``) and stored with the ids.

A ``PilotBatch`` is the HF analogue of the toy ``Batch``: inputs are tokens 0..n-2 and targets
tokens 1..n-1 of each window, right-padded (pads: target -100, ends NEVER, so a pad never reads
or is read). ``ends`` = whole chars each input position has read (``reader_ends``: its token's end,
less a char it has only some bytes of; a zero-width special token such as BOS has read 0),
``closed`` = chars to read before it is final.
Bits/char use the solo scoring rule (``blammoe/models/bpc.py``): tokens starting at or after
``skip_chars`` are scored, divided by the chars from the first scored token to the window end,
so two tokenizers are scored on the same text.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from blammoe.data.closed_ends import closed_ends
from blammoe.models.bpc import scored_positions
from blammoe.toy.fused import NEVER


@dataclass
class TokView:
    """One window as one tokenizer sees it: ids, (start, end) char offsets, closed ends."""

    ids: list[int]
    offsets: list[tuple[int, int]]
    closed: list[int]
    text_len: int


def tokenize(tokenizer, text: str) -> TokView:
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True, split_special_tokens=True)
    off = [tuple(o) for o in enc["offset_mapping"]]
    closed = closed_ends(tokenizer, text, add_special_tokens=True)
    if len(closed) != len(off):
        raise ValueError("closed ends and tokenization disagree")
    return TokView(list(enc["input_ids"]), off, closed, len(text))


def reader_ends(offsets: list[tuple[int, int]]) -> list[int]:
    """Whole chars each token has read. A byte-level token can stop inside a char (Qwen spells
    Arabic-Indic digits and many CJK chars as two byte pieces); its offset end already counts that
    char, so a reader there could see a partner token that needs the char's remaining bytes. Such a
    token is followed by one starting inside its last char, so the end is capped at that start. It
    depends only on the token's own bytes (whether it stops inside a char), so it is prefix-honest;
    ``audit.consumed_chars`` checks it independently by decoding the bytes."""
    out = []
    for t, (_, e) in enumerate(offsets):
        nxt = next((s for s, x in offsets[t + 1:] if x > s), e)
        out.append(min(e, nxt))
    return out


def pad_id(tokenizer) -> int:
    for t in (tokenizer.pad_token_id, tokenizer.eos_token_id, 0):
        if t is not None:
            return int(t)
    return 0


@dataclass
class PilotBatch:
    ids: torch.Tensor  # [B, T] input ids, right-padded
    targets: torch.Tensor  # [B, T] next-token ids, -100 = ignore
    ends: torch.Tensor  # [B, T] chars read by each input position (pads NEVER)
    closed: torch.Tensor  # [B, T] chars to read before each input token is final (pads NEVER)
    views: list[TokView]

    def to(self, device) -> "PilotBatch":
        return PilotBatch(self.ids.to(device), self.targets.to(device), self.ends.to(device),
                          self.closed.to(device), self.views)


def make_batch(views: list[TokView], pad: int, device=None) -> PilotBatch:
    T = max(len(v.ids) for v in views) - 1
    B = len(views)
    ids = torch.full((B, T), pad, dtype=torch.long)
    tgt = torch.full((B, T), -100, dtype=torch.long)
    ends = torch.full((B, T), NEVER, dtype=torch.long)
    closed = torch.full((B, T), NEVER, dtype=torch.long)
    for i, v in enumerate(views):
        n = len(v.ids) - 1
        ids[i, :n] = torch.tensor(v.ids[:-1])
        tgt[i, :n] = torch.tensor(v.ids[1:])
        ends[i, :n] = torch.tensor(reader_ends(v.offsets)[:-1])
        closed[i, :n] = torch.tensor(v.closed[:-1])
    b = PilotBatch(ids, tgt, ends, closed, views)
    return b if device is None else b.to(device)


def run(pair, a: PilotBatch, b: PilotBatch, **kw):
    """Forward a pair on two batches of the same windows with leak-proof writer ends."""
    return pair(a.ids, b.ids, a.ends, b.ends, write_ends_a=a.closed, write_ends_b=b.closed, **kw)


def lm_loss(logits: torch.Tensor, batch: PilotBatch) -> torch.Tensor:
    """Mean next-token CE over every real target."""
    lg = logits if logits.dtype == torch.float64 else logits.float()
    return F.cross_entropy(lg.flatten(0, 1), batch.targets.flatten(), ignore_index=-100)


def token_nats(logits: torch.Tensor, batch: PilotBatch, skip_chars: int = 64, chunk: int = 256
               ) -> list[tuple[list[int], torch.Tensor, int]]:
    """Per window (scored token indices, [n] float64 nats of each on the CPU, char where scoring starts).
    Float64 log-softmax of the scored rows, done on the logits' device ``chunk`` rows at a time (GPU
    memory), so only the target log-probs leave it."""
    out = []
    for i, v in enumerate(batch.views):
        ts, start = scored_positions(v.offsets, skip_chars)
        t = torch.tensor(ts, device=logits.device)
        tgt = torch.tensor(v.ids, device=logits.device)[t]
        parts = []
        for s in range(0, len(ts), chunk):
            lp = torch.log_softmax(logits[i, t[s:s + chunk] - 1].double(), dim=-1)
            parts.append(-lp.gather(1, tgt[s:s + chunk, None]).squeeze(1))
        out.append((ts, torch.cat(parts).cpu(), start))
    return out


def doc_bits(logits: torch.Tensor, batch: PilotBatch, skip_chars: int = 64, chunk: int = 256) -> list[list[float]]:
    """Per window [bits, chars] over the scored span (``token_nats`` summed)."""
    return [[float(n.sum()) / math.log(2), v.text_len - start]
            for (_, n, start), v in zip(token_nats(logits, batch, skip_chars, chunk), batch.views)]


def source_order(sources: list[str]) -> list[int]:
    """Window indices taken round-robin over their source documents (sources in first-seen order,
    windows of one source in file order). Any prefix is then balanced across sources, and
    neighbours come from different sources while 2+ sources have windows left."""
    by: dict[str, list[int]] = {}
    for i, src in enumerate(sources):
        by.setdefault(src, []).append(i)
    queues, out = list(by.values()), []
    while queues:
        out += [q.pop(0) for q in queues]
        queues = [q for q in queues if q]
    return out


def load_views(path) -> list[TokView]:
    """Views saved by ``scripts/pilot_tokenize.py``."""
    d = torch.load(path, weights_only=False)
    return [TokView(v["ids"], [tuple(o) for o in v["offsets"]], v["closed"], v["text_len"]) for v in d["views"]]
