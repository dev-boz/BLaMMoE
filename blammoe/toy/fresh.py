"""One-way toy fusion with fresh partner states (docs/HANDOFF.md, 2026-11-11).

In ``FusedPair`` a reader may read a BPE partner's token only once its pre-token chunk is closed
(CLAUDE.md rule 7), so the freshest partner state it can read lags its own prefix. The pilot's
vocabulary bridge found a fresh donor state (the donor run on exactly the reader's prefix) worth far more
than the freshest closed one. This asks the same on the toys, with the real learned expert bus: model A
(the reader, char-level here) reads frozen model B's routed expert outputs, either

- ``stale``: B run once on the whole window, each token readable from its closed end (what the bus does
  today), or
- ``fresh``: for every char count p, B run on the tokens of ``text[:p]``; the state at its last token is
  readable from p on. It has read exactly p chars, and it is prefix-honest by construction.

Only A reads (B runs alone, so B's states don't depend on A): the comparison is one-way, and it uses the
pair's own links (``rx_a``, ``tx_b``, B's expert tags), so a trained translator is an ordinary
``FusedPair`` state dict with B's readers untouched.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from blammoe.toy.batching import Batch, make_batch
from blammoe.toy.corpus import Sample
from blammoe.toy.fused import NEVER, FusedPair, _causal, char_distance_buckets, closed_token_ends, read_mask, token_ends
from blammoe.toy.moe import ToyMoELM

MODES = ("stale", "fresh")


@dataclass
class PartnerStates:
    """B's routed expert outputs at each link layer: ``slots[l]`` [N, S, k, d], ``idx[l]`` [N, S, k],
    ``ends`` [N, S] = chars a reader must have read to read entry s (closed end; NEVER = padding),
    and ``token_ends`` [N, S] = actual chars read by entry s (for ``rel_ends == "token"``)."""
    slots: dict[int, torch.Tensor]
    idx: dict[int, torch.Tensor]
    ends: torch.Tensor
    token_ends: torch.Tensor | None = None


def _recorded(B: ToyMoELM, ids: torch.Tensor, links: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Run B alone on ``ids``; per link layer its (routed expert outputs [N, T, k, d], expert ids [N, T, k])."""
    x = B.tok(ids) + B.pos(torch.arange(ids.shape[1], device=ids.device))
    c, out = _causal(ids.shape[1], ids.device), {}
    for l, blk in enumerate(B.layers[: max(links) + 1]):
        blk.moe.record = l in links
        try:
            x = blk(x, c)
        finally:
            blk.moe.record = False
        if l in links:
            out[l] = (blk.moe.last_slots, blk.moe.last_idx)
            blk.moe.last_slots = blk.moe.last_idx = None
    return out


@torch.no_grad()
def partner_states(B: ToyMoELM, tok_b, samples: list[Sample], links: list[int], L: int, mode: str, device,
                   chunk: int = 4096) -> PartnerStates:
    if mode == "stale":
        b = make_batch(samples, tok_b, L, device=device)
        rec = _recorded(B, b.ids, links)
        return PartnerStates({l: s for l, (s, _) in rec.items()}, {l: i for l, (_, i) in rec.items()},
                             closed_token_ends(b), token_ends(b))
    if mode != "fresh":
        raise ValueError(mode)
    rows, where = [], []  # every prefix text[:p] of every sample: its tokens, and (sample, p)
    for n, s in enumerate(samples):
        for p in range(1, min(len(s.text), L) + 1):
            rows.append(tok_b.encode(s.text[:p])[0])
            where.append((n, p))
    S = max(p for _, p in where)
    k, d = B.cfg.top_k, B.cfg.d_model
    slots = {l: torch.zeros(len(samples), S, k, d, device=device, dtype=B.tok.weight.dtype) for l in links}
    idx = {l: torch.zeros(len(samples), S, k, dtype=torch.long, device=device) for l in links}
    ends = torch.full((len(samples), S), NEVER, dtype=torch.long, device=device)
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]))  # similar lengths share a batch
    for s0 in range(0, len(order), chunk):
        ix = order[s0:s0 + chunk]
        T = max(len(rows[i]) for i in ix)
        ids = torch.full((len(ix), T), tok_b.pad_id, dtype=torch.long)
        for j, i in enumerate(ix):
            ids[j, :len(rows[i])] = torch.tensor(rows[i])
        last = torch.tensor([len(rows[i]) - 1 for i in ix], device=device)
        n_i = torch.tensor([where[i][0] for i in ix], device=device)
        p_i = torch.tensor([where[i][1] for i in ix], device=device)
        ar = torch.arange(len(ix), device=device)
        for l, (sl, ii) in _recorded(B, ids.to(device), links).items():  # causal: right padding changes nothing
            slots[l][n_i, p_i - 1] = sl[ar, last]
            idx[l][n_i, p_i - 1] = ii[ar, last]
        ends[n_i, p_i - 1] = p_i
    return PartnerStates(slots, idx, ends, ends)


def read_forward(pair: FusedPair, batch_a: Batch, st: PartnerStates, *, disabled: frozenset[int] = frozenset(),
                 partner_roll: int = 0) -> torch.Tensor:
    """A's logits with its readers on ``st`` (B does not run here and reads nothing). ``partner_roll``:
    each document hears another document's partner states; ``disabled``: link layers switched off."""
    if pair.signal != "experts":
        raise ValueError("fresh partner states are built for the expert bus")
    A = pair.A
    ends_a = token_ends(batch_a)
    wb = st.ends.roll(partner_roll, 0).repeat_interleave(pair.B.cfg.top_k, 1)
    mask = read_mask(ends_a, wb)
    rel = None
    if pair.rel_pos:
        db = wb
        if getattr(pair, "rel_ends", "closed") == "token" and st.token_ends is not None:
            db = st.token_ends.roll(partner_roll, 0).repeat_interleave(pair.B.cfg.top_k, 1)
        rel = char_distance_buckets(ends_a, db)
    x = A.tok(batch_a.ids) + A.pos(torch.arange(batch_a.ids.shape[1], device=batch_a.ids.device))
    c = _causal(batch_a.ids.shape[1], batch_a.ids.device)
    for l, blk in enumerate(A.layers):
        x = blk(x, c)
        if str(l) in pair.links and l not in disabled:
            lk = pair.links[str(l)]
            bus = lk._bus(lk.tx_b, st.slots[l].roll(partner_roll, 0), lk.eid_b, st.idx[l].roll(partner_roll, 0))
            x = lk.rx_a(x, bus, mask, False, rel)
    return A.head(A.ln_f(x))
