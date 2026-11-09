"""Evaluate a trained pilot translator per domain (docs/pilot-plan.md, P5).

For every eval window, both models, under each condition:
- ``fused``: links as trained;  ``solo``: every link off (= the model alone, exactly);
- ``wrong``: each model hears another window's partner (``partner_roll=1`` within the batch,
  so batches must hold 2+ windows of one domain). Given ``sources``, every wrong partner must
  come from a different source document (order windows with ``data.source_order``);
- ``drop<n>``: link n switched off at eval time (which links the translator leans on).
Rows are per-window [bits, chars] (``blammoe.pilot.data.doc_bits``), so differences get paired
bootstrap CIs (``summarize``); with ``sources`` the bootstrap resamples whole source documents,
since windows of one document are correlated.

Attraction (``scripts/toy_partner_shift.py``, docs/toy-char-gate*-results.md): at the char
positions where both tokenizers have a clean boundary, each model's next-token distribution is
read as a next-character one (each token -> its first character; tokens that start mid-character
or are special go to one "other" column), and

  shift      JS(fused, solo)            dependence  JS(fused, wrong)
  attraction JS(solo, partner solo) - JS(fused, partner solo)
  repulsion  JS(wrong, partner solo) - JS(solo, partner solo)

per window (mean over its shared positions), in nats.
"""
from __future__ import annotations

import torch

from blammoe.pilot.data import TokView, doc_bits, make_batch, run
from blammoe.stats import paired_bootstrap_diff

OTHER = "\0other"


def first_char_columns(tokenizers: list, sizes: list[int]) -> tuple[list[torch.Tensor], int]:
    """Per tokenizer, a [V] long tensor: the column of each token id's first character in one
    shared char vocabulary (``sizes`` = each model's logits width, which may exceed the
    tokenizer). Returns (columns per tokenizer, number of columns)."""
    col: dict[str, int] = {OTHER: 0}
    out = []
    for tok, V in zip(tokenizers, sizes):
        special = set(tok.all_special_ids)
        fc = torch.zeros(V, dtype=torch.long)
        for i in range(min(V, len(tok))):
            s = "" if i in special else tok.decode([i])
            c = s[0] if s and s[0] != "�" else OTHER
            fc[i] = col.setdefault(c, len(col))
        out.append(fc)
    return out, len(col)


def shared_boundaries(va: TokView, vb: TokView, skip_chars: int) -> list[tuple[int, int]]:
    """(input position in A, input position in B) pairs that have read exactly the same chars
    c >= skip_chars, and whose next tokens both start cleanly at c."""
    ca, cb = _clean_ends(va, skip_chars), _clean_ends(vb, skip_chars)
    return [(ca[c], cb[c]) for c in sorted(ca.keys() & cb.keys())]


def _clean_ends(v: TokView, skip_chars: int) -> dict[int, int]:
    """char c >= skip_chars -> the input position t whose token ends at c, where token t+1 starts at c."""
    out = {}
    for t in range(len(v.ids) - 1):
        e, (s1, e1) = v.offsets[t][1], v.offsets[t + 1]
        if e >= skip_chars and s1 == e and e1 > s1:
            out[e] = t
    return out


def shared_segments(va: TokView, vb: TokView, skip_chars: int) -> list[tuple[list[int], list[int], int]]:
    """Cut a window at every char where both tokenizations have a clean boundary (``shared_boundaries``,
    plus the end of the text if both end a token there). Per segment: (A's token indices, B's token
    indices, chars), the tokens that spell exactly that segment's chars in each tokenization, so either
    model's probability of the segment given the text so far is the product of those tokens'
    probabilities. Zero-width tokens are left out, as in scoring. Only used for the output-level
    mixture reference (``scripts/pilot_headroom.py``)."""
    def cuts(v: TokView) -> dict[int, int]:
        out = _clean_ends(v, skip_chars)
        real = [t for t in range(len(v.ids)) if v.offsets[t][1] > v.offsets[t][0]]
        if real and v.offsets[real[-1]][1] == v.text_len >= skip_chars:
            out[v.text_len] = real[-1]
        return out

    ca, cb = cuts(va), cuts(vb)
    cs = sorted(ca.keys() & cb.keys())

    def toks(v: TokView, t0: int, t1: int) -> list[int]:
        return [t for t in range(t0 + 1, t1 + 1) if v.offsets[t][1] > v.offsets[t][0]]

    return [(toks(va, ca[c0], ca[c1]), toks(vb, cb[c0], cb[c1]), c1 - c0) for c0, c1 in zip(cs, cs[1:])]


def _char_probs(rows: torch.Tensor, fc: torch.Tensor, n_cols: int) -> torch.Tensor:
    """[P, V] logits -> [P, n_cols] next-character probabilities (float64 softmax, float32 out, CPU)."""
    p = rows.double().softmax(-1)
    q = torch.zeros(p.shape[0], n_cols, dtype=p.dtype, device=p.device).index_add_(1, fc.to(p.device), p)
    return q.float().cpu()


def js(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Row-wise Jensen-Shannon divergence in nats (computed in float64)."""
    p, q = p.double(), q.double()
    m = 0.5 * (p + q)
    lm = m.clamp_min(1e-300).log()
    kl = lambda x: torch.where(x > 0, x * (x.clamp_min(1e-300).log() - lm), 0).sum(-1)  # noqa: E731
    return 0.5 * kl(p) + 0.5 * kl(q)


ATT_KEYS = ("shift", "dependence", "attraction", "repulsion")


def _attraction_rows(P: dict) -> dict:
    """One window's attraction measures from its char probs P[side, cond] ([n_pos, C])."""
    out = {}
    for side, other in (("a", "b"), ("b", "a")):
        f, s, w, ps = P[side, "fused"], P[side, "solo"], P[side, "wrong"], P[other, "solo"]
        out[side] = {"shift": float(js(f, s).mean()), "dependence": float(js(f, w).mean()),
                     "attraction": float((js(s, ps) - js(f, ps)).mean()),
                     "repulsion": float((js(w, ps) - js(s, ps)).mean()), "n": f.shape[0]}
    return out


@torch.no_grad()
def evaluate_domain(pair, views_a: list[TokView], views_b: list[TokView], pad_a: int, pad_b: int, *,
                    batch_size: int = 4, skip_chars: int = 64, fcs=None, n_cols: int = 0,
                    sources: list[str] | None = None) -> dict:
    """{"bits": {cond: {"a": rows, "b": rows}}, "attraction": {side: {key: rows}} if ``fcs`` given,
    "sources": per scored window if ``sources`` given}."""
    if batch_size < 2:
        raise ValueError("the wrong-partner control needs 2+ windows per batch")
    if sources is not None:
        if len(sources) != len(views_a):
            raise ValueError("one source per window")
        for k in range(0, len(views_a), batch_size):
            b = sources[k:k + batch_size]
            same = [i for i in range(len(b)) if len(b) > 1 and b[i] == b[i - 1]]  # roll 1: i hears i-1
            if same:
                raise ValueError(f"wrong partner from the same source in batch at {k}: {b}")
    dev = next(pair.parameters()).device
    conds = {"fused": {}, "solo": {"disabled": frozenset(range(len(pair.links)))}, "wrong": {"partner_roll": 1},
             **{f"drop{n}": {"disabled": frozenset({n})} for n in range(len(pair.links))}}
    bits = {c: {"a": [], "b": []} for c in conds}
    attraction = {s: {k: [] for k in (*ATT_KEYS, "n")} for s in ("a", "b")} if fcs is not None else None
    for k in range(0, len(views_a), batch_size):
        ia, ib = views_a[k:k + batch_size], views_b[k:k + batch_size]
        if len(ia) < 2:
            break  # a lone last window has no wrong partner
        ba, bb = make_batch(ia, pad_a, dev), make_batch(ib, pad_b, dev)
        pos = [shared_boundaries(va, vb, skip_chars) for va, vb in zip(ia, ib)] if fcs is not None else None
        P = [{} for _ in ia]
        for c, kw in conds.items():
            la, lb = run(pair, ba, bb, **kw)
            bits[c]["a"] += doc_bits(la, ba, skip_chars)
            bits[c]["b"] += doc_bits(lb, bb, skip_chars)
            if fcs is not None and c in ("fused", "solo", "wrong"):
                for i, pi in enumerate(pos):
                    if pi:
                        ta = torch.tensor([a for a, _ in pi], device=dev)
                        tb = torch.tensor([b for _, b in pi], device=dev)
                        P[i]["a", c] = _char_probs(la[i, ta], fcs[0], n_cols)
                        P[i]["b", c] = _char_probs(lb[i, tb], fcs[1], n_cols)
            del la, lb
        if attraction is not None:
            for i, Pi in enumerate(P):
                r = _attraction_rows(Pi) if Pi else {s: {**dict.fromkeys(ATT_KEYS, 0.0), "n": 0} for s in ("a", "b")}
                for s in r:
                    for key, v in r[s].items():
                        attraction[s][key].append(v)
    out = {"bits": bits}
    if sources is not None:
        out["sources"] = list(sources[:len(bits["solo"]["a"])])
    if attraction is not None:
        out["attraction"] = attraction
    return out


def bpc(rows: list[list[float]]) -> float:
    return sum(b for b, _ in rows) / sum(c for _, c in rows)


def by_source(rows: list[list[float]], sources: list[str] | None) -> list[list[float]]:
    """Rows summed per source document (first-seen order); unchanged without sources. Pooled
    bits/char is the same, and a bootstrap over the result resamples whole documents."""
    if sources is None:
        return rows
    acc: dict[str, list[float]] = {}
    for (b, c), src in zip(rows, sources, strict=True):
        a = acc.setdefault(src, [0.0, 0.0])
        a[0] += b
        a[1] += c
    return list(acc.values())


def summarize(res: dict) -> dict:
    """Per side: bits/char per condition, and fused / wrong / each drop minus solo with paired
    bootstrap CIs (over source documents if ``res`` has them); attraction means."""
    out = {}
    src = res.get("sources")
    for side in ("a", "b"):
        bits = res["bits"]
        r = {"bpc": {c: bpc(bits[c][side]) for c in bits}}
        r["minus_solo"] = {c: paired_bootstrap_diff(by_source(bits[c][side], src), by_source(bits["solo"][side], src))
                           for c in bits if c != "solo"}
        if "attraction" in res:
            att = res["attraction"][side]
            n = att["n"]  # windows weighted by their shared positions
            r["attraction"] = {k: sum(x * w for x, w in zip(att[k], n)) / max(1, sum(n)) for k in ATT_KEYS}
            r["attraction"]["positions"] = sum(n)
        out[side] = r
    return out
