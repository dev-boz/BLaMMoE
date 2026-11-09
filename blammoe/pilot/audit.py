"""Prefix-honest leak audit for an ``HFFusedPair`` with real tokenizers (pilot P6; CLAUDE.md rule 7).

The toy audit (``blammoe/toy/audit.py``) for any two HF tokenizers. For every scored input
position t of each model (the reader), the pair is re-run on only what t has read: the reader
keeps its own full-text tokens 0..t (with their full-text closed ends), and the partner is
re-tokenized on ``text[:e_t]``, with closed ends measured on that prefix. e_t (``consumed_chars``)
is the whole chars the reader's tokens 0..t decode to, found from their bytes, not from the
offsets the full run's read ends (``data.reader_ends``) come from, so a reader end that counts a
char the reader only has some bytes of shows up as a mismatch.
Partner tokens ending past ``cover`` (the end of the partner's last full-text input token) are
dropped, since in the full run its final token is only a target. The reader's log-probs at t
must equal the full-text run's at every position, both models, or the reader learned about
characters it had not read. Run it in float64: float32 / bf16 rounding flips near-tied routing
and looks like a leak. ``.double()`` alone is not enough: the HF modelling code casts norms,
routers, softmaxes and the Mamba scan to float32 on purpose, so ``causality_gate`` runs a
float64 pair under ``float64_mode``, which turns every request for a narrower float into float64.

``safe=False`` audits the unsafe variant (partner writer ends = token ends, not closed ends), so a
test can show the audit catches the boundary leak it exists for.
"""
from __future__ import annotations

import torch
from torch.overrides import TorchFunctionMode

from blammoe.pilot.data import TokView, make_batch, reader_ends, tokenize
from blammoe.toy.fused import NEVER


_NARROW = (torch.float32, torch.float16, torch.bfloat16)
_NARROW_METHODS = (torch.Tensor.float, torch.Tensor.half, torch.Tensor.bfloat16)


def _wide(x):
    return torch.float64 if isinstance(x, torch.dtype) and x in _NARROW else x


class float64_mode(TorchFunctionMode):
    """Inside this context every cast or creation asking for float32 / float16 / bfloat16 gets
    float64 instead (``.float()``, ``.to(torch.float32)``, ``.type(torch.float32)``,
    ``dtype=torch.float32``), so a float64 model stays float64 end to end."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func in _NARROW_METHODS:
            return args[0].double()
        return func(*(_wide(a) for a in args), **{k: _wide(v) for k, v in (kwargs or {}).items()})


def _fill(rows: list[list[int]], fill: int) -> torch.Tensor:
    out = torch.full((len(rows), max(len(r) for r in rows)), fill, dtype=torch.long)
    for i, r in enumerate(rows):
        out[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return out


def _byte_level_table() -> dict[str, int]:
    """The GPT-2 byte-level alphabet (char standing for each byte -> byte), as both pilot tokenizers use."""
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    chars, n = list(keep), 0
    for x in range(256):
        if x not in keep:
            keep.append(x)
            chars.append(256 + n)
            n += 1
    return {chr(c): x for x, c in zip(keep, chars)}


_BYTES = _byte_level_table()


def token_bytes(tokenizer, ids: list[int]) -> bytes:
    """The UTF-8 bytes a byte-level tokenizer's ``ids`` spell (special tokens spell none). Raises for a
    token outside the byte-level alphabet rather than guess."""
    special = set(tokenizer.all_special_ids)
    out = bytearray()
    for i, tok in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
        if i in special:
            continue
        try:
            out += bytes(_BYTES[ch] for ch in tok)
        except KeyError as e:
            raise ValueError(f"token {i} {tok!r} is not byte-level") from e
    return bytes(out)


def consumed_chars(tokenizer, ids: list[int], text: str) -> int:
    """Whole chars of ``text`` that ``ids`` (a prefix of its tokenization) spell, from their bytes: a
    strict incremental UTF-8 decode, so the bytes of an unfinished char are held back, not decoded to
    U+FFFD (which a text may itself contain). Raises if the bytes are not a prefix of ``text``."""
    import codecs
    s = codecs.getincrementaldecoder("utf-8")("strict").decode(token_bytes(tokenizer, ids), final=False)
    if not text.startswith(s):
        raise ValueError(f"tokens spell {s[-20:]!r}, not a prefix of the text")
    return len(s)


@torch.no_grad()
def honest_logprobs(pair, side: str, text: str, tok_a, tok_b, pad_a: int, pad_b: int, positions: list[int],
                    view_a: TokView, view_b: TokView, batch: int = 8, safe: bool = True) -> torch.Tensor:
    """[P, V] log-probs of model ``side`` at its input ``positions``, each re-run prefix-honestly."""
    own_view, own_tok, p_tok, own_pad, p_pad = ((view_a, tok_a, tok_b, pad_a, pad_b) if side == "a"
                                                else (view_b, tok_b, tok_a, pad_b, pad_a))
    p_view = view_b if side == "a" else view_a
    cover = p_view.offsets[-2][1] if len(p_view.ids) > 1 else 0
    own_ends = reader_ends(own_view.offsets)
    own_write = own_view.closed if safe else own_ends
    dev = next(pair.parameters()).device
    out = []
    for k in range(0, len(positions), batch):
        chunk = positions[k:k + batch]
        o_ids, o_end, o_w, p_ids, p_end, p_w = [], [], [], [], [], []
        for t in chunk:
            e = consumed_chars(own_tok, own_view.ids[: t + 1], text)
            o_ids.append(own_view.ids[: t + 1])
            o_end.append(own_ends[: t + 1])
            o_w.append(own_write[: t + 1])
            pv = tokenize(p_tok, text[:e])
            keep = [j for j, (_, x) in enumerate(pv.offsets) if x <= cover]
            if keep:
                p_read = reader_ends(pv.offsets)
                p_ids.append([pv.ids[j] for j in keep])
                p_end.append([p_read[j] for j in keep])
                p_w.append([(pv.closed if safe else p_read)[j] for j in keep])
            else:  # nothing to read yet: one unreadable pad
                p_ids.append([p_pad])
                p_end.append([NEVER])
                p_w.append([NEVER])
        own = (_fill(o_ids, own_pad), _fill(o_end, NEVER), _fill(o_w, NEVER))
        par = (_fill(p_ids, p_pad), _fill(p_end, NEVER), _fill(p_w, NEVER))
        (ia, ea, wa), (ib, eb, wb) = (own, par) if side == "a" else (par, own)
        la, lb = pair(ia.to(dev), ib.to(dev), ea.to(dev), eb.to(dev), write_ends_a=wa.to(dev), write_ends_b=wb.to(dev))
        lo = la if side == "a" else lb
        out.append(lo[torch.arange(len(chunk), device=dev), torch.tensor(chunk, device=dev)].log_softmax(-1).cpu())
    return torch.cat(out)


@torch.no_grad()
def causality_gate(pair, texts: list[str], tok_a, tok_b, pad_a: int, pad_b: int, tol: float = 1e-4,
                   batch: int = 8, safe: bool = True) -> dict:
    """Full-text vs prefix-honest log-probs at every input position of every text, both models.
    ``ok`` is False if any position differs by more than ``tol`` (or is not finite). A float64
    pair runs under ``float64_mode``."""
    if next(pair.parameters()).dtype == torch.float64:
        with float64_mode():
            return _causality_gate(pair, texts, tok_a, tok_b, pad_a, pad_b, tol, batch, safe)
    return _causality_gate(pair, texts, tok_a, tok_b, pad_a, pad_b, tol, batch, safe)


def _causality_gate(pair, texts, tok_a, tok_b, pad_a, pad_b, tol, batch, safe) -> dict:
    dev = next(pair.parameters()).device
    res = {s: {"max_diff": 0.0, "n_positions": 0, "n_bad": 0, "worst": None} for s in ("a", "b")}
    for d, text in enumerate(texts):
        va, vb = tokenize(tok_a, text), tokenize(tok_b, text)
        ba, bb = make_batch([va], pad_a, dev), make_batch([vb], pad_b, dev)
        wa, wb = (ba.closed, bb.closed) if safe else (ba.ends, bb.ends)
        la, lb = pair(ba.ids, bb.ids, ba.ends, bb.ends, write_ends_a=wa, write_ends_b=wb)
        for side, logits, v in (("a", la, va), ("b", lb, vb)):
            pos = list(range(len(v.ids) - 1))
            full = logits[0, pos].log_softmax(-1).cpu()
            honest = honest_logprobs(pair, side, text, tok_a, tok_b, pad_a, pad_b, pos, va, vb, batch, safe)
            diff = (full - honest).abs().amax(-1)
            diff = torch.where(diff.isfinite(), diff, torch.full_like(diff, float("inf")))  # NaN fails
            r = res[side]
            r["n_positions"] += len(pos)
            r["n_bad"] += int((diff > tol).sum())
            if float(diff.max()) > r["max_diff"]:
                j = int(diff.argmax())
                r["max_diff"], r["worst"] = float(diff[j]), {"doc": d, "position": pos[j]}
    res["tol"] = tol
    res["ok"] = res["a"]["n_bad"] == 0 and res["b"]["n_bad"] == 0
    return res
