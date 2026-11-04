"""When is each token of a real tokenizer final? (pilot P6; CLAUDE.md rule 7).

A partner may read a token only once its boundaries can no longer change, or it learns about
characters the reader hasn't seen. The toy BPE's rule came from its own pre-tokenizer
(``blammoe/toy/tokenizers.py``). Real byte-level BPEs use regexes with look-ahead, so this module
measures it: tokenize every prefix ``text[:p]`` and call token t final at the smallest p such that
t (same id, same char span) is in the tokenization of every prefix from p to the whole text. That is
the property the prefix-honest audit checks, so the ends are exact for the text given (one
window), not a rule of thumb. Cost: one batched tokenizer call over len(text) prefixes.
"""
from __future__ import annotations

NEVER = 10**9


def _tokens(tokenizer, texts: list[str], add_special_tokens: bool) -> list[list[tuple[int, int, int]]]:
    enc = tokenizer(texts, return_offsets_mapping=True, add_special_tokens=add_special_tokens)
    return [list(zip(ids, (s for s, _ in off), (e for _, e in off)))
            for ids, off in zip(enc["input_ids"], enc["offset_mapping"])]


def closed_ends(tokenizer, text: str, add_special_tokens: bool = True) -> list[int]:
    """Per token of ``tokenizer(text)``: chars to read before it is final. Zero-width (special)
    tokens are final at 0."""
    full = _tokens(tokenizer, [text], add_special_tokens)[0]
    prefixes = _tokens(tokenizer, [text[:p] for p in range(1, len(text) + 1)], add_special_tokens)
    closed = [NEVER] * len(full)
    stable = [True] * len(full)
    for p in range(len(text), 0, -1):  # walk prefixes from longest to shortest
        present = set(prefixes[p - 1])
        for t, tok in enumerate(full):
            if stable[t] and tok[2] <= p and tok in present:
                closed[t] = p
            elif tok[2] <= p:
                stable[t] = False  # missing at p: final only at a longer prefix (already recorded)
    for t, (_, s, e) in enumerate(full):
        if e == s:
            closed[t] = 0  # special token: no text behind it
        elif closed[t] == NEVER:
            closed[t] = len(text)  # the last token is final only when the text ends
    return closed
