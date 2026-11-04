"""When is each token of a real tokenizer final? (pilot P6; CLAUDE.md rule 7).

A partner may read a token only once its boundaries can no longer change, or it learns about
characters the reader hasn't seen. The decision has to use only the characters read so far.
(The first version here, b778a2f, called a token final at the first prefix after which it
never changed again. That looks at the future: if "th" is readable at char 2, the next
char is not "e". The prefix-honest audit, ``blammoe/pilot/audit.py``, caught it.)

Rule, for byte-level BPE tokenizers with a regex pre-tokenizer (Qwen3, Nemotron-3, most
current LLMs): BPE never crosses a pre-token, so a token is final once its pre-token is. Pre-token
k (chars s..e) is closed at the first p >= e such that, for every probe character c in
``PROBES``, pre-tokenizing ``normalize(text[s:p] + c)`` still starts with exactly that
pre-token. The test reads only text[:p], so the closed end is causal by construction. The
probes cover every character class the regexes branch on (letter cases and scripts, marks that
NFC can merge, digits, each kind of whitespace and line break, punctuation, the contraction
letters after an apostrophe, symbols). A pre-token never closed inside the text (the last one,
usually) gets ``NEVER``: nothing after it has been read. The audit then checks the whole fused
model at every position. Special (zero-width) tokens are final at 0.

Text is tokenized with ``split_special_tokens=True`` (a literal "<|endoftext|>" in the data stays
text, not a control token), and text containing a non-special added token (matched before the
pre-tokenizer) is refused: drop such windows (``scripts/pilot_filter_added.py``).
"""
from __future__ import annotations

NEVER = 10**9

PROBES = (
    # letters: lower / upper / title / modifier / other scripts, contraction letters
    "a", "d", "e", "l", "m", "r", "s", "t", "v", "z", "A", "D", "L", "M", "R", "S", "T", "V", "Z",
    "é", "É", "ß", "ǅ", "ʰ", "数", "ア", "가", "ا", "я", "Я", "ω",
    # combining marks / Hangul vowel jamo: NFC can merge them into the char before
    "́", "̈", "̧", "ᅡ", "゙",
    # digits and other numbers
    "0", "7", "٣", "Ⅻ", "½", "²",
    # whitespace and line breaks
    " ", "\t", "\n", "\r", " ", "　", " ", " ", "\x0b", "\x0c", "\x85",
    # punctuation and symbols
    ".", ",", "'", '"', "-", "_", "(", ")", "[", "]", "{", "}", "#", "/", "\\", "!", "?", ":", ";", "*", "=",
    "+", "<", ">", "@", "$", "%", "&", "|", "~", "`", "^", "…", "—", "«", "。", "，", "、", "€", "😀", "​",
)


def _backend(tokenizer):
    bt = tokenizer.backend_tokenizer
    norm = bt.normalizer.normalize_str if bt.normalizer is not None else (lambda s: s)
    return norm, bt.pre_tokenizer.pre_tokenize_str


def pretoken_spans(tokenizer, text: str) -> list[tuple[int, int]]:
    norm, pre = _backend(tokenizer)
    if norm(text) != text:
        raise ValueError("text changes under the tokenizer's normalizer: normalize it first (e.g. NFC)")
    return [span for _, span in pre(text)]


def pretoken_closed(tokenizer, text: str) -> list[tuple[tuple[int, int], int]]:
    """[(pre-token span, closed end)] for every pre-token of ``text``."""
    norm, pre = _backend(tokenizer)
    out = []
    for s, e in pretoken_spans(tokenizer, text):
        want = text[s:e]
        closed = NEVER
        for p in range(e, len(text) + 1):
            stem = text[s:p]
            if all(_first(pre, norm(stem + c)) == want for c in PROBES):
                closed = p
                break
        out.append(((s, e), closed))
    return out


def _first(pre, s: str) -> str | None:
    pieces = pre(s)
    if not pieces:
        return None
    _, (a, b) = pieces[0]
    return s[a:b] if a == 0 else None


def added_token_strings(tokenizer) -> list[str]:
    """Strings the tokenizer matches before pre-tokenizing even with ``split_special_tokens``
    (its non-special added tokens, e.g. Qwen3's ``<think>``)."""
    return sorted(v.content for v in tokenizer.added_tokens_decoder.values() if not v.special)


def _tokens(tokenizer, texts: list[str], add_special_tokens: bool) -> list[list[tuple[int, int, int]]]:
    enc = tokenizer(texts, return_offsets_mapping=True, add_special_tokens=add_special_tokens, split_special_tokens=True)
    return [list(zip(ids, (s for s, _ in off), (e for _, e in off)))
            for ids, off in zip(enc["input_ids"], enc["offset_mapping"])]


def closed_ends(tokenizer, text: str, add_special_tokens: bool = True) -> list[int]:
    """Per token of ``tokenizer(text)``: chars to read before it is final (``NEVER`` if not
    within ``text``). Zero-width (special) tokens are final at 0."""
    hit = [t for t in added_token_strings(tokenizer) if t in text]
    if hit:
        raise ValueError(f"text contains added-token strings {hit[:3]}: they bypass the pre-tokenizer; drop the window")
    full = _tokens(tokenizer, [text], add_special_tokens)[0]
    pts = pretoken_closed(tokenizer, text) if text else []
    out, k = [], 0
    for _, s, e in full:
        if e == s:
            out.append(0)
            continue
        while k < len(pts) and pts[k][0][1] < e:
            k += 1
        if k == len(pts) or not (pts[k][0][0] <= s and e <= pts[k][0][1]):
            raise ValueError(f"token ({s}, {e}) is not inside one pre-token")
        out.append(pts[k][1])
    return out
