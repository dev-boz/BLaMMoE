"""Pilot P6: causal closed ends. A char tokenizer's tokens are final when read; for the real Qwen3
and Nemotron-3 tokenizers (skipped if not in the local HF cache), at every prefix p:
- causal: the tokens final by p, and their closed ends, are the same whether computed on
  text[:p] or on the whole text (so a reader's view never depends on unread chars);
- robust: each of them is in the tokenization of text[:p] + c for every probe c;
- never final before its own end, and the last pre-token is never final inside the text."""
import os

import pytest

from blammoe.data.closed_ends import NEVER, PROBES, _tokens, closed_ends
from test_bpc import char_tokenizer

TEXTS = [
    "Hello  world,\tit's   a test.\n\n  def f(x):\n        return x**2  # done\n",
    "数学：设 x ≥ 0，则 √x 存在。Ein Beispiel: Größe 12,5 cm — fertig.  ",
    "    if (a!=b) { y = a  +  b; }\r\n\r\n",
]


def test_char_tokenizer_tokens_are_final_when_read():
    tk = char_tokenizer(bos=True)
    text = "abc def"
    closed = closed_ends(tk, text)
    assert closed == [0] + list(range(1, len(text) + 1))  # BOS final at 0


def real_tokenizer(hf_id):
    from transformers import AutoTokenizer
    hub = os.path.join(os.environ.get("HF_HOME", "/media/boz/Data/blammoe/hf_cache"), "hub")
    try:
        return AutoTokenizer.from_pretrained(hf_id, local_files_only=True, cache_dir=hub)
    except OSError as e:
        pytest.skip(f"{hf_id} tokenizer not in the local HF cache ({e})")


def final_by(tk, text, p):
    """{(id, start, end): closed} for tokens of ``text`` final by char p."""
    return {tok: c for tok, c in zip(_tokens(tk, [text], True)[0], closed_ends(tk, text)) if c <= p}


@pytest.mark.parametrize("hf_id", ["Qwen/Qwen3-30B-A3B-Base", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"])
def test_real_tokenizer_closed_ends_are_causal_and_robust(hf_id):
    tk = real_tokenizer(hf_id)
    delayed = 0
    for text in TEXTS:
        full = _tokens(tk, [text], True)[0]
        closed = closed_ends(tk, text)
        assert len(closed) == len(full)
        assert all(c >= e for c, (_, s, e) in zip(closed, full) if e > s)
        assert closed[-1] == NEVER  # nothing read after the last token
        for p in range(0, len(text) + 1):
            whole = final_by(tk, text, p)
            assert final_by(tk, text[:p], p) == whole, (hf_id, repr(text[:p]))
            for c in PROBES:
                present = set(_tokens(tk, [text[:p] + c], True)[0])
                assert all(tok in present for tok in whole), (hf_id, repr(text[:p]), repr(c))
        delayed += sum(c > e for c, (_, s, e) in zip(closed, full) if c != NEVER)
    assert delayed > 0, "expected tokens that are final only after the next char is read"


def test_the_th_leak_is_gone():
    """b778a2f's rule made "th" readable at char 2 in "thx" but not in "the"."""
    tk = real_tokenizer("Qwen/Qwen3-30B-A3B-Base")
    assert final_by(tk, "thx is", 2) == final_by(tk, "the is", 2) == {}


def test_special_token_text_stays_text_and_added_tokens_are_refused():
    tk = real_tokenizer("Qwen/Qwen3-30B-A3B-Base")
    text = 'eos = "<|endoftext|>"  # literal '
    closed = closed_ends(tk, text)  # would fail if the literal became one special token spanning pre-tokens
    assert len(closed) == len(_tokens(tk, [text], True)[0]) > 5
    with pytest.raises(ValueError, match="added-token"):
        closed_ends(tk, "a <think> b")
