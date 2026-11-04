"""Pilot P6: measured closed ends. A char tokenizer's tokens are final when read; for the real Qwen3
and Nemotron-3 tokenizers (skipped if not in the local HF cache) every token whose closed end is
<= p appears unchanged when only text[:p] is tokenized, for every p, and is never final before
its own end."""
import os

import pytest

from blammoe.data.closed_ends import _tokens, closed_ends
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


@pytest.mark.parametrize("hf_id", ["Qwen/Qwen3-30B-A3B-Base", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"])
def test_real_tokenizer_closed_ends_hold_at_every_prefix(hf_id):
    tk = real_tokenizer(hf_id)
    delayed = 0
    for text in TEXTS:
        full = _tokens(tk, [text], True)[0]
        closed = closed_ends(tk, text)
        assert len(closed) == len(full)
        assert all(c >= e for c, (_, s, e) in zip(closed, full) if e > s)
        for p in range(1, len(text) + 1):
            present = set(_tokens(tk, [text[:p]], True)[0])
            assert all(tok in present for tok, c in zip(full, closed) if c <= p), (hf_id, text[:p])
        delayed += sum(c > e for c, (_, s, e) in zip(closed, full))
    assert delayed > 0, "expected some tokens (e.g. whitespace runs) to need look-ahead"
