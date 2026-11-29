"""Pilot P4: bits/char scores only tokens starting after the warm-up, skips special tokens, and
equals a hand computation; a uniform model scores log2(V) bits per one-char token."""
import math

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from blammoe.models.bpc import doc_bits, encode, scored_positions


def char_tokenizer(bos: bool):
    vocab = {"<s>": 0, **{c: i + 1 for i, c in enumerate("abcdefgh ")}}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<s>"))
    tok.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    if bos:
        tok.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>")


@pytest.mark.parametrize("bos", [False, True])
def test_scored_span_and_uniform_model(bos):
    tk = char_tokenizer(bos)
    text = "abc defgh abc"
    ids, off = encode(tk, text)
    assert len(ids) == len(text) + bos
    ts, start = scored_positions(off, skip_chars=4)
    assert start == 4 and off[ts[0]] == (4, 5) and len(ts) == len(text) - 4
    bits, chars = doc_bits(torch.zeros(len(ids), 10), ids, off, len(text), skip_chars=4)
    assert chars == len(text) - 4
    assert bits == pytest.approx(chars * math.log2(10))


def test_matches_hand_computation():
    tk = char_tokenizer(False)
    text = "ab ab"
    ids, off = encode(tk, text)
    logits = torch.randn(len(ids), 10, generator=torch.Generator().manual_seed(0))
    bits, chars = doc_bits(logits, ids, off, len(text), skip_chars=2)
    lp = torch.log_softmax(logits.double(), -1)
    want = -sum(lp[t - 1, ids[t]].item() for t in (2, 3, 4)) / math.log(2)
    assert chars == 3 and bits == pytest.approx(want)


def test_encode_matches_pilot_nfc_and_split_special_tokens():
    import unicodedata
    from blammoe.pilot import data
    tk = char_tokenizer(True)
    # Combining NFD form normalizes to NFC; literal "<s>" inside text splits rather than inserting special id 0
    raw = "e\u0301"
    nfc = unicodedata.normalize("NFC", raw)
    ids, off = encode(tk, "ab<s>cd")
    v = data.tokenize(tk, "ab<s>cd")
    assert ids.tolist() == v.ids and off == v.offsets
    ids_nfd, _ = encode(tk, raw)
    ids_nfc, _ = encode(tk, nfc)
    assert torch.equal(ids_nfd, ids_nfc)
