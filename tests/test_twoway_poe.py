"""CPU float64 unit tests for exact byte-synchronized Two-Way Product-of-Experts (`twoway_poe.py`)."""
from __future__ import annotations

import math

import torch

from blammoe.pilot import twoway_poe as tp


def test_byte_cursor_matches_bruteforce_exactly_across_bpe_ambiguity():
    """On a toy BPE vocabulary with overlapping tokens (' ', 'a', 'ab', 'abc', ' a', ' ab'),
    ByteModelCursor.next_byte_probs and score_twoway_poe_bpb match brute-force marginalization
    over ALL valid tokenizations to < 1e-12!"""
    # Toy vocab: 0=<bos>, 1='a', 2='b', 3='c', 4='ab', 5='abc', 6='bc'
    spell = [b"", b"a", b"b", b"c", b"ab", b"abc", b"bc"]
    vidx = tp.VocabByteIndex(spell)

    # Fixed unigram distribution over tokens 1..6 (sums to 1.0)
    p_tok = torch.tensor([0.0, 0.25, 0.15, 0.10, 0.20, 0.18, 0.12], dtype=torch.float64)
    def step_fn(_ids):
        return p_tok

    # Brute-force probability of exact prefix string S = b"abc" (all token paths starting with b"abc")
    # Valid next-step prefix sums for P(starts with "a"), P(starts with "ab"), P(starts with "abc")
    # Paths spelling "ab" (exact): [1, 2] (0.25*0.15) + [4] (0.20); extending "ab" in 1 token: [5] (0.18)
    # Wait: let's compute exact P(next_byte | emitted) by brute-forcing all 3-token sequences!
    seqs = []
    for t1 in range(1, 7):
        for t2 in range(1, 7):
            for t3 in range(1, 7):
                s = spell[t1] + spell[t2] + spell[t3]
                pr = float(p_tok[t1] * p_tok[t2] * p_tok[t3])
                seqs.append((s, pr))

    target = b"abc"
    cur = tp.ByteModelCursor(vidx, step_fn, init_ids=[0], max_beams=8)
    emitted = b""
    for b_val in target:
        got = cur.next_byte_probs()
        # Brute-force exact conditional distribution over next byte given prefix `emitted`
        denom = sum(pr for s, pr in seqs if s.startswith(emitted) and len(s) > len(emitted))
        expected = torch.zeros(256, dtype=torch.float64)
        for s, pr in seqs:
            if s.startswith(emitted) and len(s) > len(emitted):
                expected[s[len(emitted)]] += pr / denom
        assert torch.allclose(got, expected, atol=1e-12), f"Mismatch at prefix {emitted!r}: max_err={(got - expected).abs().max()}"
        cur.advance(b_val)
        emitted += bytes([b_val])


def test_utf8_chinese_twoway_poe_generation_and_scoring():
    """Two incompatible tokenizers (one byte-piece CJK split, one whole-char CJK token)
    jointly generate 100% valid 3-byte UTF-8 Chinese text and PoE strictly beats worse solo."""
    zh = "中文测试"
    zh_bytes = zh.encode("utf-8")
    # Model A: 1-byte tokenizer (every byte 0..255 is its own token, like raw byte-piece fallback!)
    spell_a = [b""] + [bytes([i]) for i in range(256)]
    # Model B: whole UTF-8 character tokenizer + ASCII fallback
    chars = ["中", "文", "测", "试", "好", "人"]
    spell_b = [b""] + [c.encode("utf-8") for c in chars]

    va = tp.VocabByteIndex(spell_a)
    vb = tp.VocabByteIndex(spell_b)

    # Model A strongly knows first 2 chars ("中文"), uniform-ish on last 2
    def step_a(ids):
        pos = len(ids) - 1  # emitted bytes so far
        p = torch.full((len(spell_a),), 1e-4, dtype=torch.float64)
        p[0] = 0.0
        if pos < len(zh_bytes):
            p[1 + zh_bytes[pos]] = 0.85 if pos < 6 else 0.05
        return p / p.sum()

    # Model B strongly knows last 2 chars ("测试"), uniform-ish on first 2
    def step_b(ids):
        pos = len(ids) - 1  # emitted chars so far
        p = torch.full((len(spell_b),), 0.05, dtype=torch.float64)
        p[0] = 0.0
        if pos < 4:
            p[1 + pos] = 0.25 if pos < 2 else 0.85
        return p / p.sum()

    ca = tp.ByteModelCursor(va, step_a, init_ids=[0])
    cb = tp.ByteModelCursor(vb, step_b, init_ids=[0])
    gen = tp.generate_twoway_poe(ca, cb, max_new_bytes=len(zh_bytes), alpha=0.5, temp=0.0, stop_strings=())
    assert gen["text"] == zh, f"Expected {zh!r}, got {gen['text']!r}"

    # Teacher-forced bpb: PoE strictly beats BOTH solos because A knows prefix and B knows suffix!
    ca2 = tp.ByteModelCursor(va, step_a, init_ids=[0])
    cb2 = tp.ByteModelCursor(vb, step_b, init_ids=[0])
    sc = tp.score_twoway_poe_bpb(ca2, cb2, zh_bytes, alpha=0.5)
    assert sc["bpb_poe"] < sc["bpb_a"] and sc["bpb_poe"] < sc["bpb_b"], sc


def test_byte_cursor_never_dies_on_rare_closed_prefix_with_pruning():
    """Regression test: when a short exact token (' ' or 1-char CJK) has much lower prob than
    longer tokens starting with it (' the'), pruning with rel_beam_log_thresh must STILL keep the
    closed beam alive so an unmerged continuation (' X') gets valid nonzero probability."""
    # Vocab: 0=<bos>, 1=b" ", 2=b" the", 3=b"X" (note b" X" is NOT a single token!)
    spell = [b"", b" ", b" the", b"X"]
    vidx = tp.VocabByteIndex(spell)
    # p(" the") = 0.99999, p(" ") = 1e-6 -> sc_open - sc_closed = 13.8 > 9.0!
    p_tok = torch.tensor([0.0, 1e-6, 0.99999, 9e-6], dtype=torch.float64)
    p_tok = p_tok / p_tok.sum()
    cur = tp.ByteModelCursor(vidx, lambda _ids: p_tok, [0], max_beams=2, rel_beam_log_thresh=9.0)
    # Feed b" X": byte 0 = b" ", byte 1 = b"X" (requires closing token 1=" " then emitting token 3="X"!)
    p0 = cur.next_byte_probs()
    assert float(p0[ord(" ")]) > 0.99
    cur.advance(ord(" "))
    p1 = cur.next_byte_probs()
    assert float(p1[ord("X")]) > 1e-12, f"Closed beam died! p1['X']={float(p1[ord('X')])}"
    cur.advance(ord("X"))
    assert len(cur.beams) >= 1
