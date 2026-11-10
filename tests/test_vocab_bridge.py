"""Vocabulary-space bridge (blammoe/pilot/vocab_bridge.py): the byte trie, the conditioned compatible mass
against a brute-force definition, the packed table, and the two-number gate."""
import random

import pytest
import torch

from blammoe.pilot import vocab_bridge as vb
from test_closed_ends import real_tokenizer

READER = [b"", b"a", b"ab", b"abc", b"b", b"ba", b"c", b"\xe6\x95", b"\xe6\x95\xb0", b"\xb0", b"ab", b"\xff", b"\xff\xff"]


def brute(reader: list[bytes], donor: list[tuple[bytes, float]], known: bytes) -> list[float]:
    """m(v) straight from the definition in the module docstring."""
    const = max(0.0, 1.0 - sum(p for _, p in donor))
    z, m = const, [const] * len(reader)
    for b, p in donor:
        if not b or known.startswith(b):
            z += p
            m = [x + p for x in m]
        elif b.startswith(known):
            r = b[len(known):]
            z += p
            m = [x + p if v and (r.startswith(v) or v.startswith(r)) else x for x, v in zip(m, reader)]
    return [x / z for x in m]


def test_trie_ranges_and_shorter_tokens():
    t = vb.ByteTrie(READER)
    lo, hi, shorter = t.compatible(b"ab")
    assert sorted(t.order[lo:hi]) == [2, 3, 10] and shorter == (1,)  # "ab" twice, "abc"; "a" is a proper prefix
    lo, hi, shorter = t.compatible(b"abcd")
    assert lo == hi and sorted(shorter) == [1, 2, 3, 10]
    lo, hi, shorter = t.compatible(b"\xff")  # the range end past a 0xff byte
    assert sorted(t.order[lo:hi]) == [11, 12] and shorter == ()
    assert 0 not in t.order  # a token without bytes is in no range
    # a vocabulary with no empty spelling (Astra review 9: the range end used to index past the table)
    t2 = vb.ByteTrie([b"a", b"b"])
    m = vb.MassTable(t2, [vb.compatible_mass(t2, [(b"b", 1.0)], b"")]).dense(0, 1)[0]
    assert m.tolist() == [0.0, 1.0]


def test_dense_mass_equals_the_definition():
    rnd = random.Random(0)
    t = vb.ByteTrie(READER)
    alphabet = [b"a", b"b", b"c", b"\xe6", b"\x95", b"\xb0", b"\xff"]
    items, want = [], []
    for _ in range(60):
        donor = []
        for _ in range(rnd.randint(1, 6)):
            donor.append((b"".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 4))), rnd.random()))
        tot = sum(p for _, p in donor) * rnd.choice([1.0, 1.5])  # sometimes mass left outside the top-k
        donor = [(b, p / tot) for b, p in donor]
        known = b"".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 2)))
        items.append(vb.compatible_mass(t, donor, known))
        want.append(brute(READER, donor, known) if items[-1][0] + sum(p for *_, p in items[-1][1]) > 0 else None)
    table = vb.MassTable(t, items)
    got = table.dense(0, 60)
    for k, wnt in enumerate(want):
        if wnt is not None:
            assert got[k].tolist() == pytest.approx(wnt, abs=1e-6)
    assert torch.equal(table.dense(7, 19), got[7:19])
    order = [5, 5, 59, 0, 33]
    assert torch.allclose(table.take(order).dense(0, 5), got[order])
    assert torch.allclose(table.take(order).dense(2, 4), got[[59, 0]])


def test_known_bytes_condition_the_donor():
    t = vb.ByteTrie(READER)
    donor = [(b"ab", 0.5), (b"ac", 0.3), (b"b", 0.2)]
    # nothing known: "a"-tokens get the mass of both a-continuations
    m = vb.MassTable(t, [vb.compatible_mass(t, donor, b"")]).dense(0, 1)[0]
    assert m[1] == pytest.approx(0.8) and m[2] == pytest.approx(0.5) and m[4] == pytest.approx(0.2) and m[0] == 0
    # the reader has read "a" beyond the donor state: "b" is contradicted, the rest renormalised
    m = vb.MassTable(t, [vb.compatible_mass(t, donor, b"a")]).dense(0, 1)[0]
    assert m[4] == pytest.approx(0.5 / 0.8) and m[6] == pytest.approx(0.3 / 0.8) and m[1] == 0
    # the donor's token is already inside the known bytes: it says nothing, every token gets it
    m = vb.MassTable(t, [vb.compatible_mass(t, [(b"a", 1.0)], b"ab")]).dense(0, 1)[0]
    assert torch.allclose(m, torch.ones(len(READER)))


def test_gate_learns_to_use_true_evidence_and_starts_as_the_reader():
    gen = torch.Generator().manual_seed(0)
    spell = [b""] + [bytes([97 + i]) for i in range(8)]
    t = vb.ByteTrie(spell)
    n = 600
    target = torch.randint(1, 9, (n,), generator=gen)
    x, w = torch.randn(n, 5, generator=gen), torch.randn(9, 5, generator=gen)
    # the donor puts 0.7 on the right byte and 0.3 on another
    items = [vb.compatible_mass(t, [(spell[int(y)], 0.7), (spell[1 + (int(y) % 8)], 0.3)], b"") for y in target]
    table = vb.MassTable(t, items)
    base = vb.bridge_nats(None, x, target, w, None, None)
    assert torch.allclose(vb.bridge_nats(vb.BridgeGate(), x, target, w, None, table), base)
    gate = vb.fit_gate(x[:400], target[:400], w, None, vb.MassTable(t, items[:400]), steps=200, batch=64)
    held = vb.bridge_nats(gate, x[400:], target[400:], w, None, vb.MassTable(t, items[400:]))
    assert float(held.mean()) < 0.5 * float(base[400:].mean()) and float(gate.g.detach()) > 0.5
    wrong = vb.bridge_nats(gate, x[400:], target[400:], w, None, vb.MassTable(t, items[400:]).take(list(range(1, 200)) + [0]))
    assert float(wrong.mean()) > float(base[400:].mean())


@pytest.mark.parametrize("hf_id", ["Qwen/Qwen3-30B-A3B-Base", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"])
def test_vocab_bytes_spell_the_text(hf_id):
    tk = real_tokenizer(hf_id)
    spell = vb.vocab_bytes(tk)
    assert len(spell) == len(tk)
    text = "数学是研究数量的学科。A١٢٣ und Ⅰ Ⅱ, the end."
    ids = tk(text, add_special_tokens=True)["input_ids"]
    assert b"".join(spell[i] for i in ids) == text.encode()
    assert all(spell[i] == b"" for i in tk.all_special_ids)
    padded = vb.vocab_bytes(tk, len(tk) + 5)  # a head with more rows than tokens
    assert padded[:len(tk)] == spell and padded[len(tk):] == [b""] * 5
    with pytest.raises(ValueError):
        vb.vocab_bytes(tk, len(tk) - 1)
