"""Pilot P5/P6 on tiny random HF MoEs (float64, CPU):

- batches: inputs/targets/ends/closed line up with each tokenizer's offsets, pads never read;
  bits/char rows equal the solo scorer's;
- links by relative depth;
- training: only the links change, from a seed the run is reproducible, link dropout runs;
- eval: ``solo`` equals each model run alone, gates at 0 make fused == solo and attraction 0;
- eval windows round-robin over source documents; a wrong partner from the same document is
  refused; the bootstrap resamples documents;
- leak audit with the real Qwen3 / Nemotron-3 tokenizers (skipped if not cached): the safe pair
  passes at every position, the unsafe one (token ends as writer ends) is caught; under
  ``float64_mode`` the fused pair runs no float32 / bf16 op at all (the HF code casts on purpose).
"""
import math

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from blammoe.models import bpc
from blammoe.models.hf_pair import HFFusedPair, HFStack, links_at_depths
from blammoe.pilot import audit, data, evaluate, train
from blammoe.toy.fused import NEVER
from test_bpc import char_tokenizer
from test_closed_ends import real_tokenizer
from tiny_hf import build

QWEN, NEMO = "Qwen/Qwen3-30B-A3B-Base", "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16"
TEXTS = [
    "The cat sat.  Then it  ran off,\n\n  quickly!   def f(x):\n    return x  # ok\n",
    "Zahlen: 12,5 cm  und  3.14  ...  数学 很 好。  end   ",
    "if (a != b) {\n\ty = a  +  b;\n}\n\n// two  spaces   here    ",
    "Short one.   With   gaps and\ttabs\t\tand a long-ish tail of words.",
]
BYTE_TEXT = "A١٢٣ und Ⅰ Ⅱ x, 数学 ok A\ufffd然 x"  # chars a byte-level tokenizer may split into pieces;
# U+FFFD is in the text itself, so an unfinished char that decodes to it must not count as read


def tiny_pair(vocab_a=97, vocab_b=97, gate=0.0, links=((0, 1), (1, 3)), rel_ends="closed"):
    qa = build("qwen3_moe", hidden=32, seed=0, vocab=vocab_a)
    nb = build("nemotron_h", hidden=48, seed=1, vocab=vocab_b)
    pair = HFFusedPair(HFStack(qa), HFStack(nb), list(links), d_bus=16, n_heads=4, rel_ends=rel_ends).double()
    if gate:
        pair.start_gates(gate, gate)
        torch.manual_seed(5)
        with torch.no_grad():  # move the links off their init so the bus carries something
            for p in pair.links.parameters():
                if p.dim() > 1:
                    p.add_(0.3 * torch.randn_like(p))
    return qa, nb, pair


@pytest.fixture(scope="module")
def toks():
    return real_tokenizer(QWEN), real_tokenizer(NEMO)


@pytest.fixture(scope="module", params=["closed", "token"])
def real_pair(toks, request):
    ta, tb = toks
    return tiny_pair(vocab_a=len(ta), vocab_b=len(tb), gate=0.6, rel_ends=request.param)


# --------------------------------------------------------------------------- data
def test_batch_lines_up_with_offsets_and_pads():
    tk = char_tokenizer(bos=True)
    views = [data.tokenize(tk, "abc def"), data.tokenize(tk, "ab")]
    b = data.make_batch(views, pad=0)
    assert b.ids.shape == (2, 7)  # BOS + 7 chars -> 7 inputs
    assert b.ends[0].tolist() == [0, 1, 2, 3, 4, 5, 6]  # BOS has read 0 chars
    assert b.closed[0].tolist() == [0, 1, 2, 3, 4, 5, 6]  # char tokens are final when read
    assert b.targets[1].tolist()[:2] == views[1].ids[1:] and (b.targets[1, 2:] == -100).all()
    assert (b.ends[1, 2:] == NEVER).all() and (b.closed[1, 2:] == NEVER).all()


def test_doc_bits_match_the_solo_scorer():
    tk = char_tokenizer(bos=False)
    texts = ["abc defgh abc abc", "hgf edc ba"]
    views = [data.tokenize(tk, t) for t in texts]
    b = data.make_batch(views, pad=0)
    logits = torch.randn(*b.ids.shape, 10, generator=torch.Generator().manual_seed(0))
    rows = data.doc_bits(logits, b, skip_chars=3)
    for i, (t, v) in enumerate(zip(texts, views)):
        n = len(v.ids) - 1
        want = bpc.doc_bits(torch.cat([logits[i, :n], torch.zeros(1, 10)]), torch.tensor(v.ids), v.offsets, len(t), 3)
        assert rows[i] == pytest.approx(list(want))
    for chunk in (1, 4):  # scoring a few rows at a time changes only the float64 summation order
        got = data.doc_bits(logits, b, skip_chars=3, chunk=chunk)
        assert [x for r in got for x in r] == pytest.approx([x for r in rows for x in r], rel=1e-12)


def test_links_at_depths():
    qa, nb, pair = tiny_pair()
    A, B = pair.A, pair.B
    assert links_at_depths(A, B, [0.5, 1.0]) == [(0, 1), (1, 3)]
    with pytest.raises(ValueError):
        links_at_depths(A, B, [0.9, 1.0])  # both land on A's last block


# --------------------------------------------------------------------------- training
def char_views(texts):
    tk = char_tokenizer(bos=False)
    return [data.tokenize(tk, t) for t in texts]


def test_training_moves_only_the_links_and_is_reproducible():
    texts = ["abc defgh abc", "hgf edc ba ab", "aa bb cc dd ee", "fed cba hg"] * 2
    va = char_views(texts)
    hist = []
    for _ in range(2):
        qa, nb, pair = tiny_pair(gate=0.3)
        frozen = [p.clone() for p in list(qa.parameters()) + list(nb.parameters())]
        before = {k: v.clone() for k, v in pair.state_dict().items()}
        h = train.train(pair, va, va, 0, 0, steps=4, batch_size=2, lr=1e-2, warmup=1, seed=3, log=lambda s: None,
                        log_every=1)
        assert all(torch.equal(p, q) for p, q in zip(frozen, list(qa.parameters()) + list(nb.parameters())))
        assert any(not torch.equal(before[k], v) for k, v in pair.state_dict().items())
        assert all(math.isfinite(r["loss_a"]) and math.isfinite(r["loss_b"]) for r in h)
        hist.append([(r["loss_a"], r["loss_b"]) for r in h])
    assert hist[0] == hist[1]


def test_freeze_gates_keeps_every_gate_and_trains_the_rest():
    va = char_views(["abc defgh abc", "hgf edc ba ab", "aa bb cc dd ee", "fed cba hg"])
    _, _, pair = tiny_pair(gate=0.3)
    before = {k: v.clone() for k, v in pair.state_dict().items()}
    h = train.train(pair, va, va, 0, 0, steps=3, batch_size=2, lr=1e-2, warmup=1, log=lambda s: None, log_every=1,
                    freeze_gates=True)
    after = pair.state_dict()
    gates = [k for k in before if k.endswith(".gate")]
    assert len(gates) == 2 * len(pair.links)
    assert all(torch.equal(before[k], after[k]) for k in gates)
    assert any(not torch.equal(before[k], after[k]) for k in before if k not in gates)
    assert all(g == [0.3, 0.3] for r in h for g in r["gates"])


def test_link_dropout_runs_and_logs():
    va = char_views(["abc defgh abc", "hgf edc ba ab", "aa bb cc dd ee"])
    _, _, pair = tiny_pair(gate=0.3)
    h = train.train(pair, va, va, 0, 0, steps=3, batch_size=2, lr=1e-3, warmup=1, link_drop=0.5, log=lambda s: None,
                    log_every=1)
    assert all("dropped" in r for r in h)


# --------------------------------------------------------------------------- eval
def test_eval_solo_is_each_model_alone_and_zero_gates_change_nothing(toks):
    ta, tb = toks
    qa, nb, pair = tiny_pair(vocab_a=len(ta), vocab_b=len(tb))
    va = [data.tokenize(ta, t) for t in TEXTS]
    vb = [data.tokenize(tb, t) for t in TEXTS]
    fcs, n_cols = evaluate.first_char_columns([ta, tb], [len(ta), len(tb)])
    pa, pb = data.pad_id(ta), data.pad_id(tb)
    res = evaluate.evaluate_domain(pair, va, vb, pa, pb, batch_size=2, skip_chars=8, fcs=fcs, n_cols=n_cols)
    with torch.no_grad():
        for i, (t, v) in enumerate(zip(TEXTS, va)):
            want = bpc.doc_bits(qa(torch.tensor([v.ids])).logits[0], torch.tensor(v.ids), v.offsets, len(t), 8)
            assert res["bits"]["solo"]["a"][i] == pytest.approx(list(want), rel=1e-12)
    for c in res["bits"]:
        assert res["bits"][c] == res["bits"]["solo"]
    att = evaluate.summarize(res)
    for side in ("a", "b"):
        assert att[side]["attraction"]["positions"] > 0
        for k in evaluate.ATT_KEYS:
            assert abs(att[side]["attraction"][k]) < 1e-9


def test_eval_open_gates_shift_the_models(toks, real_pair):
    ta, tb = toks
    _, _, pair = real_pair
    va = [data.tokenize(ta, t) for t in TEXTS]
    vb = [data.tokenize(tb, t) for t in TEXTS]
    fcs, n_cols = evaluate.first_char_columns([ta, tb], [len(ta), len(tb)])
    res = evaluate.evaluate_domain(pair, va, vb, data.pad_id(ta), data.pad_id(tb), batch_size=2, skip_chars=8,
                                   fcs=fcs, n_cols=n_cols)
    s = evaluate.summarize(res)
    for side in ("a", "b"):
        assert s[side]["attraction"]["shift"] > 0 and s[side]["attraction"]["dependence"] > 0
        assert set(s[side]["minus_solo"]) == {"fused", "fused_oneway", "wrong", "drop0", "drop1"}
        assert "fused_oneway_minus_wrong" in s[side]


def test_shared_boundaries_and_first_chars(toks):
    ta, tb = toks
    text = "Hello  world, 数学 test."
    va, vb = data.tokenize(ta, text), data.tokenize(tb, text)
    pos = evaluate.shared_boundaries(va, vb, skip_chars=0)
    assert pos
    for a, b in pos:
        assert va.offsets[a][1] == vb.offsets[b][1]
        assert va.offsets[a + 1][0] == va.offsets[a][1] and vb.offsets[b + 1][0] == vb.offsets[b][1]
    fcs, n_cols = evaluate.first_char_columns([ta, tb], [len(ta) + 5, len(tb)])
    assert fcs[0].shape == (len(ta) + 5,) and (fcs[0][len(ta):] == 0).all()  # padded logits -> "other"
    hello = ta("Hello")["input_ids"][0]
    assert fcs[0][hello] == fcs[1][tb("Hello")["input_ids"][0]] != 0  # same 'H' column in both


def test_shared_segments_spell_the_same_chars_in_both_tokenizations(toks):
    ta, tb = toks
    text = "Hello  world, 数学 test. Ünïcode ok"
    va, vb = data.tokenize(ta, text), data.tokenize(tb, text)
    segs = evaluate.shared_segments(va, vb, skip_chars=3)
    assert len(segs) > 2
    spans, overlaps = [], 0
    for ia, ib, n in segs:
        sa = (va.offsets[ia[0]][0], va.offsets[ia[-1]][1])
        sb = (vb.offsets[ib[0]][0], vb.offsets[ib[-1]][1])
        assert sa == sb and sa[1] - sa[0] == n  # same chars in both
        for v, ix in ((va, ia), (vb, ib)):  # tokens cover the segment in order, no gap (byte pieces may overlap)
            assert all(v.offsets[u][0] <= v.offsets[t][1] <= v.offsets[u][1] for t, u in zip(ix, ix[1:]))
            overlaps += sum(v.offsets[u][0] < v.offsets[t][1] for t, u in zip(ix, ix[1:]))
        spans.append(sa)
    assert all(e == s for (_, e), (s, _) in zip(spans, spans[1:]))  # segments touch end to end
    cuts = {va.offsets[a][1] for a, _ in evaluate.shared_boundaries(va, vb, 3)}
    assert spans[0][0] == min(cuts) and {s for s, _ in spans[1:]} | {spans[0][0]} == cuts
    assert spans[-1][1] == len(text)  # runs to the end of the text
    assert overlaps  # the text has a char split into overlapping byte tokens (Nemotron's 数学)


def test_rel_ends_token_changes_the_reader_only_where_closure_lags(toks):
    ta, tb = toks
    tk = char_tokenizer(bos=True)
    cases = [  # char tokens are closed when read, so both settings are the same model there
        ([data.tokenize(tk, t) for t in TEXTS[:2]], [data.tokenize(tk, t) for t in TEXTS[:2]], 97, 97, True),
        ([data.tokenize(ta, t) for t in TEXTS[:2]], [data.tokenize(tb, t) for t in TEXTS[:2]], len(ta), len(tb), False),
    ]
    for va, vb, n_a, n_b, same in cases:
        ba, bb = data.make_batch(va, 0), data.make_batch(vb, 0)
        outs = []
        for rel in ("closed", "token"):
            _, _, pair = tiny_pair(vocab_a=n_a, vocab_b=n_b, gate=0.6, rel_ends=rel)
            with torch.no_grad():
                outs.append(data.run(pair, ba, bb))
        diff = max(float((x - y).abs().max()) for x, y in zip(outs[0], outs[1]))
        assert (diff == 0) if same else (diff > 1e-6), diff
    with pytest.raises(ValueError, match="rel_ends"):
        tiny_pair(rel_ends="ends")


def test_state_ages_and_token_chars():
    text = "abcdefgh"
    reader = data.TokView([0] + [1] * 8, [(0, 0)] + [(i, i + 1) for i in range(8)], [0] + list(range(1, 9)), 8)
    writer = data.TokView([5, 6, 7], [(0, 3), (3, 6), (6, 8)], [4, 7, NEVER], len(text))
    ts = list(range(1, 9))
    # predicting token t the reader has read t - 1 chars; it may read writer token 0 (ends 3) from
    # char 4 and token 1 (ends 6) from char 7; before char 4 nothing (age = chars read)
    assert evaluate.state_ages(reader, writer, ts) == [0, 1, 2, 3, 1, 2, 3, 1]
    # the writer's last token is only a target (never an input state), even once it is closed; the
    # reader ends on two byte pieces of char 7, and after the first piece it has read only 7 chars
    reader2 = data.TokView([0] + [1] * 9, [(0, 0)] + [(i, i + 1) for i in range(7)] + [(7, 8), (7, 8)],
                           [0] + list(range(1, 8)) + [8, 8], 8)
    closed_last = data.TokView([5, 6, 7], [(0, 3), (3, 6), (6, 8)], [4, 7, 8], len(text))
    assert evaluate.state_ages(reader2, closed_last, list(range(1, 10))) == [0, 1, 2, 3, 1, 2, 3, 1, 1]
    reader3 = data.TokView([0] + [1] * 10, reader2.offsets + [(8, 8)], reader2.closed + [8], 8)
    assert evaluate.state_ages(reader3, closed_last, [10]) == [2]  # both pieces read: 8 chars
    assert evaluate.token_chars(reader, ts, 0) == [1] * 8
    overlap = data.TokView([1, 2, 3], [(0, 2), (1, 2), (2, 4)], [2, 2, 4], 4)  # byte pieces overlap
    assert evaluate.token_chars(overlap, [1, 2], 1) == [1, 2]
    rows = evaluate.age_rows(torch.tensor([1.0, 2.0, 3.0]), [1, 1, 2], [0, 5, 9])
    assert rows["0"] == pytest.approx([1 / math.log(2), 1]) and rows["1-2"] == [0.0, 0]
    assert rows["3-7"][1] == 1 and rows["8+"] == pytest.approx([3 / math.log(2), 2])


def test_reader_ends_stop_before_a_char_read_only_in_part(toks):
    assert data.reader_ends([(0, 0), (0, 2), (1, 2), (2, 4)]) == [0, 1, 2, 4]  # BOS; 2 pieces share char 1
    assert data.reader_ends([(0, 1), (1, 2), (1, 2), (1, 2), (2, 3)]) == [1, 1, 1, 2, 3]  # 3 pieces of char 1
    assert data.reader_ends([(0, 2), (2, 2), (1, 3)]) == [1, 1, 3]  # zero-width: no more than the piece before
    ta, tb = toks
    va, vb = data.tokenize(ta, BYTE_TEXT), data.tokenize(tb, BYTE_TEXT)
    # Qwen spells each Arabic-Indic digit as two byte pieces, Nemotron as one token
    assert [o for o in va.offsets[1:3]] == [(1, 2), (1, 2)] and vb.offsets[1] == (1, 2)
    assert data.reader_ends(va.offsets)[1:4] == [1, 2, 2]
    fffd = BYTE_TEXT.index("\ufffd")  # Nemotron splits its bytes EF | BF | BD+然 into 3 tokens
    part = [t for t, (s, e) in enumerate(vb.offsets) if s <= fffd < e and data.reader_ends(vb.offsets)[t] <= fffd]
    assert len(part) >= 2  # ... and has read none of it after the first two
    for tk, v in ((ta, va), (tb, vb)):  # agrees with the decoded bytes at every position
        got = [audit.consumed_chars(tk, v.ids[:t + 1], BYTE_TEXT) for t in range(len(v.ids))]
        assert got == data.reader_ends(v.offsets)
        assert data.make_batch([v], pad=0).ends[0].tolist() == got[:-1]


# --------------------------------------------------------------------------- leak audit
def test_audit_catches_a_reader_end_inside_a_char(toks, real_pair, monkeypatch):
    """With offset ends as read ends (the old rule), Qwen's first byte piece of a digit may read
    Nemotron's whole-digit token; the audit's prefix comes from the decoded bytes, so it disagrees."""
    ta, tb = toks
    _, _, pair = real_pair
    pa, pb = data.pad_id(ta), data.pad_id(tb)
    ok = audit.causality_gate(pair, [BYTE_TEXT], ta, tb, pa, pb, tol=1e-10, batch=16)
    assert ok["ok"], ok
    offset_ends = lambda off: [e for _, e in off]  # noqa: E731
    monkeypatch.setattr(data, "reader_ends", offset_ends)
    monkeypatch.setattr(audit, "reader_ends", offset_ends)
    bad = audit.causality_gate(pair, [BYTE_TEXT], ta, tb, pa, pb, tol=1e-10, batch=16)
    assert not bad["ok"] and bad["a"]["n_bad"] > 0, bad
    # a literal U+FFFD: a decode that turns Nemotron's unfinished bytes into U+FFFD would match the
    # text and pass this (Astra review 5); the strict byte decode does not
    bad = audit.causality_gate(pair, ["A\ufffd然 x"], ta, tb, pa, pb, tol=1e-10, batch=16)
    assert not bad["ok"] and bad["b"]["n_bad"] > 0, bad


def test_audit_passes_safe_pair_and_catches_unsafe_writer_ends(toks, real_pair):
    ta, tb = toks
    _, _, pair = real_pair
    pa, pb = data.pad_id(ta), data.pad_id(tb)
    ok = audit.causality_gate(pair, TEXTS, ta, tb, pa, pb, tol=1e-10, batch=16)
    assert ok["ok"], ok
    assert ok["a"]["n_positions"] > 0 and ok["b"]["n_positions"] > 0
    bad = audit.causality_gate(pair, TEXTS, ta, tb, pa, pb, tol=1e-10, batch=16, safe=False)
    assert not bad["ok"] and bad["a"]["n_bad"] + bad["b"]["n_bad"] > 0, bad


class _NarrowOps(TorchDispatchMode):
    """Records every op that produces a float32 / float16 / bfloat16 tensor."""

    def __init__(self):
        super().__init__()
        self.ops = set()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for o in out if isinstance(out, (tuple, list)) else [out]:
            if isinstance(o, torch.Tensor) and o.dtype in (torch.float32, torch.float16, torch.bfloat16):
                self.ops.add(str(func))
        return out


def test_float64_mode_leaves_no_narrow_op_in_the_fused_pair():
    _, _, pair = tiny_pair(gate=0.6)
    tk = char_tokenizer(bos=True)
    va = vb = [data.tokenize(tk, t) for t in TEXTS[:2]]
    ba, bb = data.make_batch(va, 0), data.make_batch(vb, 0)
    with torch.no_grad():
        plain = _NarrowOps()
        with plain:
            la0, lb0 = data.run(pair, ba, bb)
        wide = _NarrowOps()
        with audit.float64_mode(), wide:
            la1, lb1 = data.run(pair, ba, bb)
    assert plain.ops  # positive control: the HF code does cast to float32 in a float64 model
    assert not wide.ops, wide.ops
    assert la1.dtype == lb1.dtype == torch.float64
    assert 0 < float((la0 - la1).abs().max()) < 1e-5  # only float32 rounding changed


def test_padded_batch_equals_each_window_alone_fused():
    """Pads skip the routed experts, but nothing real reads a pad, so each window's fused
    logits in a padded batch equal that window run alone."""
    _, _, pair = tiny_pair(gate=0.6)
    tk = char_tokenizer(bos=True)
    va = [data.tokenize(tk, t) for t in TEXTS]
    vb = [data.tokenize(tk, t) for t in TEXTS]
    with torch.no_grad():
        la, lb = data.run(pair, data.make_batch(va, 0), data.make_batch(vb, 0))
        for i in range(len(TEXTS)):
            a1, b1 = data.run(pair, data.make_batch([va[i]], 0), data.make_batch([vb[i]], 0))
            n_a, n_b = a1.shape[1], b1.shape[1]
            assert n_a < la.shape[1] or n_b < lb.shape[1] or i == 0  # most windows are padded
            assert torch.allclose(la[i, :n_a], a1[0], atol=1e-10, rtol=0)
            assert torch.allclose(lb[i, :n_b], b1[0], atol=1e-10, rtol=0)


# --------------------------------------------------------------------------- eval sources
def test_source_order_is_round_robin():
    src = ["d0", "d0", "d0", "d1", "d1", "d2"]
    order = data.source_order(src)
    assert sorted(order) == list(range(6))
    assert [src[i] for i in order] == ["d0", "d1", "d2", "d0", "d1", "d0"]
    assert order[:3] == [0, 3, 5]


def test_eval_refuses_same_source_wrong_partner_and_bootstraps_documents():
    _, _, pair = tiny_pair(gate=0.6)
    tk = char_tokenizer(bos=True)
    v = [data.tokenize(tk, t) for t in TEXTS]
    with pytest.raises(ValueError, match="same source"):
        evaluate.evaluate_domain(pair, v, v, 0, 0, batch_size=2, skip_chars=8, sources=["x", "x", "y", "z"])
    res = evaluate.evaluate_domain(pair, v, v, 0, 0, batch_size=2, skip_chars=8, sources=["x", "y", "x", "y"])
    assert res["sources"] == ["x", "y", "x", "y"]
    rows = res["bits"]["fused"]["a"]
    grouped = evaluate.by_source(rows, res["sources"])
    assert len(grouped) == 2 and grouped[0] == pytest.approx([rows[0][0] + rows[2][0], rows[0][1] + rows[2][1]])
    s = evaluate.summarize(res)["a"]["minus_solo"]["fused"]
    assert s["n_docs"] == 2
    assert s["diff"] == pytest.approx(evaluate.bpc(rows) - evaluate.bpc(res["bits"]["solo"]["a"]))
    summ = evaluate.summarize(res)["a"]
    assert summ["fused_minus_wrong"]["diff"] == pytest.approx(evaluate.bpc(rows) - evaluate.bpc(res["bits"]["wrong"]["a"]))
    for c in res["bits"]:  # the age buckets split each window's bits and chars exactly
        for side in ("a", "b"):
            for whole, split in zip(res["bits"][c][side], res["by_age"][c][side]):
                assert sum(b for b, _ in split.values()) == pytest.approx(whole[0])
                assert sum(n for _, n in split.values()) == whole[1]
    assert sum(summ["by_age"][k]["char_share"] for k in summ["by_age"]) == pytest.approx(1.0)
    assert set(summ["by_age"]["0"]) >= {"char_share", "solo_bpc", "fused_minus_wrong", "contrib_fused_minus_wrong"}
    for c in ("solo", "wrong"):  # bucket contributions add up to the whole-window difference
        key = "fused_minus_solo" if c == "solo" else "fused_minus_wrong"
        want = summ["minus_solo"]["fused"]["diff"] if c == "solo" else summ["fused_minus_wrong"]["diff"]
        assert sum(summ["by_age"][k][f"contrib_{key}"]["diff"] for k in summ["by_age"]) == pytest.approx(want)


# --------------------------------------------------------------------------- memory paths
def _loss_and_grads(pair, va, vb, chunk=None):
    ba, bb = data.make_batch(va, 0), data.make_batch(vb, 0)
    pair.zero_grad(set_to_none=True)
    if chunk is None:
        la, lb = data.run(pair, ba, bb)
        loss = data.lm_loss(la, ba) + data.lm_loss(lb, bb)
    else:
        ha, hb = data.run(pair, ba, bb, hidden=True)
        loss = pair.A.ce(ha, ba.targets, chunk) + pair.B.ce(hb, bb.targets, chunk)
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in pair.parameters() if p.grad is not None]


def test_chunked_ce_and_block_checkpointing_match_the_plain_path():
    va = char_views(["abc defgh abc", "hgf edc ba ab cc"])
    _, _, plain = tiny_pair(gate=0.4, links=((0, 1),))  # A block 1 and B blocks 2-3 run after the link
    ref_loss, ref_grads = _loss_and_grads(plain, va, va)
    for chunk, ckpt in ((5, False), (3, True), (1024, True)):
        _, _, pair = tiny_pair(gate=0.4, links=((0, 1),))
        pair.checkpoint_blocks = ckpt
        loss, grads = _loss_and_grads(pair, va, va, chunk)
        assert torch.allclose(loss, ref_loss, rtol=0, atol=1e-12)
        assert len(grads) == len(ref_grads) > 0
        assert all(torch.allclose(g, r, rtol=0, atol=1e-12) for g, r in zip(grads, ref_grads))


def test_query_chunked_readers_match_and_keep_grads():
    va = char_views(["abc defgh abc", "hgf edc ba ab cc"])
    _, _, plain = tiny_pair(gate=0.4)
    ref_loss, ref_grads = _loss_and_grads(plain, va, va)
    attn_ref = {}
    with torch.no_grad():
        ref_out = data.run(plain, data.make_batch(va, 0), data.make_batch(va, 0), attn=attn_ref)
    for qc in (1, 3, 5):
        _, _, pair = tiny_pair(gate=0.4)
        pair.q_chunk = qc
        loss, grads = _loss_and_grads(pair, va, va)
        assert torch.allclose(loss, ref_loss, rtol=0, atol=1e-12)
        assert all(torch.allclose(g, r, rtol=0, atol=1e-12) for g, r in zip(grads, ref_grads))
        attn = {}
        with torch.no_grad():
            out = data.run(pair, data.make_batch(va, 0), data.make_batch(va, 0), attn=attn)
        assert all(torch.allclose(o, r, rtol=0, atol=1e-12) for o, r in zip(out, ref_out))
        assert torch.allclose(attn[0]["a_reads_b"], attn_ref[0]["a_reads_b"], rtol=0, atol=1e-12)


def test_wrong_partner_one_way_has_no_two_hop_self_echo_at_batch_2():
    """Regression: at eval_batch=2 with 2+ links, bidirectional partner_roll=1 creates a 2-hop loop
    A[0]->B[1]->A[0] from link 1 on. One-way read_sides=(True, False) keeps B[1] strictly independent
    of A[0] at every link."""
    _, _, pair = tiny_pair(gate=0.6, links=((0, 1), (1, 3)))
    va = char_views(["abc defgh abc", "hgf edc ba ab"])
    vb = char_views(["abc defgh abc", "hgf edc ba ab"])
    ba, bb = data.make_batch(va, 0), data.make_batch(vb, 0)
    ba2 = data.make_batch(char_views(["zzz yyyxx zzz", "hgf edc ba ab"]), 0)
    att1, att2 = {}, {}
    with torch.no_grad():
        data.run(pair, ba, bb, partner_roll=1, read_sides=(True, False), attn=att1)
        data.run(pair, ba2, bb, partner_roll=1, read_sides=(True, False), attn=att2)
    assert float((att1[0]["b_expert_out"][0] - att2[0]["b_expert_out"][0]).abs().max()) == 0.0
    assert float((att1[1]["b_expert_out"][0] - att2[1]["b_expert_out"][0]).abs().max()) == 0.0
    # Positive control: bidirectional roll=1 at batch=2 DOES echo back at link 1
    bi1, bi2 = {}, {}
    with torch.no_grad():
        data.run(pair, ba, bb, partner_roll=1, attn=bi1)
        data.run(pair, ba2, bb, partner_roll=1, attn=bi2)
    assert float((bi1[1]["b_expert_out"][0] - bi2[1]["b_expert_out"][0]).abs().max()) > 1e-6


def test_nested_checkpointing_with_quantized_non_link_moe_matches_plain():
    """Regression: checkpoint_blocks=True over a 4-bit quantized non-link MoE block matches the
    uncheckpointed path in both loss and translator gradients."""
    va = char_views(["abc defgh abc", "hgf edc ba ab cc"])
    _, _, plain = tiny_pair(gate=0.4, links=((0, 1),))  # block 1 (q) and block 3 (n) are non-link MoE blocks
    for st in (plain.A, plain.B):
        for b in st.moe.values():
            b.quantize(16)
    ref_loss, ref_grads = _loss_and_grads(plain, va, va, chunk=5)
    plain.checkpoint_blocks = True
    loss, grads = _loss_and_grads(plain, va, va, chunk=5)
    assert torch.allclose(loss, ref_loss, rtol=0, atol=1e-12)
    assert all(torch.allclose(g, r, rtol=0, atol=1e-12) for g, r in zip(grads, ref_grads))
