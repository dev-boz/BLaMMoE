"""Pilot P3: a tiny Qwen3-MoE and a tiny Nemotron-H (different widths, depths, block types and
sequence lengths) in an ``HFFusedPair``. With every gate at 0 each model's logits equal its own
HF forward bit-for-bit (float64); with the gates open the read mask is honoured exactly (a
partner token the reader may not read yet changes nothing); only the translator gets gradients."""
import pytest
import torch

from blammoe.models.hf_pair import HFFusedPair, HFStack
from tiny_hf import VOCAB, build

TA, TB = 16, 7  # A: one char per token; B: two chars per token (different "tokenizers")


def make_pair(links=((0, 1), (1, 3)), **kw):
    qa, nb = build("qwen3_moe", hidden=32, seed=0), build("nemotron_h", hidden=48, seed=1)
    pair = HFFusedPair(HFStack(qa), HFStack(nb), list(links), d_bus=16, n_heads=4, **kw).double()
    return qa, nb, pair


def batch(seed=2):
    g = torch.Generator().manual_seed(seed)
    ids_a, ids_b = torch.randint(0, VOCAB, (2, TA), generator=g), torch.randint(0, VOCAB, (2, TB), generator=g)
    ends_a = torch.arange(1, TA + 1).repeat(2, 1)
    ends_b = (2 * torch.arange(1, TB + 1)).repeat(2, 1)
    return ids_a, ids_b, ends_a, ends_b


def test_zero_gates_reproduce_each_model_exactly():
    qa, nb, pair = make_pair()
    ids_a, ids_b, ends_a, ends_b = batch()
    with torch.no_grad():
        ref_a, ref_b = qa(ids_a).logits, nb(ids_b).logits
        out_a, out_b = pair(ids_a, ids_b, ends_a, ends_b, write_ends_a=ends_a, write_ends_b=ends_b)
    assert torch.equal(out_a, ref_a) and torch.equal(out_b.to(ref_b.dtype), ref_b)  # HF nemotron head returns float32
    assert all(k.startswith("links.") for k in pair.state_dict())  # frozen models stay out


def test_open_gates_change_output_but_respect_the_read_mask():
    qa, nb, pair = make_pair()
    pair.start_gates(0.5, 0.5)
    ids_a, ids_b, ends_a, ends_b = batch()
    kw = dict(write_ends_a=ends_a, write_ends_b=ends_b)
    with torch.no_grad():
        out_a, out_b = pair(ids_a, ids_b, ends_a, ends_b, **kw)
        assert not torch.equal(out_a, qa(ids_a).logits)
        ids_b2 = ids_b.clone()
        ids_b2[:, -1] = (ids_b2[:, -1] + 1) % VOCAB  # B's last token: chars 13-14, readable from A's end 14
        out_a2, _ = pair(ids_a, ids_b2, ends_a, ends_b, **kw)
    last_b_end = int(ends_b[0, -1])
    blind = ends_a[0] < last_b_end  # A positions that may not read B's last token yet
    assert torch.equal(out_a2[:, blind], out_a[:, blind])
    assert not torch.equal(out_a2[:, ~blind], out_a[:, ~blind])


def test_disabled_links_and_wrong_partner_run():
    qa, nb, pair = make_pair()
    pair.start_gates(0.5, 0.5)
    ids_a, ids_b, ends_a, ends_b = batch()
    kw = dict(write_ends_a=ends_a, write_ends_b=ends_b)
    with torch.no_grad():
        off_a, off_b = pair(ids_a, ids_b, ends_a, ends_b, disabled=frozenset({0, 1}), **kw)
        ref_b = nb(ids_b).logits
        assert torch.equal(off_a, qa(ids_a).logits) and torch.equal(off_b.to(ref_b.dtype), ref_b)
        attn = {}
        pair(ids_a, ids_b, ends_a, ends_b, partner_roll=1, attn=attn, **kw)
    assert set(attn) == {0, 1}
    assert attn[0]["a_reads_b"].shape == (2, TA, 1 + TB * 3)  # nemotron top-3 bus entries per token


def test_only_the_translator_learns():
    qa, nb, pair = make_pair()
    pair.start_gates(0.3, 0.3)
    ids_a, ids_b, ends_a, ends_b = batch()
    out_a, out_b = pair(ids_a, ids_b, ends_a, ends_b, write_ends_a=ends_a, write_ends_b=ends_b)
    (out_a.logsumexp(-1).mean() + out_b.logsumexp(-1).mean()).backward()
    assert all(p.grad is None for p in list(qa.parameters()) + list(nb.parameters()))
    assert all(p.grad is not None for p in pair.bridge_parameters() if p.requires_grad)


def test_bad_links_and_missing_writer_ends_are_refused():
    with pytest.raises(ValueError, match="not MoE blocks"):
        make_pair(links=[(0, 0)])  # nemotron block 0 is Mamba
    with pytest.raises(ValueError, match="increasing"):
        make_pair(links=[(1, 1), (0, 3)])
    _, _, pair = make_pair()
    ids_a, ids_b, ends_a, ends_b = batch()
    with pytest.raises(ValueError, match="writer ends"):
        pair(ids_a, ids_b, ends_a, ends_b)
