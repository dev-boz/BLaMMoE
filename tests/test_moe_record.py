"""Pilot P2: on tiny random Qwen3-MoE and Nemotron-H models (float64, CPU), the recording
wrapper leaves the logits bit-for-bit unchanged, its recorded slots are each routed expert's
own output (re-weighted they rebuild the routed sum; each equals that expert run on that
token alone), and the 4-bit path equals the HF model running on the unpacked weights, in the
forward and in the input gradient, at any unpack chunk size, without autograd keeping any
unpacked weight for backward. Both expert paths: the per-expert loop is bit-for-bit HF; the
grouped path (sorted tokens, padded batched matmuls, checkpointed chunks) equals it to 1e-12,
slots, outputs and gradients (input and router), packed or not."""
import copy

import pytest
import torch

from blammoe.models import moe_record
from blammoe.models.moe_record import RecordingMoE, install_recording
from blammoe.models.quant import pack4, unpack4
from tiny_hf import MAKERS, build


IDS = torch.randint(0, 97, (2, 11), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_wrapper_is_exact_and_finds_every_moe_layer(kind, grouped):
    m = build(kind)
    with torch.no_grad():
        ref = m(IDS).logits
    blocks = install_recording(m)
    assert sorted(blocks) == ([0, 1] if kind == "qwen3_moe" else [1, 3])
    for b in blocks.values():
        b.record, b.grouped = True, grouped
    with torch.no_grad():
        out = m(IDS).logits
    if grouped:  # padded batched matmuls may round differently from one expert at a time
        assert torch.allclose(out, ref, atol=1e-12, rtol=0)
    else:
        assert torch.equal(out, ref)


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_slots_are_each_routed_experts_own_output(kind):
    m = build(kind)
    blocks = install_recording(m)
    inputs = {}
    for layer, b in blocks.items():
        b.record = True
        b.register_forward_hook(lambda mod, i, o, layer=layer: inputs.__setitem__(layer, (i[0].clone(), o.clone())))
    with torch.no_grad():
        m(IDS)
        for layer, b in blocks.items():
            x, out = inputs[layer]
            assert b.last_idx.shape == (2, 11, b.top_k)
            assert b.last_slots.shape == (2, 11, b.top_k, 32)
            flat = x.reshape(-1, 32)
            _, w, _ = b.gate(flat if kind == "qwen3_moe" else x)
            routed = (b.last_slots.reshape(-1, b.top_k, 32) * w[..., None]).sum(1).reshape(out.shape)
            shared = b.shared(x) if b.shared is not None else 0
            tol = 1e-12 if w.dtype == torch.float64 else 1e-8  # nemotron routes in float32 by design
            assert torch.allclose(routed + shared, out, atol=tol)
            t, s = 7, 1  # one token, one slot: same as running that expert on that token alone
            e = int(b.last_idx.reshape(-1, b.top_k)[t, s])
            assert torch.allclose(b.last_slots.reshape(-1, b.top_k, 32)[t, s], b.expert(flat[t:t + 1], e)[0], atol=1e-12)


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_quantized_path_equals_hf_on_unpacked_weights(kind):
    m = build(kind)
    ref_model = copy.deepcopy(m)
    with torch.no_grad():  # HF reference: experts replaced by exactly what the packs unpack to
        for mod in ref_model.modules():
            if type(mod).__name__ in ("Qwen3MoeExperts", "NemotronHExperts"):
                for n in ("gate_up_proj", "up_proj", "down_proj"):
                    if hasattr(mod, n):
                        p = getattr(mod, n)
                        p.copy_(unpack4(pack4(p.data, 16), torch.float64))
        ref = ref_model(IDS).logits
    blocks = install_recording(m)
    for b in blocks.values():
        b.quantize(16)
        assert all(getattr(b.experts, n).numel() == 0 for n in b.weight_names)  # originals freed
    for b in blocks.values():
        b.grouped = False  # bit-for-bit HF; the grouped path is checked against this one below
    with torch.no_grad():
        out = m(IDS).logits
    assert torch.equal(out, ref)


def _unpacked_reference(m, group):
    ref_model = copy.deepcopy(m)
    with torch.no_grad():
        for mod in ref_model.modules():
            if type(mod).__name__ in ("Qwen3MoeExperts", "NemotronHExperts"):
                for n in ("gate_up_proj", "up_proj", "down_proj"):
                    if hasattr(mod, n):
                        p = getattr(mod, n)
                        p.copy_(unpack4(pack4(p.data, group), torch.float64))
    return ref_model


def _moe_block(model):
    return next(mod for mod in model.modules() if type(mod).__name__ in ("Qwen3MoeSparseMoeBlock", "NemotronHMoE"))


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("chunk_bytes", [1, 1 << 30])  # one expert per unpack / all hit experts in one
@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_quantized_block_forward_and_input_grad_equal_hf(kind, chunk_bytes, grouped, monkeypatch):
    monkeypatch.setattr(moe_record, "UNPACK_CHUNK_BYTES", chunk_bytes)
    m = build(kind)
    ref_block = _moe_block(_unpacked_reference(m, 16))
    block = RecordingMoE(_moe_block(m))
    block.quantize(16)
    block.grouped = grouped
    block.record = True
    x = torch.randn(2, 11, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    xr, xq = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    g = torch.randn(2, 11, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    yr, yq = ref_block(xr), block(xq)
    if grouped:  # batched matmuls round differently from one expert at a time
        assert torch.allclose(yq, yr, atol=1e-12, rtol=0)
    else:
        assert torch.equal(yq, yr)
    (yr * g).sum().backward()
    (yq * g).sum().backward()
    tol = 0 if kind == "qwen3_moe" and not grouped else 1e-12  # nemotron sums experts in float32 on both sides
    assert torch.allclose(xq.grad, xr.grad, atol=tol, rtol=0)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("chunk_bytes", [1, 5000, 1 << 30])  # 1 expert / a few / all per chunk
@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_grouped_equals_loop_slots_outputs_and_grads(kind, chunk_bytes, packed, monkeypatch):
    monkeypatch.setattr(moe_record, "UNPACK_CHUNK_BYTES", chunk_bytes)
    m = build(kind)
    runs = {}
    for grouped in (False, True):
        block = RecordingMoE(_moe_block(copy.deepcopy(m)))
        if packed:
            block.quantize(16)
        block.grouped, block.record = grouped, True
        x = torch.randn(3, 13, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(4)).requires_grad_(True)
        g = torch.randn(3, 13, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(5))
        y = block(x)
        gs = torch.randn(block.last_slots.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(6))
        ((y * g).sum() + (block.last_slots * gs).sum()).backward()  # grads through output and slots
        router = [p for p in block.gate.parameters() if p.requires_grad]
        runs[grouped] = (y.detach(), block.last_slots.detach(), block.last_idx, x.grad, [p.grad for p in router])
    (y0, s0, i0, gx0, gr0), (y1, s1, i1, gx1, gr1) = runs[False], runs[True]
    assert torch.equal(i0, i1)
    for a, b in [(y0, y1), (s0, s1), (gx0, gx1), *zip(gr0, gr1)]:
        assert torch.allclose(a, b, atol=1e-12, rtol=0), float((a - b).abs().max())
    assert gr0 and all(float(p.abs().max()) > 0 for p in gr0)  # the router does get a gradient


def _fresh_float_saves(fn, params):
    """Float tensors autograd saves that need no grad and aren't stored parameters: that is
    what an unpacked expert weight held for backward looks like."""
    owned = {p.untyped_storage().data_ptr() for p in params}
    found = []

    def pack(t):
        if t.is_floating_point() and not t.requires_grad and t.untyped_storage().data_ptr() not in owned:
            found.append(tuple(t.shape))
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn()
    return found


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_backward_keeps_only_packed_weights(kind, grouped):
    m = build(kind)
    block = RecordingMoE(_moe_block(m))
    block.quantize(16)
    block.grouped = grouped
    x = torch.randn(2, 11, 32, dtype=torch.float64, requires_grad=True)
    params = list(m.parameters()) + [t for p in block.packed.values() for t in (p.codes, p.scale, p.minv)]
    assert _fresh_float_saves(lambda: block(x), params) == []
    # positive control: a plain linear on an unpacked weight is caught
    w = unpack4(block.packed["down_proj"][0], torch.float64)
    caught = _fresh_float_saves(lambda: torch.nn.functional.linear(x[0, :, :w.shape[1]], w), params)
    assert any(sorted(c) == sorted(w.shape) for c in caught)  # linear saves it transposed


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_padding_skips_the_routed_experts_only_at_pads(kind, grouped):
    m = build(kind)
    block = RecordingMoE(_moe_block(m))
    block.quantize(16)
    block.grouped = grouped
    x = torch.randn(2, 11, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    valid = torch.ones(2, 11, dtype=torch.bool)
    valid[0, 8:] = False  # right padding
    with torch.no_grad():
        full = block(x)
        block.token_valid = valid.reshape(-1)
        block.record = True
        part = block(x)
        shared = block.shared(x) if block.shared is not None else torch.zeros_like(x)
    assert torch.allclose(part[valid], full[valid], atol=1e-12, rtol=0)
    assert torch.allclose(part[~valid], shared[~valid], atol=1e-12, rtol=0)  # pads: no routed expert
    assert not torch.equal(part[~valid], full[~valid])
    assert float(block.last_slots[~valid].abs().max()) == 0  # nothing recorded for pads
    assert int(block.last_idx.max()) < block.num_experts  # the router's choice is still what's recorded


def test_rejects_unsupported_block():
    with pytest.raises(ValueError):
        RecordingMoE(torch.nn.Linear(2, 2))
