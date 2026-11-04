"""Pilot P2: on tiny random Qwen3-MoE and Nemotron-H models (float64, CPU), the recording
wrapper leaves the logits bit-for-bit unchanged, its recorded slots are each routed expert's
own output (re-weighted they rebuild the routed sum; each equals that expert run on that
token alone), and the 4-bit path equals the HF model running on the unpacked weights, in the
forward and in the input gradient, at any unpack chunk size, without autograd keeping any
unpacked weight for backward."""
import copy

import pytest
import torch

from blammoe.models import moe_record
from blammoe.models.moe_record import RecordingMoE, install_recording
from blammoe.models.quant import pack4, unpack4
from tiny_hf import MAKERS, build


IDS = torch.randint(0, 97, (2, 11), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_wrapper_is_exact_and_finds_every_moe_layer(kind):
    m = build(kind)
    with torch.no_grad():
        ref = m(IDS).logits
    blocks = install_recording(m)
    assert sorted(blocks) == ([0, 1] if kind == "qwen3_moe" else [1, 3])
    for b in blocks.values():
        b.record = True
    with torch.no_grad():
        out = m(IDS).logits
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


@pytest.mark.parametrize("chunk_bytes", [1, 1 << 30])  # one expert per unpack / all hit experts in one
@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_quantized_block_forward_and_input_grad_equal_hf(kind, chunk_bytes, monkeypatch):
    monkeypatch.setattr(moe_record, "UNPACK_CHUNK_BYTES", chunk_bytes)
    m = build(kind)
    ref_block = _moe_block(_unpacked_reference(m, 16))
    block = RecordingMoE(_moe_block(m))
    block.quantize(16)
    block.record = True
    x = torch.randn(2, 11, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(2))
    xr, xq = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    g = torch.randn(2, 11, 32, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
    yr, yq = ref_block(xr), block(xq)
    assert torch.equal(yq, yr)
    (yr * g).sum().backward()
    (yq * g).sum().backward()
    tol = 0 if kind == "qwen3_moe" else 1e-12  # nemotron sums experts in float32 on both sides
    assert torch.allclose(xq.grad, xr.grad, atol=tol, rtol=0)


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


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_backward_keeps_only_packed_weights(kind):
    m = build(kind)
    block = RecordingMoE(_moe_block(m))
    block.quantize(16)
    x = torch.randn(2, 11, 32, dtype=torch.float64, requires_grad=True)
    params = list(m.parameters()) + [t for p in block.packed.values() for t in (p.codes, p.scale, p.minv)]
    assert _fresh_float_saves(lambda: block(x), params) == []
    # positive control: a plain linear on an unpacked weight is caught
    w = unpack4(block.packed["down_proj"][0], torch.float64)
    caught = _fresh_float_saves(lambda: torch.nn.functional.linear(x[0, :, :w.shape[1]], w), params)
    assert any(sorted(c) == sorted(w.shape) for c in caught)  # linear saves it transposed


def test_rejects_unsupported_block():
    with pytest.raises(ValueError):
        RecordingMoE(torch.nn.Linear(2, 2))
