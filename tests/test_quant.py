"""Pilot P1: 4-bit group-wise quantisation of fused expert tensors round-trips within half
a step, exactly representable weights come back bit-for-bit, per-expert slicing matches
unpacking the whole tensor, and the format really is ~4.5 bits per weight."""
import pytest
import torch

from blammoe.models.quant import LEVELS, pack4, unpack4


def test_round_trip_error_is_at_most_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(4, 48, 128) * 0.02  # [E, out, in], expert-like scale
    p = pack4(w, group=64)
    back = unpack4(p, torch.float32)
    assert back.shape == w.shape
    step = p.scale.to(torch.float32).repeat_interleave(64, dim=-1)
    err = (back - w).abs()
    assert torch.all(err <= step / 2 + 1e-6)
    assert err.mean() < 0.02 * 0.1  # far below the weights' own spread


def test_representable_weights_round_trip_exactly():
    torch.manual_seed(1)
    codes = torch.randint(0, LEVELS + 1, (3, 8, 64)).float()
    codes[..., 0], codes[..., 1] = 0, LEVELS  # pin each group's min and max codes
    w = -0.5 + codes * 0.0625  # exact in fp16 meta and float32
    p = pack4(w, group=64)
    assert torch.equal(unpack4(p, torch.float32), w)
    assert torch.equal(unpack4(p, torch.float64), w.double())


def test_expert_slicing_matches_full_unpack():
    torch.manual_seed(2)
    w = torch.randn(6, 16, 128)
    p = pack4(w, group=32)
    full = unpack4(p, torch.float32)
    assert torch.equal(unpack4(p[3], torch.float32), full[3])
    idx = torch.tensor([5, 0, 2])
    assert torch.equal(unpack4(p[idx], torch.float32), full[idx])


def test_constant_group_and_bits_per_weight():
    w = torch.zeros(2, 4, 128)
    w[0] = 0.25
    p = pack4(w, group=64)
    assert torch.equal(unpack4(p, torch.float32), w)
    assert p.codes.dtype == torch.uint8 and p.codes.shape == (2, 4, 64)
    assert p.bits_per_weight() == pytest.approx(4.5)  # 4 + 2*16/64


def test_rejects_bad_group():
    with pytest.raises(ValueError):
        pack4(torch.randn(2, 100), group=64)
    with pytest.raises(ValueError):
        pack4(torch.randn(2, 63), group=63)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA (the Triton unpack kernel)")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_triton_unpack_is_bit_identical_to_torch(dtype):
    from blammoe.models.quant import unpack4_torch
    w = torch.randn(5, 96, 256, generator=torch.Generator().manual_seed(0)) * 0.05
    p = pack4(w, 64).to("cuda")
    for sub in (p, p[1:4], p[torch.tensor([4, 0], device="cuda")], p[2]):
        assert torch.equal(unpack4(sub, dtype), unpack4_torch(sub, dtype))
