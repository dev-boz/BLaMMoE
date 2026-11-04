"""Pilot P1: a tiny Qwen3-MoE / Nemotron-H saved with 4-bit experts reloads (from the meta
device, nothing random-initialised) to a model with bit-for-bit the quantised model's logits."""
import pytest
import torch

from blammoe.models.loader import load_quantized, quantize_and_save
from blammoe.models.moe_record import RecordingMoE
from tiny_hf import MAKERS, VOCAB, build


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_save_and_reload_quantized_is_exact(kind, tmp_path):
    m = build(kind)
    quantize_and_save(m, tmp_path, group=16)
    ids = torch.randint(0, VOCAB, (2, 9), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        ref = m(ids).logits
    m2 = load_quantized(tmp_path)
    assert all(not p.requires_grad for p in m2.parameters())
    n_moe = sum(isinstance(x, RecordingMoE) for x in m.modules())
    assert n_moe == 2 and sum(isinstance(x, RecordingMoE) for x in m2.modules()) == n_moe
    with torch.no_grad():
        out = m2(ids).logits
    assert torch.equal(out, ref)
