"""CPU unit tests for DecoupledExpertLaM (Attack 2 — End-to-End Cross-Model Expert Decoupling)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from blammoe.toy import decouple
from blammoe.toy.moe import ToyMoEConfig, ToyMoELM


def _tiny_pair():
    torch.manual_seed(0)
    rec = ToyMoELM(ToyMoEConfig(vocab_size=32, d_model=24, n_layers=2, n_heads=2, n_experts=4, top_k=2, d_expert=32, max_len=32)).eval()
    torch.manual_seed(1)
    don = ToyMoELM(ToyMoEConfig(vocab_size=48, d_model=16, n_layers=2, n_heads=2, n_experts=6, top_k=2, d_expert=24, max_len=32)).eval()
    return rec, don


def test_decoupled_expert_lam_gradients_and_controls():
    rec, don = _tiny_pair()
    fmoes = decouple.extract_frozen_moes(don)
    rmoes = decouple.make_random_frozen_moes(don, seed=7)
    assert all(not p.requires_grad for p in fmoes.parameters())
    assert all(not p.requires_grad for p in rmoes.parameters())

    real_m = decouple.DecoupledExpertLaM(rec, fmoes, d_foreign=16, n_foreign_experts=6, d_mid=16, mode="real")
    rand_m = decouple.DecoupledExpertLaM(rec, rmoes, d_foreign=16, n_foreign_experts=6, d_mid=16, mode="real")
    byp_m = decouple.DecoupledExpertLaM(rec, None, d_foreign=16, n_foreign_experts=6, d_mid=16, mode="bypass", learned_router=False)

    # Identical trainable param counts between real and random frozen experts
    n_real = sum(p.numel() for p in real_m.parameters() if p.requires_grad)
    n_rand = sum(p.numel() for p in rand_m.parameters() if p.requires_grad)
    assert n_real == n_rand and n_real > 0
    # Frozen receiver and foreign experts stay out of state_dict
    assert not any(k.startswith(("receiver", "foreign")) for k in real_m.state_dict())

    ids = torch.randint(0, 32, (2, 10))
    tgts = torch.randint(0, 32, (2, 10))

    # Forward + backward flows straight through frozen foreign SwiGLU experts into encoder, z_gate, router, decoder
    logits, lats = real_m(ids, return_latents=True)
    assert logits.shape == (2, 10, 32) and set(lats.keys()) == {0, 1}
    loss = F.cross_entropy(logits.reshape(-1, 32), tgts.reshape(-1))
    loss.backward()

    # Check gradients reached encoder, virtual-stream z_gate, meta-router, and decoder
    assert real_m.enc_mlp["0"][0].weight.grad.abs().sum().item() > 0.0
    assert real_m.z_gate["1"].grad.abs().sum().item() > 0.0
    assert real_m.meta_router["0"][0].weight.grad.abs().sum().item() > 0.0
    assert real_m.dec_mlp["0"][0].weight.grad.abs().sum().item() > 0.0
    assert all(p.grad is None for p in rec.parameters())
    assert all(p.grad is None for p in fmoes.parameters())

    # Expert derangement strictly changes logits
    perm = [1, 2, 3, 4, 5, 0]
    with torch.no_grad():
        l_clean = real_m(ids)
        l_perm = real_m(ids, perm=perm)
        l_byp = byp_m(ids)
    assert (l_clean - l_perm).abs().max().item() > 1e-6
    assert l_byp.shape == (2, 10, 32) and torch.isfinite(l_byp).all()

    # Donor target capture shape check
    dt = decouple.capture_donor_targets(don, torch.randint(0, 48, (2, 8)))
    assert dt[0]["u"].shape == (2, 8, 16) and dt[0]["probs"].shape == (2, 8, 6) and dt[1]["y"].shape == (2, 8, 16)
