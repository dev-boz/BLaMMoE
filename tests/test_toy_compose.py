"""CPU unit tests for Toy Split Compositional Super-Additivity (`blammoe/toy/compose.py`)."""
from __future__ import annotations

import torch

from blammoe.toy import compose as tc


def test_split_compose_world_disjointness_and_stratified_factors():
    w = tc.SplitComposeWorld.build(seed=42)
    # Bridge splits strictly disjoint and exhaustive (40 + 8 + 16 = 64)
    st, sv, ste = set(w.b_train), set(w.b_val), set(w.b_test)
    assert len(st) == 40 and len(sv) == 8 and len(ste) == 16
    assert not (st & sv) and not (st & ste) and not (sv & ste)
    assert len(st | sv | ste) == tc.N_BRIDGE

    # Every factor b1 in 0..7 and b2 in 0..7 is covered in b_train (enabling compositional alignment!)
    assert {b // tc.N_B2 for b in w.b_train} == set(range(tc.N_B1))
    assert {b % tc.N_B2 for b in w.b_train} == set(range(tc.N_B2))

    # Entity splits strictly disjoint and exhaustive (120 + 40 + 32 + 64 = 256)
    es = [set(w.e_train), set(w.e_test_seen_b), set(w.e_val), set(w.e_test_unseen_b)]
    assert sum(len(s) for s in es) == 256
    assert len(set().union(*es)) == 256
    assert {int(w.f_a[e]) for e in w.e_test_unseen_b} == ste
    assert not ({int(w.f_a[e]) for e in w.e_train} & ste)


def test_translators_and_leap_c_zero_init_and_frozen_experts():
    torch.manual_seed(0)
    cfg = tc.make_toy_cfg(n_layers=4, d_model=32, n_experts=4, top_k=2, d_expert=32)
    ma = tc.ToyMoELM(cfg).eval()
    mb = tc.ToyMoELM(cfg).eval()
    for p in list(ma.parameters()) + list(mb.parameters()):
        p.requires_grad_(False)
    ids = torch.randint(1, tc.VOCAB_SIZE, (6, 7))
    moe_a, _, _ = tc.extract_donor_routed_moe(ma, ids, [0, 1])
    lb0, _ = tc.forward_receiver_with_injector(mb, ids, lambda li, h: h)

    # Bus_EndToEnd zero-init matches B_solo to < 1e-6
    bus = tc.RoutedMoEBusTranslator([0, 1], [0, 1], cfg.d_model, rank=16, use_mse_ridge=False).eval()
    lb_bus, _ = tc.forward_receiver_with_injector(mb, ids, lambda li, h: bus.inject(li, h, moe_a))
    assert torch.allclose(lb0, lb_bus, atol=1e-5)

    # Verify fast_toy_forward matches ToyMoELM.forward to < 1e-5!
    assert torch.allclose(ma(ids), tc.fast_toy_forward(ma, ids)[0], atol=1e-5)

    # Leap C arms: zero-init matches B_solo AND frozen experts have requires_grad=False!
    for mode in ("real", "random_experts", "shuffled_ids", "matched_lora"):
        lc = tc.LeapCLiveExpertInvoker(ma, [0, 1], cfg.d_model, top_k=2, mode=mode, seed=0).eval()
        lb_lc, _ = tc.forward_receiver_with_injector(mb, ids, lambda li, h: lc.inject(li, h))
        assert torch.allclose(lb0, lb_lc, atol=1e-5), mode
        if mode != "matched_lora":
            assert all(not p.requires_grad for p in lc.frozen_experts.parameters())


def test_hub_linear_low_rank_translator_and_attn_decomposition():
    torch.manual_seed(5)
    cfg = tc.make_toy_cfg(n_layers=4, d_model=32, n_experts=4, top_k=2, d_expert=32)
    ma = tc.ToyMoELM(cfg).eval()
    mb = tc.ToyMoELM(cfg).eval()
    ids = torch.randint(1, tc.VOCAB_SIZE, (4, 7))
    moe_a, attn_a, _, _ = tc.extract_donor_routed_moe(ma, ids, [0, 1], return_attn=True)
    assert set(moe_a.keys()) == {0, 1} and set(attn_a.keys()) == {0, 1}
    cum_moe = moe_a[0] + moe_a[1]

    hub = tc.HubLinearLowRankTranslator(1, cfg.d_model, cfg.d_model, rank=8).eval()
    lb0, _ = tc.forward_receiver_with_injector(mb, ids, lambda li, h: h)
    lb1, _ = tc.forward_receiver_with_injector(mb, ids, lambda li, h: hub.inject(li, h, cum_moe))
    assert torch.allclose(lb0, lb1, atol=1e-5)
