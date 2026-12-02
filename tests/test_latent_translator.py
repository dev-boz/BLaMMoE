"""CPU unit tests for 30B End-to-End Translators & Vertically-Causal Latent Transformer."""
from __future__ import annotations

import torch

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import latent_translator as lt


def test_step0_zero_perturbation_and_vertical_causality():
    torch.manual_seed(0)
    layers = [13, 17, 20, 24]
    d_r, d_d, K, M = 32, 24, 5, 6
    hd = torch.randn(M, K, d_d)
    cf = torch.randn(M, 3)
    xs = {l: torch.randn(M, d_r) for l in layers}

    # 1. Step-0 exact parity with solo receiver for both architectures
    e2e = lt.E2ELowRankIndepTranslator(layers, d_r, d_d, K, rank=8, d_attn=8, conf_dim=3, dropout=0.0).eval()
    vtf = lt.VerticallyCausalLatentTranslator(layers, d_r, d_d, K, d_lat=32, n_heads=4, n_enc=2, n_dec=2, d_ff=64, rank=8, conf_dim=3, dropout=0.0).eval()
    for mod in (e2e, vtf):
        st = mod.begin_pass(hd, cf)
        for l in layers:
            xo, g = mod.step_layer(l, xs[l], st)
            assert torch.allclose(xo, xs[l], atol=1e-6), f"{type(mod).__name__} layer {l} not step-0 identity"
            assert g.shape == (M, 1)

    # 2. Strict vertical causality on VerticallyCausalLatentTranslator with non-zero weights
    with torch.no_grad():
        for l in layers:
            vtf.out_up[str(l)].weight.normal_(0, 0.2)

    # Perturb layer 24 ONLY with a non-constant vector -> layers 13, 17, 20 must be IDENTICAL (< 1e-6)!
    perturb24 = torch.randn_like(xs[24]) * 5.0
    st_a = vtf.begin_pass(hd, cf)
    st_b = vtf.begin_pass(hd, cf)
    for l in layers:
        x_a = xs[l]
        x_b = xs[l] + (perturb24 if l == 24 else 0.0)
        oa, _ = vtf.step_layer(l, x_a, st_a)
        ob, _ = vtf.step_layer(l, x_b, st_b)
        if l < 24:
            assert torch.allclose(oa, ob, atol=1e-6), f"Vertical lookahead leak into layer {l}!"
        else:
            assert not torch.allclose(oa, ob, atol=1e-4)

    # Perturb layer 13 ONLY with a non-constant vector -> MUST propagate upward into layer 20 & 24!
    perturb13 = torch.randn_like(xs[13]) * 5.0
    st_c = vtf.begin_pass(hd, cf)
    st_d = vtf.begin_pass(hd, cf)
    outs_c, outs_d = {}, {}
    for l in layers:
        xc = xs[l] + (perturb13 if l == 13 else 0.0)
        xd = xs[l]
        outs_c[l], _ = vtf.step_layer(l, xc, st_c)
        outs_d[l], _ = vtf.step_layer(l, xd, st_d)
    assert not torch.allclose(outs_c[20], outs_d[20], atol=1e-5), "Layer 13 state did not flow vertically to layer 20!"
    assert not torch.allclose(outs_c[24], outs_d[24], atol=1e-5), "Layer 13 state did not flow vertically to layer 24!"


def test_gradient_flow_all_latent_transformer_submodules():
    torch.manual_seed(1)
    layers = [2, 4]
    d_r, d_d, K, M = 16, 12, 3, 4
    vtf = lt.VerticallyCausalLatentTranslator(layers, d_r, d_d, K, d_lat=16, n_heads=2, n_enc=1, n_dec=2, d_ff=32, rank=8, conf_dim=3, dropout=0.0)
    # Give out_up tiny non-zero weight on step 1 (after 1st grad step) to verify full upstream gradient flow
    with torch.no_grad():
        for l in layers:
            vtf.out_up[str(l)].weight.normal_(0, 0.01)
    hd = torch.randn(M, K, d_d)
    cf = torch.randn(M, 3)
    st = vtf.begin_pass(hd, cf)
    x = torch.randn(M, d_r)
    for l in layers:
        x, _ = vtf.step_layer(l, x, st)
    loss = x.pow(2).mean()
    loss.backward()
    assert vtf.donor_proj.weight.grad is not None and vtf.donor_proj.weight.grad.abs().sum() > 0
    assert vtf.conf_proj.weight.grad is not None and vtf.conf_proj.weight.grad.abs().sum() > 0
    assert vtf.dec_blocks[0].cross_attn.in_proj_weight.grad.abs().sum() > 0
    assert vtf.out_up["4"].weight.grad.abs().sum() > 0


def test_tiny_nemotron_stack_eval_and_train_translators():
    from transformers import NemotronHConfig, NemotronHForCausalLM

    torch.manual_seed(2)
    cfg = NemotronHConfig(
        vocab_size=64, hidden_size=32, intermediate_size=32,
        num_hidden_layers=5, num_attention_heads=4, num_key_value_heads=2,
        head_dim=8, hybrid_override_pattern="M*E*E",
        mamba_num_heads=4, mamba_head_dim=8, ssm_state_size=8, n_groups=1,
        n_routed_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=16,
        use_cache=False,
    )
    lm = NemotronHForCausalLM(cfg).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    stack = HFStack(lm)
    layers = [2, 4]
    d_r, d_d, K = 32, 16, 3

    rows = [torch.randint(1, 60, (8,)).tolist() for _ in range(6)]
    pos = [[3, 5] for _ in range(6)]
    tgts = [[r[p + 1] for p in ps] for r, ps in zip(rows, pos)]
    doms = ["en", "code", "maths", "de", "zh", "en"]
    N = 12
    H_real = torch.randn(N, K, d_d)
    H_const = H_real.mean(0, keepdim=True).expand(N, -1, -1).clone()
    C_real = torch.randn(N, 3)
    C_const = C_real.mean(0, keepdim=True).expand(N, -1).clone()

    trs = {
        "e2e": lt.E2ELowRankIndepTranslator(layers, d_r, d_d, K, rank=8, d_attn=8, conf_dim=3, dropout=0.0),
        "vtf": lt.VerticallyCausalLatentTranslator(layers, d_r, d_d, K, d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, rank=8, conf_dim=3, dropout=0.0),
        "vtf_const": lt.VerticallyCausalLatentTranslator(layers, d_r, d_d, K, d_lat=16, n_heads=2, n_enc=1, n_dec=1, d_ff=32, rank=8, conf_dim=3, dropout=0.0),
    }

    # Step 0 eval matches base exactly
    ev0 = lt.eval_translators(
        stack, trs, rows, pos, tgts, layers,
        {"e2e": H_real, "vtf": H_real, "vtf_const": H_const},
        {"e2e": C_real, "vtf": C_real, "vtf_const": C_const},
        pad=0, batch_windows=3, cond_batch=3, return_logits=True,
    )
    for k in trs:
        assert torch.allclose(ev0["nats"][k], ev0["nats"]["base"], atol=1e-5)

    # Short 2-step training loop runs cleanly with use_checkpoint=True
    res = lt.train_translators_ce(
        stack, trs, rows, pos, tgts, doms, rows[:2], pos[:2], tgts[:2], ["en", "en", "code", "code"], layers,
        {"e2e": H_real, "vtf": H_real, "vtf_const": H_const},
        {"e2e": C_real, "vtf": C_real, "vtf_const": C_const},
        {"e2e": H_real[:4], "vtf": H_real[:4], "vtf_const": H_const[:4]},
        {"e2e": C_real[:4], "vtf": C_real[:4], "vtf_const": C_const[:4]},
        {"e2e": 0.2, "vtf": 0.2, "vtf_const": 0.0},
        pad=0, steps=2, batch_windows=3, lr=1e-3, val_every=2, seed=0, use_checkpoint=True,
    )
    assert len(res["history"]) == 2


def test_vertically_causal_latent_hybrid_causality_and_grad_flow():
    torch.manual_seed(9)
    layers = [13, 17, 20]
    d_r, d_d, K, M = 32, 24, 4, 5
    W_eff = {l: torch.randn(K, d_d, d_r) * 0.1 for l in layers}
    b_eff = {l: torch.randn(K, d_r) * 0.05 for l in layers}
    hyb = lt.VerticallyCausalLatentHybrid(
        layers, d_r, d_d, K, W_eff, b_eff, d_lat=32, n_heads=4, n_enc=2, n_dec=2, d_ff=64, rank=8, conf_dim=3, dropout=0.0
    ).eval()
    hd = torch.randn(M, K, d_d)
    hdr = torch.randn(M, K, d_d)
    cf = torch.randn(M, 3)
    xs = {l: torch.randn(M, d_r) for l in layers}

    # Vertical causality: perturbing layer 20 never alters layers 13 or 17!
    p20 = torch.randn_like(xs[20]) * 5.0
    st1 = hyb.begin_pass(hd, cf, h_donor_raw=hdr)
    st2 = hyb.begin_pass(hd, cf, h_donor_raw=hdr)
    for l in layers:
        o1, _ = hyb.step_layer(l, xs[l], st1)
        o2, _ = hyb.step_layer(l, xs[l] + (p20 if l == 20 else 0.0), st2)
        if l < 20:
            assert torch.allclose(o1, o2, atol=1e-6)
        else:
            assert not torch.allclose(o1, o2, atol=1e-4)

    # Full gradient flow to BOTH WP4 routing path AND nonlinear residual path
    hyb.train()
    st = hyb.begin_pass(hd, cf, h_donor_raw=hdr)
    x = xs[13].clone()
    for l in layers:
        x, _ = hyb.step_layer(l, x, st)
    x.pow(2).mean().backward()
    assert hyb.slot_head["20"].weight.grad.abs().sum() > 0
    assert hyb.out_up["20"].weight.grad.abs().sum() > 0
    assert hyb.donor_proj.weight.grad.abs().sum() > 0


def test_latent_decision_transformer_causality_and_reset_ablation():
    torch.manual_seed(15)
    layers = [1, 6, 13, 20]
    d_r, d_d, K, M = 32, 24, 4, 5
    W_eff = {l: torch.randn(K, d_d, d_r) * 0.1 for l in layers}
    b_eff = {l: torch.randn(K, d_r) * 0.05 for l in layers}
    dt_v = lt.LatentDecisionTransformer(
        layers, d_r, d_d, K, W_eff, b_eff, d_lat=32, n_heads=4, n_enc=2, n_dec=2, d_ff=64, d_recv_proj=16, conf_dim=3, dropout=0.0, reset_vertical=False
    ).eval()
    dt_r = lt.LatentDecisionTransformer(
        layers, d_r, d_d, K, W_eff, b_eff, d_lat=32, n_heads=4, n_enc=2, n_dec=2, d_ff=64, d_recv_proj=16, conf_dim=3, dropout=0.0, reset_vertical=True
    ).eval()
    dt_r.load_state_dict(dt_v.state_dict())
    with torch.no_grad():
        dt_v.slot_head.weight.normal_(0, 0.5)
        dt_v.gate_head.weight.normal_(0, 0.5)
        dt_r.load_state_dict(dt_v.state_dict())

    hd = torch.randn(M, K, d_d)
    hdr = torch.randn(M, K, d_d)
    cf = torch.randn(M, 3)
    xs = {l: torch.randn(M, d_r) for l in layers}

    # Vertical causality: perturbing layer 20 never alters layers 1, 6, 13!
    p20 = torch.randn_like(xs[20]) * 5.0
    s1 = dt_v.begin_pass(hd, cf, h_donor_raw=hdr)
    s2 = dt_v.begin_pass(hd, cf, h_donor_raw=hdr)
    for l in layers:
        o1, _ = dt_v.step_layer(l, xs[l], s1)
        o2, _ = dt_v.step_layer(l, xs[l] + (p20 if l == 20 else 0.0), s2)
        if l < 20:
            assert torch.allclose(o1, o2, atol=1e-6)
        else:
            assert not torch.allclose(o1, o2, atol=1e-4)

    # reset_vertical=False matches reset_vertical=True at layer 1, and STRICTLY differs at layer 20!
    sv = dt_v.begin_pass(hd, cf, h_donor_raw=hdr)
    sr = dt_r.begin_pass(hd, cf, h_donor_raw=hdr)
    ov, or_ = {}, {}
    for l in layers:
        ov[l], _ = dt_v.step_layer(l, xs[l], sv)
        or_[l], _ = dt_r.step_layer(l, xs[l], sr)
    assert torch.allclose(ov[1], or_[1], atol=1e-6)
    assert not torch.allclose(ov[20], or_[20], atol=1e-5)

    # Full gradient flow to Donor Encoder + Receiver Decoder
    dt_v.train()
    st = dt_v.begin_pass(hd, cf, h_donor_raw=hdr)
    x = xs[1].clone()
    for l in layers:
        x, _ = dt_v.step_layer(l, x, st)
    x.pow(2).mean().backward()
    assert dt_v.donor_proj.weight.grad.abs().sum() > 0
    assert dt_v.recv_proj.weight.grad.abs().sum() > 0

    # geom_only=True XXS tier works cleanly with zero raw-hidden projection weights and full grad flow
    dt_g = lt.LatentDecisionTransformer(
        layers, d_r, d_d, K, W_eff, b_eff, d_lat=32, n_heads=4, n_enc=1, n_dec=1, d_ff=64, conf_dim=3, dropout=0.0, geom_only=True
    )
    assert dt_g.recv_proj is None and dt_g.donor_proj.in_features == 2
    st_g = dt_g.begin_pass(hd, cf, h_donor_raw=hdr)
    xg = xs[1].clone()
    for l in layers:
        xg, _ = dt_g.step_layer(l, xg, st_g)
    xg.pow(2).mean().backward()
    assert dt_g.donor_proj.weight.grad.abs().sum() > 0
    assert dt_g.recv_to_lat.weight.grad.abs().sum() > 0


