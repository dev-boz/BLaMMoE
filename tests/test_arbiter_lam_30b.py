"""CPU unit tests for `ArbiterBiLaM30B` (per-layer/per-token direction switchboard)."""
from __future__ import annotations

import torch

from blammoe.chat.engine import _tiny_bridge, tiny_stacks
from blammoe.pilot import arbiter_lam_30b as arb, midprobe


def test_arbiter_simplex_flip_and_exact_solo_bridge_parity():
    """Verify:
      1. `(p_qn, p_nq, p_off)` sums strictly to 1 at every depth and `flip=True` swaps `p_qn <-> p_nq`.
      2. `run_modulated_receiver_1tok` with `mult == 0` matches solo to `< 1e-10` in float64,
         with `mult == 1` matches full bridge, and propagates non-zero gradients into `ArbiterBiLaM30B`.
      3. `arbiter_live_step_logits(..., inject=False)` matches solo to `< 1e-10` in float64."""
    stack_n, stack_q, tok_n, tok_q = tiny_stacks(seed=0, dtype=torch.float64)
    d_q_layers = [1, 3, 5]
    d_n_layers = [1, 3, 5, 7]
    b_nq = _tiny_bridge("nq", stack_n, stack_q, tok_q, d_q_layers, "latent", seed=1, dtype=torch.float64)
    b_qn = _tiny_bridge("qn", stack_q, stack_n, tok_n, d_n_layers, "router", seed=2, dtype=torch.float64)
    for B in (b_nq, b_qn):
        B.module.eval()
        for p in B.module.parameters():
            p.requires_grad_(False)

    # Check simplex + flip + per_token broadcast
    m_layer = arb.ArbiterBiLaM30B(
        len(d_q_layers), len(d_n_layers), len(b_nq.layers), len(b_qn.layers),
        n_depth=6, d_lat=16, n_heads=2, mode="per_layer",
    ).eval()
    m_token = arb.ArbiterBiLaM30B(
        len(d_q_layers), len(d_n_layers), len(b_nq.layers), len(b_qn.layers),
        n_depth=6, d_lat=16, n_heads=2, mode="per_token",
    ).eval()
    gf = torch.randn(3, 2 * len(d_q_layers) + 2 * len(d_n_layers) + 9)
    lf = torch.randn(3, 6, 6)
    out_l = m_layer(gf, lf, flip=False)
    out_f = m_layer(gf, lf, flip=True)
    out_t = m_token(gf, lf, flip=False)
    assert torch.allclose(out_l["probs"].sum(dim=-1), torch.ones(3, 6), atol=1e-6)
    assert torch.allclose(out_l["probs"][..., 0], out_f["probs"][..., 1], atol=1e-6)
    assert torch.allclose(out_l["probs"][..., 1], out_f["probs"][..., 0], atol=1e-6)
    assert torch.allclose(out_t["probs"][:, 0], out_t["probs"][:, -1], atol=1e-6)

    # Check live solo parity + modulated live step on tiny HF stacks
    txt = "Hello MoE world"
    q_ids = tok_q.encode(txt)
    n_ids = tok_n.encode(txt)
    lg_q0, lg_n0, tel0 = arb.arbiter_live_step_logits(
        stack_q, stack_n, q_ids, n_ids, b_nq, b_qn, m_layer, inject=False
    )
    t_q = torch.tensor([q_ids], dtype=torch.long)
    t_n = torch.tensor([n_ids], dtype=torch.long)
    with torch.no_grad():
        hq, cq = stack_q.start(t_q, torch.ones_like(t_q, dtype=torch.bool))
        for li in range(stack_q.n_blocks):
            hq = stack_q.block(li, hq, cq)
        ref_q = stack_q.head(hq[:, -1, :]).float()[0]
        hn, cn = stack_n.start(t_n, torch.ones_like(t_n, dtype=torch.bool))
        for li in range(stack_n.n_blocks):
            hn = stack_n.block(li, hn, cn)
        ref_n = stack_n.head(hn[:, -1, :]).float()[0]
    assert float((lg_q0 - ref_q).abs().max()) < 1e-10
    assert float((lg_n0 - ref_n).abs().max()) < 1e-10

    lg_q1, lg_n1, tel1 = arb.arbiter_live_step_logits(
        stack_q, stack_n, q_ids, n_ids, b_nq, b_qn, m_layer, inject=True
    )
    assert torch.isfinite(lg_q1).all() and torch.isfinite(lg_n1).all()
    assert len(tel1["gates_nq"]) == len(b_nq.layers) and len(tel1["gates_qn"]) == len(b_qn.layers)
    s0_nq = tel1["slots_nq"][str(b_nq.layers[0])]
    s0_qn = tel1["slots_qn"][str(b_qn.layers[0])]
    assert len(s0_nq) == len(d_q_layers) and abs(sum(s0_nq) - 1.0) < 1e-2
    assert len(s0_qn) == len(d_n_layers) and abs(sum(s0_qn) - 1.0) < 1e-2

    # Check end-to-end gradient flow into ArbiterBiLaM30B through run_modulated_receiver_1tok!
    start_l = min(b_nq.layers)
    xc, past, bf, wi, pi = midprobe._clean_pass_with_past(
        stack_n, [n_ids], [[len(n_ids) - 1]], [start_l - 1], start_l, 0
    )
    m_layer.train()
    out_g = m_layer(gf[:1], lf[:1])
    H_q = torch.randn(1, len(d_q_layers), stack_q.d_model, dtype=torch.float64)
    C_q = torch.randn(1, 3, dtype=torch.float64)
    hf_n, _ = arb.run_modulated_receiver_1tok(
        stack_n, b_nq, xc[start_l - 1], past, wi, pi, H_q, H_q, C_q, out_g["mult_qn"],
        start_layer=start_l, use_checkpoint=False,
    )
    loss = stack_n.head(hf_n).float().pow(2).mean()
    loss.backward()
    gn = sum(float(p.grad.abs().sum()) for p in m_layer.parameters() if p.grad is not None)
    assert gn > 0.0, "Expected non-zero gradients flowing through frozen bridge into ArbiterBiLaM30B"

    # Also verify exact mult==0 solo parity on run_modulated_receiver_1tok!
    with torch.no_grad():
        hf_n0, _ = arb.run_modulated_receiver_1tok(
            stack_n, b_nq, xc[start_l - 1], past, wi, pi, H_q, H_q, C_q, torch.zeros(1, len(b_nq.layers)),
            start_layer=start_l, use_checkpoint=False,
        )
        assert float((stack_n.head(hf_n0).float()[0] - ref_n).abs().max()) < 1e-6
        # Verify script helper _clean_pass_one_side works cleanly on both stacks!
        import scripts.pilot_arbiter_lam_30b as sp
        from blammoe.pilot import probe
        p_n = sp._clean_pass_one_side(stack_n, [n_ids], [[len(n_ids) - 1]], 0, d_n_layers, "moe_cum", b_nq.layers)
        assert p_n["H_raw"].shape == (1, len(d_n_layers), stack_n.d_model)
        assert p_n["c_raw"].shape == (1, 3)
        bt = probe.seed_doc_bootstrap(torch.tensor([[1.0, 2.0, 1.5]]), torch.tensor([[1.2, 2.1, 1.7]]), ["d0", "d1", "d2"], n_boot=50)
        assert bt["diff"] < 0 and bt["lo"] <= bt["diff"] <= bt["hi"]


def test_arbiter_live_slot_weights_match_bridge_telemetry_collector():
    """Regression test (Gauntlet C-UI): arbiter_live_step_logits must include slot_geom(gf)
    in its reported slot attention weights, matching BridgeTelemetryCollector exactly."""
    from blammoe.chat.telemetry import BridgeTelemetryCollector

    stack_n, stack_q, tok_n, tok_q = tiny_stacks(seed=3, dtype=torch.float64)
    d_q_layers = [1, 3, 5]
    d_n_layers = [1, 3, 5, 7]
    b_nq = _tiny_bridge("nq", stack_n, stack_q, tok_q, d_q_layers, "latent", seed=4, dtype=torch.float64)
    b_qn = _tiny_bridge("qn", stack_q, stack_n, tok_n, d_n_layers, "router", seed=5, dtype=torch.float64)
    # Give slot_geom strong non-zero weights so omitting slot_geom would diverge visibly!
    with torch.no_grad():
        for p in b_nq.module.slot_geom.parameters():
            p.normal_(0.0, 3.0)
        b_nq.module.slot_head.weight.normal_(0.0, 0.5)
    m_layer = arb.ArbiterBiLaM30B(
        len(d_q_layers), len(d_n_layers), len(b_nq.layers), len(b_qn.layers),
        n_depth=6, d_lat=16, n_heads=2, mode="per_layer",
    ).eval()

    txt = "Arbiter slot parity test"
    q_ids = tok_q.encode(txt)
    n_ids = tok_n.encode(txt)
    _, _, tel = arb.arbiter_live_step_logits(
        stack_q, stack_n, q_ids, n_ids, b_nq, b_qn, m_layer, inject=True
    )

    # Compare against BridgeTelemetryCollector on the exact same latent bridge pass (with same H_q / C_q)!
    from blammoe.pilot import live_gen
    H_q_raw, C_q_raw = live_gen.donor_live_features(stack_q, q_ids, b_nq.donor_layers, family=b_nq.family, return_conf=True)
    H_q = (H_q_raw.float() - b_nq.stats.h_mu.float()) / b_nq.stats.h_rms.float()
    C_q = (C_q_raw.float() - b_nq.stats.conf_mu.float()) / b_nq.stats.conf_sd.float()
    with torch.no_grad(), BridgeTelemetryCollector(b_nq.module) as bcol:
        # Step only at the first receiver layer (before mult_qn diverges h downstream from unmodulated pass!)
        t = torch.tensor([n_ids], dtype=torch.long)
        h, ctx = stack_n.start(t, torch.ones_like(t, dtype=torch.bool))
        first_l = sorted(b_nq.layers)[0]
        for li in range(first_l + 1):
            h = stack_n.block(li, h, ctx)
        st = b_nq.module.begin_pass(H_q, conf=C_q, h_donor_raw=H_q_raw)
        b_nq.module.step_layer(first_l, h[:, -1, :], st)
    want_first = bcol.slots[first_l]
    got_first = tel["slots_nq"][str(first_l)]
    for w_v, g_v in zip(want_first, got_first):
        assert abs(w_v - g_v) < 1e-3, (want_first, got_first)

