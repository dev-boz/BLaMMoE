"""CPU unit tests for simultaneous closed-loop `CoupledStageLaM30B` (`coupled_lam_30b.py`)."""
from __future__ import annotations

import torch

from blammoe.pilot import coupled_lam_30b as cl


def test_coupled_lam_closed_loop_cross_model_gradients():
    """Verify gradients from Nemotron's final loss flow backwards through Stage 1 Q->N,
    through a synthetic Qwen segment, into Stage 0 N->Q (true closed-loop co-evolution!)."""
    torch.manual_seed(0)
    lam = cl.CoupledStageLaM30B(d_q=16, d_n=20, stages=((1, 1), (3, 3)), d_lat=16, n_heads=2, d_proj=4, dropout=0.0)
    for s in range(2):
        lam.set_stage_ridges(
            s,
            torch.randn(16, 20) * 0.1, torch.zeros(20),
            torch.randn(20, 16) * 0.1, torch.zeros(16),
            1.0, 1.0,
        )

    xq0 = torch.randn(4, 16)
    hq0 = torch.randn(4, 16)
    xn0 = torch.randn(4, 20)
    hn0 = torch.randn(4, 20)

    # Stage 0 exchange
    xq1, xn1, z1, g0 = lam.exchange_stage(0, xq0, hq0, xn0, hn0, None)
    assert xq1.shape == (4, 16) and xn1.shape == (4, 20) and z1.shape == (4, 16)
    assert 0.0 < g0["g_qn"] < 1.0 and 0.0 < g0["g_nq"] < 1.0

    # Simulate coupled segment where Qwen's routed band hq1 depends on Stage-0 modified xq1!
    W_q_sim = torch.randn(16, 16) * 0.2
    W_n_sim = torch.randn(20, 20) * 0.2
    hq1_live = torch.tanh(xq1 @ W_q_sim)
    hn1_live = torch.tanh(xn1 @ W_n_sim)

    # Stage 1 exchange
    xq2, xn2, z2, _ = lam.exchange_stage(1, xq1 + hq1_live, hq1_live, xn1 + hn1_live, hn1_live, z1)

    # Backprop ONLY from Nemotron's final state xn2!
    loss_n_only = xn2.pow(2).mean()
    loss_n_only.backward()

    # CRITICAL PROOF: Stage 0's N->Q gate (`gate_nq_head[0]`) MUST receive non-zero gradient
    # SOLELY from Nemotron's loss (`L_N -> Stage 1 Q->N -> Qwen segment -> Stage 0 N->Q`)!
    g_stage0_nq = float(lam.gate_nq_head[0].weight.grad.abs().sum())
    assert g_stage0_nq > 0.0, "Closed-loop N -> Q -> N gradient failed to flow into Stage 0 N->Q!"
    assert float(lam.shared_core.layers[0].self_attn.in_proj_weight.grad.abs().sum()) > 0.0


def test_coupled_live_step_parity_and_chat_engine():
    """Verify single-pass `coupled_live_step_logits` matches exact solo forward when `inject=False`,
    alters BOTH models' logits when `inject=True`, and streams cleanly through `DualModelChatEngine`."""
    from blammoe.chat import engine as E

    nstack, qstack, tok_n, tok_q = E.tiny_stacks(seed=7, dtype=torch.float64)
    stages = ((1, 1), (3, 3), (4, 5))
    torch.manual_seed(11)
    lam = cl.CoupledStageLaM30B(qstack.d_model, nstack.d_model, stages, d_lat=16, n_heads=2, d_proj=4, dropout=0.0, gate_bias_init=0.5).eval()
    for s in range(len(stages)):
        lam.set_stage_ridges(
            s,
            torch.randn(qstack.d_model, nstack.d_model) * 0.2, torch.zeros(nstack.d_model),
            torch.randn(nstack.d_model, qstack.d_model) * 0.2, torch.zeros(qstack.d_model),
            1.0, 1.0,
        )

    prompt = "Hello coupled world!"
    q_ids = tok_q.encode(prompt, add_special_tokens=False)
    n_ids = tok_n.encode(prompt, add_special_tokens=False)

    # 1) Exact solo parity when inject=False
    lg_q0, lg_n0, sg0 = cl.coupled_live_step_logits(qstack, nstack, q_ids, n_ids, lam, inject=False)
    with torch.no_grad():
        iq = torch.tensor([q_ids], dtype=torch.long)
        hq, ctx_q = qstack.start(iq, torch.ones_like(iq, dtype=torch.bool))
        for li in range(qstack.n_blocks):
            hq = qstack.block(li, hq, ctx_q)
        ref_q = qstack.head(hq[:, -1]).squeeze(0)

        in_ = torch.tensor([n_ids], dtype=torch.long)
        hn, ctx_n = nstack.start(in_, torch.ones_like(in_, dtype=torch.bool))
        for li in range(nstack.n_blocks):
            hn = nstack.block(li, hn, ctx_n)
        ref_n = nstack.head(hn[:, -1]).squeeze(0)

    assert float((lg_q0 - ref_q).abs().max()) < 1e-10
    assert float((lg_n0 - ref_n).abs().max()) < 1e-10
    assert all(g["g_qn"] == 0.0 and g["g_nq"] == 0.0 for g in sg0)

    # 2) Live injection alters BOTH models' logits cleanly
    lg_q1, lg_n1, sg1 = cl.coupled_live_step_logits(qstack, nstack, q_ids, n_ids, lam, inject=True)
    assert float((lg_q1 - ref_q).abs().max()) > 1e-4
    assert float((lg_n1 - ref_n).abs().max()) > 1e-4
    assert all(0.0 < g["g_qn"] < 1.0 and 0.0 < g["g_nq"] < 1.0 for g in sg1)

    # 3) Full DualModelChatEngine streaming in direction="coupled"
    eng = E.DualModelChatEngine.from_bridges(
        {"q": qstack, "n": nstack}, {"q": tok_q, "n": tok_n},
        {"q": tok_q.spell(), "n": tok_n.spell()}, {},
        default_direction="coupled", coupled_lam=lam, system_prompt="Chat.",
    )
    assert "coupled" in eng.info()["directions"]
    evs = list(eng.stream("Hi", mode="merged", direction="coupled", max_new_tokens=3, seed=0))
    tok_evs = [e for e in evs if e["type"] == "token"]
    assert len(tok_evs) == 3
    for te in tok_evs:
        assert te["direction"] == "coupled"
        assert te["speaker"] in ("q", "n")
        assert te["bridge_nq"]["kind"] == "coupled" and te["bridge_qn"]["kind"] == "coupled"
        assert te["qwen"]["layers"] and te["nemotron"]["layers"]

