"""CPU unit tests for `Coupled23FreeformLaM30B` (all schedules, Hybrids A/B/C/D, Conductor, solo parity)."""
from __future__ import annotations

import torch

from blammoe.chat.engine import tiny_stacks
from blammoe.pilot import coupled23_lam_30b as c23


def test_coupled23_all_schedules_carryover_loopback_conductor_and_solo_parity():
    stack_n, stack_q, tok_n, tok_q = tiny_stacks(seed=0, dtype=torch.float64)
    # 3 disjoint bands matching tiny stacks: Q has 6 blocks (0..5), N has 8 blocks (0..7)
    q_ends = (1, 3, 5)
    n_ends = (1, 5, 7)
    q_inj = (1, 3, 5)
    n_inj = (1, 3, 5, 7)

    lam = c23.Coupled23FreeformLaM30B(
        stack_q.d_model, stack_n.d_model,
        q_band_ends=q_ends, n_band_ends=n_ends, q_inj_layers=q_inj, n_inj_layers=n_inj,
        d_lat=16, dropout=0.0, gate_bias_init=-1.0,
    )
    W_qn = {li: torch.randn(3, stack_q.d_model, stack_n.d_model) * 0.1 for li in n_inj}
    b_qn = {li: torch.zeros(3, stack_n.d_model) for li in n_inj}
    W_nq = {li: torch.randn(3, stack_n.d_model, stack_q.d_model) * 0.1 for li in q_inj}
    b_nq = {li: torch.zeros(3, stack_q.d_model) for li in q_inj}
    lam.load_band_ridges(W_qn, b_qn, W_nq, b_nq)

    txt = "Hello coupled world"
    q_ids = tok_q.encode(txt)
    n_ids = tok_n.encode(txt)

    # 1. Exact solo parity when inject=False
    lg_q0, lg_n0, tel0 = c23.coupled23_live_step_logits(
        stack_q, stack_n, q_ids, n_ids, lam, schedule="lockstep", inject=False
    )
    with torch.no_grad():
        tq = torch.tensor([q_ids], dtype=torch.long)
        hq, cq = stack_q.start(tq, torch.ones_like(tq, dtype=torch.bool))
        for li in range(stack_q.n_blocks):
            hq = stack_q.block(li, hq, cq)
        ref_q = stack_q.head(hq[:, -1, :]).float()[0]
        tn = torch.tensor([n_ids], dtype=torch.long)
        hn, cn = stack_n.start(tn, torch.ones_like(tn, dtype=torch.bool))
        for li in range(stack_n.n_blocks):
            hn = stack_n.block(li, hn, cn)
        ref_n = stack_n.head(hn[:, -1, :]).float()[0]
    assert float((lg_q0 - ref_q).abs().max()) < 1e-6
    assert float((lg_n0 - ref_n).abs().max()) < 1e-6

    # 2. Exercise EVERY schedule + Hybrid B carryover + Hybrid C loopback + Freeform Conductor!
    prev_q = tel0["bands_q"]
    prev_n = tel0["bands_n"]
    for sched, kw in [
        ("lockstep", {}),
        ("lockstep", {"prev_bands_q": prev_q, "prev_bands_n": prev_n}),
        ("staggered_q", {}),
        ("staggered_n", {}),
        ("lockstep", {"loopback_from": 2}),
        ("freeform", {"prev_bands_q": prev_q, "prev_bands_n": prev_n}),
    ]:
        lg_q, lg_n, tel = c23.coupled23_live_step_logits(
            stack_q, stack_n, q_ids, n_ids, lam, schedule=sched, inject=True, **kw
        )
        assert torch.isfinite(lg_q).all() and torch.isfinite(lg_n).all()
        assert len(tel["schedule"]) == 2 * len(q_ends)
        assert tel["schedule"].count("q") == len(q_ends) and tel["schedule"].count("n") == len(n_ends)

    # 3. Verify true closed-loop gradient flow + Conductor REINFORCE log_prob grad!
    import scripts.pilot_coupled23_lam_30b as sc23
    pq = sc23._clean_c23_one_side(stack_q, [q_ids], [[len(q_ids) - 1]], 0, q_ends, q_inj)
    pn = sc23._clean_c23_one_side(stack_n, [n_ids], [[len(n_ids) - 1]], 0, n_ends, n_inj)
    lam.train()
    res = lam.forward_coupled23(
        stack_q, stack_n, pq["h_embed"], pq["past"], pq["wi"], pq["pi"],
        pn["h_embed"], pn["past"], pn["wi"], pn["pi"],
        schedule="freeform", prev_bands_q=pq["prev_bands"], prev_bands_n=pn["prev_bands"],
        conductor_sample=True,
    )
    loss = stack_n.head(res["hf_n"]).float().pow(2).mean() + res["conductor_log_prob"]
    loss.backward()
    g_cont = sum(float(p.grad.abs().sum()) for n, p in lam.named_parameters() if p.grad is not None and not n.startswith("conductor_head"))
    g_cond = sum(float(p.grad.abs().sum()) for n, p in lam.named_parameters() if p.grad is not None and n.startswith("conductor_head"))
    assert g_cont > 0.0 and g_cond > 0.0
