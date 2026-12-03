"""CPU unit tests for 30B 3-hop simultaneous ping-pong (`blammoe/pilot/pingpong_30b.py`)."""
from __future__ import annotations

import torch

from blammoe.pilot import pingpong_30b as pp


def test_pingpong_world_disjointness_and_bijection():
    w = pp.PingPongWorld30B.build(seed=42, ent_per_b=4)
    assert w.n_bridge == 144
    assert w.n_ent == 576
    assert len(set(w.t_n.tolist())) == 144, "T_N must be an exact bijection on {0..143}"

    s_tr = set(w.t_n[w.b_train].tolist())
    s_va = set(w.t_n[w.b_val].tolist())
    s_te = set(w.t_n[w.b_test].tolist())
    assert len(s_tr) == 108 and len(s_va) == 12 and len(s_te) == 24
    assert s_tr.isdisjoint(s_va) and s_tr.isdisjoint(s_te) and s_va.isdisjoint(s_te)

    # Every color & animal appears >= 6 times in T_N(b_train) for compositional Exchange 2 learning
    tr_out = w.t_n[w.b_train]
    assert int(torch.bincount(tr_out // w.n_b2, minlength=w.n_b1).min()) >= 6
    assert int(torch.bincount(tr_out % w.n_b2, minlength=w.n_b2).min()) >= 6

    # No fixed points on b_test
    te_in = torch.tensor(w.b_test, dtype=torch.long)
    assert bool((w.t_n[te_in] != te_in).all())

    # Prompt prefix alignment & record integrity
    recs = w.comp_records(w.e_test_unseen_b)
    assert len(recs) == 96 * 4
    for r in recs[:16]:
        assert r["prompt"].startswith(r["prefix"])
        assert r["b2"] == int(w.t_n[r["b1"]])
        assert r["y"] == int(w.g_q3[r["b2"], r["op"]])


def test_shared_bidirectional_lam_gradients():
    torch.manual_seed(0)
    lam = pp.SharedBidirectionalLaM30B(d_q=32, d_n=48, k_q=5, k_n=4, d_lat=16, n_heads=2, rank=8, dropout=0.0)
    hq = torch.randn(6, 5, 32)
    hn = torch.randn(6, 4, 48)
    yn = lam.forward_qn(hq)
    yq = lam.forward_nq(hn)
    assert yn.shape == (6, 48) and yq.shape == (6, 32)
    loss = yn.pow(2).mean() + yq.pow(2).mean()
    loss.backward()
    # Shared core MUST receive gradients from BOTH directions!
    core_grad = sum(float(p.grad.abs().sum()) for p in lam.shared_core.parameters() if p.grad is not None)
    assert core_grad > 0.0
    assert float(lam.dir_emb.grad.abs().sum()) > 0.0
