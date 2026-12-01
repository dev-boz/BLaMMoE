"""CPU float64 unit tests for VerticalGRURouter ("Latent Model v1")."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from blammoe.pilot import latent_controller as lc, midrouter


def test_vertical_gru_zero_init_equivalence_to_independent():
    """At step 0, VerticalGRURouter must match independent MultiLayerMidRouter to < 1e-6."""
    layers = [0, 2, 4]
    torch.manual_seed(0)
    indep = midrouter.MultiLayerMidRouter(layers, 16, 3, d_proj=8, dropout=0.0, null_bias_init=2.0).eval()
    vgru = lc.VerticalGRURouter(layers, 16, 3, d_proj=8, dropout=0.0, null_bias_init=2.0, d_ctrl=16).eval()
    vgru.base.load_state_dict(indep.state_dict())

    M = 20
    x = torch.randn(M, 16)
    preds = {l: torch.randn(M, 3, 16) for l in layers}
    hi = x.clone()
    hv = x.clone()
    vs = vgru.init_vertical_state(M, x.device)
    for l in layers:
        hi, wi = indep.step_layer(l, hi, preds[l])
        hv, wv, vs = vgru.step_layer_stateful(l, hv, preds[l], vstate=vs)
        assert torch.allclose(wi, wv, atol=1e-6), f"Layer {l} weight mismatch at init"
        assert torch.allclose(hi, hv, atol=1e-6), f"Layer {l} hidden mismatch at init"


def test_vertical_gru_depth_causality():
    """Perturbing layer l+1 inputs must have exact 0.0 effect on layers <= l."""
    layers = [0, 1, 2]
    torch.manual_seed(3)
    vgru = lc.VerticalGRURouter(layers, 12, 2, d_proj=4, dropout=0.0, d_ctrl=12).eval()
    # Non-zero delta readouts so vertical state is actively used
    with torch.no_grad():
        vgru.delta_slots.weight.normal_(std=0.5)
        vgru.delta_gate.weight.normal_(std=0.5)

    M = 10
    x = torch.randn(M, 12)
    p1 = {l: torch.randn(M, 2, 12) for l in layers}
    p2 = {l: p1[l].clone() for l in layers}
    p2[2] = p2[2] + 5.0  # perturb final layer only!

    def _run(p_dict):
        h = x.clone()
        vs = vgru.init_vertical_state(M, x.device)
        ws, hs = {}, {}
        for l in layers:
            h, w, vs = vgru.step_layer_stateful(l, h, p_dict[l], vstate=vs)
            ws[l], hs[l] = w, h
        return ws, hs

    w1, h1 = _run(p1)
    w2, h2 = _run(p2)
    for l in (0, 1):
        assert torch.equal(w1[l], w2[l]) and torch.equal(h1[l], h2[l]), f"Future-layer leak at layer {l}!"
    assert not torch.allclose(h1[2], h2[2]), "Perturbation at layer 2 should affect layer 2"


def test_vertical_gru_beats_parameter_matched_reset_on_cross_layer_coordination():
    """Synthetic 2-layer coordination task where layer 1 sees identical local (x, p) across
    two regimes that differ ONLY in what happened at layer 0!
    - Regime A (layer 0 had high cos(x0, p0) = +1 -> layer 1 must STAY SHUT, target = x1)
    - Regime B (layer 0 had low cos(x0, p0) = -1 -> layer 1 must OPEN, target = p1_0)
    VerticalGRURouter (reset_state=False) remembers layer 0 and solves it; parameter-matched
    reset control (reset_state=True) cannot tell A from B at layer 1!"""
    torch.manual_seed(11)
    N, D = 256, 8
    x0 = F.normalize(torch.randn(N, D), dim=-1)
    is_b = torch.arange(N) >= (N // 2)
    # Layer 0 candidate matches x0 in regime A (+x0) and opposes x0 in regime B (-x0)
    p0_0 = torch.where(is_b[:, None], -x0, x0)
    p0 = torch.stack([p0_0, torch.zeros_like(x0)], dim=1)

    # Layer 1 input is IDENTICAL distribution in A and B (completely independent of regime!)
    x1_base = F.normalize(torch.randn(N, D), dim=-1)
    p1_0 = F.normalize(torch.randn(N, D), dim=-1)
    p1 = torch.stack([p1_0, x1_base], dim=1)
    target1 = torch.where(is_b[:, None], p1_0, x1_base)

    losses = {}
    for reset in (True, False):
        torch.manual_seed(0)
        m = lc.VerticalGRURouter(
            [0, 1], D, 2, geom_only=True, dropout=0.0, null_bias_init=1.0, d_ctrl=16, reset_state=reset
        )
        opt = torch.optim.Adam(m.parameters(), lr=3e-2)
        for _ in range(200):
            opt.zero_grad()
            vs = m.init_vertical_state(N, x0.device)
            _, _, vs = m.step_layer_stateful(0, x0, p0, vstate=vs)
            out1, _, _ = m.step_layer_stateful(1, x1_base, p1, vstate=vs)
            loss = F.mse_loss(out1, target1)
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            vs = m.init_vertical_state(N, x0.device)
            _, _, vs = m.step_layer_stateful(0, x0, p0, vstate=vs)
            out1, w1, _ = m.step_layer_stateful(1, x1_base, p1, vstate=vs)
            losses[reset] = float(F.mse_loss(out1, target1))
    assert losses[False] < losses[True] * 0.25, f"Vertical GRU ({losses[False]:.4f}) should crush reset ({losses[True]:.4f})"
