"""Unit tests for blammoe/pilot/midrouter.py (Rung-1 per-token multi-layer routing translator).

Verifies on a 5-layer quantized Nemotron-H (Mamba2 + full attention + quantized MoE, CPU float64):
1. ``eval_mid_routers`` matches naive uncached full-prefix runs with explicit per-layer hooks
   to ``< 1e-6`` and returns exact convex routing weights summing to 1.
2. ``train_mid_routers`` backpropagates cleanly through frozen Mamba2 + Attention + quantized MoE
   for multiple simultaneous routers (``geom_only=True`` and ``geom_only=False``), learns to route
   specifically to the informative donor slot while ignoring distractor noise slots, lowers held-out
   propagated CE, and preserves frozen model parameters identically.
"""
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM

from blammoe.models.hf_pair import HFStack
from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import install_recording
from blammoe.pilot import midprobe, midrouter


def _tiny_nemotron5(seed: int = 0) -> HFStack:
    route_mamba_kernels()
    torch.manual_seed(seed)
    cfg = NemotronHConfig(
        vocab_size=97, hidden_size=32,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
        mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
        n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
        max_position_embeddings=64, experts_implementation="eager",
    )
    m = NemotronHForCausalLM(cfg).double().eval()
    for b in install_recording(m).values():
        b.quantize(16)
        b.grouped = True
    return HFStack(m)


def test_eval_mid_routers_matches_uncached_full_prefix_hooks():
    stack = _tiny_nemotron5(0)
    m = stack.lm
    g = torch.Generator().manual_seed(1)
    rows = [
        torch.randint(1, 97, (16,), generator=g).tolist(),
        torch.randint(1, 97, (12,), generator=g).tolist(),
    ]
    pos = [[2, 7, 12], [3, 9]]
    tgts = [[rows[i][t + 1] for t in pos[i]] for i in range(2)]
    N = sum(len(p) for p in pos)
    layers = [1, 3]
    preds = {
        1: torch.randn(N, 3, 32, generator=g, dtype=torch.float64),
        3: torch.randn(N, 3, 32, generator=g, dtype=torch.float64),
    }
    torch.manual_seed(2)
    rtr = midrouter.MultiLayerMidRouter(layers, 32, n_slots=3, geom_only=False, d_proj=8, d_hidden=8, null_bias_init=0.5)
    # Give non-zero weights to final layers so routing is genuinely input-dependent
    for l in layers:
        lr = rtr.routers[str(l)]
        with torch.no_grad():
            lr.slot_geom[-1].weight.normal_(0, 0.3)
            lr.gate_geom[-1].weight.normal_(0, 0.3)
            lr.content_scale.fill_(0.5)
            lr.gate_q.weight.normal_(0, 0.2)
            lr.gate_bilin.fill_(0.5)
    rtr.eval()

    nats, ws = midrouter.eval_mid_routers(
        stack, {"r": rtr}, rows, pos, tgts, layers, {"r": preds}, pad=0, batch_windows=2, cond_batch=2
    )
    for l in layers:
        assert ws["r"][l].shape == (N, 4)
        assert torch.allclose(ws["r"][l].sum(-1), torch.ones(N), atol=1e-6)

    idx = 0
    for r, ps, ts in zip(rows, pos, tgts):
        for t, tgt in zip(ps, ts):
            ids = torch.tensor([r[:t + 1]], dtype=torch.long)
            with torch.no_grad():
                lb = m(ids, use_cache=False).logits[0, -1].double()
                want_b = float(F.cross_entropy(lb, torch.tensor(tgt)))
            assert abs(float(nats["base"][idx]) - want_b) < 1e-6

            hooks = []
            for ell in layers:
                p_cur = preds[ell][idx:idx + 1]
                def mk(ell=ell, p_cur=p_cur):
                    def hk(_mod, _inp, out):
                        o = out.clone()
                        h_new, _ = rtr.step_layer(ell, o[:, t], p_cur)
                        o[:, t] = h_new
                        return o
                    return hk
                hooks.append(m.model.layers[ell].register_forward_hook(mk()))
            with torch.no_grad():
                lo = m(ids, use_cache=False).logits[0, -1].double()
            for h in hooks:
                h.remove()
            want_r = float(F.cross_entropy(lo, torch.tensor(tgt)))
            assert abs(float(nats["r"][idx]) - want_r) < 1e-6, (idx, float(nats["r"][idx]), want_r)
            idx += 1


def test_train_mid_routers_learns_signal_slot_and_ignores_noise_slots():
    """Positive control: slot 1 carries a clean ascent direction while slots 0 and 2 are pure noise.
    Both geom_only and content routers trained end-to-end through frozen Mamba2+Attn+MoE must
    route primarily to slot 1 and reduce held-out CE."""
    stack = _tiny_nemotron5(3)
    g = torch.Generator().manual_seed(4)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(16)]
    pos = [[3, 6, 9, 12] for _ in rows]
    tgts = [[r[t + 1] for t in ps] for r, ps in zip(rows, pos)]
    layers = [1, 3]
    col = midprobe.collect_mid_states_and_grads(stack, rows, pos, tgts, layers, pad=0, batch_windows=4)

    def _build_preds(win_slice):
        s0, s1 = win_slice.start * 4, win_slice.stop * 4
        out = {}
        for l in layers:
            x = col["layers"][l]["x"][s0:s1]
            gr = col["layers"][l]["grad"][s0:s1]
            # Slot 0: pure noise; Slot 1: clean x + 0.5 * grad (true signal!); Slot 2: pure noise
            n0 = x + torch.randn(x.shape, generator=g, dtype=x.dtype) * 1.5
            sig = x + 0.5 * gr
            n2 = x + torch.randn(x.shape, generator=g, dtype=x.dtype) * 1.5
            out[l] = torch.stack([n0, sig, n2], dim=1)
        return out

    tr_s, va_s, te_s = slice(0, 10), slice(10, 13), slice(13, 16)
    p_tr, p_va, p_te = _build_preds(tr_s), _build_preds(va_s), _build_preds(te_s)

    torch.manual_seed(5)
    r_geom = midrouter.MultiLayerMidRouter(layers, 32, n_slots=3, geom_only=True, d_hidden=12, dropout=0.0, null_bias_init=1.5)
    r_cont = midrouter.MultiLayerMidRouter(layers, 32, n_slots=3, geom_only=False, d_proj=8, d_hidden=12, dropout=0.0, null_bias_init=1.5)
    r_safe = midrouter.MultiLayerMidRouter(layers, 32, n_slots=3, geom_only=True, d_hidden=12, dropout=0.0, null_bias_init=1.5)
    x_fit_by_l = {l: col["layers"][l]["x"][:40] for l in layers}
    for r in (r_geom, r_cont, r_safe):
        r.set_x_rms(x_fit_by_l)

    routers = {"geom": r_geom, "cont": r_cont, "safe": r_safe}
    snap_lm = [p.detach().clone() for p in stack.lm.parameters()]
    hist = midrouter.train_mid_routers(
        stack, routers,
        rows[tr_s], pos[tr_s], tgts[tr_s], {k: p_tr for k in routers},
        rows[va_s], pos[va_s], tgts[va_s], {k: p_va for k in routers},
        layers, pad=0, steps=25, batch_windows=5, val_batch_windows=3,
        lr=2e-2, geom_lr_mult=2.0, weight_decay=0.0, warmup=3, val_every=5, seed=0,
        p_wrong={"safe": 0.25},
    )
    # Frozen backbone weights must be untouched
    for p0, p1 in zip(snap_lm, stack.lm.parameters()):
        assert torch.equal(p0, p1)

    # Evaluate on held-out windows (correct + wrong-donor self-protection check for "safe")
    p_te_wr = {l: p_te[l].roll(6, dims=0) for l in layers}
    te_nats, te_w = midrouter.eval_mid_routers(
        stack, {"geom": r_geom, "cont": r_cont, "safe": r_safe, "safe_wr": r_safe},
        rows[te_s], pos[te_s], tgts[te_s], layers,
        {"geom": p_te, "cont": p_te, "safe": p_te, "safe_wr": p_te_wr}, pad=0, batch_windows=3, cond_batch=4,
    )
    base_m = float(te_nats["base"].mean())
    for k in ("geom", "cont", "safe"):
        assert float(te_nats[k].mean()) < base_m - 0.15, (k, float(te_nats[k].mean()), base_m)
        w1, w3 = te_w[k][1].mean(0), te_w[k][3].mean(0)
        # Across the active layer(s), slot 1 (col 2) must dominate both noise slots (cols 1 and 3)
        assert max(float(w1[2]), float(w3[2])) > 0.5, (k, w1.tolist(), w3.tolist())
        assert float(w1[2] + w3[2]) > 10.0 * float(w1[1] + w3[1]) and float(w1[2] + w3[2]) > 10.0 * float(w1[3] + w3[3])
        assert hist["best_val_nats"][k] < hist["val_base_nats"] - 0.15


def test_p_wrong_learns_self_protection_when_wrong_donor_hurts():
    """When a real donor is aligned with x and helps while a rolled/wrong donor disagrees with x
    and genuinely hurts CE, training with ``p_wrong > 0`` teaches the geometric gate to stay open
    on correct donors and shut down on wrong donors."""
    stack = _tiny_nemotron5(7)
    with torch.no_grad():
        stack.lm.lm_head.weight.mul_(4.0)
    g = torch.Generator().manual_seed(8)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(16)]
    pos = [[3, 6, 9, 12] for _ in rows]
    # Pick targets as the model's 2nd-highest logit so base is genuinely knowledgeable (low CE,
    # real headroom to improve via donor, and rolled/wrong donors genuinely HURT CE!)
    tgts = []
    with torch.no_grad():
        for r, ps in zip(rows, pos):
            logits = stack.lm(torch.tensor([r], dtype=torch.long), use_cache=False).logits[0]
            tgts.append([int(logits[t].topk(2).indices[1]) for t in ps])
    layers = [3]
    col = midprobe.collect_mid_states_and_grads(stack, rows, pos, tgts, layers, pad=0, batch_windows=4)

    x_all = col["layers"][3]["x"]
    gr_all = col["layers"][3]["grad"]
    x_rms = x_all.norm(dim=-1, keepdim=True)
    gr_unit = F.normalize(gr_all, dim=-1)
    sig_all = (x_all + 0.35 * x_rms * gr_unit).unsqueeze(1)
    p_tr = {3: sig_all[:40]}
    p_va = {3: sig_all[40:52]}
    p_te = {3: sig_all[52:64]}
    p_te_wr = {3: sig_all[52:64].roll(6, dims=0)}

    torch.manual_seed(9)
    r_safe = midrouter.MultiLayerMidRouter(layers, 32, n_slots=1, geom_only=True, d_hidden=12, dropout=0.0, null_bias_init=1.0)
    r_safe.set_x_rms({3: x_all[:40]})
    midrouter.train_mid_routers(
        stack, {"safe": r_safe},
        rows[:10], pos[:10], tgts[:10], {"safe": p_tr},
        rows[10:13], pos[10:13], tgts[10:13], {"safe": p_va},
        layers, pad=0, steps=40, batch_windows=5, val_batch_windows=3,
        lr=3e-2, geom_lr_mult=2.0, weight_decay=0.0, warmup=4, val_every=10, seed=0,
        p_wrong={"safe": 0.4},
    )
    te_nats, te_w = midrouter.eval_mid_routers(
        stack, {"ok": r_safe, "wr": r_safe},
        rows[13:], pos[13:], tgts[13:], layers,
        {"ok": p_te, "wr": p_te_wr}, pad=0, batch_windows=3, cond_batch=2,
    )
    open_ok = 1.0 - float(te_w["ok"][3][:, 0].mean())
    open_wr = 1.0 - float(te_w["wr"][3][:, 0].mean())
    assert float(te_nats["ok"].mean()) < float(te_nats["base"].mean()) - 0.1
    assert open_wr < open_ok - 0.25, (open_ok, open_wr)


def test_slot_projector_masked_views_and_checkpoint_parity():
    """SlotProjector (ok / mean / wrong) matches materialized preds; MaskedRouterView & mixed
    active-layer batches match standalone sub-layer routers identically; use_checkpoint=True
    produces identical gradients and validation trajectory to use_checkpoint=False."""
    stack = _tiny_nemotron5(11)
    g = torch.Generator().manual_seed(12)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(8)]
    pos = [[2, 6, 10] for _ in rows]
    tgts = [[r[t + 1] for t in ps] for r, ps in zip(rows, pos)]
    N = len(rows) * 3
    layers = [1, 3, 4]

    # Build synthetic donor H [N, K=2, D_in=16] and affine maps W_eff, b_eff -> D_out=32
    H = torch.randn(N, 2, 16, generator=g, dtype=torch.float64)
    W_eff = {l: torch.randn(2, 16, 32, generator=g, dtype=torch.float64) * 0.2 for l in layers}
    b_eff = {l: torch.randn(2, 32, generator=g, dtype=torch.float64) * 0.1 for l in layers}
    H_mean = H.mean(dim=0, keepdim=True)
    perm = torch.roll(torch.arange(N), 5)

    proj_ok = midrouter.SlotProjector(H, W_eff, b_eff)
    proj_mn = midrouter.SlotProjector(H_mean, W_eff, b_eff, is_constant=True)
    proj_wr = midrouter.SlotProjector(H, W_eff, b_eff, index_map=perm)
    mat_ok = {l: torch.einsum("nkd,kdo->nko", H, W_eff[l]) + b_eff[l][None] for l in layers}
    mat_mn = {l: (torch.einsum("nkd,kdo->nko", H_mean, W_eff[l]) + b_eff[l][None]).expand(N, -1, -1) for l in layers}
    mat_wr = {l: mat_ok[l][perm] for l in layers}

    torch.manual_seed(13)
    rtr = midrouter.MultiLayerMidRouter(layers, 32, n_slots=2, geom_only=False, d_proj=8, d_hidden=8, null_bias_init=0.5)
    for l in layers:
        with torch.no_grad():
            rtr.routers[str(l)].slot_geom[-1].weight.normal_(0, 0.2)
            rtr.routers[str(l)].gate_geom[-1].weight.normal_(0, 0.2)
            rtr.routers[str(l)].content_scale.fill_(0.3)

    # 1) SlotProjector + MaskedRouterView parity vs materialized dicts & standalone sub-routers
    r_only13 = midrouter.MultiLayerMidRouter([1, 3], 32, n_slots=2, geom_only=False, d_proj=8, d_hidden=8, null_bias_init=0.5)
    r_only13.load_state_dict({k: v for k, v in rtr.state_dict().items() if not k.startswith("routers.4.")})
    n_proj, w_proj = midrouter.eval_mid_routers(
        stack,
        {"ok": rtr, "mn": rtr, "wr": rtr, "m_13": rtr.masked_view([1, 3]), "m_none": rtr.masked_view([])},
        rows, pos, tgts, layers,
        {"ok": proj_ok, "mn": proj_mn, "wr": proj_wr, "m_13": proj_ok, "m_none": proj_ok},
        pad=0, batch_windows=4, cond_batch=5,
    )
    n_mat, w_mat = midrouter.eval_mid_routers(
        stack,
        {"ok": rtr, "mn": rtr, "wr": rtr, "sub_13": r_only13},
        rows, pos, tgts, layers,
        {"ok": mat_ok, "mn": mat_mn, "wr": mat_wr, "sub_13": mat_ok},
        pad=0, batch_windows=4, cond_batch=4,
    )
    for k in ("base", "ok", "mn", "wr"):
        assert torch.allclose(n_proj[k], n_mat[k], atol=1e-12)
    assert torch.allclose(n_proj["m_13"], n_mat["sub_13"], atol=1e-12)
    assert torch.allclose(n_proj["m_none"], n_proj["base"], atol=1e-12)
    assert torch.allclose(w_proj["m_13"][4][:, 0], torch.ones(N), atol=1e-12)

    # 2) Train parity: SlotProjector + use_checkpoint=True vs materialized + use_checkpoint=False
    r_a = midrouter.MultiLayerMidRouter(layers, 32, n_slots=2, geom_only=True, d_hidden=8, dropout=0.0, null_bias_init=1.0)
    r_b = midrouter.MultiLayerMidRouter(layers, 32, n_slots=2, geom_only=True, d_hidden=8, dropout=0.0, null_bias_init=1.0)
    r_b.load_state_dict(r_a.state_dict())
    proj_tr = midrouter.SlotProjector(H[:18], W_eff, b_eff)
    proj_va = midrouter.SlotProjector(H[18:], W_eff, b_eff)
    mat_tr = {l: mat_ok[l][:18] for l in layers}
    mat_va = {l: mat_ok[l][18:] for l in layers}
    midrouter.train_mid_routers(
        stack, {"r": r_a}, rows[:6], pos[:6], tgts[:6], {"r": mat_tr},
        rows[6:], pos[6:], tgts[6:], {"r": mat_va}, layers, pad=0,
        steps=4, batch_windows=3, val_batch_windows=2, lr=1e-2, warmup=1, val_every=2, seed=0,
        use_checkpoint=False,
    )
    midrouter.train_mid_routers(
        stack, {"r": r_b}, rows[:6], pos[:6], tgts[:6], {"r": proj_tr},
        rows[6:], pos[6:], tgts[6:], {"r": proj_va}, layers, pad=0,
        steps=4, batch_windows=3, val_batch_windows=2, lr=1e-2, warmup=1, val_every=2, seed=0,
        use_checkpoint=True,
    )
    for (n1, p1), (n2, p2) in zip(r_a.named_parameters(), r_b.named_parameters()):
        assert n1 == n2 and torch.allclose(p1, p2, atol=1e-6), (n1, float((p1 - p2).abs().max()))
