"""Tests for blammoe/pilot/midprobe.py (Opus 5.5 §4 mid-layer downstream-propagation probe).

Verifies on a 5-layer quantized Nemotron-H (Mamba2 + full attention + quantized MoE ABOVE the
injection layers, float64 CPU, chunk_size=8) that:
1. ``collect_mid_states_and_grads`` matches uncached full-prefix forward & backward at multiple
   layers simultaneously across unequal-length right-padded windows and chunk boundaries
   (``t = 0``, ``t % chunk_size == 0``, ``t % chunk_size > 0``), and is strictly prefix-honest.
2. ``eval_mid_injections`` propagates multi-condition perturbations through upper Mamba2,
   Attention, and quantized MoE layers identically to separate uncached full-prefix runs.
3. ``fit_mid_ridge`` recovers a linear map to ``-dCE/dx_l`` and lowers held-out propagated CE.
"""
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM

from blammoe.models.hf_pair import HFStack
from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import install_recording
from blammoe.pilot import midprobe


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


def test_collect_mid_states_and_grads_matches_full_prefix_and_is_causal():
    stack = _tiny_nemotron5(0)
    m = stack.lm
    g = torch.Generator().manual_seed(1)
    # Two unequal-length windows spanning chunk_size=8 boundaries (t=0, l>0, l==0 in chunk 1, c=2)
    rows = [
        torch.randint(1, 97, (20,), generator=g).tolist(),
        torch.randint(1, 97, (14,), generator=g).tolist(),
    ]
    pos = [[0, 3, 7, 8, 11, 16], [2, 8, 12]]
    tgts = [[rows[i][t + 1] for t in pos[i]] for i in range(2)]
    layers = [1, 3]
    got = midprobe.collect_mid_states_and_grads(stack, rows, pos, tgts, layers, pad=0, batch_windows=2)

    assert torch.allclose(got["solo_nats"], got["step_nats"], atol=1e-6)
    idx = 0
    for r, ps, ts in zip(rows, pos, tgts):
        for t, tgt in zip(ps, ts):
            ids = torch.tensor([r[:t + 1]], dtype=torch.long)
            cap_x, cap_d, hooks = {}, {}, []
            for l in layers:
                def mk(li):
                    def hk(mod, inp, out):
                        cap_x[li] = out[0, t].detach().clone()
                        d = torch.zeros_like(out[:, t:t + 1], requires_grad=True)
                        cap_d[li] = d
                        o = out.clone()
                        o[:, t:t + 1] = o[:, t:t + 1] + d
                        return o
                    return hk
                hooks.append(m.model.layers[l].register_forward_hook(mk(l)))
            logits = m(ids, use_cache=False).logits[0, -1]
            loss = F.cross_entropy(logits, torch.tensor(tgt))
            rgs = torch.autograd.grad(loss, [cap_d[l] for l in layers])
            for h in hooks:
                h.remove()
            assert abs(float(got["solo_nats"][idx]) - float(loss.detach())) < 1e-6
            assert abs(float(got["step_nats"][idx]) - float(loss.detach())) < 1e-6
            for l, rg in zip(layers, rgs):
                assert torch.allclose(got["layers"][l]["x"][idx], cap_x[l], atol=1e-6)
                assert torch.allclose(got["layers"][l]["grad"][idx], -rg[0, 0], atol=1e-6)
            idx += 1

    # Strict prefix-honesty (CLAUDE.md rule 7): mutating every token after pos[0][1]=3 must leave
    # positions 0 and 1 (t=0, t=3) identically unchanged (0.0 diff).
    row0_alt = list(rows[0])
    for k in range(pos[0][1] + 1, len(row0_alt)):
        row0_alt[k] = 1 + (row0_alt[k] + 13) % 96
    tgts_alt = [[tgts[0][0], tgts[0][1]] + [row0_alt[t + 1] for t in pos[0][2:]], tgts[1]]
    got_alt = midprobe.collect_mid_states_and_grads(
        stack, [row0_alt, rows[1]], pos, tgts_alt, layers, pad=0, batch_windows=2
    )
    for j in (0, 1):
        assert abs(float(got["solo_nats"][j]) - float(got_alt["solo_nats"][j])) == 0.0
        assert abs(float(got["step_nats"][j]) - float(got_alt["step_nats"][j])) == 0.0
        for l in layers:
            assert torch.equal(got["layers"][l]["x"][j], got_alt["layers"][l]["x"][j])
            assert torch.equal(got["layers"][l]["grad"][j], got_alt["layers"][l]["grad"][j])


def test_eval_mid_injections_matches_uncached_full_prefix_for_all_conditions():
    stack = _tiny_nemotron5(2)
    m = stack.lm
    g = torch.Generator().manual_seed(3)
    rows = [
        torch.randint(1, 97, (19,), generator=g).tolist(),
        torch.randint(1, 97, (12,), generator=g).tolist(),
    ]
    pos = [[0, 4, 8, 15], [3, 8, 10]]
    tgts = [[rows[i][t + 1] for t in pos[i]] for i in range(2)]
    N = sum(len(p) for p in pos)
    deltas = {
        "cond_a": torch.randn(N, 32, generator=g, dtype=torch.float64) * 0.4,
        "cond_b": torch.randn(N, 32, generator=g, dtype=torch.float64) * 0.4,
    }
    ell = 1  # above ell: L2 (mamba), L3 (full_attention), L4 (quantized moe)
    got = midprobe.eval_mid_injections(stack, rows, pos, tgts, ell, deltas, pad=0, batch_windows=2, cond_batch=3)
    got_cb1 = midprobe.eval_mid_injections(stack, rows, pos, tgts, ell, deltas, pad=0, batch_windows=2, cond_batch=1)
    assert set(got) == {"base", "cond_a", "cond_b"}
    for name in got:
        assert torch.allclose(got[name], got_cb1[name], atol=1e-12)

    idx = 0
    for r, ps, ts in zip(rows, pos, tgts):
        for t, tgt in zip(ps, ts):
            ids = torch.tensor([r[:t + 1]], dtype=torch.long)
            for name in ("base", "cond_a", "cond_b"):
                d = torch.zeros(32, dtype=torch.float64) if name == "base" else deltas[name][idx]
                def hk(mod, inp, out, d=d):
                    o = out.clone()
                    o[0, t] = o[0, t] + d
                    return o
                h = m.model.layers[ell].register_forward_hook(hk)
                with torch.no_grad():
                    logits = m(ids, use_cache=False).logits[0, -1].double()
                h.remove()
                want = float(F.cross_entropy(logits, torch.tensor(tgt)))
                assert abs(float(got[name][idx]) - want) < 1e-6, (name, idx, float(got[name][idx]), want)
            idx += 1


def test_fit_mid_ridge_recovers_ascent_direction_and_improves_propagated_ce():
    """Positive control: when a donor carries a rotated copy of the reader's true -dCE/dx_l ascent
    direction, fit_mid_ridge learns W and eval_mid_injections lowers next-token CE through the upper
    layers."""
    stack = _tiny_nemotron5(4)
    g = torch.Generator().manual_seed(5)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(12)]
    pos = [[3, 6, 9, 12] for _ in rows]
    tgts = [[r[t + 1] for t in ps] for r, ps in zip(rows, pos)]
    col = midprobe.collect_mid_states_and_grads(stack, rows, pos, tgts, [1], pad=0, batch_windows=4)
    y = col["layers"][1]["grad"].float()  # [48, 32]
    Q, _ = torch.linalg.qr(torch.randn(32, 32, generator=g))
    h = y @ Q + 0.05 * torch.randn(y.shape, generator=g)
    tr, va, ev = slice(0, 32), slice(32, 40), slice(40, 48)
    model, stats = midprobe.fit_mid_ridge(h[tr], y[tr], h[va], y[va], lambdas=(0.1, 1.0, 10.0))
    assert stats["val_cos"] > 0.7
    pred_ev = midprobe.predict_mid_ridge(model, h[ev])
    res = midprobe.eval_mid_injections(
        stack, rows[10:], pos[10:], tgts[10:], 1,
        {"good": 0.2 * pred_ev, "wrong": 0.2 * pred_ev.roll(1, 0)}, pad=0, batch_windows=2,
    )
    assert float(res["good"].mean()) < float(res["base"].mean()) - 0.1
    assert float(res["good"].mean()) < float(res["wrong"].mean()) - 0.1


def test_pilot_midprobe_split_and_controls():
    """Verify source-disjoint 3-way split, ID-shuffle feature builder, and paired summary."""
    from scripts import pilot_midprobe as pm

    wins = [{"window": i, "source": f"doc{i}", "samples": [[j, j, j, j % 3] for j in range(4)]} for i in range(20)]
    wsp, ssp = pm._split_train_sources(wins, seed=0, val_frac=0.15, virgin_frac=0.15)
    src_sets = [{wins[i]["source"] for i in idxs} for idxs in wsp.values()]
    assert len(src_sets[0]) + len(src_sets[1]) + len(src_sets[2]) == 20
    assert not (src_sets[0] & src_sets[1]) and not (src_sets[0] & src_sets[2]) and not (src_sets[1] & src_sets[2])
    assert sum(len(v) for v in ssp.values()) == 80

    # Check slot feature builder and expert-ID shuffle leaves mean(slots) identical while permuting IDs
    g = torch.Generator().manual_seed(7)
    slots = torch.randn(16, 4, 8, generator=g)
    idx = torch.randint(0, 10, (16, 4), generator=g)
    resid = torch.randn(16, 8, generator=g)
    D_sp = {"fresh": {"slots": slots, "idx": idx, "resid": resid},
            "stale": {"slots": slots * 0.5, "idx": idx, "resid": resid * 0.5}}
    feats = pm._build_donor_feats(D_sp, 10, donor_norm=None, shuffle_seed=11)
    assert feats["fresh_slots"].shape == (16, 8)
    assert feats["fresh_slots_id"].shape == (16, 18)
    assert torch.equal(feats["fresh_slots_id"][:, :8], feats["fresh_slots_id_shuf"][:, :8])
    assert not torch.equal(feats["fresh_slots_id"][:, 8:], feats["fresh_slots_id_shuf"][:, 8:])

    # Check summary produces expected paired contrast keys
    nats = {
        "base": torch.full((80,), 2.0, dtype=torch.float64),
        "fresh_slots_grad": torch.full((80,), 1.9, dtype=torch.float64),
        "fresh_slots_grad_mean": torch.full((80,), 2.01, dtype=torch.float64),
        "fresh_slots_grad_wrong": torch.full((80,), 2.05, dtype=torch.float64),
        "stale_slots_grad": torch.full((80,), 2.0, dtype=torch.float64),
        "reader_only_grad": torch.full((80,), 1.98, dtype=torch.float64),
        "oracle_grad": torch.full((80,), 1.5, dtype=torch.float64),
    }
    clusters = [f"p{i // 8}" for i in range(80)]
    sm = pm._summarize_split(nats, wins, clusters, ["fresh_slots_grad", "stale_slots_grad", "reader_only_grad"])
    for key in ("fresh_slots_grad-base", "fresh_slots_grad-fresh_slots_grad_mean",
                "fresh_slots_grad-fresh_slots_grad_wrong", "fresh_slots_grad-stale_slots_grad",
                "fresh_slots_grad-reader_only_grad", "oracle_grad-base"):
        assert key in sm["diffs_all"]
        assert sm["diffs_all"][key]["diff"] < 0


def test_eval_mid_multi_injections_matches_simultaneous_uncached_hooks():
    """Simultaneous multi-layer injection (L1 + L3 together, plus single-layer subsets) must match
    naive uncached full-prefix runs with simultaneous PyTorch forward hooks to < 1e-6."""
    stack = _tiny_nemotron5(9)
    m = stack.lm
    g = torch.Generator().manual_seed(10)
    rows = [
        torch.randint(1, 97, (17,), generator=g).tolist(),
        torch.randint(1, 97, (13,), generator=g).tolist(),
    ]
    pos = [[2, 7, 13], [4, 10]]
    tgts = [[rows[i][t + 1] for t in pos[i]] for i in range(2)]
    N = sum(len(p) for p in pos)
    d1 = torch.randn(N, 32, generator=g, dtype=torch.float64) * 0.35
    d3 = torch.randn(N, 32, generator=g, dtype=torch.float64) * 0.35
    conds = {"l1_only": {1: d1}, "l3_only": {3: d3}, "both": {1: d1, 3: d3}}
    got = midprobe.eval_mid_multi_injections(stack, rows, pos, tgts, [1, 3], conds, pad=0, batch_windows=2, cond_batch=4)
    assert set(got) == {"base", "l1_only", "l3_only", "both"}

    idx = 0
    for r, ps, ts in zip(rows, pos, tgts):
        for t, tgt in zip(ps, ts):
            ids = torch.tensor([r[:t + 1]], dtype=torch.long)
            for name in ("base", "l1_only", "l3_only", "both"):
                hooks = []
                if name != "base":
                    for ell, dtens in conds[name].items():
                        dv = dtens[idx]
                        def mk(dv=dv):
                            def hk(_mod, _inp, out):
                                o = out.clone()
                                o[0, t] = o[0, t] + dv
                                return o
                            return hk
                        hooks.append(m.model.layers[ell].register_forward_hook(mk()))
                with torch.no_grad():
                    logits = m(ids, use_cache=False).logits[0, -1].double()
                for h in hooks:
                    h.remove()
                want = float(F.cross_entropy(logits, torch.tensor(tgt)))
                assert abs(float(got[name][idx]) - want) < 1e-6, (name, idx, float(got[name][idx]), want)
            idx += 1


def test_collect_donor_multi_routed_only_and_cum_moe_sum():
    """collect_donor_multi captures exact routed-only moe_sum (excluding shared expert on Nemotron),
    unweighted slots_mean, cum_moe_sum across all MoE layers, resid, and resid_norm."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    # 1) Tiny Qwen3-MoE (3 MoE layers, no shared expert)
    torch.manual_seed(12)
    qcfg = Qwen3MoeConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True,
        max_position_embeddings=64,
    )
    qm = Qwen3MoeForCausalLM(qcfg).double().eval()
    for b in install_recording(qm).values():
        b.grouped = True
    qstack = HFStack(qm)
    g = torch.Generator().manual_seed(13)
    rows = [torch.randint(1, 97, (L,), generator=g).tolist() for L in (9, 5, 12, 7)]
    got = midprobe.collect_donor_multi(qstack, rows, [0, 2], pad=0, batch=2, store_dtype=torch.float64)

    # Verify each prefix alone against manual forward
    for i, r in enumerate(rows):
        ids = torch.tensor([r], dtype=torch.long)
        moe_outs = {}
        hooks = []
        for li in range(3):
            qstack.moe[li].record = True
            def mk(li=li):
                def hk(_m, _inp, out):
                    moe_outs[li] = out[0, -1].detach().clone()
                return hk
            hooks.append(qstack.moe[li].register_forward_hook(mk()))
        with torch.no_grad():
            h, ctx = qstack.start(ids, torch.ones_like(ids, dtype=torch.bool))
            resids = {}
            slots_m = {}
            for li in range(3):
                h = qstack.block(li, h, ctx)
                resids[li] = h[0, -1].clone()
                slots_m[li] = qstack.moe[li].last_slots[0, -1].mean(0).clone()
                qstack.moe[li].record = False
            rn = qstack.final_norm(h[0, -1])
        for hk in hooks:
            hk.remove()
        assert torch.allclose(got["resid_norm"][i], rn, atol=1e-10)
        assert torch.allclose(got["layers"][0]["moe_sum"][i], moe_outs[0], atol=1e-10)
        assert torch.allclose(got["layers"][0]["cum_moe_sum"][i], moe_outs[0], atol=1e-10)
        assert torch.allclose(got["layers"][2]["moe_sum"][i], moe_outs[2], atol=1e-10)
        assert torch.allclose(got["layers"][2]["cum_moe_sum"][i], moe_outs[0] + moe_outs[1] + moe_outs[2], atol=1e-10)
        assert torch.allclose(got["layers"][2]["slots_mean"][i], slots_m[2], atol=1e-10)
        assert torch.allclose(got["layers"][2]["resid"][i], resids[2], atol=1e-10)

    # 2) Tiny Nemotron-H (shared expert MUST be excluded from moe_sum / cum_moe_sum per rule 8)
    nstack = _tiny_nemotron5(14)
    ngot = midprobe.collect_donor_multi(nstack, rows[:2], [1, 4], pad=0, batch=2, store_dtype=torch.float64)
    # Check at layer 1 that moe_sum == out - shared(inp) (strictly routed-only)
    ids0 = torch.tensor([rows[0]], dtype=torch.long)
    cap = {}
    def hk_n(mod, inp, out):
        cap["routed"] = (out[0, -1] - mod.shared(inp[0][0, -1])).detach()
    h = nstack.moe[1].register_forward_hook(hk_n)
    with torch.no_grad():
        hh, cctx = nstack.start(ids0, torch.ones_like(ids0, dtype=torch.bool))
        for li in range(2):
            hh = nstack.block(li, hh, cctx)
    h.remove()
    assert torch.allclose(ngot["layers"][1]["moe_sum"][0], cap["routed"], atol=1e-10)

    # 3) collect_donor_multi_windowed matches standalone collect_donor_multi identically for both
    #    exact-prefix (tail==0) and divergent-tail (tail>0) samples
    full_rows = [
        torch.randint(1, 97, (14,), generator=g).tolist(),
        torch.randint(1, 97, (11,), generator=g).tolist(),
    ]
    sample_pre = [
        full_rows[0][:5],                         # tail == 0
        full_rows[0][:9] + [95],                  # tail > 0 (divergent open pre-token)
        full_rows[0][:12],                        # tail == 0
        full_rows[1][:4],                         # tail == 0
        full_rows[1][:7] + [94, 93],              # tail > 0
    ]
    win_of = [0, 0, 0, 1, 1]
    ref = midprobe.collect_donor_multi(
        qstack, sample_pre, [0, 2], pad=0, batch=2, store_dtype=torch.float64, capture_pre_moe_layers=[2]
    )
    got_w = midprobe.collect_donor_multi_windowed(
        qstack, full_rows, win_of, sample_pre, [0, 2], pad=0, win_batch=2, prefix_batch=2,
        store_dtype=torch.float64, capture_pre_moe_layers=[2],
    )
    assert got_w["n_tail"] == 2 and got_w["n_total"] == 5
    assert torch.allclose(got_w["resid_norm"], ref["resid_norm"], atol=1e-10)
    for l in (0, 2):
        for k in ("moe_sum", "slots_mean", "cum_moe_sum", "resid"):
            assert torch.allclose(got_w["layers"][l][k], ref["layers"][l][k], atol=1e-10)
        assert torch.equal(got_w["layers"][l]["idx"], ref["layers"][l]["idx"])
    assert "pre_moe_in" not in got_w["layers"][0]
    assert torch.allclose(got_w["layers"][2]["pre_moe_in"], ref["layers"][2]["pre_moe_in"], atol=1e-10)


def test_collect_mid_states_only_and_fit_mid_ridge_multi_parity():
    """collect_mid_states_only matches collect_mid_states_and_grads bit-for-bit on x_l and solo_nats;
    fit_mid_ridge_multi matches fit_mid_ridge + predict_mid_ridge across multiple target layers."""
    stack = _tiny_nemotron5(15)
    g = torch.Generator().manual_seed(16)
    rows = [torch.randint(1, 97, (16,), generator=g).tolist() for _ in range(6)]
    pos = [[1, 4, 8, 12] for _ in rows]
    tgts = [[r[t + 1] for t in ps] for r, ps in zip(rows, pos)]
    layers = [0, 1, 2, 3, 4]
    ref = midprobe.collect_mid_states_and_grads(stack, rows, pos, tgts, layers, pad=0, batch_windows=3)
    got = midprobe.collect_mid_states_only(stack, rows, pos, tgts, layers, pad=0, batch_windows=3)
    assert torch.allclose(got["solo_nats"], ref["solo_nats"], atol=1e-12)
    for l in layers:
        assert torch.allclose(got["layers"][l]["x"], ref["layers"][l]["x"], atol=1e-12)

    # Parity between fit_mid_ridge_multi (eigendecomposition) and fit_mid_ridge (per-layer solve)
    h = torch.randn(40, 20, generator=g)
    y_by_l = {l: torch.randn(40, 16, generator=g) + (0.5 * (l + 1)) * h[:, :16] for l in (1, 3, 4)}
    h_tr, h_va = h[:30], h[30:]
    y_tr_by_l = {l: y[:30] for l, y in y_by_l.items()}
    y_va_by_l = {l: y[30:] for l, y in y_by_l.items()}
    lams = (0.1, 1.0, 10.0, 100.0)
    aff_m, stats_m = midprobe.fit_mid_ridge_multi(h_tr, y_tr_by_l, h_va, y_va_by_l, lambdas=lams)
    for l in y_by_l:
        mod, st = midprobe.fit_mid_ridge(h_tr, y_tr_by_l[l], h_va, y_va_by_l[l], lambdas=lams)
        assert stats_m[l]["lambda"] == st["lambda"]
        assert abs(stats_m[l]["val_mse"] - st["val_mse"]) < 1e-5
        assert abs(stats_m[l]["val_r2"] - st["val_r2"]) < 1e-5
        p_ref = midprobe.predict_mid_ridge(mod, h_va)
        W_eff, b_eff = aff_m[l]
        W_f, b_f = midprobe.fold_mid_ridge(mod)
        assert torch.allclose(W_eff, W_f, atol=1e-4)
        assert torch.allclose(b_eff, b_f, atol=1e-4)
        assert torch.allclose(h_va @ W_eff + b_eff, p_ref, atol=1e-4)


def test_qwen3_moe_reader_midprobe_and_midrouter_parity_and_causality():
    """Verify reverse-direction (Nemotron -> Qwen) support: quantized Qwen3MoeForCausalLM
    matches uncached full-prefix forward, backward gradients, multi-layer injections, and
    midrouter evaluation to < 1e-6 and passes strict prefix-honesty."""
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM
    from blammoe.pilot import midrouter

    torch.manual_seed(21)
    qcfg = Qwen3MoeConfig(
        vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        num_experts=6, num_experts_per_tok=2, decoder_sparse_step=1, norm_topk_prob=True,
        max_position_embeddings=64,
    )
    qm = Qwen3MoeForCausalLM(qcfg).double().eval()
    for b in install_recording(qm).values():
        b.quantize(16)
        b.grouped = True
    qstack = HFStack(qm)

    g = torch.Generator().manual_seed(22)
    rows = [
        torch.randint(1, 97, (17,), generator=g).tolist(),
        torch.randint(1, 97, (12,), generator=g).tolist(),
    ]
    pos = [[0, 4, 9, 14], [2, 8]]
    tgts = [[rows[i][t + 1] for t in pos[i]] for i in range(2)]
    layers = [1, 2]

    got = midprobe.collect_mid_states_and_grads(qstack, rows, pos, tgts, layers, pad=0, batch_windows=2)
    assert torch.allclose(got["solo_nats"], got["step_nats"], atol=1e-6)

    idx = 0
    for r, ps, ts in zip(rows, pos, tgts):
        for t, tgt in zip(ps, ts):
            ids = torch.tensor([r[:t + 1]], dtype=torch.long)
            cap_x, cap_d, hooks = {}, {}, []
            for l in layers:
                def mk(li=l):
                    def hk(_m, _i, out):
                        cap_x[li] = out[0, t].detach().clone()
                        d = torch.zeros_like(out[:, t:t + 1], requires_grad=True)
                        cap_d[li] = d
                        o = out.clone()
                        o[:, t:t + 1] = o[:, t:t + 1] + d
                        return o
                    return hk
                hooks.append(qm.model.layers[l].register_forward_hook(mk()))
            logits = qm(ids, use_cache=False).logits[0, -1]
            loss = F.cross_entropy(logits, torch.tensor(tgt))
            rgs = torch.autograd.grad(loss, [cap_d[l] for l in layers])
            for hk in hooks:
                hk.remove()
            assert abs(float(got["solo_nats"][idx]) - float(loss.detach())) < 1e-6
            for l, rg in zip(layers, rgs):
                assert torch.allclose(got["layers"][l]["x"][idx], cap_x[l], atol=1e-6)
                assert torch.allclose(got["layers"][l]["grad"][idx], -rg[0, 0], atol=1e-6)
            idx += 1

    # Strict prefix-honesty on qwen3_moe
    row0_alt = list(rows[0])
    for k in range(pos[0][1] + 1, len(row0_alt)):
        row0_alt[k] = 1 + (row0_alt[k] + 11) % 96
    tgts_alt = [[tgts[0][0], tgts[0][1]] + [row0_alt[t + 1] for t in pos[0][2:]], tgts[1]]
    got_alt = midprobe.collect_mid_states_and_grads(qstack, [row0_alt, rows[1]], pos, tgts_alt, layers, pad=0, batch_windows=2)
    for j in (0, 1):
        assert abs(float(got["solo_nats"][j]) - float(got_alt["solo_nats"][j])) == 0.0
        for l in layers:
            assert torch.equal(got["layers"][l]["x"][j], got_alt["layers"][l]["x"][j])
            assert torch.equal(got["layers"][l]["grad"][j], got_alt["layers"][l]["grad"][j])

    # Midrouter forward + backward parity on qwen3_moe
    N = sum(len(p) for p in pos)
    preds = {l: torch.randn(N, 2, 32, generator=g, dtype=torch.float64) for l in layers}
    torch.manual_seed(23)
    rtr = midrouter.MultiLayerMidRouter(layers, 32, n_slots=2, geom_only=False, d_proj=8, d_hidden=8, null_bias_init=0.4)
    for l in layers:
        with torch.no_grad():
            rtr.routers[str(l)].slot_geom[-1].weight.normal_(0, 0.25)
            rtr.routers[str(l)].gate_geom[-1].weight.normal_(0, 0.25)
    nats, _ = midrouter.eval_mid_routers(qstack, {"r": rtr}, rows, pos, tgts, layers, {"r": preds}, pad=0, batch_windows=2)
    # Check one position against naive hook
    ids = torch.tensor([rows[0][:pos[0][2] + 1]], dtype=torch.long)
    hooks = []
    for ell in layers:
        p_cur = preds[ell][2:3]
        def mk(ell=ell, p_cur=p_cur):
            def hk(_m, _i, out):
                o = out.clone()
                ho, _ = rtr.step_layer(ell, o[:, pos[0][2]], p_cur)
                o[:, pos[0][2]] = ho
                return o
            return hk
        hooks.append(qm.model.layers[ell].register_forward_hook(mk()))
    with torch.no_grad():
        lo = qm(ids, use_cache=False).logits[0, -1].double()
    for hk in hooks:
        hk.remove()
    assert abs(float(nats["r"][2]) - float(F.cross_entropy(lo, torch.tensor(tgts[0][2])))) < 1e-6



