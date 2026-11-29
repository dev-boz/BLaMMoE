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

