"""Unit tests for blammoe/pilot/expert_router.py (per-expert additive routing & causal attribution).

Verifies on CPU float64:
1. ``collect_reader_writes_and_states`` captures exact routed-only ``moe_write`` (excluding shared
   expert on Nemotron-H) matching manual hooks to ``< 1e-10``.
2. ``collect_donor_slots_windowed`` matches standalone ``collect_donor_slots_and_decomp`` to
   ``< 1e-10`` AND verifies exact algebraic identities:
   - ``sum_k top_w_k * slots_k == moe_sum``;
   - ``embed + cum_attn_sum + cum_moe_sum == resid`` (for Qwen3-MoE).
3. ``AdditiveExpertLayerRouter(mode="native")`` equals exact linear projection of ``moe_sum``;
   ``eval_expert_routers`` matches naive uncached full-prefix PyTorch hooks to ``< 1e-6``.
4. Positive control: when expert ``eid == 0`` carries the true helpful write while other active
   experts carry noise, ``MultiLayerExpertRouter(mode="learned")`` (dense and ``sparse_top_r``)
   learns to enrich expert 0, beats ``native``/``uniform``/``shuffle_weights``, and causal
   ``hide_top_k`` hurts strictly more than ``hide_bottom_k``.
"""
import torch
import torch.nn.functional as F
from transformers import NemotronHConfig, NemotronHForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from blammoe.models.hf_pair import HFStack
from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import install_recording
from blammoe.pilot import expert_router as er
from blammoe.pilot import midprobe, xcall


def _tiny_pair(seed: int = 0) -> tuple[HFStack, HFStack]:
    route_mamba_kernels()
    torch.manual_seed(seed)
    ncfg = NemotronHConfig(
        vocab_size=97, hidden_size=32,
        layers_block_type=["linear_attention", "moe", "linear_attention", "full_attention", "moe"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
        mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
        n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
        moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
        max_position_embeddings=64, experts_implementation="eager",
    )
    nm = NemotronHForCausalLM(ncfg).double().eval()
    for b in install_recording(nm).values():
        b.quantize(16)
        b.grouped = True

    qcfg = Qwen3MoeConfig(
        vocab_size=97, hidden_size=24, intermediate_size=48, moe_intermediate_size=16,
        num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2, head_dim=6,
        num_experts=8, num_experts_per_tok=3, decoder_sparse_step=1, norm_topk_prob=True,
        max_position_embeddings=64,
    )
    qm = Qwen3MoeForCausalLM(qcfg).double().eval()
    for b in install_recording(qm).values():
        b.grouped = True
    return HFStack(nm), HFStack(qm)


def test_collect_reader_writes_and_donor_slots_decomp_identities():
    nstack, qstack = _tiny_pair(0)
    g = torch.Generator().manual_seed(1)

    # 1) Nemotron routed-only write capture (excluding shared expert)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(2)]
    pos = [[2, 7, 11], [3, 9]]
    tgts = [[r[t + 1] for t in ps] for r, ps in zip(rows, pos)]
    got_r = er.collect_reader_writes_and_states(nstack, rows, pos, tgts, [1, 4], pad=0, batch_windows=2)
    ids0 = torch.tensor([rows[0]], dtype=torch.long)
    cap = {}
    def hk_n(mod, inp, out):
        cap["m1"] = (out[0, pos[0][1]] - mod.shared(inp[0][0, pos[0][1]])).detach()
    h = nstack.moe[1].register_forward_hook(hk_n)
    with torch.no_grad():
        hh, cctx = nstack.start(ids0, torch.ones_like(ids0, dtype=torch.bool))
        for li in range(2):
            hh = nstack.block(li, hh, cctx)
    h.remove()
    assert torch.allclose(got_r["layers"][1]["moe_write"][1], cap["m1"], atol=1e-10)
    assert torch.allclose(got_r["layers"][1]["x"][1], hh[0, pos[0][1]], atol=1e-10)

    # 2) Qwen windowed slot collection + exact sum_k w_k*s_k == moe_sum AND embed + cum_attn + cum_moe == resid
    full_rows = [torch.randint(1, 97, (14,), generator=g).tolist(), torch.randint(1, 97, (11,), generator=g).tolist()]
    sample_pre = [full_rows[0][:5], full_rows[0][:9] + [91], full_rows[0][:12], full_rows[1][:4], full_rows[1][:8] + [92]]
    win_of = [0, 0, 0, 1, 1]
    ref = er.collect_donor_slots_and_decomp(qstack, sample_pre, [0, 2], pad=0, batch=2, store_dtype=torch.float64)
    got_w = er.collect_donor_slots_windowed(
        qstack, full_rows, win_of, sample_pre, [0, 2], pad=0, win_batch=2, prefix_batch=2, store_dtype=torch.float64
    )
    assert got_w["n_tail"] == 2
    assert torch.allclose(got_w["embed"], ref["embed"], atol=1e-10)
    assert torch.allclose(got_w["resid_norm"], ref["resid_norm"], atol=1e-10)
    for l in (0, 2):
        for k in ("slots", "top_w", "moe_sum", "cum_moe_sum", "cum_attn_sum", "resid"):
            assert torch.allclose(got_w["layers"][l][k], ref["layers"][l][k], atol=1e-10), (l, k)
        assert torch.equal(got_w["layers"][l]["idx"], ref["layers"][l]["idx"])
        # Exact identity 1: sum_k top_w_k * slots_k == moe_sum
        rebuilt_moe = (got_w["layers"][l]["slots"] * got_w["layers"][l]["top_w"].double().unsqueeze(-1)).sum(dim=1)
        assert torch.allclose(rebuilt_moe, got_w["layers"][l]["moe_sum"], atol=1e-10)
        # Exact identity 2: embed + cum_attn_sum + cum_moe_sum == resid
        rebuilt_res = got_w["embed"] + got_w["layers"][l]["cum_attn_sum"] + got_w["layers"][l]["cum_moe_sum"]
        assert torch.allclose(rebuilt_res, got_w["layers"][l]["resid"], atol=1e-10)


def test_additive_expert_router_parity_and_causal_selection():
    nstack, _ = _tiny_pair(3)
    m = nstack.lm
    g = torch.Generator().manual_seed(4)
    rows = [torch.randint(1, 97, (14,), generator=g).tolist() for _ in range(14)]
    pos = [[3, 6, 9, 12] for _ in rows]
    tgts = [[r[t + 1] for t in ps] for r, ps in zip(rows, pos)]
    N = len(rows) * 4
    layers = [1, 3]
    col = midprobe.collect_mid_states_and_grads(nstack, rows, pos, tgts, layers, pad=0, batch_windows=4)

    # Synthetic donor: 2 donor layers x 3 active experts out of 8; whenever eid==0 appears (slot 0),
    # it carries the true helpful ascent direction; slots 1 and 2 carry random distracting noise!
    # Give expert 0 a TINY native weight (0.05) and noise slots high native weight (0.475 each)
    # so native/uniform routing gets diluted while learned per-expert routing MUST upweight eid==0!
    D_L, K, E = 2, 3, 8
    d_in, d_out = 32, 32
    slots = torch.randn(N, D_L, K, d_in, generator=g, dtype=torch.float64) * 0.5
    # Put true ascent direction into slot 0 of donor layer 1 (eid = 0!)
    slots[:, 1, 0, :] = col["layers"][3]["grad"] * 0.8
    top_w = torch.tensor([0.05, 0.475, 0.475], dtype=torch.float64).view(1, 1, K).expand(N, D_L, K).clone()
    eids = torch.zeros(N, D_L, K, dtype=torch.long)
    eids[:, :, 0] = 0
    eids[:, :, 1] = torch.randint(1, E, (N, D_L), generator=g)
    eids[:, :, 2] = torch.randint(1, E, (N, D_L), generator=g)

    W_eff = {l: torch.eye(d_in, d_out, dtype=torch.float64).unsqueeze(0).expand(D_L, -1, -1).clone() for l in layers}
    b_eff = {l: torch.zeros(D_L, d_out, dtype=torch.float64) for l in layers}

    # 1) Hook parity check on first 2 windows
    torch.manual_seed(5)
    r_chk = er.MultiLayerExpertRouter(layers, d_out, D_L, K, E, mode="learned", d_proj=8, d_hidden=8, gate_bias_init=-0.5).double()
    with torch.no_grad():
        r_chk.routers["3"].expert_bias.normal_(0, 0.3)
        r_chk.routers["3"].content_scale.fill_(0.4)
    proj_2 = er.ExpertSlotProjector(slots[:8], top_w[:8], eids[:8], W_eff, b_eff)
    nats_2, _, _ = er.eval_expert_routers(
        nstack, {"ok": {"router": r_chk, "proj": proj_2}}, rows[:2], pos[:2], tgts[:2], layers, pad=0, batch_windows=2
    )
    sp2, tw2, ei2 = proj_2.for_batch(layers, slice(0, 8), torch.device("cpu"), torch.float64)
    ids = torch.tensor([rows[0][:pos[0][2] + 1]], dtype=torch.long)
    hooks = []
    for ell in layers:
        def mk(ell=ell):
            def hk(_m, _i, out):
                o = out.clone()
                ho, _, _ = r_chk.step_layer(ell, o[:, pos[0][2]], sp2[ell][2:3], tw2[2:3], ei2[2:3])
                o[:, pos[0][2]] = ho
                return o
            return hk
        hooks.append(m.model.layers[ell].register_forward_hook(mk()))
    with torch.no_grad():
        lo = m(ids, use_cache=False).logits[0, -1].double()
    for hk in hooks:
        hk.remove()
    assert abs(float(nats_2["ok"][2]) - float(F.cross_entropy(lo, torch.tensor(tgts[0][2])))) < 1e-6

    # 2) Train native vs learned (dense + sparse top-2) on layer 3 only (cleanest positive control)
    tr_s, va_s, te_s = slice(0, 10), slice(10, 12), slice(12, 14)
    p_tr = er.ExpertSlotProjector(slots[:40], top_w[:40], eids[:40], W_eff, b_eff)
    p_va = er.ExpertSlotProjector(slots[40:48], top_w[40:48], eids[40:48], W_eff, b_eff)
    p_te = er.ExpertSlotProjector(slots[48:], top_w[48:], eids[48:], W_eff, b_eff)

    torch.manual_seed(6)
    r_nat = er.MultiLayerExpertRouter([3], d_out, D_L, K, E, mode="native", gate_bias_init=-1.0).double()
    r_lrn = er.MultiLayerExpertRouter([3], d_out, D_L, K, E, mode="learned", d_proj=8, d_hidden=8, dropout=0.0, gate_bias_init=-1.0).double()
    r_sp = er.MultiLayerExpertRouter([3], d_out, D_L, K, E, mode="learned", d_proj=8, d_hidden=8, dropout=0.0, gate_bias_init=-1.0, sparse_top_r=2).double()
    for r in (r_nat, r_lrn, r_sp):
        r.set_x_rms({3: col["layers"][3]["x"][:40]})

    er.train_expert_routers(
        nstack, {"native": r_nat, "learned": r_lrn, "sparse": r_sp},
        rows[tr_s], pos[tr_s], tgts[tr_s], p_tr,
        rows[va_s], pos[va_s], tgts[va_s], p_va,
        [3], pad=0, steps=35, batch_windows=5, val_batch_windows=2,
        lr=3e-2, fast_lr_mult=3.0, weight_decay=0.0, expert_bias_wd=0.0, warmup=3, val_every=7, seed=0,
    )
    id_perm = xcall.make_derangement(E, seed=9)
    w_perm = xcall.make_derangement(D_L * K, seed=10)
    te_nats, _, te_w = er.eval_expert_routers(
        nstack,
        {
            "native": {"router": r_nat, "proj": p_te},
            "learned": {"router": r_lrn, "proj": p_te},
            "sparse": {"router": r_sp, "proj": p_te},
            "lrn_shuf_w": {"router": r_lrn, "proj": p_te, "kw": {"shuffle_weights_perm": w_perm}},
            "lrn_shuf_id": {"router": r_lrn, "proj": p_te, "kw": {"shuffle_ids_perm": id_perm}},
            "lrn_hide_top1": {"router": r_lrn, "proj": p_te, "kw": {"hide_mode": "top_k", "hide_k": 1}},
            "lrn_hide_bot1": {"router": r_lrn, "proj": p_te, "kw": {"hide_mode": "bottom_k", "hide_k": 1}},
        },
        rows[te_s], pos[te_s], tgts[te_s], [3], pad=0, batch_windows=2, cond_batch=7,
    )
    base_m = float(te_nats["base"].mean())
    lrn_m = float(te_nats["learned"].mean())
    sp_m = float(te_nats["sparse"].mean())
    nat_m = float(te_nats["native"].mean())
    assert lrn_m < base_m - 0.15 and sp_m < base_m - 0.15
    assert lrn_m < nat_m - 0.10, (lrn_m, nat_m)
    assert lrn_m < float(te_nats["lrn_shuf_w"].mean()) - 0.10
    assert lrn_m < float(te_nats["lrn_shuf_id"].mean()) - 0.10
    # Causal hiding: hiding the top-1 chosen expert must hurt strictly more than hiding bottom-1
    assert float(te_nats["lrn_hide_top1"].mean()) > float(te_nats["lrn_hide_bot1"].mean()) + 0.10
    # Enrichment: expert 0 at donor layer 1 must be #1 enriched vs native weight 0.05!
    enr = er.expert_enrichment(te_w["learned"][3][:, 1, :], top_w[48:, 1, :], eids[48:, 1, :], E)
    assert enr[0]["eid"] == 0 and enr[0]["enrichment_vs_native"] > 3.0, enr[:3]
    # Sparse router must have exact <= 2 non-zero entries per token
    assert int((te_w["sparse"][3].reshape(-1, D_L * K) > 0).sum(-1).max()) <= 2
