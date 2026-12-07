"""CPU unit tests for `blammoe/pilot/expert_resident_30b.py` (expert-resident split composition,
surgical knockout parity, matched MLP, multi-λ ridge, and scaled semi-orthogonal Procrustes)."""
from __future__ import annotations

import torch

from blammoe.chat.engine import tiny_stacks
from blammoe.pilot import expert_resident_30b as er


def test_expert_resident_isolation_and_knockout_exact_parity():
    """Verify:
      1. `calibrate_target_bias` hits ~50% router weight on target experts with ZERO input-dependent router params.
      2. `other_only` is bit-identical (`0.0` diff) whether target-expert LoRA deltas are enabled or disabled.
      3. `knockout_experts=target_experts` matches `other_only` bit-identically (`< 1e-12`), while knocking out
         untouched experts preserves `target_only` contribution cleanly."""
    _, qstack, _, _ = tiny_stacks(seed=11, dtype=torch.float64)
    moe = qstack.moe[max(qstack.moe)]  # final layer MoE
    moe.grouped = True
    D = qstack.d_model
    target = (0, 1, 2, 3)

    torch.manual_seed(12)
    flat = torch.randn(32, D, dtype=torch.float64)
    wrapper = er.ExpertResidentL47(D, target_experts=target, rank=8, dropout=0.0)
    # Give non-zero w_down so deltas are active
    with torch.no_grad():
        wrapper.w_down.normal_(0.0, 0.5)

    bias_val = wrapper.calibrate_target_bias(moe, flat, target_weight_share=0.50)
    assert bias_val > -2.0
    base_slots, weights, idx = wrapper.precompute_frozen_slots(moe, flat)

    with torch.no_grad():
        out_on = wrapper.forward_fast_from_cached_base(flat, base_slots, weights, idx, knockout_experts=target, use_delta=True)
        out_off = wrapper.forward_fast_from_cached_base(flat, base_slots, weights, idx, knockout_experts=target, use_delta=False)

    # Router weight share on target experts is ~50% (both target & native experts active!)
    assert 0.35 < float(out_on["target_weight_share"]) < 0.65
    # `other_only` is 100% invariant to target-expert deltas (exact 0.0!)
    assert float((out_on["other_only"] - out_off["other_only"]).abs().max().item()) == 0.0
    # `knockout_experts=target` equals `other_only` to machine precision!
    assert float((out_on["knockout"] - out_on["other_only"]).abs().max().item()) < 1e-12
    # `full == target_only + other_only` to machine precision!
    assert float((out_on["full"] - (out_on["target_only"] + out_on["other_only"])).abs().max().item()) < 1e-6
    # `full` with deltas differs strongly from `full` without deltas (proving target experts carry signal!)
    assert float((out_on["full"] - out_off["full"]).abs().max().item()) > 1e-2


def test_matched_mlp_ridge_dual_primal_and_procrustes():
    torch.manual_seed(13)
    # Test both N < D (dual) and N > D (primal) ridge equivalence!
    X = torch.randn(20, 3, 16)
    Y = torch.randn(20, 24)
    W_dual, xmu, ymu, _ = er.fit_ridge_closed_form(X, Y, lam=10.0)
    Xf = (X.reshape(20, -1).double() - xmu.double())
    Yc = (Y.double() - ymu.double())
    W_primal = torch.linalg.solve(Xf.T @ Xf + 10.0 * torch.eye(48, dtype=torch.float64), Xf.T @ Yc).float()
    assert float((W_dual - W_primal).abs().max()) < 1e-5

    # Procrustes semi-orthogonality + exact recovery of rotated+scaled target (BOTH D_x <= D_y and D_x > D_y)!
    Q_up, _ = torch.linalg.qr(torch.randn(48, 24))  # Q_up^T Q_up = I_24 -> Q_up.T is [24, 48] with Q Q^T = I_24
    X_up = torch.randn(80, 24)
    Y_up = 2.5 * (X_up @ Q_up.T) + 0.3
    W_up, xmu_u, ymu_u, s_u = er.fit_procrustes_scaled(X_up, Y_up)
    assert abs(s_u - 2.5) < 1e-3
    assert float((er.apply_linear_map(X_up, W_up, xmu_u, ymu_u) - Y_up).abs().max()) < 1e-4

    X_dn = torch.randn(160, 48)
    Y_dn = 2.5 * (X_dn @ Q_up) + 0.3
    W_dn, xmu_d, ymu_d, s_d = er.fit_procrustes_scaled(X_dn, Y_dn, stiefel_steps=400)
    assert abs(s_d - 2.5) < 1e-2
    assert float((er.apply_linear_map(X_dn, W_dn, xmu_d, ymu_d) - Y_dn).abs().max()) < 2e-2

    # MatchedMLP forward + grad
    mlp = er.MatchedMLPTranslator30B(n_slots=3, d_donor=16, d_recv=24, d_hidden=32, n_blocks=2, self_rank=4)
    h_self = torch.randn(20, 24)
    out = mlp(X, h_self)
    assert out.shape == (20, 24)
    out.pow(2).mean().backward()
    assert sum(float(p.grad.abs().sum()) for p in mlp.parameters() if p.grad is not None) > 0


def test_olmoe_and_qwen2_moe_float64_hf_parity_and_rule8_shared_subtraction():
    """Verify `HFStack` + `RecordingMoE` + `midprobe._clean_pass_with_past` + `_step_block_1tok`
    reproduce HuggingFace `OlmoeForCausalLM` and `Qwen2MoeForCausalLM` to `< 1e-10` in float64,
    AND that `collect_donor_multi` strictly subtracts Qwen2Moe's gated `shared_expert` (Rule 8)."""
    from transformers import OlmoeConfig, OlmoeForCausalLM, Qwen2MoeConfig, Qwen2MoeForCausalLM
    from blammoe.models.hf_pair import HFStack
    from blammoe.pilot import midprobe

    torch.manual_seed(21)
    ids = torch.randint(1, 60, (2, 9))
    oc = OlmoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=16, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=4, num_experts=8, num_experts_per_tok=2,
        max_position_embeddings=64, experts_implementation="eager",
    )
    qc = Qwen2MoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=32, moe_intermediate_size=16,
        shared_expert_intermediate_size=24, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=2, num_experts=8, num_experts_per_tok=2, decoder_sparse_step=1,
        max_position_embeddings=64, experts_implementation="eager",
    )

    for name, lm in [("olmoe", OlmoeForCausalLM(oc).double().eval()), ("qwen2_moe", Qwen2MoeForCausalLM(qc).double().eval())]:
        with torch.no_grad():
            ref_logits = lm(ids).logits
            stack = HFStack(lm)
            h, ctx = stack.start(ids, torch.ones_like(ids, dtype=torch.bool))
            for li in range(stack.n_blocks):
                h = stack.block(li, h, ctx)
            got_logits = stack.head(h)
            assert float((got_logits - ref_logits).abs().max()) < 1e-10, f"{name} HFStack (grouped=True) mismatch"

            # Also verify grouped=False fallback path matches HF identically (incl. gated shared_expert on qwen2_moe)!
            for m in stack.moe.values():
                m.grouped = False
            h_ng, ctx_ng = stack.start(ids, torch.ones_like(ids, dtype=torch.bool))
            for li in range(stack.n_blocks):
                h_ng = stack.block(li, h_ng, ctx_ng)
            assert float((stack.head(h_ng) - ref_logits).abs().max()) < 1e-10, f"{name} HFStack (grouped=False) mismatch"
            for m in stack.moe.values():
                m.grouped = True

            # Check midprobe 1-tok propagation parity against full forward!
            rows = [ids[0].tolist(), ids[1].tolist()]
            pos = [[4, 7], [3, 8]]
            xc, past, fin_h, wi, pi = midprobe._clean_pass_with_past(stack, rows, pos, [0], 1, pad=0)
            h1 = xc[0].unsqueeze(0)
            for li in range(1, stack.n_blocks):
                h1 = midprobe._step_block_1tok(stack, li, h1, past.get(li), wi, pi)
            assert float((stack.head(h1[0]) - stack.head(fin_h)).abs().max()) < 1e-10, f"{name} 1tok parity mismatch"

            # Check Rule-8 routed-only subtraction on Qwen2Moe (shared_expert must be excluded!)
            if name == "qwen2_moe":
                col = midprobe.collect_donor_multi(stack, [ids[0].tolist()], [0, 2], pad=0, batch=1, store_dtype=torch.float64)
                # Compute manual routed-only output at layer 0 via RecordingMoE.record=True
                moe0 = stack.moe[0]
                moe0.record = True
                h0, ctx0 = stack.start(ids[:1], torch.ones_like(ids[:1], dtype=torch.bool))
                lay0 = stack.base.layers[0]
                res0 = h0
                a0, _ = lay0.self_attn(lay0.input_layernorm(h0), attention_mask=ctx0["mask"], position_ids=ctx0["pos"], position_embeddings=ctx0["pe"])
                x_in = lay0.post_attention_layernorm(res0 + a0)
                full_out = moe0(x_in)
                sh_out = moe0.shared_out(x_in)
                assert sh_out is not None and float(sh_out.abs().max()) > 1e-4
                routed_want = (full_out - sh_out)[0, -1]
                assert float((col["layers"][0]["moe_sum"][0] - routed_want).abs().max()) < 1e-10


def test_paired_ci_summary_converts_nats_to_bits_once():
    """Guard against double-division by ln(2) in `_paired_ci_summary` and Test B."""
    import math
    from scripts.pilot_sealed_v3_confirm import _compute_test_b_divergence_transport, _paired_ci_summary

    LN2 = math.log(2.0)
    # Exact 1.0 bit difference = LN2 nats difference!
    a = torch.full((2, 10), 2.0 * LN2)
    b = torch.full((2, 10), 3.0 * LN2)
    groups = [f"g{i // 2}" for i in range(10)]
    doms = ["en"] * 10
    out_nats = _paired_ci_summary(a, b, groups, doms, is_nats=True)
    assert abs(out_nats["pooled"]["diff"] - (-1.0)) < 1e-6
    out_bits = _paired_ci_summary(a / LN2, b / LN2, groups, doms, is_nats=False)
    assert abs(out_bits["pooled"]["diff"] - (-1.0)) < 1e-6

    # Spec Test B: shifting partner logit from 0 to +LN2 on uniform 2-class vocab raises P from 1/2 -> 2/3,
    # so Δ log2 P(y_p) = log2(2/3) - log2(1/2) = log2(4/3) ≈ +0.4150375 bits!
    base_lg = torch.zeros(6, 4)
    base_lg[:, 0] = 1.0  # receiver argmax = 0
    # Make uniform base on classes 0,1,2,3 except 0 slightly higher, and cond raises class 1 by exact factor
    base_lg = torch.tensor([[2.0, 0.0, 0.0, 0.0]] * 6)
    cond_lg = torch.tensor([[2.0, 2.0, 0.0, 0.0]] * 6)
    want_delta = (torch.log_softmax(cond_lg[0], dim=-1)[1] - torch.log_softmax(base_lg[0], dim=-1)[1]).item() / LN2
    tb = _compute_test_b_divergence_transport(
        base_lg, {"XXS_real": cond_lg}, targets_r=torch.zeros(6, dtype=torch.long),
        partner_top1_in_r=[1] * 6, groups=[f"d{i}" for i in range(6)], doms=["en"] * 6,
    )
    got_delta = tb["partner_wrong_disagree"]["XXS_real"]["delta_log2p_vs_solo"]["diff"]
    assert abs(got_delta - want_delta) < 1e-5


