"""Experiment 1 (Post-Gauntlet Hardening):
  PART A: True Expert-Resident Split Composition on 30B↔30B (w=42) — Closes Rule-8 C1/C2 Permanently!
    - ZERO dense residual adapters (`MoELoRAAdapter`) anywhere in Donor A (Qwen3-30B).
    - Private codename table lives EXCLUSIVELY inside 4 routed experts `e ∈ (0, 1, 2, 3)` of Qwen3's
      FINAL layer `L47` (weighted by Qwen3's native top-8 softmax router with a single fixed
      input-independent scalar bias calibrated for ~50% weight share; ZERO learned router weights).
    - All 48 attention layers (`L0..L47`), all 47 earlier MoE layers (`L0..L46`), and all 124 other
      routed experts (`e ∈ 4..127`) at `L47` are 100% frozen untouched Qwen3-30B!
    - Evaluates on `UNSEEN_B` (24 unseen bridges, 384 queries, chance 3.85%, 24-bridge cluster CIs):
      1. `FullRoutedMoE` (blind to which 4 of 640 routed experts hold `G_Q`): val-tuned WP4 Ridge,
         Semi-Orthogonal Procrustes + scale, 3-seed `MatchedMLP` (5.62M), 3-seed `LatentTF_L` (5.58M).
      2. **Causal Expert Knockouts** on the EXACT trained `FullRoutedMoE` bridges:
         - `Knockout_Target4` (zero ONLY `e ∈ {0,1,2,3}` at `L47`) -> must collapse to chance (~3.85%)!
         - `Knockout_Top4Other` (zero the 4 MOST-ACTIVE untouched experts in `{4..127}` at `L47`) -> stays intact!
      3. **Clean Negative Channels** (trained fresh with the same pipeline):
         - `Other124Only` (only untouched experts `{4..127}`), `AttnOnly` (`L40..47`), `Pre_L47_MoE` (`L40..46`),
           and strict-derangement `WrongDonor` -> ALL must sit at chance (~3.85%)!
      4. `Target4Only` (oracle upper bound of the 4 knowledge-bearing experts alone).

  PART B: 5-World Val-Tuned Ridge λ Sweep + Semi-Orthogonal Procrustes + Capacity-Matched MLP
    - Closes Opus M1 & Sonnet 5.5 across ALL 5 cached worlds (`w42, 101, 202, 303, 404`) on
      `cum_routed_only`, sweeping `λ ∈ {1e1, 3e1, ..., 1e6}` selected strictly on `b_val` (both
      `val_mse` and `val_ce_cal` criteria), comparing apples-to-apples against `LatentTF_L` (5.58M)
      and capacity-matched `MatchedMLP` (5.62M, 3 seeds per world).

Usage (STRICTLY on x4 GPU 0 ONLY):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_expert_resident_30b.py configs/pilot_qn.yaml --out-dir results/expert_resident_30b
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import expert_resident_30b as er, midprobe, split_compose_30b as sc30
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id
from blammoe.toy.compose import fit_val_temperature
from scripts.pilot_probe import hf_id_of
from scripts.pilot_split30b_rule8_decomp import _bridge_cluster_bootstrap
from scripts.pilot_split_compose_30b import (
    NEMO_HUB,
    NEMO_UPPER_MOE,
    _linear_probe_b12,
    _paired_t,
    _step_nemo_upper,
)

LN2 = math.log(2.0)
TARGET_EXPERTS = (0, 1, 2, 3)
SLOT_LAYERS_5 = (40, 42, 44, 46, 47)
LAMBDA_GRID = [1e1, 3e1, 1e2, 3e2, 1e3, 3e3, 1e4, 3e4, 1e5, 3e5, 1e6]


@torch.no_grad()
def _eval_nemo_logits(
    stack_n: HFStack,
    h_in: torch.Tensor,
    sp_cache: dict[str, Any],
    ans_t_n: torch.Tensor,
    dev: torch.device,
) -> torch.Tensor:
    N = len(h_in)
    outs = []
    for i0 in range(0, N, 128):
        ix = torch.arange(i0, min(N, i0 + 128))
        spast = {li: {k: v[ix].to(dev) for k, v in pd.items()} for li, pd in sp_cache["past"].items()}
        hf = _step_nemo_upper(
            stack_n,
            h_in[i0 : i0 + 128].to(device=dev, dtype=torch.bfloat16),
            spast,
            torch.arange(len(ix), device=dev),
            sp_cache["pi"][ix].to(dev),
            NEMO_HUB,
        )
        outs.append(stack_n.head(hf).float()[:, ans_t_n])
    return torch.cat(outs, 0)


def _score_h42_on_nemo(
    stack_n: HFStack,
    h42_val: torch.Tensor,
    h42_unseen: torch.Tensor,
    rcache: dict[str, dict],
    ans_t_n: torch.Tensor,
    unseen_bridges: list[int],
    dev: torch.device,
) -> dict[str, Any]:
    """Evaluate predicted Nemotron `L42` states through frozen Nemotron `L43..L51` + `lora_b`."""
    lg_v = _eval_nemo_logits(stack_n, h42_val, rcache["val"], ans_t_n, dev)
    temp = fit_val_temperature(lg_v.cpu(), rcache["val"]["y"].cpu())
    lg_u = _eval_nemo_logits(stack_n, h42_unseen, rcache["unseen_b"], ans_t_n, dev)
    y_u = rcache["unseen_b"]["y"]
    correct_u = (lg_u.argmax(-1) == y_u).float()
    ce_cal_per_q = F.cross_entropy(lg_u / temp, y_u, reduction="none") / LN2
    acc = float(correct_u.mean().item())
    ce_raw = float(F.cross_entropy(lg_u, y_u).item() / LN2)
    ce_cal = float(ce_cal_per_q.mean().item())
    ci = _bridge_cluster_bootstrap(correct_u, ce_cal_per_q, unseen_bridges)
    val_ce_cal = float(F.cross_entropy(lg_v / temp, rcache["val"]["y"]).item() / LN2)
    val_acc = float((lg_v.argmax(-1) == rcache["val"]["y"]).float().mean().item())
    return {
        "val_temp": round(float(temp), 4),
        "val_acc": round(val_acc, 5),
        "val_ce_cal": round(val_ce_cal, 5),
        "unseen_acc": round(acc, 5),
        "unseen_acc_ci95": ci["acc_ci95"],
        "unseen_ce_cal": round(ce_cal, 5),
        "unseen_ce_cal_ci95": ci["ce_ci95"],
        "unseen_ce_raw": round(ce_raw, 5),
    }


def _train_neural_translator(
    kind: str,
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    h_self_tr: torch.Tensor,
    h_self_va: torch.Tensor,
    Y_tr: torch.Tensor,
    Y_va: torch.Tensor,
    *,
    seed: int,
    steps: int = 1000,
    bs: int = 128,
    lr: float = 1e-3,
    dev: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    """Train either `LatentTF_L` (5.58M) or `MatchedMLP` (5.62M) strictly on `b_train` MSE alignment
    (ZERO `G_B`, ZERO `b_test`), early-stopping strictly on `b_val` MSE."""
    torch.manual_seed(seed)
    K, D_d = int(X_tr.shape[1]), int(X_tr.shape[2])
    D_r = int(Y_tr.shape[1])
    if kind == "latent_tf_l":
        model: nn.Module = sc30.LatentTransformerHybrid30B(
            D_d, D_r, K, d_lat=256, n_heads=8, n_enc=3, n_dec=3, rank=96, self_rank=8, dropout=0.10
        ).to(dev)
    elif kind == "matched_mlp":
        model = er.MatchedMLPTranslator30B(
            K, D_d, D_r, d_hidden=352, n_blocks=2, self_rank=8, dropout=0.10
        ).to(dev)
    else:
        raise ValueError(kind)
    model._kind = kind

    # Standardize donor slots on `b_train` only!
    x_mu = X_tr.mean(0, keepdim=True)
    x_rms = X_tr.sub(x_mu).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
    X_tr_n = ((X_tr - x_mu) / x_rms).to(dev)
    X_va_n = ((X_va - x_mu) / x_rms).to(dev)
    hs_tr = h_self_tr.float().to(dev)
    hs_va = h_self_va.float().to(dev)
    Y_tr_d = Y_tr.float().to(dev)
    Y_va_d = Y_va.float().to(dev)
    y_var = float(Y_va_d.var().clamp_min(1e-6).item())

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    gen = torch.Generator(device=dev).manual_seed(seed + 17)
    N = X_tr_n.shape[0]
    best_val = 1e9
    best_step = 0
    best_sd = None

    for step in range(1, steps + 1):
        ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
        prog = (step - 1) / max(1, steps)
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        opt.zero_grad(set_to_none=True)
        pred = model(hs_tr[ix], X_tr_n[ix]) if kind == "latent_tf_l" else model(X_tr_n[ix], hs_tr[ix])
        loss = F.mse_loss(pred, Y_tr_d[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                p_va = model(hs_va, X_va_n) if kind == "latent_tf_l" else model(X_va_n, hs_va)
                v_mse = float(F.mse_loss(p_va, Y_va_d).item()) / y_var
            if v_mse < best_val:
                best_val = v_mse
                best_step = step
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    assert best_sd is not None
    model.load_state_dict({k: v.to(dev) for k, v in best_sd.items()})
    model.eval()
    # Attach train standardization buffers for clean inference
    model._x_mu_norm = x_mu.cpu()
    model._x_rms_norm = x_rms.cpu()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "best_step": best_step,
        "best_val_nmse": round(best_val, 5),
    }


@torch.no_grad()
def _predict_neural(model: nn.Module, X: torch.Tensor, h_self: torch.Tensor, dev: torch.device) -> torch.Tensor:
    x_mu = model._x_mu_norm.to(X.device)
    x_rms = model._x_rms_norm.to(X.device)
    Xn = ((X - x_mu) / x_rms).to(dev)
    hs = h_self.float().to(dev)
    return (model(hs, Xn) if getattr(model, "_kind", "") == "latent_tf_l" else model(Xn, hs)).detach()


def _eval_ridge_grid(
    stack_n: HFStack,
    X_tr: torch.Tensor,
    X_va: torch.Tensor,
    X_un: torch.Tensor,
    Y_tr: torch.Tensor,
    Y_va: torch.Tensor,
    rcache: dict[str, dict],
    ans_t_n: torch.Tensor,
    unseen_bridges: list[int],
    dev: torch.device,
    *,
    lambdas: Sequence[float] = LAMBDA_GRID,
) -> dict[str, Any]:
    """Sweep ridge `λ`, selecting best `λ` strictly on `b_val` by BOTH `val_mse` and `val_ce_cal`."""
    y_var = float(Y_va.float().var().clamp_min(1e-6).item())
    per_lam: dict[str, Any] = {}
    best_by_mse = None
    best_by_ce = None
    best_w_mse = None

    for lam in lambdas:
        W, x_mu, y_mu, _ = er.fit_ridge_closed_form(X_tr, Y_tr, lam=lam)
        p_va = er.apply_linear_map(X_va, W, x_mu, y_mu).to(dev)
        p_un = er.apply_linear_map(X_un, W, x_mu, y_mu).to(dev)
        v_nmse = float(F.mse_loss(p_va, Y_va.float().to(dev)).item()) / y_var
        sc = _score_h42_on_nemo(stack_n, p_va, p_un, rcache, ans_t_n, unseen_bridges, dev)
        rec = {"lam": lam, "val_nmse": round(v_nmse, 5), **sc}
        per_lam[f"{lam:g}"] = rec
        if best_by_mse is None or v_nmse < best_by_mse["val_nmse"]:
            best_by_mse = rec
            best_w_mse = (W, x_mu, y_mu)
        if best_by_ce is None or sc["val_ce_cal"] < best_by_ce["val_ce_cal"]:
            best_by_ce = rec

    return {
        "best_by_val_mse": best_by_mse,
        "best_by_val_ce_cal": best_by_ce,
        "fixed_1e4": per_lam.get("10000"),
        "grid": per_lam,
        "_best_w_mse": best_w_mse,
    }


def _run_stage_a_qwen_expert_resident(
    cfg: PilotConfig,
    world: sc30.NaturalSplitWorld30B,
    tok_q,
    pad_q: int,
    recs: dict[str, list[dict]],
    out_dir: Path,
    dev: torch.device,
) -> dict[str, Any]:
    """Train ONLY 4 routed experts `e ∈ (0,1,2,3)` inside Qwen3-30B `L47` (ZERO dense adapters,
    ZERO downstream layers, ZERO learned router params!) and extract ALL decomposed channels."""
    cache_p = out_dir / "donor_a_expert_resident_w42.pt"
    if cache_p.exists():
        print(f"[exp1/A] Loading cached expert-resident Donor A from {cache_p}", flush=True)
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    print(f"[exp1/A] Loading frozen Qwen3-30B-A3B-Base on {dev}...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev)
    stack_q = HFStack(lm_q)

    # All 576 unique entity causal prefixes "Lookup {codename};"
    prompts_ent = [world.comp_prefix(e) for e in range(world.n_ent)]
    c_tids, a_tids = [], []
    for e in range(world.n_ent):
        col, ani = world.bridge_words(int(world.f_a[e]))
        ct = tok_q.encode(" " + col, add_special_tokens=False)
        at = tok_q.encode(" " + ani, add_special_tokens=False)
        assert len(ct) == 1 and len(at) == 1
        c_tids.append(ct[0]); a_tids.append(at[0])
    ids_all, val_all, lp_all = sc30.encode_prompts_padded(prompts_ent, tok_q, pad_q, dev)
    c_all = torch.tensor(c_tids, dtype=torch.long, device=dev)
    a_all = torch.tensor(a_tids, dtype=torch.long, device=dev)
    N = len(prompts_ent)

    # Single 100% FROZEN pass through L0..L46 + L47.self_attn (capturing Pre_L47_MoE, AttnOnly, h_after_attn_47, h_in_moe_47)
    print(f"[exp1/A] Running 100% frozen Qwen3 L0..L46 + L47.self_attn on {N} codename prefixes...", flush=True)
    pre_moe_l: dict[int, list[torch.Tensor]] = {l: [] for l in (40, 42, 44, 46)}
    attn_l: dict[int, list[torch.Tensor]] = {l: [] for l in SLOT_LAYERS_5}
    h_after_attn_47_l: list[torch.Tensor] = []
    h_in_moe_47_l: list[torch.Tensor] = []

    with torch.no_grad():
        for i0 in range(0, N, 128):
            i1 = min(N, i0 + 128)
            ids_b, val_b, lp_b = ids_all[i0:i1], val_all[i0:i1], lp_all[i0:i1]
            bi = torch.arange(i1 - i0, device=dev)
            cap_moe: dict[int, torch.Tensor] = {}
            cap_attn: dict[int, torch.Tensor] = {}
            hks = []
            for l in (40, 42, 44, 46):
                def _mk_m(li):
                    def _hk(_m, _inp, out):
                        cap_moe[li] = out[bi, lp_b].detach().float()
                    return _hk
                hks.append(stack_q.moe[l].register_forward_hook(_mk_m(l)))
            for l in SLOT_LAYERS_5:
                def _mk_a(li):
                    def _hk(_m, _inp, out):
                        t_out = out[0] if isinstance(out, tuple) else out
                        cap_attn[li] = t_out[bi, lp_b].detach().float()
                    return _hk
                hks.append(stack_q.lm.model.layers[l].self_attn.register_forward_hook(_mk_a(l)))
            try:
                h, ctx = stack_q.start(ids_b, val_b)
                for li in range(47):
                    h = stack_q.block(li, h, ctx)
                # Run L47 self_attn ONLY (100% frozen untouched Qwen3!)
                lay47 = stack_q.lm.model.layers[47]
                res47 = h
                h_ln = lay47.input_layernorm(h)
                attn47_out, _ = lay47.self_attn(
                    h_ln, attention_mask=ctx["mask"], position_ids=ctx["pos"], position_embeddings=ctx["pe"]
                )
                h_after = res47 + attn47_out
                h_in_m = lay47.post_attention_layernorm(h_after)
                h_after_attn_47_l.append(h_after[bi, lp_b].detach())
                h_in_moe_47_l.append(h_in_m[bi, lp_b].detach())
                for l in (40, 42, 44, 46):
                    pre_moe_l[l].append(cap_moe[l])
                for l in SLOT_LAYERS_5:
                    attn_l[l].append(cap_attn[l])
            finally:
                for hk in hks:
                    hk.remove()

    h_after_47 = torch.cat(h_after_attn_47_l, dim=0)  # [N, 2048] bf16
    h_in_47 = torch.cat(h_in_moe_47_l, dim=0)          # [N, 2048] bf16
    pre_moe_4 = torch.stack([torch.cat(pre_moe_l[l], dim=0) for l in (40, 42, 44, 46)], dim=1)  # [N, 4, 2048]
    attn_5 = torch.stack([torch.cat(attn_l[l], dim=0) for l in SLOT_LAYERS_5], dim=1)           # [N, 5, 2048]

    # Calibrate ONE fixed input-independent scalar bias on experts (0,1,2,3) for ~50% top-8 router weight share!
    moe47 = stack_q.moe[47]
    exp_mod = er.ExpertResidentL47(stack_q.d_model, target_experts=TARGET_EXPERTS, rank=160, dropout=0.05).to(dev)
    bias_val = exp_mod.calibrate_target_bias(moe47, h_in_47, target_weight_share=0.50)
    base_slots, weights, idx = exp_mod.precompute_frozen_slots(moe47, h_in_47)

    # Find the 4 MOST-FREQUENTLY-ROUTED untouched experts in {4..127} for our fair knockout control!
    counts = torch.bincount(idx.reshape(-1), minlength=moe47.num_experts).cpu()
    for e in TARGET_EXPERTS:
        counts[e] = -1
    top4_other = tuple(int(x) for x in torch.topk(counts, 4).indices.tolist())
    t_share_0 = float(exp_mod.forward_fast_from_cached_base(h_in_47, base_slots, weights, idx, use_delta=False)["target_weight_share"].item())
    print(
        f"[exp1/A] L47 calibrated fixed scalar bias={bias_val:.4f} | target_experts={TARGET_EXPERTS} "
        f"router_weight_share={t_share_0:.4f} | control top4_other={top4_other} "
        f"(counts={[int(counts[e]) for e in top4_other]}/{N})",
        flush=True,
    )

    # Helper to compute Qwen3 final logits from a given L47 MoE output
    def _eval_top2(moe_out: torch.Tensor, subset: torch.Tensor) -> tuple[float, float, float]:
        h_fin = (h_after_47[subset] + moe_out[subset].to(h_after_47.dtype))
        lg = stack_q.head(h_fin).float()
        top2 = lg.topk(2, dim=-1).indices
        has_c = (top2 == c_all[subset].unsqueeze(1)).any(dim=-1)
        has_a = (top2 == a_all[subset].unsqueeze(1)).any(dim=-1)
        return float(has_c.float().mean()), float(has_a.float().mean()), float((has_c & has_a).float().mean())

    # Train ONLY the 4 target experts' SwiGLU weight deltas inside L47 (strictly checking ALL 576 rows!)
    opt = torch.optim.AdamW(exp_mod.parameters(), lr=2.5e-3, weight_decay=0.01)
    gen = torch.Generator(device=dev).manual_seed(42 + 707)
    all_idx = torch.arange(N, device=dev)
    steps = 700
    bs = 96
    for step in range(1, steps + 1):
        ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
        prog = (step - 1) / max(1, steps)
        lr = 2.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        exp_mod.train()
        opt.zero_grad(set_to_none=True)
        h_in_noisy = h_in_47[ix] + torch.randn_like(h_in_47[ix]) * 0.15
        out_m = exp_mod.forward_fast_from_cached_base(h_in_noisy, base_slots[ix], weights[ix], idx[ix], use_delta=True)
        h_fin = h_after_47[ix] + out_m["full"].to(h_after_47.dtype)
        logits = stack_q.head(h_fin).float()
        loss = 0.5 * F.cross_entropy(logits, c_all[ix]) + 0.5 * F.cross_entropy(logits, a_all[ix])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(exp_mod.parameters(), 1.0)
        opt.step()
        if step % 100 == 0 or step == steps:
            exp_mod.eval()
            with torch.no_grad():
                o_all = exp_mod.forward_fast_from_cached_base(h_in_47, base_slots, weights, idx, use_delta=True)
                hc, ha, hj = _eval_top2(o_all["full"], all_idx)
            print(f"  [exp1/A L47 ExpertResident 4/128] step {step:3d}/{steps} | loss={float(loss.detach()):.3f} | all576_top2={hc:.3f}/{ha:.3f}/{hj:.3f}", flush=True)
            if hj >= 0.995 and float(loss.detach()) < 0.72:
                break

    exp_mod.eval()
    for p in exp_mod.parameters():
        p.requires_grad_(False)

    # Extract ALL clean decomposed features & Donor A knockout diagnostics!
    with torch.no_grad():
        o_on = exp_mod.forward_fast_from_cached_base(h_in_47, base_slots, weights, idx, knockout_experts=TARGET_EXPERTS, use_delta=True)
        o_ko_other = exp_mod.forward_fast_from_cached_base(h_in_47, base_slots, weights, idx, knockout_experts=top4_other, use_delta=True)
        o_off = exp_mod.forward_fast_from_cached_base(h_in_47, base_slots, weights, idx, use_delta=False)

        bt_idx = torch.tensor(world.e_test_unseen_b, dtype=torch.long, device=dev)
        diag_a = {
            "n_params_expert_lora": sum(p.numel() for p in exp_mod.parameters()),
            "target_experts": list(TARGET_EXPERTS),
            "control_top4_other_experts": list(top4_other),
            "calibrated_fixed_scalar_bias": round(bias_val, 5),
            "target4_router_weight_share": round(float(o_on["target_weight_share"].item()), 5),
            "all576_top2_full": round(_eval_top2(o_on["full"], all_idx)[2], 5),
            "btest_top2_full": round(_eval_top2(o_on["full"], bt_idx)[2], 5),
            "btest_top2_without_expert_lora": round(_eval_top2(o_off["full"], bt_idx)[2], 5),
            "btest_top2_knockout_target4": round(_eval_top2(o_on["knockout"], bt_idx)[2], 5),
            "btest_top2_knockout_top4_other": round(_eval_top2(o_ko_other["knockout"], bt_idx)[2], 5),
            "max_abs_other124_invariance": float((o_on["other_only"] - o_off["other_only"]).abs().max().item()),
            "max_abs_ko_target4_vs_other124": float((o_on["knockout"] - o_on["other_only"]).abs().max().item()),
        }
        print(f"[exp1/A] Donor A Expert-Resident Diagnostics: {json.dumps(diag_a, indent=2)}", flush=True)

        # Build per-split entity-indexed feature tensors (strictly prefix-only at `Lookup {codename};`!)
        # 5-slot tensors [M, 5, 2048] = [L40, L42, L44, L46, L47_*] where L40..46 are 100% frozen Qwen3!
        ent_feats = {
            "full_5L": torch.cat([pre_moe_4, o_on["full"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
            "target4_5L": torch.cat([pre_moe_4, o_on["target_only"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
            "other124_5L": torch.cat([pre_moe_4, o_on["other_only"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
            "ko_target4_5L": torch.cat([pre_moe_4, o_on["knockout"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
            "ko_top4other_5L": torch.cat([pre_moe_4, o_ko_other["knockout"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
            "attn_5L": attn_5.cpu().to(torch.bfloat16),
            "pre_l47_4L": pre_moe_4.cpu().to(torch.bfloat16),
            "full_L47_1L": o_on["full"].unsqueeze(1).cpu().to(torch.bfloat16),
            "target4_L47_1L": o_on["target_only"].unsqueeze(1).cpu().to(torch.bfloat16),
            "other124_L47_1L": o_on["other_only"].unsqueeze(1).cpu().to(torch.bfloat16),
            "ko_target4_L47_1L": o_on["knockout"].unsqueeze(1).cpu().to(torch.bfloat16),
            "ko_top4other_L47_1L": o_ko_other["knockout"].unsqueeze(1).cpu().to(torch.bfloat16),
        }

        splits: dict[str, dict[str, torch.Tensor]] = {}
        for sp, rlist in recs.items():
            e_idx = torch.tensor([r["e"] for r in rlist], dtype=torch.long)
            splits[sp] = {k: v[e_idx] for k, v in ent_feats.items()}

    payload = {
        "world_seed": 42,
        "diag_a": diag_a,
        "splits": splits,
        "exp_mod_sd": {k: v.cpu() for k, v in exp_mod.state_dict().items()},
    }
    torch.save(payload, cache_p)
    del lm_q, stack_q, exp_mod
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return payload


def _build_nemo_cache(
    stack_n: HFStack,
    world: sc30.NaturalSplitWorld30B,
    recs: dict[str, list[dict]],
    tok_n,
    pad_n: int,
    lora_b_sd: dict[str, torch.Tensor],
    dev: torch.device,
) -> tuple[sc30.MoELoRAAdapter, dict[str, dict], dict[str, torch.Tensor]]:
    """Attach cached `lora_b` to frozen Nemotron-30B and precompute `h42_nat` targets & `rcache`."""
    lora_b = sc30.MoELoRAAdapter(NEMO_UPPER_MOE, stack_n.d_model, rank=128, dropout=0.05).to(dev)
    lora_b.load_state_dict({k: v.to(dev) for k, v in lora_b_sd.items()})
    lora_b.eval()
    for p in lora_b.parameters():
        p.requires_grad_(False)

    with torch.no_grad(), lora_b.attach(stack_n):
        nat_p = [world.direct_op_prompt(b, op, use_g_b=True)[0] for b in range(world.n_bridge) for op in range(world.n_op)]
        nat_rows = [tok_n.encode(p, add_special_tokens=False) for p in nat_p]
        nat_pos = [[len(r) - 1] for r in nat_rows]
        xc_nat, _, _, _, _ = midprobe._clean_pass_with_past(stack_n, nat_rows, nat_pos, [NEMO_HUB], NEMO_HUB + 1, pad_n)
        h42_nat = xc_nat[NEMO_HUB].detach().float()

        rcache: dict[str, dict] = {}
        Y_map: dict[str, torch.Tensor] = {}
        for sp in ("train", "val", "unseen_b"):
            rows_s = [tok_n.encode(r["prompt"], add_special_tokens=False) for r in recs[sp]]
            pos_s = [[len(r) - 1] for r in rows_s]
            h42_l, pi_l, past_chunks = [], [], {}
            for i0 in range(0, len(rows_s), 128):
                xc, past_c, _, _, pi_c = midprobe._clean_pass_with_past(
                    stack_n, rows_s[i0 : i0 + 128], pos_s[i0 : i0 + 128], [NEMO_HUB], NEMO_HUB + 1, pad_n
                )
                h42_l.append(xc[NEMO_HUB].detach()); pi_l.append(pi_c.detach().cpu())
                for li, pd in past_c.items():
                    past_chunks.setdefault(li, {})
                    for k, v in pd.items():
                        past_chunks[li].setdefault(k, []).append(v.detach().cpu())
            rcache[sp] = {
                "h42": torch.cat(h42_l, 0),
                "pi": torch.cat(pi_l, 0),
                "past": {li: {k: torch.cat(vs, 0) for k, vs in pd.items()} for li, pd in past_chunks.items()},
                "y": torch.tensor([r["y"] for r in recs[sp]], device=dev),
            }
            nat_idx = torch.tensor([r["b"] * world.n_op + r["op"] for r in recs[sp]], dtype=torch.long, device=dev)
            Y_map[sp] = h42_nat[nat_idx].cpu()
    return lora_b, rcache, Y_map


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-Gauntlet Exp 1: True Expert-Resident Split Composition + 5-World λ/MLP/Procrustes")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/expert_resident_30b")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"[exp1] Device={dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'}) | seeds={seeds}", flush=True)

    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)

    # =========================================================================
    # STAGE A: True Expert-Resident Qwen3 L47 Donor A (w=42, ZERO dense LoRA!)
    # =========================================================================
    world42 = sc30.NaturalSplitWorld30B.build(seed=42, ent_per_b=4)
    recs42 = {
        "train": world42.comp_records(world42.e_train, use_g_b=True),
        "val": world42.comp_records(world42.e_val, use_g_b=True),
        "seen_b": world42.comp_records(world42.e_test_seen_b, use_g_b=True),
        "unseen_b": world42.comp_records(world42.e_test_unseen_b, use_g_b=True),
    }
    donor_er = _run_stage_a_qwen_expert_resident(cfg, world42, tok_q, pad_q, recs42, out_dir, dev)

    # =========================================================================
    # STAGE B: Evaluate Expert-Resident Channels + Surgical Knockouts on Nemotron
    # =========================================================================
    print(f"\n[exp1/B] Loading frozen Nemotron-3-Nano-30B-A3B-Base ONCE on {dev}...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)
    ans_ids_n = [tok_n.encode(s, add_special_tokens=False)[0] for s in world42.ans_strs]
    ans_t_n = torch.tensor(ans_ids_n, dtype=torch.long, device=dev)

    rc42 = torch.load("results/split_compose_30b/recv_b_upper_lora.pt", map_location="cpu", weights_only=False)
    lora_b42, rcache42, Y42 = _build_nemo_cache(stack_n, world42, recs42, tok_n, pad_n, rc42["lora_b"], dev)
    unseen_b42 = [r["b"] for r in recs42["unseen_b"]]

    # Donor linear probes on UNSEEN_B for all separated L47 channels
    b1_tr = torch.tensor([r["b1"] for r in recs42["train"]], dtype=torch.long, device=dev)
    b2_tr = torch.tensor([r["b2"] for r in recs42["train"]], dtype=torch.long, device=dev)
    b1_un = torch.tensor([r["b1"] for r in recs42["unseen_b"]], dtype=torch.long, device=dev)
    b2_un = torch.tensor([r["b2"] for r in recs42["unseen_b"]], dtype=torch.long, device=dev)
    sp_er = donor_er["splits"]
    er_probes = {}
    for ch in ("full_L47_1L", "target4_L47_1L", "other124_L47_1L", "ko_target4_L47_1L", "ko_top4other_L47_1L", "attn_5L", "pre_l47_4L"):
        xtr_p = sp_er["train"][ch][:, -1].float().to(dev)
        xun_p = sp_er["unseen_b"][ch][:, -1].float().to(dev)
        er_probes[ch] = _linear_probe_b12(xtr_p, b1_tr, b2_tr, xun_p, b1_un, b2_un, 12, 12, dev)
    print(f"[exp1/B] Expert-Resident UNSEEN_B Donor Probes: {json.dumps(er_probes, indent=2)}", flush=True)

    er_results: dict[str, Any] = {"donor_a_diag": donor_er["diag_a"], "donor_probes_unseen_b": er_probes, "linear_arms": {}, "knockout_eval_of_full": {}, "neural_arms": {}}
    # Strict-derangement wrong-donor roll (shift by half)
    n_un = len(recs42["unseen_b"])
    wrong_perm = torch.roll(torch.arange(n_un), shifts=n_un // 2)

    with torch.no_grad(), lora_b42.attach(stack_n):
        # 1. Val-tuned WP4 Ridge on EVERY separated channel (both 1L L47 and 5L L40..47)
        for ch_name in ("full_L47_1L", "target4_L47_1L", "other124_L47_1L", "full_5L", "target4_5L", "other124_5L", "attn_5L", "pre_l47_4L"):
            X_tr = sp_er["train"][ch_name].float()
            X_va = sp_er["val"][ch_name].float()
            X_un = sp_er["unseen_b"][ch_name].float()
            res_g = _eval_ridge_grid(stack_n, X_tr, X_va, X_un, Y42["train"], Y42["val"], rcache42, ans_t_n, unseen_b42, dev)
            W_best, x_mu, y_mu = res_g.pop("_best_w_mse")
            er_results["linear_arms"][ch_name] = {
                "best_by_val_mse": res_g["best_by_val_mse"],
                "best_by_val_ce_cal": res_g["best_by_val_ce_cal"],
            }
            print(
                f"  [exp1/B WP4] {ch_name:16s} | val_mse_λ={res_g['best_by_val_mse']['lam']:g} -> "
                f"acc={res_g['best_by_val_mse']['unseen_acc']:.4f} {res_g['best_by_val_mse']['unseen_acc_ci95']} "
                f"cal_CE={res_g['best_by_val_mse']['unseen_ce_cal']:.4f}",
                flush=True,
            )
            # Causal knockouts + WrongDonor on the EXACT bridge trained on `full_L47_1L` and `full_5L`!
            if ch_name in ("full_L47_1L", "full_5L"):
                sfx = "L47_1L" if ch_name == "full_L47_1L" else "5L"
                p_va = er.apply_linear_map(X_va, W_best, x_mu, y_mu).to(dev)
                for ko_tag, ko_X in [
                    ("Knockout_Target4", sp_er["unseen_b"][f"ko_target4_{sfx}"].float()),
                    ("Knockout_Top4Other", sp_er["unseen_b"][f"ko_top4other_{sfx}"].float()),
                    ("WrongDonor", X_un[wrong_perm]),
                ]:
                    p_ko = er.apply_linear_map(ko_X, W_best, x_mu, y_mu).to(dev)
                    sc_ko = _score_h42_on_nemo(stack_n, p_va, p_ko, rcache42, ans_t_n, unseen_b42, dev)
                    er_results["knockout_eval_of_full"][f"WP4_{ch_name}__{ko_tag}"] = sc_ko
                    print(
                        f"    -> [CAUSAL EVAL] WP4_{ch_name} under {ko_tag:18s}: "
                        f"acc={sc_ko['unseen_acc']:.4f} {sc_ko['unseen_acc_ci95']} cal_CE={sc_ko['unseen_ce_cal']:.4f}",
                        flush=True,
                    )

        # 2. Exact Closed-Form Semi-Orthogonal Procrustes + global scale on `full_L47_1L` (D_x=2048 <= D_y=2688!)
        W_p, xmu_p, ymu_p, s_p = er.fit_procrustes_scaled(sp_er["train"]["full_L47_1L"].float(), Y42["train"])
        p_va_p = er.apply_linear_map(sp_er["val"]["full_L47_1L"].float(), W_p, xmu_p, ymu_p).to(dev)
        p_un_p = er.apply_linear_map(sp_er["unseen_b"]["full_L47_1L"].float(), W_p, xmu_p, ymu_p).to(dev)
        sc_p = _score_h42_on_nemo(stack_n, p_va_p, p_un_p, rcache42, ans_t_n, unseen_b42, dev)
        er_results["linear_arms"]["Procrustes_Scaled_full_L47_1L"] = {"scale": round(s_p, 5), **sc_p}
        print(
            f"  [exp1/B Procrustes 2048->2688] s={s_p:.4f} -> acc={sc_p['unseen_acc']:.4f} {sc_p['unseen_acc_ci95']} "
            f"cal_CE={sc_p['unseen_ce_cal']:.4f}",
            flush=True,
        )

    # 3. 3-Seed `LatentTF_L` (5.58M) & 3-Seed `MatchedMLP` (5.62M) on `full_5L` + Causal Knockouts!
    X_tr_5 = sp_er["train"]["full_5L"].float()
    X_va_5 = sp_er["val"]["full_5L"].float()
    X_un_5 = sp_er["unseen_b"]["full_5L"].float()
    X_ko_t4 = sp_er["unseen_b"]["ko_target4_5L"].float()
    X_ko_o4 = sp_er["unseen_b"]["ko_top4other_5L"].float()
    hs_tr, hs_va, hs_un = rcache42["train"]["h42"], rcache42["val"]["h42"], rcache42["unseen_b"]["h42"]

    for kind in ("latent_tf_l", "matched_mlp"):
        per_s = []
        for sd in seeds:
            mod, info = _train_neural_translator(
                kind, X_tr_5, X_va_5, hs_tr, hs_va, Y42["train"], Y42["val"],
                seed=sd + (100 if kind == "latent_tf_l" else 200), steps=args.steps, dev=dev,
            )
            with torch.no_grad(), lora_b42.attach(stack_n):
                p_va = _predict_neural(mod, X_va_5, hs_va, dev)
                sc_full = _score_h42_on_nemo(stack_n, p_va, _predict_neural(mod, X_un_5, hs_un, dev), rcache42, ans_t_n, unseen_b42, dev)
                sc_ko_t = _score_h42_on_nemo(stack_n, p_va, _predict_neural(mod, X_ko_t4, hs_un, dev), rcache42, ans_t_n, unseen_b42, dev)
                sc_ko_o = _score_h42_on_nemo(stack_n, p_va, _predict_neural(mod, X_ko_o4, hs_un, dev), rcache42, ans_t_n, unseen_b42, dev)
                sc_wr = _score_h42_on_nemo(stack_n, p_va, _predict_neural(mod, X_un_5[wrong_perm], hs_un, dev), rcache42, ans_t_n, unseen_b42, dev)
            per_s.append({"seed": sd, **info, "full": sc_full, "ko_target4": sc_ko_t, "ko_top4other": sc_ko_o, "wrong_donor": sc_wr})
            print(
                f"  [exp1/B {kind:11s} s={sd}] full={sc_full['unseen_acc']:.4f} | "
                f"ko_target4={sc_ko_t['unseen_acc']:.4f} | ko_top4other={sc_ko_o['unseen_acc']:.4f} | "
                f"wr={sc_wr['unseen_acc']:.4f} | cal_CE={sc_full['unseen_ce_cal']:.4f}",
                flush=True,
            )
        er_results["neural_arms"][kind] = {
            "n_params": per_s[0]["n_params"],
            "full_acc_mean": round(sum(r["full"]["unseen_acc"] for r in per_s) / len(per_s), 5),
            "full_ce_cal_mean": round(sum(r["full"]["unseen_ce_cal"] for r in per_s) / len(per_s), 5),
            "ko_target4_acc_mean": round(sum(r["ko_target4"]["unseen_acc"] for r in per_s) / len(per_s), 5),
            "ko_top4other_acc_mean": round(sum(r["ko_top4other"]["unseen_acc"] for r in per_s) / len(per_s), 5),
            "wrong_donor_acc_mean": round(sum(r["wrong_donor"]["unseen_acc"] for r in per_s) / len(per_s), 5),
            "per_seed": per_s,
        }

    del lora_b42, rcache42, Y42
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # STAGE C: 5-World Val-Tuned λ Grid + Procrustes + Capacity-Matched MLP
    #          across ALL 5 existing cached worlds (`w42, 101, 202, 303, 404`)!
    # =========================================================================
    print(f"\n[exp1/C] Running 5-World Val-Tuned λ + Procrustes + MatchedMLP Audit (w=42,101,202,303,404)...", flush=True)
    five_world: dict[str, Any] = {}
    wp4_mse_accs, wp4_ce_accs, wp4_1e4_accs, proc_accs, mlp_accs, ltf_accs = [], [], [], [], [], []
    wp4_mse_ces, mlp_ces, ltf_ces = [], [], []

    for w in (42, 101, 202, 303, 404):
        ww = sc30.NaturalSplitWorld30B.build(seed=w, ent_per_b=4)
        rr = {
            "train": ww.comp_records(ww.e_train, use_g_b=True),
            "val": ww.comp_records(ww.e_val, use_g_b=True),
            "unseen_b": ww.comp_records(ww.e_test_unseen_b, use_g_b=True),
        }
        ub = [r["b"] for r in rr["unseen_b"]]
        if w == 42:
            dc = torch.load("results/split_compose_30b/donor_a_routed_only_cache.pt", map_location="cpu", weights_only=False)
            X_tr_w = dc["train"]["cum_routed_only"][:, 1:, :].float()   # L40,42,44,46,47
            X_va_w = dc["val"]["cum_routed_only"][:, 1:, :].float()
            X_un_w = dc["unseen_b"]["cum_routed_only"][:, 1:, :].float()
            rc_w = torch.load("results/split_compose_30b/recv_b_upper_lora.pt", map_location="cpu", weights_only=False)
            ltf_ref = json.loads(Path("results/split_compose_30b/split30b_param_scale_summary.json").read_text())["results"]["cum_routed_only"]["L_6L_d256_r96"]
            ltf_acc_w, ltf_ce_w = float(ltf_ref["unseen_acc_mean"]), float(ltf_ref["unseen_ce_cal_mean"])
        else:
            dc = torch.load(f"results/split_compose_30b_w{w}/donor_a_confirm.pt", map_location="cpu", weights_only=False)
            X_tr_w = dc["decomp"]["train"]["cum_routed_only"][:, 1:, :].float()
            X_va_w = dc["decomp"]["val"]["cum_routed_only"][:, 1:, :].float()
            X_un_w = dc["decomp"]["unseen_b"]["cum_routed_only"][:, 1:, :].float()
            rc_w = torch.load(f"results/split_compose_30b_w{w}/recv_b_confirm.pt", map_location="cpu", weights_only=False)
            ltf_ref = json.loads(Path(f"results/split_compose_30b_w{w}/confirm_w{w}_summary.json").read_text())["agg"]["LatentTF_L_RoutedOnly"]
            ltf_acc_w, ltf_ce_w = float(ltf_ref["unseen_acc_mean"]), float(ltf_ref["unseen_ce_cal_mean"])

        lb_w, rcache_w, Y_w = _build_nemo_cache(stack_n, ww, rr, tok_n, pad_n, rc_w["lora_b"], dev)
        with torch.no_grad(), lb_w.attach(stack_n):
            rg = _eval_ridge_grid(stack_n, X_tr_w, X_va_w, X_un_w, Y_w["train"], Y_w["val"], rcache_w, ans_t_n, ub, dev)
            rg.pop("_best_w_mse")
            # Closed-form Procrustes on the final slot L47 (D_x=2048 <= D_y=2688, exact isometry!)
            Wp, xmp, ymp, sp_s = er.fit_procrustes_scaled(X_tr_w[:, -1, :], Y_w["train"])
            sc_proc = _score_h42_on_nemo(
                stack_n,
                er.apply_linear_map(X_va_w[:, -1, :], Wp, xmp, ymp).to(dev),
                er.apply_linear_map(X_un_w[:, -1, :], Wp, xmp, ymp).to(dev),
                rcache_w, ans_t_n, ub, dev,
            )

        # 3-seed capacity-matched MatchedMLP (5.62M) on exact same `cum_routed_only`!
        mlp_per_s = []
        for sd in seeds:
            mod, info = _train_neural_translator(
                "matched_mlp", X_tr_w, X_va_w, rcache_w["train"]["h42"], rcache_w["val"]["h42"],
                Y_w["train"], Y_w["val"], seed=w * 10 + sd, steps=args.steps, dev=dev,
            )
            with torch.no_grad(), lb_w.attach(stack_n):
                p_va = _predict_neural(mod, X_va_w, rcache_w["val"]["h42"], dev)
                p_un = _predict_neural(mod, X_un_w, rcache_w["unseen_b"]["h42"], dev)
                sc_m = _score_h42_on_nemo(stack_n, p_va, p_un, rcache_w, ans_t_n, ub, dev)
            mlp_per_s.append({"seed": sd, **info, **sc_m})

        mlp_acc_m = sum(r["unseen_acc"] for r in mlp_per_s) / len(mlp_per_s)
        mlp_ce_m = sum(r["unseen_ce_cal"] for r in mlp_per_s) / len(mlp_per_s)
        five_world[f"w{w}"] = {
            "WP4_fixed_1e4": rg["fixed_1e4"],
            "WP4_best_val_mse": rg["best_by_val_mse"],
            "WP4_best_val_ce_cal": rg["best_by_val_ce_cal"],
            "Procrustes_Scaled_L47": {"scale": round(sp_s, 5), **sc_proc},
            "MatchedMLP_5_62M": {"unseen_acc_mean": round(mlp_acc_m, 5), "unseen_ce_cal_mean": round(mlp_ce_m, 5), "per_seed": mlp_per_s},
            "LatentTF_L_5_58M_ref": {"unseen_acc_mean": round(ltf_acc_w, 5), "unseen_ce_cal_mean": round(ltf_ce_w, 5)},
        }
        wp4_1e4_accs.append(rg["fixed_1e4"]["unseen_acc"])
        wp4_mse_accs.append(rg["best_by_val_mse"]["unseen_acc"])
        wp4_ce_accs.append(rg["best_by_val_ce_cal"]["unseen_acc"])
        wp4_mse_ces.append(rg["best_by_val_mse"]["unseen_ce_cal"])
        proc_accs.append(sc_proc["unseen_acc"])
        mlp_accs.append(mlp_acc_m); mlp_ces.append(mlp_ce_m)
        ltf_accs.append(ltf_acc_w); ltf_ces.append(ltf_ce_w)
        print(
            f"  [exp1/C w={w:3d}] WP4(1e4)={rg['fixed_1e4']['unseen_acc']:.4f} | "
            f"WP4(λ*_mse={rg['best_by_val_mse']['lam']:g})={rg['best_by_val_mse']['unseen_acc']:.4f} | "
            f"WP4(λ*_ce={rg['best_by_val_ce_cal']['lam']:g})={rg['best_by_val_ce_cal']['unseen_acc']:.4f} | "
            f"Procrustes={sc_proc['unseen_acc']:.4f} | MatchedMLP={mlp_acc_m:.4f} | LatentTF_L={ltf_acc_w:.4f}",
            flush=True,
        )
        del lb_w, rcache_w, Y_w
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    agg_5w = {
        "WP4_fixed_1e4_mean": round(sum(wp4_1e4_accs) / 5, 5),
        "WP4_best_val_mse_mean": round(sum(wp4_mse_accs) / 5, 5),
        "WP4_best_val_ce_cal_mean": round(sum(wp4_ce_accs) / 5, 5),
        "Procrustes_Scaled_L47_mean": round(sum(proc_accs) / 5, 5),
        "MatchedMLP_5_62M_mean": round(sum(mlp_accs) / 5, 5),
        "LatentTF_L_5_58M_mean": round(sum(ltf_accs) / 5, 5),
        "paired_LatentTF_vs_WP4_val_mse_acc": _paired_t(ltf_accs, wp4_mse_accs),
        "paired_LatentTF_vs_WP4_val_ce_acc": _paired_t(ltf_accs, wp4_ce_accs),
        "paired_LatentTF_vs_MatchedMLP_acc": _paired_t(ltf_accs, mlp_accs),
        "paired_LatentTF_vs_MatchedMLP_ce_cal": _paired_t(ltf_ces, mlp_ces),
        "paired_MatchedMLP_vs_WP4_val_mse_acc": _paired_t(mlp_accs, wp4_mse_accs),
    }
    print("\n=== EXP 1 STAGE C: 5-WORLD AGGREGATE ===", flush=True)
    print(json.dumps(agg_5w, indent=2), flush=True)

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "stage_a_b_expert_resident_w42": er_results,
        "stage_c_five_world_baselines": {"worlds": five_world, "aggregate": agg_5w},
    }
    out_p = out_dir / "expert_resident_30b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[exp1] Done in {summary['elapsed_s']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
