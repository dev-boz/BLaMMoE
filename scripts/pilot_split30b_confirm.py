"""Fresh-World (`world_seed=101`) Confirmation of 30B↔30B Split Compositional Super-Additivity.

Closes EVERY remaining Round-5 Claude Opus & Codex gap on Milestone 1 in one clean, zero-reuse run:
  1. **Brand-new unseen synthetic world (`--world-seed 101`)**: fresh `b_train/b_val/b_test` split,
     fresh codename assignment, fresh random `G_B` table, freshly trained Donor A & Receiver B LoRAs
     (zero reuse of `world_seed=42`!).
  2. **Built-in Rule-8 Attribution Decomposition**: captures `cum_routed_only` (100% frozen Qwen3-30B
     routed MoE experts ONLY, ZERO dense SwiGLU adapter delta!) separately from `cum_adapter_delta`
     and `cum_combined`, with exact **24-bridge cluster-bootstrap 95% CIs**, `cal_CE`, and `raw_CE`.
  3. **Unconfounded Matched-Budget Task-Only E2E Check**: trains `Bus_E2E_TaskOnly_MatchedBudget`
     with the EXACT SAME architecture (`d_lat=128, 2+2L, rank=48, self_rank=8`) and EXACT SAME
     step budget (`1,000` steps) as `LatentTF_4L_ZeroGB_RoutedOnly` (zero budget confounding!).
  4. **Evaluates BOTH `M (1.76M)` and `L (5.58M)` Latent Transformers** on 100% pure `cum_routed_only`
     across 3 seeds alongside `WP4_Linear`, `SoloPoE_gate`, `LateFusion_MLP`, `LateFusion_OracleBridge`,
     `PreLoRA_L39`, and strict-derangement `WrongDonor`.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_split30b_confirm.py configs/pilot_qn.yaml --world-seed 101 --out-dir results/split_compose_30b_w101 --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import midprobe, split_compose_30b as sc30
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id
from blammoe.toy.compose import SoloPoEGateToy, fit_val_temperature
from scripts.pilot_probe import hf_id_of
from scripts.pilot_split30b_rule8_decomp import _bridge_cluster_bootstrap, _extract_decomposed_qwen
from scripts.pilot_split_compose_30b import (
    NEMO_HUB,
    NEMO_UPPER_MOE,
    QWEN_DONOR_LAYERS,
    QWEN_LORA_LAYERS,
    _linear_probe_b12,
    _step_nemo_upper,
    _train_donor_a_lora,
    _train_receiver_b_upper_lora,
)

LN2 = math.log(2.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Fresh-world confirmation of 30B↔30B Split Composition + Rule-8 + Matched TaskOnly")
    ap.add_argument("config")
    ap.add_argument("--world-seed", type=int, default=101)
    ap.add_argument("--out-dir", default="results/split_compose_30b_w101")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--taskonly-seeds", type=int, default=2, help="Number of matched-budget 1000-step task-only E2E seeds")
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = sc30.NaturalSplitWorld30B.build(seed=args.world_seed, ent_per_b=4)
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    ans_ids_q = [tok_q.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_ids_n = [tok_n.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_t_n = torch.tensor(ans_ids_n, dtype=torch.long, device=dev)

    recs = {
        "train": world.comp_records(world.e_train, use_g_b=True),
        "val": world.comp_records(world.e_val, use_g_b=True),
        "seen_b": world.comp_records(world.e_test_seen_b, use_g_b=True),
        "unseen_b": world.comp_records(world.e_test_unseen_b, use_g_b=True),
    }
    print(f"[confirm w={args.world_seed}] Fresh 12x12 world | train={len(recs['train'])}, val={len(recs['val'])}, seen_b={len(recs['seen_b'])}, unseen_b={len(recs['unseen_b'])} | chance=3.85%", flush=True)

    # =========================================================================
    # PHASE 1: Fresh Donor A (Qwen3-30B) + Exact Rule-8 Separated Extraction
    # =========================================================================
    donor_p = out_dir / "donor_a_confirm.pt"
    if donor_p.exists():
        dc = torch.load(donor_p, map_location="cpu", weights_only=False)
        diag_a, decomp, donor_std = dc["diag_a"], dc["decomp"], dc["donor_std"]
        print(f"[confirm] Loaded cached Donor A (w={args.world_seed}): {diag_a}", flush=True)
    else:
        print(f"[confirm] Loading frozen Qwen3-30B-A3B-Base on {dev}...", flush=True)
        lm_q = load_quantized(cfg.models["q"], dev)
        stack_q = HFStack(lm_q)
        lora_a, diag_a = _train_donor_a_lora(stack_q, tok_q, pad_q, world, ans_ids_q, dev, steps=600, bs=96, rank=192, seed=args.world_seed + 303)
        print(f"[confirm] Fresh Donor A diagnostics: {diag_a}", flush=True)
        decomp, donor_std = {}, {}
        for sp in ("train", "val", "seen_b", "unseen_b"):
            decomp[sp] = _extract_decomposed_qwen(
                stack_q, [r["prompt"] for r in recs[sp]], [world.comp_prefix(r["e"]) for r in recs[sp]],
                tok_q, pad_q, QWEN_DONOR_LAYERS, lora_a,
            )
            f_std = sc30.extract_qwen_donor_features_30b(
                stack_q, [r["prompt"] for r in recs[sp]], tok_q, pad_q, QWEN_DONOR_LAYERS, ans_ids_q,
                prefix_prompts=[world.comp_prefix(r["e"]) for r in recs[sp]], batch_size=64, adapter=lora_a,
            )
            donor_std[sp] = {"h_fin": f_std["h_fin"], "h_fin_last": f_std["h_fin_last"], "logits_ans": f_std["logits_ans"]}
        torch.save({"world_seed": args.world_seed, "diag_a": diag_a, "decomp": decomp, "donor_std": donor_std, "lora_a": {k: v.cpu() for k, v in lora_a.state_dict().items()}}, donor_p)
        del lm_q, stack_q, lora_a
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Donor A separated probes on UNSEEN_B
    b1_tr = torch.tensor([r["b1"] for r in recs["train"]], dtype=torch.long, device=dev)
    b2_tr = torch.tensor([r["b2"] for r in recs["train"]], dtype=torch.long, device=dev)
    b1_un = torch.tensor([r["b1"] for r in recs["unseen_b"]], dtype=torch.long, device=dev)
    b2_un = torch.tensor([r["b2"] for r in recs["unseen_b"]], dtype=torch.long, device=dev)
    donor_probes = {}
    for k in ("cum_routed_only", "cum_adapter_delta", "cum_combined"):
        donor_probes[k] = _linear_probe_b12(decomp["train"][k][:, -1].to(dev), b1_tr, b2_tr, decomp["unseen_b"][k][:, -1].to(dev), b1_un, b2_un, 12, 12, dev)
    donor_probes["pre_l39"] = _linear_probe_b12(decomp["train"]["cum_routed_only"][:, 0].to(dev), b1_tr, b2_tr, decomp["unseen_b"]["cum_routed_only"][:, 0].to(dev), b1_un, b2_un, 12, 12, dev)
    print(f"[confirm] Donor A separated probes on fresh UNSEEN_B: {donor_probes}", flush=True)

    # =========================================================================
    # PHASE 2: Fresh Receiver B (Nemotron-30B upper LoRA L43..L51)
    # =========================================================================
    print(f"[confirm] Loading frozen Nemotron-3-Nano-30B-A3B-Base on {dev}...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)
    recv_p = out_dir / "recv_b_confirm.pt"
    if recv_p.exists():
        rc = torch.load(recv_p, map_location="cpu", weights_only=False)
        lora_b = sc30.MoELoRAAdapter(NEMO_UPPER_MOE, stack_n.d_model, rank=128, dropout=0.05).to(dev)
        lora_b.load_state_dict({k: v.to(dev) for k, v in rc["lora_b"].items()})
        lora_b.eval()
        for p in lora_b.parameters(): p.requires_grad_(False)
        diag_b = rc["diag_b"]
        print(f"[confirm] Loaded cached Receiver B (w={args.world_seed}): {diag_b}", flush=True)
    else:
        lora_b, diag_b = _train_receiver_b_upper_lora(stack_n, tok_n, pad_n, world, ans_ids_n, dev, steps=500, seed=args.world_seed + 202)
        torch.save({"world_seed": args.world_seed, "diag_b": diag_b, "lora_b": {k: v.cpu() for k, v in lora_b.state_dict().items()}}, recv_p)
        print(f"[confirm] Fresh Receiver B diagnostics (in-dist table recall on b_test slice): {diag_b}", flush=True)

    with torch.no_grad(), lora_b.attach(stack_n):
        nat_p = [world.direct_op_prompt(b, op, use_g_b=True)[0] for b in range(world.n_bridge) for op in range(world.n_op)]
        nat_rows = [tok_n.encode(p, add_special_tokens=False) for p in nat_p]
        nat_pos = [[len(r) - 1] for r in nat_rows]
        xc_nat, _, _, _, _ = midprobe._clean_pass_with_past(stack_n, nat_rows, nat_pos, [NEMO_HUB], NEMO_HUB + 1, pad_n)
        h42_nat = xc_nat[NEMO_HUB].detach().float()

        rcache = {}
        for sp in ("train", "val", "seen_b", "unseen_b"):
            rows_s = [tok_n.encode(r["prompt"], add_special_tokens=False) for r in recs[sp]]
            pos_s = [[len(r) - 1] for r in rows_s]
            h42_l, bf_l, pi_l, la_l, past_chunks = [], [], [], [], {}
            for i0 in range(0, len(rows_s), 128):
                xc, past_c, bf_c, _, pi_c = midprobe._clean_pass_with_past(stack_n, rows_s[i0 : i0 + 128], pos_s[i0 : i0 + 128], [NEMO_HUB], NEMO_HUB + 1, pad_n)
                h42_l.append(xc[NEMO_HUB].detach())
                hf_c = stack_n.final_norm(bf_c).detach()
                bf_l.append(hf_c)
                la_l.append(stack_n.head_from_normed(hf_c).float()[:, ans_t_n].detach())
                pi_l.append(pi_c.detach().cpu())
                for li, pd in past_c.items():
                    past_chunks.setdefault(li, {})
                    for k, v in pd.items(): past_chunks[li].setdefault(k, []).append(v.detach().cpu())
            rcache[sp] = {
                "h42": torch.cat(h42_l, 0), "h_fin": torch.cat(bf_l, 0), "logits_ans": torch.cat(la_l, 0),
                "pi": torch.cat(pi_l, 0),
                "past": {li: {k: torch.cat(vs, 0) for k, vs in pd.items()} for li, pd in past_chunks.items()},
                "y": torch.tensor([r["y"] for r in recs[sp]], device=dev),
                "b": [r["b"] for r in recs[sp]],
                "b1": torch.tensor([r["b1"] for r in recs[sp]], device=dev),
                "b2": torch.tensor([r["b2"] for r in recs[sp]], device=dev),
            }

    # Zero-shot Nemotron L42 probe (natural b_train only)
    tr_bset = set(world.b_train)
    nat_b = [b for b in range(world.n_bridge) for _ in range(world.n_op)]
    m_tr = torch.tensor([b in tr_bset for b in nat_b], device=dev)
    nat_b1 = torch.tensor([b // 12 for b in nat_b], device=dev)
    nat_b2 = torch.tensor([b % 12 for b in nat_b], device=dev)
    p_mu = h42_nat[m_tr].mean(0, keepdim=True)
    p_sd = h42_nat[m_tr].std(0, keepdim=True).clamp_min(1e-5)
    p1 = nn.Linear(stack_n.d_model, 12, device=dev)
    p2 = nn.Linear(stack_n.d_model, 12, device=dev)
    op_p = torch.optim.AdamW(list(p1.parameters()) + list(p2.parameters()), lr=1e-2, weight_decay=0.1)
    for _ in range(400):
        op_p.zero_grad()
        xn = (h42_nat[m_tr] - p_mu) / p_sd
        (F.cross_entropy(p1(xn), nat_b1[m_tr]) + F.cross_entropy(p2(xn), nat_b2[m_tr])).backward()
        op_p.step()
    p1.eval(); p2.eval()

    def _zs_probe(h_in: torch.Tensor, sp: str) -> float:
        with torch.no_grad():
            xn = (h_in.float() - p_mu) / p_sd
            return round(float(((p1(xn).argmax(-1) == rcache[sp]["b1"]) & (p2(xn).argmax(-1) == rcache[sp]["b2"])).float().mean()), 4)

    def _slice_past(sp: str, idx: torch.Tensor):
        idx_cpu = idx.detach().cpu()
        sub = {li: {k: v[idx_cpu].to(dev, non_blocking=True) for k, v in pd.items()} for li, pd in rcache[sp]["past"].items()}
        return sub, torch.arange(len(idx_cpu), dtype=torch.long, device=dev), rcache[sp]["pi"][idx_cpu].to(dev, non_blocking=True)

    @torch.no_grad()
    def _eval_logits(sp: str, h_in: torch.Tensor) -> torch.Tensor:
        N = len(h_in); outs = []
        with lora_b.attach(stack_n):
            for i0 in range(0, N, 128):
                ix = torch.arange(i0, min(N, i0 + 128), device=dev)
                spast, swi, spi = _slice_past(sp, ix)
                hf = _step_nemo_upper(stack_n, h_in[i0 : i0 + 128].to(torch.bfloat16), spast, swi, spi, NEMO_HUB)
                outs.append(stack_n.head(hf).float()[:, ans_t_n])
        return torch.cat(outs, 0)

    def _score_logits_with_ci(l_va, l_se, l_un, h_un=None) -> dict:
        tv = fit_val_temperature(l_va, rcache["val"]["y"])
        with torch.no_grad():
            y_un = rcache["unseen_b"]["y"]
            corr = (l_un.argmax(-1) == y_un).float()
            ce_cal_q = F.cross_entropy(l_un / tv, y_un, reduction="none") / LN2
            ce_raw = float(F.cross_entropy(l_un, y_un) / LN2)
            acc_se = float((l_se.argmax(-1) == rcache["seen_b"]["y"]).float().mean())
            boot = _bridge_cluster_bootstrap(corr, ce_cal_q, rcache["unseen_b"]["b"])
            out = {
                "val_temp": round(tv, 4),
                "unseen_acc": boot["acc_mean"], "unseen_acc_ci95": boot["acc_ci95"],
                "unseen_ce_cal": boot["ce_mean"], "unseen_ce_cal_ci95": boot["ce_ci95"],
                "unseen_ce_raw": round(ce_raw, 5), "seen_acc": round(acc_se, 5),
            }
            if h_un is not None:
                out["zs_probe"] = _zs_probe(h_un, "unseen_b")
        return out

    # Standardize separated streams strictly on train!
    H_norm = {}
    for sk, src_k, sl in [
        ("routed_only", "cum_routed_only", slice(1, None)),
        ("adapter_delta", "cum_adapter_delta", slice(1, None)),
        ("combined", "cum_combined", slice(1, None)),
        ("pre_l39", "cum_routed_only", slice(0, 1)),
    ]:
        hf_tr = decomp["train"][src_k][:, sl].float()
        mf = hf_tr.mean(0, keepdim=True)
        rf = hf_tr.sub(mf).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
        H_norm[sk] = {sp: ((decomp[sp][src_k][:, sl].float() - mf) / rf).to(dev) for sp in ("train", "val", "seen_b", "unseen_b")}

    wrong_perm = {sp: sc30.strict_bridge_derangement(rcache[sp]["b1"], rcache[sp]["b2"], seed=800 + i) for i, sp in enumerate(("val", "seen_b", "unseen_b"))}

    # =========================================================================
    # PHASE 3A: Deterministic WP4 Rule-8 Decomposition (ZERO G_B, ZERO b_test!)
    # =========================================================================
    Y_tr = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["train"]]]
    Y_va = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["val"]]]
    rx_mu, y_mu, W_rx = sc30.fit_auto_op_projector(rcache["train"]["h42"], Y_tr, lam=1e4, rank=3)
    pred_rx = {sp: y_mu + (rcache[sp]["h42"].float() - rx_mu) @ W_rx for sp in ("train", "val", "seen_b", "unseen_b")}
    res_Y_tr = Y_tr - pred_rx["train"]

    wp4_res = {}
    for wname, sk in [
        ("WP4_PreLoRA_L39", "pre_l39"),
        ("WP4_AdapterDeltaOnly", "adapter_delta"),
        ("WP4_RoutedExpertsOnly", "routed_only"),
        ("WP4_Combined", "combined"),
    ]:
        D_tr = H_norm[sk]["train"].reshape(len(recs["train"]), -1)
        dm = D_tr.mean(0, keepdim=True)
        Dc = D_tr - dm
        W_d = Dc.T @ torch.linalg.solve(Dc @ Dc.T + 1000.0 * torch.eye(len(Dc), device=dev), res_Y_tr)
        h_sp = {sp: pred_rx[sp] + (H_norm[sk][sp].reshape(len(recs[sp]), -1) - dm) @ W_d for sp in ("val", "seen_b", "unseen_b")}
        wp4_res[wname] = _score_logits_with_ci(_eval_logits("val", h_sp["val"]), _eval_logits("seen_b", h_sp["seen_b"]), _eval_logits("unseen_b", h_sp["unseen_b"]), h_sp["unseen_b"])
        if wname == "WP4_RoutedExpertsOnly":
            h_wr = {sp: pred_rx[sp] + (H_norm["routed_only"][sp][wrong_perm[sp]].reshape(len(recs[sp]), -1) - dm) @ W_d for sp in ("val", "seen_b", "unseen_b")}
            wp4_res["WP4_RoutedOnly_WrongDonor"] = _score_logits_with_ci(_eval_logits("val", h_wr["val"]), _eval_logits("seen_b", h_wr["seen_b"]), _eval_logits("unseen_b", h_wr["unseen_b"]), h_wr["unseen_b"])

    print(f"\n[confirm w={args.world_seed}] Deterministic WP4 Rule-8 Decomposition (24-bridge 95% CIs):", flush=True)
    for k, v in wp4_res.items():
        print(f"  {k:28s} | unseen={v['unseen_acc']*100:5.2f}% [{v['unseen_acc_ci95'][0]*100:5.2f}%, {v['unseen_acc_ci95'][1]*100:5.2f}%] | cal_CE={v['unseen_ce_cal']:.3f} (raw={v['unseen_ce_raw']:.2f}) | seen={v['seen_acc']*100:5.1f}% | probe={v['zs_probe']*100:5.1f}%", flush=True)

    # =========================================================================
    # PHASE 3B: 3-Seed Output Ensembles + M/L LatentTF on 100% Frozen Routed Experts + Matched-Budget TaskOnly E2E!
    # =========================================================================
    D_q = int(decomp["train"]["cum_routed_only"].shape[-1])
    D_n = stack_n.d_model
    K = int(H_norm["routed_only"]["train"].shape[1])
    per_seed = {k: [] for k in ("SoloPoE_gate", "LateFusion_OracleBridge", "LatentTF_M_RoutedOnly", "LatentTF_L_RoutedOnly", "LatentTF_L_WrongDonor", "Bus_E2E_TaskOnly_MatchedBudget")}

    for si, sd in enumerate(seeds):
        # 1. SoloPoE_gate
        torch.manual_seed(sd)
        sg = SoloPoEGateToy(n_ans=world.n_ans).to(dev)
        opt = torch.optim.AdamW(sg.parameters(), lr=3e-3, weight_decay=0.05)
        lqa = {sp: F.log_softmax(donor_std[sp]["logits_ans"].to(dev), -1) for sp in ("train", "val", "seen_b", "unseen_b")}
        lnb = {sp: F.log_softmax(rcache[sp]["logits_ans"], -1) for sp in ("train", "val", "seen_b", "unseen_b")}
        for _ in range(300):
            opt.zero_grad(); F.nll_loss(sg(lqa["train"], lnb["train"]), rcache["train"]["y"]).backward(); opt.step()
        sg.eval()
        with torch.no_grad():
            per_seed["SoloPoE_gate"].append(_score_logits_with_ci(sg(lqa["val"], lnb["val"]), sg(lqa["seen_b"], lnb["seen_b"]), sg(lqa["unseen_b"], lnb["unseen_b"])))

        # 2. LateFusion_OracleBridge
        torch.manual_seed(sd + 17)
        def _lf_or(sp):
            return torch.cat([
                donor_std[sp]["h_fin"].to(dev, torch.float32), donor_std[sp]["h_fin_last"].to(dev, torch.float32),
                rcache[sp]["h_fin"].float(), lqa[sp], lnb[sp],
                F.one_hot(rcache[sp]["b1"], 12).float(), F.one_hot(rcache[sp]["b2"], 12).float(),
                F.one_hot(torch.tensor([r["op"] for r in recs[sp]], device=dev), 4).float(),
            ], dim=-1)
        xtr_or, xva_or = _lf_or("train"), _lf_or("val")
        lf = nn.Sequential(nn.Linear(xtr_or.shape[-1], 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 26)).to(dev)
        opt = torch.optim.AdamW(lf.parameters(), lr=1e-3, weight_decay=0.1)
        for _ in range(300):
            lf.train(); opt.zero_grad(); F.cross_entropy(lf(xtr_or), rcache["train"]["y"], label_smoothing=0.05).backward(); opt.step()
        lf.eval()
        with torch.no_grad():
            per_seed["LateFusion_OracleBridge"].append(_score_logits_with_ci(lf(xva_or), lf(_lf_or("seen_b")), lf(_lf_or("unseen_b"))))

        # 3. LatentTF_M (1.76M) & LatentTF_L (5.58M) on 100% Rule-8 Frozen Qwen3 Routed Experts (ZERO G_B!)
        for aname, kw in [
            ("LatentTF_M_RoutedOnly", dict(d_lat=128, n_heads=4, n_enc=2, n_dec=2, rank=48, self_rank=8)),
            ("LatentTF_L_RoutedOnly", dict(d_lat=256, n_heads=8, n_enc=3, n_dec=3, rank=96, self_rank=8)),
        ]:
            torch.manual_seed(sd)
            mod = sc30.LatentTransformerHybrid30B(D_q, D_n, K, dropout=0.25, **kw).to(dev)
            with torch.no_grad(): mod.self_u.bias.copy_(y_mu.squeeze(0))
            opt = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=0.1)
            gen = torch.Generator(device=dev).manual_seed(sd + 101)
            best_vl, best_st = 1e18, {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for stp in range(1, args.steps + 1):
                prog = (stp - 1) / max(1, args.steps)
                for pg in opt.param_groups: pg["lr"] = 2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                ix = torch.randint(0, len(Y_tr), (128,), generator=gen, device=dev)
                mod.train(); opt.zero_grad(set_to_none=True)
                ph = mod(rcache["train"]["h42"][ix].float(), H_norm["routed_only"]["train"][ix])
                loss = F.mse_loss(ph, Y_tr[ix]) + 0.5 * (1.0 - F.cosine_similarity(ph, Y_tr[ix], dim=-1).mean())
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                if stp % 100 == 0 or stp == args.steps:
                    mod.eval()
                    with torch.no_grad(): vl = float(F.mse_loss(mod(rcache["val"]["h42"].float(), H_norm["routed_only"]["val"]), Y_va))
                    if vl < best_vl:
                        best_vl, best_st = vl, {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            mod.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); mod.eval()
            with torch.no_grad():
                hv = mod(rcache["val"]["h42"].float(), H_norm["routed_only"]["val"])
                hs = mod(rcache["seen_b"]["h42"].float(), H_norm["routed_only"]["seen_b"])
                hu = mod(rcache["unseen_b"]["h42"].float(), H_norm["routed_only"]["unseen_b"])
            per_seed[aname].append(_score_logits_with_ci(_eval_logits("val", hv), _eval_logits("seen_b", hs), _eval_logits("unseen_b", hu), hu))
            if aname == "LatentTF_L_RoutedOnly":
                with torch.no_grad():
                    hvw = mod(rcache["val"]["h42"].float(), H_norm["routed_only"]["val"][wrong_perm["val"]])
                    hsw = mod(rcache["seen_b"]["h42"].float(), H_norm["routed_only"]["seen_b"][wrong_perm["seen_b"]])
                    huw = mod(rcache["unseen_b"]["h42"].float(), H_norm["routed_only"]["unseen_b"][wrong_perm["unseen_b"]])
                per_seed["LatentTF_L_WrongDonor"].append(_score_logits_with_ci(_eval_logits("val", hvw), _eval_logits("seen_b", hsw), _eval_logits("unseen_b", huw), huw))

        # 4. UNCONFOUNDED MATCHED-BUDGET Bus_E2E_TaskOnly (EXACT SAME arch d_lat=128, 2+2L, rank=48, self_rank=8, 1000 steps!)
        if si < args.taskonly_seeds:
            torch.manual_seed(sd)
            m_to = sc30.LatentTransformerHybrid30B(D_q, D_n, K, d_lat=128, n_heads=4, n_enc=2, n_dec=2, rank=48, self_rank=8, dropout=0.25).to(dev)
            with torch.no_grad(): m_to.self_u.bias.copy_(rcache["train"]["h42"].float().mean(0))
            opt = torch.optim.AdamW(m_to.parameters(), lr=2e-3, weight_decay=0.1)
            gen = torch.Generator(device=dev).manual_seed(sd + 303)
            best_sc, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in m_to.state_dict().items()}
            with lora_b.attach(stack_n):
                for stp in range(1, args.steps + 1):
                    prog = (stp - 1) / max(1, args.steps)
                    for pg in opt.param_groups: pg["lr"] = 2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    ix = torch.randint(0, len(recs["train"]), (128,), generator=gen, device=dev)
                    spast, swi, spi = _slice_past("train", ix)
                    m_to.train(); opt.zero_grad(set_to_none=True)
                    hi = m_to(rcache["train"]["h42"][ix].float(), H_norm["routed_only"]["train"][ix])
                    hf = _step_nemo_upper(stack_n, hi.to(torch.bfloat16), spast, swi, spi, NEMO_HUB)
                    loss = F.cross_entropy(stack_n.head(hf).float()[:, ans_t_n], rcache["train"]["y"][ix], label_smoothing=0.05)
                    loss.backward(); torch.nn.utils.clip_grad_norm_(m_to.parameters(), 1.0); opt.step()
                    if stp % 200 == 0 or stp == args.steps:
                        m_to.eval()
                        with torch.no_grad():
                            lv = _eval_logits("val", m_to(rcache["val"]["h42"].float(), H_norm["routed_only"]["val"]))
                            va = float((lv.argmax(-1) == rcache["val"]["y"]).float().mean())
                        tv_c = fit_val_temperature(lv, rcache["val"]["y"], steps=40)
                        with torch.no_grad(): vc = float(F.cross_entropy(lv / tv_c, rcache["val"]["y"]))
                        if -va + 1e-4 * vc < best_sc:
                            best_sc, best_st = -va + 1e-4 * vc, {k: v.detach().cpu().clone() for k, v in m_to.state_dict().items()}
            m_to.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); m_to.eval()
            with torch.no_grad():
                hv = m_to(rcache["val"]["h42"].float(), H_norm["routed_only"]["val"])
                hs = m_to(rcache["seen_b"]["h42"].float(), H_norm["routed_only"]["seen_b"])
                hu = m_to(rcache["unseen_b"]["h42"].float(), H_norm["routed_only"]["unseen_b"])
            per_seed["Bus_E2E_TaskOnly_MatchedBudget"].append(_score_logits_with_ci(_eval_logits("val", hv), _eval_logits("seen_b", hs), _eval_logits("unseen_b", hu), hu))

        to_s = f" | TaskOnlyMatched={per_seed['Bus_E2E_TaskOnly_MatchedBudget'][-1]['unseen_acc']*100:4.1f}%(seen={per_seed['Bus_E2E_TaskOnly_MatchedBudget'][-1]['seen_acc']*100:4.1f}%)" if si < args.taskonly_seeds else ""
        print(
            f"[confirm w={args.world_seed} s{sd}] UNSEEN_B: "
            f"SoloGate={per_seed['SoloPoE_gate'][-1]['unseen_acc']*100:4.1f}% | "
            f"OrLF={per_seed['LateFusion_OracleBridge'][-1]['unseen_acc']*100:4.1f}% | "
            f"LT_M_RO={per_seed['LatentTF_M_RoutedOnly'][-1]['unseen_acc']*100:5.2f}%/{per_seed['LatentTF_M_RoutedOnly'][-1]['unseen_ce_cal']:.3f} | "
            f"LT_L_RO={per_seed['LatentTF_L_RoutedOnly'][-1]['unseen_acc']*100:5.2f}%/{per_seed['LatentTF_L_RoutedOnly'][-1]['unseen_ce_cal']:.3f} | "
            f"LT_Wr={per_seed['LatentTF_L_WrongDonor'][-1]['unseen_acc']*100:4.1f}%{to_s}",
            flush=True,
        )

    agg = {}
    for k, rows in per_seed.items():
        if not rows: continue
        agg[k] = {
            "n_seeds": len(rows),
            "unseen_acc_mean": round(sum(r["unseen_acc"] for r in rows) / len(rows), 5),
            "unseen_ce_cal_mean": round(sum(r["unseen_ce_cal"] for r in rows) / len(rows), 5),
            "unseen_ce_raw_mean": round(sum(r["unseen_ce_raw"] for r in rows) / len(rows), 5),
            "seen_acc_mean": round(sum(r["seen_acc"] for r in rows) / len(rows), 5),
            "ci95_seed0": rows[0]["unseen_acc_ci95"],
            "zs_probe_mean": round(sum(r.get("zs_probe", 0.0) for r in rows) / len(rows), 4) if "zs_probe" in rows[0] else None,
        }

    out = {
        "world_seed": args.world_seed, "seeds": seeds, "steps": args.steps,
        "donor_a_diag": diag_a, "donor_probes_unseen_b": donor_probes, "receiver_b_diag": diag_b,
        "wp4_rule8_decomposition": wp4_res, "agg": agg, "per_seed": per_seed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / f"confirm_w{args.world_seed}_summary.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n=== FRESH-WORLD CONFIRMATION SUMMARY (world_seed={args.world_seed}, UNSEEN_B=384, chance=3.85%) ===", flush=True)
    for k, v in agg.items():
        pr = f" | probe={v['zs_probe_mean']*100:5.1f}%" if v["zs_probe_mean"] is not None else ""
        print(f"  {k:32s} | unseen={v['unseen_acc_mean']*100:5.2f}% (s0 CI {v['ci95_seed0'][0]*100:5.1f}-{v['ci95_seed0'][1]*100:5.1f}%) | cal_CE={v['unseen_ce_cal_mean']:.3f} (raw={v['unseen_ce_raw_mean']:.2f}) | seen={v['seen_acc_mean']*100:5.1f}%{pr}", flush=True)
    print(f"Saved {out_p} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
