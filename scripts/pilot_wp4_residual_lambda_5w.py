"""90-second apples-to-apples WP4 Residual Ridge (`h_self + W(X_donor)`) Val-Tuned λ Sweep
across:
  1. True Expert-Resident `L47` (`w42`, ZERO dense adapters): `full_L47_1L`, `full_5L`, `target4`,
     `other124`, `attn_5L`, `pre_l47_4L`, plus surgical `Knockout_Target4` & `Knockout_Top4Other`!
  2. All 5 cached split-composition worlds (`w42, 101, 202, 303, 404`) on `cum_routed_only`,
     directly matching `pilot_split30b_rule8_decomp.py` (`Δh42 = Y - h_self`), settling Opus M1!

Runs strictly on x4 GPU 0 (`CUDA_VISIBLE_DEVICES=0`) in ~90s.
"""
from __future__ import annotations

import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import expert_resident_30b as er, split_compose_30b as sc30
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id
from scripts.pilot_expert_resident_30b import LAMBDA_GRID, _build_nemo_cache, _score_h42_on_nemo
from scripts.pilot_probe import hf_id_of
from scripts.pilot_split_compose_30b import _paired_t


def _eval_residual_ridge_grid(stack_n, X_tr, X_va, X_un, hs_tr, hs_va, hs_un, Y_tr, Y_va, rcache, ans_t_n, ub, dev):
    """EXACT apples-to-apples WP4 ridge matching `pilot_split30b_rule8_decomp.py`:
      1. `fit_auto_op_projector(h_self, Y_tr, lam=1e4, rank=3)` -> clean 3-dim op baseline `pred_rx`
      2. Standardize `X_donor` slots strictly on `b_train` (`(X - mu) / rms`)
      3. Sweep donor ridge `λ ∈ {1e1, 3e1, ..., 1e6}` on `res_Y_tr = Y_tr - pred_rx_tr`, selecting
         `λ*` strictly on `b_val` (both `val_mse` and `val_ce_cal`), alongside original `λ = 1000`!"""
    rx_mu, y_mu, W_rx = sc30.fit_auto_op_projector(hs_tr.to(dev), Y_tr.float().to(dev), lam=1e4, rank=3)
    pred_rx_tr = (y_mu + (hs_tr.float().to(dev) - rx_mu) @ W_rx).cpu()
    pred_rx_va = (y_mu + (hs_va.float().to(dev) - rx_mu) @ W_rx).cpu()
    pred_rx_un = (y_mu + (hs_un.float().to(dev) - rx_mu) @ W_rx).cpu()
    res_Y_tr = Y_tr.float() - pred_rx_tr
    res_Y_va = Y_va.float() - pred_rx_va
    dy_var = float(res_Y_va.var().clamp_min(1e-6).item())

    # Standardize donor slots on train only (matching rule8_decomp.py:285-287)
    mu_f = X_tr.float().mean(0, keepdim=True)
    rms_f = X_tr.float().sub(mu_f).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
    Xn_tr = (X_tr.float() - mu_f) / rms_f
    Xn_va = (X_va.float() - mu_f) / rms_f
    Xn_un = (X_un.float() - mu_f) / rms_f

    best_mse, best_ce, fixed_1e3, best_w = None, None, None, None
    for lam in LAMBDA_GRID:
        W, xm, ym, _ = er.fit_ridge_closed_form(Xn_tr, res_Y_tr, lam=lam)
        p_va = pred_rx_va + er.apply_linear_map(Xn_va, W, xm, ym)
        p_un = pred_rx_un + er.apply_linear_map(Xn_un, W, xm, ym)
        v_nmse = float(F.mse_loss(p_va, Y_va.float()).item()) / dy_var
        sc = _score_h42_on_nemo(stack_n, p_va.to(dev), p_un.to(dev), rcache, ans_t_n, ub, dev)
        rec = {"lam": lam, "val_nmse": round(v_nmse, 5), **sc}
        if lam == 1000.0:
            fixed_1e3 = rec
        if best_mse is None or v_nmse < best_mse["val_nmse"]:
            best_mse = rec
            best_w = (W, xm, ym, mu_f, rms_f, pred_rx_va, pred_rx_un)
        if best_ce is None or sc["val_ce_cal"] < best_ce["val_ce_cal"]:
            best_ce = rec
    return {"fixed_1e3": fixed_1e3, "best_by_val_mse": best_mse, "best_by_val_ce_cal": best_ce, "_best_w": best_w}


def main() -> int:
    t0 = time.time()
    cfg = PilotConfig.from_yaml("configs/pilot_qn.yaml")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_n = pad_id(tok_n)

    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)

    # PART 1: Expert-resident w42 with residual WP4 (`h_self + W(X_donor)`)!
    w42 = sc30.NaturalSplitWorld30B.build(seed=42, ent_per_b=4)
    recs42 = {k: w42.comp_records(getattr(w42, f"e_{k}" if k != "unseen_b" else "e_test_unseen_b"), use_g_b=True) for k in ("train", "val", "unseen_b")}
    ans_t_n = torch.tensor([tok_n.encode(s, add_special_tokens=False)[0] for s in w42.ans_strs], dtype=torch.long, device=dev)
    ub42 = [r["b"] for r in recs42["unseen_b"]]
    rc42 = torch.load("results/split_compose_30b/recv_b_upper_lora.pt", map_location="cpu", weights_only=False)
    lb42, rcache42, Y42 = _build_nemo_cache(stack_n, w42, recs42, tok_n, pad_n, rc42["lora_b"], dev)
    hs_tr, hs_va, hs_un = rcache42["train"]["h42"], rcache42["val"]["h42"], rcache42["unseen_b"]["h42"]

    sp_er = torch.load("results/expert_resident_30b/donor_a_expert_resident_w42.pt", map_location="cpu", weights_only=False)["splits"]
    wr_perm = torch.roll(torch.arange(len(ub42)), shifts=len(ub42) // 2)

    er_res = {}
    with torch.no_grad(), lb42.attach(stack_n):
        for ch in ("full_L47_1L", "target4_L47_1L", "other124_L47_1L", "full_5L", "attn_5L", "pre_l47_4L"):
            rg = _eval_residual_ridge_grid(
                stack_n, sp_er["train"][ch].float(), sp_er["val"][ch].float(), sp_er["unseen_b"][ch].float(),
                hs_tr, hs_va, hs_un, Y42["train"], Y42["val"], rcache42, ans_t_n, ub42, dev,
            )
            W, xm, ym, mu_f, rms_f, prx_va, prx_un = rg.pop("_best_w")
            er_res[ch] = rg
            b = rg["best_by_val_mse"]
            print(f"  [ResWP4 ER] {ch:16s} | λ*={b['lam']:g} -> acc={b['unseen_acc']:.4f} {b['unseen_acc_ci95']} cal_CE={b['unseen_ce_cal']:.4f}", flush=True)
            if ch in ("full_L47_1L", "full_5L"):
                sfx = "L47_1L" if ch == "full_L47_1L" else "5L"
                p_va = (prx_va + er.apply_linear_map((sp_er["val"][ch].float() - mu_f) / rms_f, W, xm, ym)).to(dev)
                for kt, kX in [
                    ("Knockout_Target4", sp_er["unseen_b"][f"ko_target4_{sfx}"].float()),
                    ("Knockout_Top4Other", sp_er["unseen_b"][f"ko_top4other_{sfx}"].float()),
                    ("WrongDonor", sp_er["unseen_b"][ch].float()[wr_perm]),
                ]:
                    p_ko = (prx_un + er.apply_linear_map((kX - mu_f) / rms_f, W, xm, ym)).to(dev)
                    sc_ko = _score_h42_on_nemo(stack_n, p_va, p_ko, rcache42, ans_t_n, ub42, dev)
                    er_res[f"{ch}__{kt}"] = sc_ko
                    print(f"    -> [CAUSAL] {ch} under {kt:18s}: acc={sc_ko['unseen_acc']:.4f} {sc_ko['unseen_acc_ci95']} cal_CE={sc_ko['unseen_ce_cal']:.4f}", flush=True)
        # Closed-form residual Procrustes on full_L47_1L (using exact pred_rx op baseline)!
        rx_mu42, y_mu42, W_rx42 = sc30.fit_auto_op_projector(hs_tr.to(dev), Y42["train"].float().to(dev), lam=1e4, rank=3)
        prx_tr42 = (y_mu42 + (hs_tr.float().to(dev) - rx_mu42) @ W_rx42).cpu()
        prx_va42 = (y_mu42 + (hs_va.float().to(dev) - rx_mu42) @ W_rx42).cpu()
        prx_un42 = (y_mu42 + (hs_un.float().to(dev) - rx_mu42) @ W_rx42).cpu()
        Wp, xmp, ymp, sp_s = er.fit_procrustes_scaled(sp_er["train"]["full_L47_1L"].float(), Y42["train"].float() - prx_tr42)
        sc_p = _score_h42_on_nemo(
            stack_n,
            (prx_va42 + er.apply_linear_map(sp_er["val"]["full_L47_1L"].float(), Wp, xmp, ymp)).to(dev),
            (prx_un42 + er.apply_linear_map(sp_er["unseen_b"]["full_L47_1L"].float(), Wp, xmp, ymp)).to(dev),
            rcache42, ans_t_n, ub42, dev,
        )
        er_res["Procrustes_Residual_full_L47_1L"] = {"scale": round(sp_s, 5), **sc_p}
        print(f"  [ResProcrustes ER L47] s={sp_s:.4f} -> acc={sc_p['unseen_acc']:.4f} {sc_p['unseen_acc_ci95']} cal_CE={sc_p['unseen_ce_cal']:.4f}", flush=True)

    del lb42, rcache42, Y42
    gc.collect()

    # PART 2: 5-world residual WP4 val-tuned λ sweep + residual Procrustes on `cum_routed_only`!
    prev = json.loads(Path("results/expert_resident_30b/expert_resident_30b_summary.json").read_text())
    worlds_out = {}
    acc_1e3, acc_mse, acc_ce, acc_proc, acc_mlp, acc_ltf = [], [], [], [], [], []
    ce_mse, ce_ltf = [], []
    for w in (42, 101, 202, 303, 404):
        ww = sc30.NaturalSplitWorld30B.build(seed=w, ent_per_b=4)
        rr = {k: ww.comp_records(getattr(ww, f"e_{k}" if k != "unseen_b" else "e_test_unseen_b"), use_g_b=True) for k in ("train", "val", "unseen_b")}
        ub = [r["b"] for r in rr["unseen_b"]]
        if w == 42:
            dc = torch.load("results/split_compose_30b/donor_a_routed_only_cache.pt", map_location="cpu", weights_only=False)
            X_tr, X_va, X_un = dc["train"]["cum_routed_only"][:, 1:].float(), dc["val"]["cum_routed_only"][:, 1:].float(), dc["unseen_b"]["cum_routed_only"][:, 1:].float()
            rc_w = torch.load("results/split_compose_30b/recv_b_upper_lora.pt", map_location="cpu", weights_only=False)
        else:
            dc = torch.load(f"results/split_compose_30b_w{w}/donor_a_confirm.pt", map_location="cpu", weights_only=False)
            X_tr, X_va, X_un = dc["decomp"]["train"]["cum_routed_only"][:, 1:].float(), dc["decomp"]["val"]["cum_routed_only"][:, 1:].float(), dc["decomp"]["unseen_b"]["cum_routed_only"][:, 1:].float()
            rc_w = torch.load(f"results/split_compose_30b_w{w}/recv_b_confirm.pt", map_location="cpu", weights_only=False)

        lb, rcache, Y_w = _build_nemo_cache(stack_n, ww, rr, tok_n, pad_n, rc_w["lora_b"], dev)
        h_tr, h_va, h_un = rcache["train"]["h42"], rcache["val"]["h42"], rcache["unseen_b"]["h42"]
        with torch.no_grad(), lb.attach(stack_n):
            rg = _eval_residual_ridge_grid(stack_n, X_tr, X_va, X_un, h_tr, h_va, h_un, Y_w["train"], Y_w["val"], rcache, ans_t_n, ub, dev)
            rg.pop("_best_w")
            rx_mu_w, y_mu_w, W_rx_w = sc30.fit_auto_op_projector(h_tr.to(dev), Y_w["train"].float().to(dev), lam=1e4, rank=3)
            prx_tr_w = (y_mu_w + (h_tr.float().to(dev) - rx_mu_w) @ W_rx_w).cpu()
            prx_va_w = (y_mu_w + (h_va.float().to(dev) - rx_mu_w) @ W_rx_w).cpu()
            prx_un_w = (y_mu_w + (h_un.float().to(dev) - rx_mu_w) @ W_rx_w).cpu()
            Wp, xmp, ymp, sp_s = er.fit_procrustes_scaled(X_tr[:, -1, :], Y_w["train"].float() - prx_tr_w)
            sc_proc = _score_h42_on_nemo(
                stack_n,
                (prx_va_w + er.apply_linear_map(X_va[:, -1, :], Wp, xmp, ymp)).to(dev),
                (prx_un_w + er.apply_linear_map(X_un[:, -1, :], Wp, xmp, ymp)).to(dev),
                rcache, ans_t_n, ub, dev,
            )
        wprev = prev["stage_c_five_world_baselines"]["worlds"][f"w{w}"]
        ltf_a = wprev["LatentTF_L_5_58M_ref"]["unseen_acc_mean"]
        ltf_c = wprev["LatentTF_L_5_58M_ref"]["unseen_ce_cal_mean"]
        mlp_a = wprev["MatchedMLP_5_62M"]["unseen_acc_mean"]
        worlds_out[f"w{w}"] = {**rg, "Procrustes_Residual_L47": {"scale": round(sp_s, 5), **sc_proc}}
        acc_1e3.append(rg["fixed_1e3"]["unseen_acc"])
        acc_mse.append(rg["best_by_val_mse"]["unseen_acc"])
        acc_ce.append(rg["best_by_val_ce_cal"]["unseen_acc"])
        ce_mse.append(rg["best_by_val_mse"]["unseen_ce_cal"])
        acc_proc.append(sc_proc["unseen_acc"])
        acc_mlp.append(mlp_a); acc_ltf.append(ltf_a); ce_ltf.append(ltf_c)
        print(
            f"  [ResWP4 5W w={w:3d}] 1e3={rg['fixed_1e3']['unseen_acc']:.4f} | "
            f"λ*_mse({rg['best_by_val_mse']['lam']:g})={rg['best_by_val_mse']['unseen_acc']:.4f} | "
            f"λ*_ce({rg['best_by_val_ce_cal']['lam']:g})={rg['best_by_val_ce_cal']['unseen_acc']:.4f} | "
            f"ResProcrustes={sc_proc['unseen_acc']:.4f} | MatchedMLP={mlp_a:.4f} | LatentTF_L={ltf_a:.4f}",
            flush=True,
        )
        del lb, rcache, Y_w
        gc.collect()

    agg = {
        "ResWP4_fixed_1e3_mean": round(sum(acc_1e3) / 5, 5),
        "ResWP4_val_mse_mean": round(sum(acc_mse) / 5, 5),
        "ResWP4_val_ce_mean": round(sum(acc_ce) / 5, 5),
        "ResProcrustes_L47_mean": round(sum(acc_proc) / 5, 5),
        "MatchedMLP_mean": round(sum(acc_mlp) / 5, 5),
        "LatentTF_L_mean": round(sum(acc_ltf) / 5, 5),
        "paired_LatentTF_vs_ResWP4_val_mse_acc": _paired_t(acc_ltf, acc_mse),
        "paired_LatentTF_vs_ResWP4_val_ce_acc": _paired_t(acc_ltf, acc_ce),
        "paired_LatentTF_vs_ResWP4_val_mse_ce_cal": _paired_t(ce_ltf, ce_mse),
        "paired_MatchedMLP_vs_ResWP4_val_mse_acc": _paired_t(acc_mlp, acc_mse),
    }
    print("\n=== APPLES-TO-APPLES RESIDUAL WP4 5-WORLD AGGREGATE ===", flush=True)
    print(json.dumps(agg, indent=2), flush=True)
    out = {"elapsed_s": round(time.time() - t0, 1), "expert_resident_w42_residual_wp4": er_res, "five_world_residual_wp4": {"worlds": worlds_out, "aggregate": agg}}
    Path("results/expert_resident_30b/residual_wp4_lambda_summary.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
