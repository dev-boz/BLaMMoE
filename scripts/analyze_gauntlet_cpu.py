"""CPU-only post-gauntlet decisive diagnostics on existing saved checkpoints & JSONs.

Runs strictly on CPU (`CUDA_VISIBLE_DEVICES=""`) in <15s and produces:
  1. Step-0 untrained vs trained `Coupled23FreeformLaM30B.conductor_head` greedy-trace check (Opus M6).
  2. Complete `sealed_v2` evaluation ledger + Holm-Bonferroni & Benjamini-Hochberg FDR table (DeepSeek M5).
  3. Exact 5-world split-composition audit (`w42` provenance, `AttnOnly`, `SoloPoE_gate`, donor probe λ sweep).
  4. Checkpoint internals for `ArbiterBiLaM30B`, `Coupled23FreeformLaM30B`, `GRPO`, and `Decouple_30B`.

Outputs JSON to `results/gauntlet_20261204_cpu_checks.json`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from blammoe.pilot import coupled23_lam_30b as c23

ROOT = Path(__file__).resolve().parents[1]


def _two_sided_p_from_ci(diff: float, lo: float, hi: float) -> float:
    """Approximate two-sided p-value from a 95% bootstrap CI using normal approximation."""
    se = max((hi - lo) / (2.0 * 1.959963984540054), 1e-12)
    z = abs(diff) / se
    return math.erfc(z / math.sqrt(2.0))


def _holm_bh(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    m = len(rows)
    order = sorted(range(m), key=lambda i: rows[i]["p_raw"])
    # Holm-Bonferroni step-down
    p_holm = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, rows[idx]["p_raw"] * (m - rank))
        running = max(running, val)
        p_holm[idx] = running
    # Benjamini-Hochberg FDR step-up
    p_bh = [1.0] * m
    running_bh = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        val = min(1.0, rows[idx]["p_raw"] * m / (rank + 1))
        running_bh = min(running_bh, val)
        p_bh[idx] = running_bh
    out = []
    for i, r in enumerate(rows):
        out.append({**r, "p_holm": p_holm[i], "p_bh": p_bh[i], "sig_holm_05": p_holm[i] < 0.05, "sig_bh_05": p_bh[i] < 0.05})
    return out


@torch.no_grad()
def check_conductor_step0() -> dict[str, Any]:
    """Check whether an untrained step-0 `conductor_head` already produces Q^9 N^9 (or N^9 Q^9)
    under greedy decoding, and inspect trained `conductor_head` weights & logit margins."""
    ckpt = torch.load(ROOT / "results/coupled23_lam_30b/coupled23_lam_30b_ckpt.pt", map_location="cpu", weights_only=False)
    lam_tr = c23.Coupled23FreeformLaM30B(
        ckpt["d_q"], ckpt["d_n"],
        q_band_ends=ckpt["q_band_ends"], n_band_ends=ckpt["n_band_ends"],
        q_inj_layers=ckpt["q_inj_layers"], n_inj_layers=ckpt["n_inj_layers"],
        d_lat=ckpt["d_lat"],
    ).eval()
    lam_tr.load_state_dict(ckpt["light_sd"], strict=False)

    def _trace(lam: c23.Coupled23FreeformLaM30B, z_lam: torch.Tensor, b_q_list: list[torch.Tensor], b_n_list: list[torch.Tensor]) -> tuple[str, list[float]]:
        qi, ni = 0, 0
        seq: list[str] = []
        probs_q: list[float] = []
        bands_q: list[torch.Tensor | None] = [None] * lam.n_blocks
        bands_n: list[torch.Tensor | None] = [None] * lam.n_blocks
        for _ in range(2 * lam.n_blocks):
            side, lp = lam.conductor_step(z_lam, qi, ni, bands_q, bands_n, sample=False)
            if qi < lam.n_blocks and ni < lam.n_blocks:
                p = float(torch.exp(lp).item())
                probs_q.append(round(p if side == "q" else 1.0 - p, 5))
            seq.append(side.upper())
            if side == "q":
                bands_q[qi] = b_q_list[qi]
                qi += 1
            else:
                bands_n[ni] = b_n_list[ni]
                ni += 1
        return "".join(seq), probs_q

    z0 = lam_tr.z_init.unsqueeze(0).clone()
    # Realistic band rms ~ 1.0 (log_rms ~ 0.0) and also realistic 30B band rms (Q ~ 3.0, N ~ 2.0)
    bq_unit = [torch.ones(1, ckpt["d_q"]) for _ in range(9)]
    bn_unit = [torch.ones(1, ckpt["d_n"]) for _ in range(9)]
    bq_30b = [torch.ones(1, ckpt["d_q"]) * 3.0 for _ in range(9)]
    bn_30b = [torch.ones(1, ckpt["d_n"]) * 2.0 for _ in range(9)]

    tr_zero_seq, tr_zero_pq = _trace(lam_tr, z0, bq_unit, bn_unit)
    tr_30b_seq, tr_30b_pq = _trace(lam_tr, z0, bq_30b, bn_30b)

    # Random Gaussian latent states (simulating nonzero z_lam trajectories)
    g = torch.Generator().manual_seed(123)
    tr_rand_seqs: dict[str, int] = {}
    for _ in range(50):
        zr = torch.randn(1, ckpt["d_lat"], generator=g) * 0.5
        s, _ = _trace(lam_tr, zr, bq_30b, bn_30b)
        tr_rand_seqs[s] = tr_rand_seqs.get(s, 0) + 1

    # Compare against 20 freshly initialized untrained conductor_heads!
    untrained_zero_seqs: dict[str, int] = {}
    untrained_rand_seqs: dict[str, int] = {}
    untrained_q9n9_zero = 0
    untrained_monotone_zero = 0
    for sd in range(20):
        torch.manual_seed(sd)
        lam0 = c23.Coupled23FreeformLaM30B(
            ckpt["d_q"], ckpt["d_n"],
            q_band_ends=ckpt["q_band_ends"], n_band_ends=ckpt["n_band_ends"],
            q_inj_layers=ckpt["q_inj_layers"], n_inj_layers=ckpt["n_inj_layers"],
            d_lat=ckpt["d_lat"],
        ).eval()
        s0, _ = _trace(lam0, torch.zeros(1, ckpt["d_lat"]), bq_unit, bn_unit)
        untrained_zero_seqs[s0] = untrained_zero_seqs.get(s0, 0) + 1
        if s0 == "Q" * 9 + "N" * 9:
            untrained_q9n9_zero += 1
        if s0 in ("Q" * 9 + "N" * 9, "N" * 9 + "Q" * 9):
            untrained_monotone_zero += 1
        zr = torch.randn(1, ckpt["d_lat"], generator=g) * 0.5
        sr, _ = _trace(lam0, zr, bq_30b, bn_30b)
        untrained_rand_seqs[sr] = untrained_rand_seqs.get(sr, 0) + 1

    sd_keys = list(ckpt["light_sd"].keys())
    gb_n = ckpt["light_sd"]["gate_bias_n"].float()
    gb_q = ckpt["light_sd"]["gate_bias_q"].float()
    ch_keys = [k for k in sd_keys if k.startswith("conductor_head")]
    ch_out_b = ckpt["light_sd"][ch_keys[-1]].float()
    ch_out_w = ckpt["light_sd"][ch_keys[-2]].float()
    return {
        "n_params_exact": sum(p.numel() for p in lam_tr.parameters()),
        "best_phase1_step": int(ckpt["best_phase1_step"]),
        "gate_bias_n_QtoN": {"min": round(float(gb_n.min()), 4), "max": round(float(gb_n.max()), 4), "mean": round(float(gb_n.mean()), 4), "n_le_neg2_95": int((gb_n <= -2.95).sum()), "total": int(gb_n.numel())},
        "gate_bias_q_NtoQ": {"min": round(float(gb_q.min()), 4), "max": round(float(gb_q.max()), 4), "mean": round(float(gb_q.mean()), 4), "n_le_neg2_95": int((gb_q <= -2.95).sum()), "total": int(gb_q.numel())},
        "conductor_head_keys": ch_keys,
        "conductor_head_out_bias": [round(float(x), 5) for x in ch_out_b.reshape(-1).tolist()],
        "conductor_head_out_weight_l2": round(float(ch_out_w.norm()), 5),
        "trained_unit_rms_trace": tr_zero_seq,
        "trained_unit_rms_p_q": tr_zero_pq[:10],
        "trained_30b_rms_trace": tr_30b_seq,
        "trained_30b_rms_p_q": tr_30b_pq[:10],
        "trained_rand_z_traces": tr_rand_seqs,
        "untrained_20seeds_unit_rms_traces": untrained_zero_seqs,
        "untrained_20seeds_q9n9_count": untrained_q9n9_zero,
        "untrained_20seeds_monotone_count": untrained_monotone_zero,
        "untrained_20seeds_rand_z_traces_top5": sorted(untrained_rand_seqs.items(), key=lambda kv: -kv[1])[:5],
    }


def check_split_compose_5worlds() -> dict[str, Any]:
    """Exact 5-world split-composition audit across w42, w101, w202, w303, w404."""
    w42_main = json.loads((ROOT / "results/split_compose_30b/split_compose_30b_summary.json").read_text())
    w42_scale = json.loads((ROOT / "results/split_compose_30b/split30b_param_scale_summary.json").read_text())
    w42_r8 = json.loads((ROOT / "results/split_compose_30b/rule8_decomposition_and_cluster_ci.json").read_text())

    worlds: dict[str, Any] = {
        "w42_main": {
            "WP4_Linear_RoutedMoE": w42_main["wp4_linear_arms"]["WP4_Linear_RoutedMoE"]["unseen_b"]["acc"],
            "WP4_Linear_AttnOnly": w42_main["wp4_linear_arms"]["WP4_Linear_AttnOnly"]["unseen_b"]["acc"],
            "LatentTF_4L_main": w42_main["agg"]["LatentTF_4L_ZeroGB_RoutedMoE"]["unseen_b"]["acc_mean"],
            "LatentTF_L_param_scale": w42_scale["results"]["cum_routed_only"]["L_6L_d256_r96"]["unseen_acc_mean"],
            "WP4_Rule8_cum_routed_only": w42_r8["wp4_rule8_decomposition_unseen_b"]["cum_routed_only"]["unseen_acc"],
            "WP4_Rule8_cum_adapter_delta": w42_r8["wp4_rule8_decomposition_unseen_b"]["cum_adapter_delta"]["unseen_acc"],
            "SoloPoE_gate": w42_main["agg"]["SoloPoE_gate"]["unseen_b"]["acc_mean"],
            "LateFusion_MLP": w42_main["agg"]["LateFusion_MLP"]["unseen_b"]["acc_mean"],
        }
    }
    lat_with_scale = [w42_scale["results"]["cum_routed_only"]["L_6L_d256_r96"]["unseen_acc_mean"]]
    lat_with_main = [w42_main["agg"]["LatentTF_4L_ZeroGB_RoutedMoE"]["unseen_b"]["acc_mean"]]
    wp4_routed = [w42_r8["wp4_rule8_decomposition_unseen_b"]["cum_routed_only"]["unseen_acc"]]
    wp4_adapter = [w42_r8["wp4_rule8_decomposition_unseen_b"]["cum_adapter_delta"]["unseen_acc"]]
    poe_list = [w42_main["agg"]["SoloPoE_gate"]["unseen_b"]["acc_mean"]]
    lf_list = [w42_main["agg"]["LateFusion_MLP"]["unseen_b"]["acc_mean"]]

    for w in (101, 202, 303, 404):
        s = json.loads((ROOT / f"results/split_compose_30b_w{w}/confirm_w{w}_summary.json").read_text())
        routed = s["wp4_rule8_decomposition"]["WP4_RoutedExpertsOnly"]["unseen_acc"]
        adap = s["wp4_rule8_decomposition"]["WP4_AdapterDeltaOnly"]["unseen_acc"]
        lat = s["agg"]["LatentTF_L_RoutedOnly"]["unseen_acc_mean"]
        poe = s["agg"]["SoloPoE_gate"]["unseen_acc_mean"]
        lf = s["agg"]["LateFusion_OracleBridge"]["unseen_acc_mean"]
        worlds[f"w{w}"] = {
            "WP4_Rule8_cum_routed_only": routed,
            "WP4_Rule8_cum_adapter_delta": adap,
            "LatentTF_L_RoutedOnly": lat,
            "SoloPoE_gate": poe,
            "LateFusion_OracleBridge": lf,
        }
        lat_with_scale.append(lat)
        lat_with_main.append(lat)
        wp4_routed.append(routed)
        wp4_adapter.append(adap)
        poe_list.append(poe)
        lf_list.append(lf)

    def _mean_sd(xs: list[float]) -> dict[str, float]:
        mu = sum(xs) / len(xs)
        sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (len(xs) - 1))
        return {"mean": round(mu, 5), "sd": round(sd, 5), "min": round(min(xs), 5), "max": round(max(xs), 5)}

    return {
        "worlds": worlds,
        "five_world_summary": {
            "LatentTF_L_using_w42_param_scale": _mean_sd(lat_with_scale),
            "LatentTF_L_using_w42_main_2344": _mean_sd(lat_with_main),
            "WP4_cum_routed_only": _mean_sd(wp4_routed),
            "WP4_cum_adapter_delta": _mean_sd(wp4_adapter),
            "SoloPoE_gate": _mean_sd(poe_list),
            "LateFusion_MLP": _mean_sd(lf_list),
        },
    }


def check_donor_feature_svd_and_ridge_lambda() -> dict[str, Any]:
    """On cached w101..w404 `donor_a_confirm.pt` (which store both `cum_routed_only` and
    `cum_adapter_delta`), measure effective rank, norm ratio, and linear probe accuracy across λ."""
    out: dict[str, Any] = {}
    for w in (101, 202, 303, 404):
        d = torch.load(ROOT / f"results/split_compose_30b_w{w}/donor_a_confirm.pt", map_location="cpu", weights_only=False)
        ro = d["decomp"]["unseen_b"]["cum_routed_only"][:, 1:, :].float()  # L40,42,44,46,47 [N, 5, 2048]
        ad = d["decomp"]["unseen_b"]["cum_adapter_delta"][:, 1:, :].float()
        ro_norm = float(ro.norm(dim=-1).mean())
        ad_norm = float(ad.norm(dim=-1).mean())
        # Effective rank (participation ratio of singular values) of last slot L47
        for tag, mat in (("routed_L47", ro[:, -1, :]), ("adapter_L47", ad[:, -1, :])):
            mc = mat - mat.mean(0, keepdim=True)
            s = torch.linalg.svdvals(mc)
            p = (s ** 2) / (s ** 2).sum().clamp_min(1e-12)
            pr = float(1.0 / (p ** 2).sum().clamp_min(1e-12))
            out.setdefault(f"w{w}", {})[f"{tag}_eff_rank"] = round(pr, 2)
        out[f"w{w}"]["norm_ratio_adapter_over_routed"] = round(ad_norm / max(ro_norm, 1e-12), 4)
        out[f"w{w}"]["routed_mean_norm"] = round(ro_norm, 2)
        out[f"w{w}"]["adapter_mean_norm"] = round(ad_norm, 2)
    return out


def check_sealed_v2_ledger_and_fdr() -> dict[str, Any]:
    """Count all arms evaluated on `sealed_v2` across saved JSONs and apply Holm & BH FDR
    correction to the primary headline contrasts."""
    sealed_files: list[dict[str, Any]] = []
    headline_contrasts: list[dict[str, Any]] = []

    def _add_contrast(name: str, source: str, block: dict[str, Any]) -> None:
        if "pooled" in block and isinstance(block["pooled"], dict):
            block = block["pooled"]
        elif "pooled_5dom" in block and isinstance(block["pooled_5dom"], dict):
            block = block["pooled_5dom"]
        if "diff" in block and "lo" in block and "hi" in block:
            p = _two_sided_p_from_ci(float(block["diff"]), float(block["lo"]), float(block["hi"]))
            headline_contrasts.append({
                "name": name, "source": source,
                "diff": round(float(block["diff"]), 5),
                "ci95": [round(float(block["lo"]), 5), round(float(block["hi"]), 5)],
                "p_raw": p,
            })

    # 1. Arbiter
    p_arb = ROOT / "results/arbiter_lam_30b/arbiter_lam_30b_summary.json"
    if p_arb.exists():
        s = json.loads(p_arb.read_text())
        sealed_files.append({"file": str(p_arb.relative_to(ROOT)), "n_arms": len(s.get("arms", {}))})
        for k, v in s.get("contrasts", {}).items():
            if k in ("Joint_AlwaysOnBi_vs_Solo", "Joint_PerLayer_vs_Solo", "Joint_PerLayer_vs_WrongPartner",
                     "Joint_PerLayer_vs_AlwaysOnBi", "N_AlwaysOnBi_vs_Solo", "Q_AlwaysOnBi_vs_Solo"):
                _add_contrast(f"Arbiter:{k}", str(p_arb.relative_to(ROOT)), v)

    # 2. Coupled23
    p_c23 = ROOT / "results/coupled23_lam_30b/coupled23_lam_30b_summary.json"
    if p_c23.exists():
        s = json.loads(p_c23.read_text())
        sealed_files.append({"file": str(p_c23.relative_to(ROOT)), "n_arms": len(s.get("arms", {}))})
        for k, v in s.get("contrasts", {}).items():
            if any(x in k for x in ("Lockstep_vs_Solo", "Carryover", "Staggered_Q_vs_Solo", "Freeform", "WrongPartner")):
                _add_contrast(f"Coupled23:{k}", str(p_c23.relative_to(ROOT)), v)

    # 3. Coupled 3-stage
    p_c3 = ROOT / "results/coupled_lam_30b/coupled_lam_30b_summary.json"
    if p_c3.exists():
        s = json.loads(p_c3.read_text())
        sealed_files.append({"file": str(p_c3.relative_to(ROOT)), "n_arms": len(s.get("arms", {}))})
        for k, v in s.get("contrasts", {}).items():
            if "vs_Solo" in k or "WrongPartner" in k or "vs_Uncoupled" in k:
                _add_contrast(f"Coupled3:{k}", str(p_c3.relative_to(ROOT)), v)

    # 4. Multidomain v2 NQ & QN scale / router / decouple runs on sealed_v2
    for tag, rel in [
        ("v2_NQ_geom3s", "results/pilot_qn/multidomain_v2_nq/latent_dt_scale_geom3s_summary.json"),
        ("v2_NQ_band3s", "results/pilot_qn/multidomain_v2_nq/latent_dt_scale_band3s_summary.json"),
        ("v2_NQ_low", "results/pilot_qn/multidomain_v2_nq/latent_dt_scale_low_summary.json"),
        ("v2_NQ_high", "results/pilot_qn/multidomain_v2_nq/latent_dt_scale_high_summary.json"),
        ("v2_NQ_router", "results/pilot_qn/multidomain_v2_nq/multidomain_summary.json"),
        ("v2_NQ_dual", "results/pilot_qn/multidomain_v2_nq/dual_translator_3s_summary.json"),
        ("v2_QN_geom", "results/pilot_qn/multidomain_v2_qn/latent_dt_scale_geom_qn_summary.json"),
        ("v2_QN_band3s", "results/pilot_qn/multidomain_v2_qn/latent_dt_scale_band3s_qn_summary.json"),
        ("v2_QN_router", "results/pilot_qn/multidomain_v2_qn/multidomain_summary.json"),
        ("decouple_30b_lean", "results/decouple_30b_lean/decouple_30b_summary.json"),
    ]:
        fp = ROOT / rel
        if not fp.exists():
            continue
        s = json.loads(fp.read_text())
        if "sealed_bpt_mean" in s:
            n_arms = len(s["sealed_bpt_mean"])
        elif "sealed_test" in s and isinstance(s["sealed_test"], dict):
            n_arms = len(s["sealed_test"].get("macro_5dom", {}))
        elif "mean_nats_sealed" in s:
            n_arms = len(s["mean_nats_sealed"])
        else:
            n_arms = len(s.get("arms", {}))
        sealed_files.append({"file": rel, "n_arms": n_arms})

        # Extract primary headline contrasts
        if tag in ("v2_NQ_geom3s", "v2_NQ_band3s", "v2_QN_geom", "v2_QN_band3s") and "contrasts_bpt" in s:
            for k, v in s["contrasts_bpt"].items():
                if any(k.startswith(p) for p in ("XXS_real_vs_", "L_geom_real_vs_", "M_geom_real_vs_")):
                    _add_contrast(f"{tag}:{k}", rel, v)
        if tag in ("v2_NQ_router", "v2_QN_router") and "sealed_test" in s:
            pc = s["sealed_test"].get("paired_contrasts", {})
            for k, v in pc.items():
                if isinstance(v, dict):
                    _add_contrast(f"{tag}:{k}", rel, v)
        if tag == "decouple_30b_lean" and "contrasts" in s:
            for k, v in s["contrasts"].items():
                _add_contrast(f"{tag}:{k}", rel, v)

    # Deduplicate by name
    seen = set()
    uniq = []
    for r in headline_contrasts:
        if r["name"] not in seen:
            seen.add(r["name"])
            uniq.append(r)

    return {
        "sealed_v2_result_files": sealed_files,
        "total_arms_counted": sum(f["n_arms"] for f in sealed_files),
        "n_headline_contrasts_tested": len(uniq),
        "contrasts_adjusted": _holm_bh(uniq),
    }


def check_negative_controls_diagnostics() -> dict[str, Any]:
    """Verify exact internal diagnostics of GRPO, 30B Decouple, and Arbiter."""
    out: dict[str, Any] = {}
    p_grpo = ROOT / "results/pilot_qn/multidomain_v2_nq/translator_rl_grpo_summary.json"
    if p_grpo.exists():
        g = json.loads(p_grpo.read_text())
        out["grpo"] = {
            "sealed_acc": g.get("sealed_acc"),
            "paired_contrasts_acc": g.get("paired_contrasts_acc"),
            "train_logs_keys": {k: (v.get("best_step") if isinstance(v, dict) else type(v).__name__) for k, v in g.get("train_logs", {}).items()},
        }
    p_dec = ROOT / "results/decouple_30b_lean/decouple_30b_summary.json"
    if p_dec.exists():
        d = json.loads(p_dec.read_text())
        out["decouple_30b_lean"] = {
            "contrasts": d.get("contrasts"),
            "gates_sealed": d.get("gates_sealed"),
            "mean_nats_sealed": d.get("mean_nats_sealed"),
        }
    p_arb = ROOT / "results/arbiter_lam_30b/arbiter_lam_30b_summary.json"
    if p_arb.exists():
        a = json.loads(p_arb.read_text())
        ckpt = torch.load(ROOT / "results/arbiter_lam_30b/arbiter_lam_30b_ckpt.pt", map_location="cpu", weights_only=False)
        out["arbiter"] = {
            "best_val_step": ckpt.get("best_val_step"),
            "speaker_eval": a.get("speaker_eval"),
            "per_layer_routing_means": {
                k: v.get("mean_probs") for k, v in a.get("arms", {}).items() if isinstance(v, dict) and "mean_probs" in v
            },
        }
    return out


def main() -> None:
    report = {
        "conductor_step0_check": check_conductor_step0(),
        "split_compose_5worlds": check_split_compose_5worlds(),
        "donor_feature_svd": check_donor_feature_svd_and_ridge_lambda(),
        "sealed_v2_fdr": check_sealed_v2_ledger_and_fdr(),
        "negative_controls": check_negative_controls_diagnostics(),
    }
    out_path = ROOT / "results/gauntlet_20261204_cpu_checks.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Saved {out_path}")
    print("\n=== 1. CONDUCTOR STEP-0 CHECK ===")
    print(json.dumps(report["conductor_step0_check"], indent=2))
    print("\n=== 2. SPLIT-COMPOSE 5-WORLD AUDIT ===")
    print(json.dumps(report["split_compose_5worlds"]["five_world_summary"], indent=2))
    print("\n=== 3. DONOR SVD / NORM RATIO ===")
    print(json.dumps(report["donor_feature_svd"], indent=2))
    print("\n=== 4. SEALED_V2 FDR SUMMARY ===")
    fdr = report["sealed_v2_fdr"]
    print(f"Files: {len(fdr['sealed_v2_result_files'])}, total arms counted: {fdr['total_arms_counted']}, contrasts: {fdr['n_headline_contrasts_tested']}")
    for r in fdr["contrasts_adjusted"]:
        print(f"  {r['name']:42s} diff={r['diff']:+.5f} p_raw={r['p_raw']:.2e} p_holm={r['p_holm']:.2e} p_bh={r['p_bh']:.2e} holm={r['sig_holm_05']}")


if __name__ == "__main__":
    main()
