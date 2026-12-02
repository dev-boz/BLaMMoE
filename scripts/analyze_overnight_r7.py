"""Reproducible CPU-only Round-7 post-hoc analyses & artifact generator.

Persists three auditable JSON artifacts under `<out_dir>/multidomain_v2_nq/`:
  1. `paired_band_vs_cum_3s.json`: exact paired `moe_band (band3s) - moe_cum (geom3s)` 3-seed
     source-cluster CIs on identical `sealed_v2` samples (both raw and own-base-subtracted, plus
     verified base drift).
  2. `multitoken_persist_offset_ci.json`: exact 3-seed source-cluster 95% CIs for offset buckets
     (`t0-3`, `t8-15`, `t20-23`, and `(t20-23) - (t0-3)` drift) plus `Persist_XXS_FT - SinglePos_XXS`
     at `t20-23`.
  3. `band_ridge_r2_table.json`: exact `23 x 9` disjoint `moe_band` val R^2 table computed from
     saved `ridges_moe_band.pt`, `donor_all.pt`, and `reader_all.pt`.

Usage:
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python scripts/analyze_overnight_r7.py configs/pilot_qn.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from blammoe.pilot import probe
from blammoe.pilot.config import PilotConfig
from scripts.pilot_all_layers import _stack_family_raw


def run_paired_band_vs_cum(nq_dir: Path) -> dict:
    plan = json.loads((nq_dir / "plan.json").read_text())
    bn = torch.load(nq_dir / "latent_dt_scale_band3s_nats.pt", map_location="cpu", weights_only=False)
    gn = torch.load(nq_dir / "latent_dt_scale_geom3s_nats.pt", map_location="cpu", weights_only=False)
    srcs = [w["source"] for w in plan["splits"]["sealed_test"] for _ in w["samples"]]
    wins = [w["window"] for w in plan["splits"]["sealed_test"] for _ in w["samples"]]
    src_map = {w["window"]: w["source"] for w in plan["splits"]["sealed_test"]}
    _, wr_cl = probe.pair_partner(wins, src_map, seed=7)
    base_max_abs = float((bn["base"] - gn["base"]).abs().max().item())
    out = {"base_max_abs_diff_nats": base_max_abs, "contrasts_bpt": {}}
    for tier in ("XXS", "L_geom"):
        out["contrasts_bpt"][f"{tier}_band_minus_cum_raw"] = probe.seed_doc_bootstrap(bn[f"{tier}_real"], gn[f"{tier}_real"], srcs)
        out["contrasts_bpt"][f"{tier}_band_minus_cum_ownbase"] = probe.seed_doc_bootstrap(
            bn[f"{tier}_real"] - bn["base"], gn[f"{tier}_real"] - gn["base"], srcs
        )
        out["contrasts_bpt"][f"{tier}_wr_band_minus_cum_raw"] = probe.seed_doc_bootstrap(bn[f"{tier}_wr"], gn[f"{tier}_wr"], wr_cl)
    (nq_dir / "paired_band_vs_cum_3s.json").write_text(json.dumps(out, indent=2))
    return out


def run_persist_offset_cis(nq_dir: Path) -> dict:
    plan = json.loads((nq_dir / "plan.json").read_text())
    mt = json.loads((nq_dir / "multitoken_persist_summary.json").read_text())
    nt = torch.load(nq_dir / "multitoken_persist_nats.pt", map_location="cpu", weights_only=False)
    # Reconstruct exact 150 sealed window sources matching pilot_multitoken_persist.py
    from blammoe.pilot import multidomain as md
    from blammoe.pilot.config import views_path
    from blammoe.pilot.data import load_views
    from scripts.pilot_multitoken_persist import build_rule7_span_records

    cfg = PilotConfig.from_yaml("configs/pilot_qn.yaml")
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, "n"))
    vd = load_views(views_path(train_jl, "q"))
    seal_recs = build_rule7_span_records(
        plan["splits"]["sealed_test"], vr, vd, span_len=mt["span_len"], max_per_dom=mt["n_seal"] // 5
    )
    del vr, vd
    assert len(seal_recs) == nt["base"].shape[1]
    srcs = [r["source"] for r in seal_recs]

    buckets = {"t0_3": slice(0, 4), "t8_15": slice(8, 16), "t20_23": slice(20, 24)}
    arms = ["SinglePos_XXS_real", "SinglePos_L_geom_real", "Persist_XXS_FT_real", "Persist_XXS_Scratch_real", "Persist_Const"]
    out: dict = {"n_windows": len(seal_recs), "span_len": mt["span_len"], "buckets": {}, "drift_t20_23_minus_t0_3": {}, "late_t20_23_contrasts": {}}
    for arm in arms:
        out["buckets"][arm] = {}
        for bname, sl in buckets.items():
            # Per-window mean across offsets in bucket -> [S, N_win], clustered by window source
            a_w = nt[arm][:, :, sl].mean(dim=-1)
            b_w = nt["base"][:, :, sl].mean(dim=-1)
            out["buckets"][arm][bname] = probe.seed_doc_bootstrap(a_w, b_w, srcs)
        d_early = (nt[arm][:, :, buckets["t0_3"]] - nt["base"][:, :, buckets["t0_3"]]).mean(dim=-1)
        d_late = (nt[arm][:, :, buckets["t20_23"]] - nt["base"][:, :, buckets["t20_23"]]).mean(dim=-1)
        out["drift_t20_23_minus_t0_3"][arm] = probe.seed_doc_bootstrap(d_late, d_early, srcs)

    ft_late = nt["Persist_XXS_FT_real"][:, :, buckets["t20_23"]].mean(dim=-1)
    sp_late = nt["SinglePos_XXS_real"][:, :, buckets["t20_23"]].mean(dim=-1)
    cn_late = nt["Persist_Const"][:, :, buckets["t20_23"]].mean(dim=-1)
    out["late_t20_23_contrasts"]["Persist_XXS_FT_vs_SinglePos_XXS"] = probe.seed_doc_bootstrap(ft_late, sp_late, srcs)
    out["late_t20_23_contrasts"]["Persist_XXS_FT_vs_Persist_Const"] = probe.seed_doc_bootstrap(ft_late, cn_late, srcs)
    (nq_dir / "multitoken_persist_offset_ci.json").write_text(json.dumps(out, indent=2))
    return out


@torch.no_grad()
def run_band_ridge_r2(nq_dir: Path) -> dict:
    rg = torch.load(nq_dir / "ridges_moe_band.pt", map_location="cpu", weights_only=False)
    MD = torch.load(nq_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    MR = torch.load(nq_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    d_layers = list(MD["layers"])
    r_layers = list(MR["layers"])
    sl = MD["split_lens"]
    val_sl = slice(sl["fit"], sl["fit"] + sl["val"])
    H_val = _stack_family_raw(MD["all"], d_layers, "moe_band")[val_sl].float()  # [N_val, K, D_d]
    del MD
    bands = [f"Q0-{d_layers[0]}"] + [f"Q{d_layers[i-1]+1}-{d_layers[i]}" for i in range(1, len(d_layers))]
    r2_mat: dict[str, list[float]] = {}
    best_band_by_reader: dict[str, dict] = {}
    for rl in r_layers:
        y = MR["all"]["layers"][rl]["x"][val_sl].float()
        y_var = (y - y.mean(dim=0, keepdim=True)).pow(2).sum().item()
        W = rg["W_eff"][rl].float()  # [K, D_d, D_r]
        b = rg["b_eff"][rl].float()  # [K, D_r]
        row = []
        for ki in range(len(d_layers)):
            pred = H_val[:, ki] @ W[ki] + b[ki]
            sse = (y - pred).pow(2).sum().item()
            row.append(round(1.0 - sse / max(y_var, 1e-12), 4))
        r2_mat[f"N{rl}"] = row
        bi = max(range(len(row)), key=lambda i: row[i])
        best_band_by_reader[f"N{rl}"] = {"band": bands[bi], "r2": row[bi]}
    del MR, rg
    out = {"donor_bands": bands, "reader_layers": r_layers, "val_r2_matrix": r2_mat, "best_band_by_reader": best_band_by_reader}
    (nq_dir / "band_ridge_r2_table.json").write_text(json.dumps(out, indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", default="configs/pilot_qn.yaml", nargs="?")
    args = ap.parse_args()
    cfg = PilotConfig.from_yaml(args.config)
    nq_dir = Path(cfg.out_dir) / "multidomain_v2_nq"

    p1 = run_paired_band_vs_cum(nq_dir)
    print("=== paired_band_vs_cum_3s.json ===")
    print("  base_max_abs_diff:", p1["base_max_abs_diff_nats"])
    for k, v in p1["contrasts_bpt"].items():
        print(f"  {k:30s}: {v['diff']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]")

    p2 = run_persist_offset_cis(nq_dir)
    print("\n=== multitoken_persist_offset_ci.json ===")
    for arm, bmap in p2["buckets"].items():
        s = " | ".join(f"{bn}={v['diff']:+.4f}[{v['lo']:+.4f},{v['hi']:+.4f}]" for bn, v in bmap.items())
        dr = p2["drift_t20_23_minus_t0_3"][arm]
        print(f"  {arm:24s}: {s} | drift={dr['diff']:+.4f}[{dr['lo']:+.4f},{dr['hi']:+.4f}]")
    for k, v in p2["late_t20_23_contrasts"].items():
        print(f"  late {k:34s}: {v['diff']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]")

    p3 = run_band_ridge_r2(nq_dir)
    print("\n=== band_ridge_r2_table.json (best band per Nemotron layer) ===")
    print(" ", {k: f"{v['band']}({v['r2']:.3f})" for k, v in p3["best_band_by_reader"].items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
