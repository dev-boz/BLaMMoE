"""Train and evaluate Rung-1 per-token multi-layer routing translators (``blammoe/pilot/midrouter.py``).

Uses the cached ``mid_donor.pt`` (Qwen L11/L23/L35/L47 routed-only MoE & residuals) and
``mid_reader.pt`` (Nemotron L13/L24/L38 states) on the exact same strict source split
(2,880 fit / 360 val / 360 untouched ``virgin_test`` / 64 ``std_eval``).

Trains 5 independent per-token routers simultaneously end-to-end through Nemotron's frozen upper
layers (Mamba2 + attention + 4-bit quantized MoE) on pure unforced next-token CE:
  1. ``moe_cum_geom``:     100% routed-only MoE (cum_moe L11..L47), geometric cues only (~150 params/layer)
  2. ``moe_cum_content``:  100% routed-only MoE (cum_moe L11..L47), geometric + low-rank content scorer
  3. ``moe_single_cont``:  100% single-layer routed MoE (moe_sum L11..L47), geometric + content scorer
  4. ``resid_geom``:       Full residual stream (L11/23/35/Final), geometric cues only
  5. ``resid_content``:    Full residual stream (L11/23/35/Final), geometric + content scorer

Evaluates every trained router against ``base``, ``mean_donor``, ``wrong_donor``, AND the forced
fixed-scale ``L24(0.15)+L38(0.18)`` stack on BOTH ``virgin_test`` and ``std_eval``, recording full
per-layer routing matrices, self-protection on wrong donors, and easy-vs-hard token selectivity.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_midrouter.py configs/pilot_qn.yaml probe_nq_zh2
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack, nearest_moe_block
from blammoe.pilot import midprobe, midrouter, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import (
    _auto_bw,
    _donor_multi_carriers,
    _parse_depths,
    _split_train_sources,
    _window_inputs,
)
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits

LN2 = math.log(2.0)


def _routing_telemetry(weights_by_l: dict[int, torch.Tensor], solo_bits: torch.Tensor,
                       slot_labels: list[str]) -> dict:
    """Summarize per-layer routing matrix, per-token spread, and easy-vs-hard token selectivity."""
    easy = solo_bits < 1.0
    med = (solo_bits >= 1.0) & (solo_bits <= 4.0)
    hard = solo_bits > 4.0
    out = {}
    for l, w in weights_by_l.items():
        # w: [N, 1 + K], col 0 = null, cols 1..K = donor slots
        open_w = (1.0 - w[:, 0]).float()
        q = torch.quantile(open_w, torch.tensor([0.1, 0.5, 0.9]))
        # Pearson correlation between open_w and solo_bits
        ow_c = open_w - open_w.mean()
        sb_c = solo_bits.float() - solo_bits.float().mean()
        denom = float(ow_c.norm() * sb_c.norm())
        corr = float((ow_c * sb_c).sum() / denom) if denom > 1e-12 else 0.0
        mean_vec = w.mean(0).tolist()
        out[str(l)] = {
            "mean_open": float(open_w.mean()),
            "open_p10_p50_p90": [round(float(x), 4) for x in q],
            "mean_weights": {"null": round(mean_vec[0], 4)} | {
                lbl: round(mean_vec[i + 1], 4) for i, lbl in enumerate(slot_labels)
            },
            "open_easy_lt1b": float(open_w[easy].mean()) if easy.any() else None,
            "open_med_1to4b": float(open_w[med].mean()) if med.any() else None,
            "open_hard_gt4b": float(open_w[hard].mean()) if hard.any() else None,
            "corr_with_solo_bits": round(corr, 4),
        }
    return out


def _ci(x: torch.Tensor, y: torch.Tensor, groups: list[str]) -> dict:
    return probe.seed_doc_bootstrap(x[None], y[None], groups)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & evaluate Rung-1 per-token multi-layer routers.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--depths", default="0.25,0.5,0.75")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-windows", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=40)
    ap.add_argument("--val-windows-track", type=int, default=120, help="Val windows used per mid-train check")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--geom-lr-mult", type=float, default=8.0)
    ap.add_argument("--p-wrong", type=float, default=0.15, help="Wrong-donor mix fraction for *_safe variants")
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--d-proj", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    mid_dir = out / "midprobe"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    MD = torch.load(mid_dir / "mid_donor.pt", map_location="cpu", weights_only=False)
    MR = torch.load(mid_dir / "mid_reader.pt", map_location="cpu", weights_only=False)
    assert MD["stamp"]["plan_hash"] == P["hash"] and MR["stamp"]["plan_hash"] == P["hash"]

    depths = _parse_depths(args.depths)
    d_layers = list(MD["layers"])
    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i, vir_i = ssp["fit"], ssp["val"], ssp["virgin"]
    fit_wins = [tr_wins[i] for i in wsp["fit"]]
    val_wins = [tr_wins[i] for i in wsp["val"]]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]

    # Track validation subset (fast during training; full 360 virgin + 64 eval at test!)
    n_va_tr = min(args.val_windows_track, len(val_wins))
    va_tr_wins = val_wins[:n_va_tr]
    n_va_tr_samp = sum(len(r["samples"]) for r in va_tr_wins)
    va_tr_i = val_i[:n_va_tr_samp]

    sp = splits(cfg, spec)
    tr_views = load_views(views_path(sp["train"][0], spec.reader))
    ev_views = load_views(views_path(sp["eval"][0], spec.reader))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, tr_views)
    va_tr_rows, va_tr_pos, va_tr_tgts = _window_inputs(va_tr_wins, tr_views)
    vir_rows, vir_pos, vir_tgts = _window_inputs(vir_wins, tr_views)
    ev_rows, ev_pos, ev_tgts = _window_inputs(ev_wins, ev_views)

    vir_wlist = [r["window"] for r in vir_wins for _ in r["samples"]]
    vir_wrong, vir_clusters = probe.pair_partner(vir_wlist, {r["window"]: r["source"] for r in vir_wins}, spec.pair_seeds[0])
    ev_wlist = [r["window"] for r in ev_wins for _ in r["samples"]]
    ev_wrong, ev_clusters = probe.pair_partner(ev_wlist, {r["window"]: r["source"] for r in ev_wins}, spec.pair_seeds[0])
    vir_wt = torch.tensor(vir_wrong, dtype=torch.long)
    ev_wt = torch.tensor(ev_wrong, dtype=torch.long)
    vir_srcs = [r["source"] for r in vir_wins for _ in r["samples"]]
    ev_srcs = [r["source"] for r in ev_wins for _ in r["samples"]]

    c_tr_all = _donor_multi_carriers(MD["train"], d_layers)
    c_ev = _donor_multi_carriers(MD["eval"], d_layers)

    # Fit WP4 ridge projections strictly on fit_i (2,880 sources) BEFORE loading 30B Nemotron (max VRAM)
    r_layers = sorted(MR["train"]["layers"].keys())
    print(f"Fitting WP4 ridge projections on {len(fit_i)} samples across reader layers {r_layers}...", flush=True)
    slot_sets = {
        "moe_cum": [f"qL{dl}_cum_moe" for dl in d_layers],
        "moe_single": [f"qL{dl}_moe_sum" for dl in d_layers],
        "resid": [f"qL{dl}_resid" for dl in d_layers[:-1]] + ["qFinal_resid_norm"],
    }
    all_needed_carriers = sorted({cn for lst in slot_sets.values() for cn in lst})
    pred_fit_c: dict[tuple[int, str], torch.Tensor] = {}
    pred_va_c: dict[tuple[int, str], torch.Tensor] = {}
    pred_vir_c: dict[tuple[int, str], torch.Tensor] = {}
    pred_ev_c: dict[tuple[int, str], torch.Tensor] = {}
    pred_vir_mean: dict[tuple[int, str], torch.Tensor] = {}
    pred_ev_mean: dict[tuple[int, str], torch.Tensor] = {}
    pred_vir_wrong: dict[tuple[int, str], torch.Tensor] = {}
    pred_ev_wrong: dict[tuple[int, str], torch.Tensor] = {}

    for ell in r_layers:
        x_tr = MR["train"]["layers"][ell]["x"].float()
        xf, xv = x_tr[fit_i].to(dev), x_tr[val_i].to(dev)
        for cn in all_needed_carriers:
            mod, _ = midprobe.fit_mid_ridge(
                c_tr_all[cn][fit_i].to(dev), xf, c_tr_all[cn][val_i].to(dev), xv,
                lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
            )
            mod_cpu = {k: v.cpu() for k, v in mod.items()}
            pred_fit_c[(ell, cn)] = midprobe.predict_mid_ridge(mod_cpu, c_tr_all[cn][fit_i]).to(torch.bfloat16)
            pred_va_c[(ell, cn)] = midprobe.predict_mid_ridge(mod_cpu, c_tr_all[cn][va_tr_i]).to(torch.bfloat16)
            p_v = midprobe.predict_mid_ridge(mod_cpu, c_tr_all[cn][vir_i])
            p_e = midprobe.predict_mid_ridge(mod_cpu, c_ev[cn])
            pred_vir_c[(ell, cn)] = p_v.to(torch.bfloat16)
            pred_ev_c[(ell, cn)] = p_e.to(torch.bfloat16)
            pred_vir_wrong[(ell, cn)] = p_v[vir_wt].to(torch.bfloat16)
            pred_ev_wrong[(ell, cn)] = p_e[ev_wt].to(torch.bfloat16)
            hm = c_tr_all[cn][fit_i].mean(0, keepdim=True)
            pm = midprobe.predict_mid_ridge(mod_cpu, hm)
            pred_vir_mean[(ell, cn)] = pm.expand_as(p_v).to(torch.bfloat16)
            pred_ev_mean[(ell, cn)] = pm.expand_as(p_e).to(torch.bfloat16)
        del xf, xv
    del c_tr_all, c_ev, MD
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def _stack_preds(src_dict, sset_name):
        cns = slot_sets[sset_name]
        return {ell: torch.stack([src_dict[(ell, cn)] for cn in cns], dim=1) for ell in r_layers}

    variant_specs = [
        ("moe_cum_geom", "moe_cum", True, 0.0),
        ("moe_cum_content", "moe_cum", False, 0.0),
        ("moe_cum_safe", "moe_cum", False, args.p_wrong),
        ("resid_content", "resid", False, 0.0),
        ("resid_safe", "resid", False, args.p_wrong),
    ]
    tr_preds = {vn: _stack_preds(pred_fit_c, ss) for vn, ss, _, _ in variant_specs}
    va_preds = {vn: _stack_preds(pred_va_c, ss) for vn, ss, _, _ in variant_specs}
    vir_preds_ok = {vn: _stack_preds(pred_vir_c, ss) for vn, ss, _, _ in variant_specs}
    vir_preds_mn = {vn: _stack_preds(pred_vir_mean, ss) for vn, ss, _, _ in variant_specs}
    vir_preds_wr = {vn: _stack_preds(pred_vir_wrong, ss) for vn, ss, _, _ in variant_specs}
    ev_preds_ok = {vn: _stack_preds(pred_ev_c, ss) for vn, ss, _, _ in variant_specs}
    ev_preds_mn = {vn: _stack_preds(pred_ev_mean, ss) for vn, ss, _, _ in variant_specs}
    ev_preds_wr = {vn: _stack_preds(pred_ev_wrong, ss) for vn, ss, _, _ in variant_specs}

    # Precompute fixed-scale stack deltas for direct paired comparison (L24@0.15 + L38@0.18)
    fixed_vir = {
        "fixed_moe_cum": {
            24: 0.15 * (pred_vir_c[(24, f"qL{d_layers[2]}_cum_moe")].float() - MR["train"]["layers"][24]["x"][vir_i].float()),
            38: 0.18 * (pred_vir_c[(38, f"qL{d_layers[3]}_cum_moe")].float() - MR["train"]["layers"][38]["x"][vir_i].float()),
        },
        "fixed_resid": {
            24: 0.15 * (pred_vir_c[(24, f"qL{d_layers[2]}_resid")].float() - MR["train"]["layers"][24]["x"][vir_i].float()),
            38: 0.18 * (pred_vir_c[(38, "qFinal_resid_norm")].float() - MR["train"]["layers"][38]["x"][vir_i].float()),
        },
    }
    fixed_ev = {
        "fixed_moe_cum": {
            24: 0.15 * (pred_ev_c[(24, f"qL{d_layers[2]}_cum_moe")].float() - MR["eval"]["layers"][24]["x"].float()),
            38: 0.18 * (pred_ev_c[(38, f"qL{d_layers[3]}_cum_moe")].float() - MR["eval"]["layers"][38]["x"].float()),
        },
        "fixed_resid": {
            24: 0.15 * (pred_ev_c[(24, f"qL{d_layers[2]}_resid")].float() - MR["eval"]["layers"][24]["x"].float()),
            38: 0.18 * (pred_ev_c[(38, "qFinal_resid_norm")].float() - MR["eval"]["layers"][38]["x"].float()),
        },
    }

    # Build routers & register x_rms from fit split
    x_fit_by_l = {ell: MR["train"]["layers"][ell]["x"][fit_i] for ell in r_layers}
    torch.manual_seed(args.seed)
    routers = {}
    p_wrong_map = {}
    for vn, ss, gonly, pw in variant_specs:
        rtr = midrouter.MultiLayerMidRouter(
            r_layers, MR["d"], n_slots=len(slot_sets[ss]),
            geom_only=gonly, d_proj=args.d_proj, dropout=args.dropout, null_bias_init=2.2,
        )
        rtr.set_x_rms(x_fit_by_l)
        routers[vn] = rtr
        p_wrong_map[vn] = pw
        n_par = sum(p.numel() for p in rtr.parameters())
        print(f"  router {vn:18s}: {n_par:,} params (geom_only={gonly}, p_wrong={pw:.2f}, slots={slot_sets[ss]})", flush=True)

    # Load frozen 30B Nemotron once
    from blammoe.models.loader import load_quantized
    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    pad = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))
    assert [nearest_moe_block(stack, d) for d in depths] == r_layers

    # Train all 5 routers simultaneously!
    print(f"\nTraining {len(routers)} factorized routers simultaneously ({args.steps} steps, bw={args.batch_windows}, "
          f"lr={args.lr}, geom_lr_mult={args.geom_lr_mult}, val every {args.val_every} on {n_va_tr_samp} samples)...", flush=True)
    hist = midrouter.train_mid_routers(
        stack, routers,
        fit_rows, fit_pos, fit_tgts, tr_preds,
        va_tr_rows, va_tr_pos, va_tr_tgts, va_preds,
        r_layers, pad,
        steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=12,
        lr=args.lr, geom_lr_mult=args.geom_lr_mult, weight_decay=args.weight_decay,
        warmup=min(20, args.steps // 5), val_every=args.val_every, seed=args.seed,
        p_wrong=p_wrong_map,
    )
    del tr_preds, va_preds

    # Evaluate on BOTH virgin_test (360 untouched sources) and std_eval (64 sources)
    results = {
        "probe": spec.name,
        "reader_layers": r_layers,
        "donor_layers": d_layers,
        "slot_sets": slot_sets,
        "train_args": vars(args),
        "train_hist": hist,
        "splits": {},
    }
    saved_nats = {}
    for sp_name, wins_s, rows_s, pos_s, tgts_s, p_ok, p_mn, p_wr, fx_d, srcs_s, cl_s in [
        ("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, vir_preds_ok, vir_preds_mn, vir_preds_wr, fixed_vir, vir_srcs, vir_clusters),
        ("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, ev_preds_ok, ev_preds_mn, ev_preds_wr, fixed_ev, ev_srcs, ev_clusters),
    ]:
        r_map, p_map = {}, {}
        for vn, _, _, _ in variant_specs:
            for suf, pd in (("", p_ok), ("_mean", p_mn), ("_wrong", p_wr)):
                r_map[f"{vn}{suf}"] = routers[vn]
                p_map[f"{vn}{suf}"] = pd[vn]
        bw = _auto_bw(wins_s, max_samples=140)
        print(f"\nEvaluating {sp_name} ({len(p_map)} router conds + 2 fixed stacks, bw={bw})...", flush=True)
        r_nats, r_w = midrouter.eval_mid_routers(
            stack, r_map, rows_s, pos_s, tgts_s, r_layers, p_map, pad, batch_windows=bw, cond_batch=8,
        )
        fx_nats = midprobe.eval_mid_multi_injections(
            stack, rows_s, pos_s, tgts_s, r_layers, fx_d, pad, batch_windows=bw, cond_batch=4,
        )
        base = r_nats["base"]
        solo_bits = base / LN2
        sp_out = {"n": len(base), "n_sources": len(set(srcs_s)), "base_bits": float(solo_bits.mean()), "variants": {}, "fixed": {}}
        for fk in fx_d:
            sp_out["fixed"][fk] = _ci(fx_nats[fk], fx_nats["base"], srcs_s)
        print(f"  [{sp_name:11s}] base={sp_out['base_bits']:.4f} | "
              f"fixed_moe={sp_out['fixed']['fixed_moe_cum']['diff']:+.4f} | "
              f"fixed_resid={sp_out['fixed']['fixed_resid']['diff']:+.4f}", flush=True)

        for vn, ss, _, _ in variant_specs:
            lbls = slot_sets[ss]
            fk_match = "fixed_resid" if ss == "resid" else "fixed_moe_cum"
            v_res = {
                "best_step": hist["best_step"][vn],
                "ok-base": _ci(r_nats[vn], base, srcs_s),
                "ok-mean": _ci(r_nats[vn], r_nats[f"{vn}_mean"], srcs_s),
                "ok-wrong": _ci(r_nats[vn], r_nats[f"{vn}_wrong"], cl_s),
                "mean-base": _ci(r_nats[f"{vn}_mean"], base, srcs_s),
                "wrong-base": _ci(r_nats[f"{vn}_wrong"], base, cl_s),
                "ok-fixed": _ci(r_nats[vn] - base, fx_nats[fk_match] - fx_nats["base"], srcs_s),
                "telemetry_ok": _routing_telemetry(r_w[vn], solo_bits, lbls),
                "telemetry_mean": _routing_telemetry(r_w[f"{vn}_mean"], solo_bits, lbls),
                "telemetry_wrong": _routing_telemetry(r_w[f"{vn}_wrong"], solo_bits, lbls),
            }
            sp_out["variants"][vn] = v_res
            ob, om, ow, wb, ofx = (v_res[k] for k in ("ok-base", "ok-mean", "ok-wrong", "wrong-base", "ok-fixed"))
            op_ok = "/".join(f"{v_res['telemetry_ok'][str(l)]['mean_open']:.2f}" for l in r_layers)
            op_wr = "/".join(f"{v_res['telemetry_wrong'][str(l)]['mean_open']:.2f}" for l in r_layers)
            print(f"    {vn:16s} (step {hist['best_step'][vn]:3d}): -base {ob['diff']:+.4f} [{ob['lo']:+.4f},{ob['hi']:+.4f}] | "
                  f"-mean {om['diff']:+.4f} | wr-base {wb['diff']:+.4f} | vs_fixed {ofx['diff']:+.4f} [{ofx['lo']:+.4f},{ofx['hi']:+.4f}] | "
                  f"open ok={op_ok} wr={op_wr}", flush=True)
        results["splits"][sp_name] = sp_out
        saved_nats[sp_name] = {"router_nats": r_nats, "fixed_nats": fx_nats}

    (mid_dir / "midrouter.json").write_text(json.dumps(results, indent=2))
    torch.save({
        "routers": {k: r.state_dict() for k, r in routers.items()},
        "nats": saved_nats,
    }, mid_dir / "midrouter_ckpt.pt")
    if dev.type == "cuda":
        print(f"\npeak VRAM {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    print(f"MIDROUTER-DONE {spec.name} {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
