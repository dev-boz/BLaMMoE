"""All-23-MoE-Layer Sharing: per-token cross-model routing at EVERY MoE layer of Nemotron-30B.

Directly tests sharing across the full depth of frozen 30B Nemotron-3-Nano (all 23 MoE blocks
``L1, L3, L6, ..., L49, L51``, spanning 2% to 100% depth), reading Qwen3-30B-A3B's pure
routed-only MoE outputs across 9 evenly spaced Qwen depths (``Q_L1 .. Q_L47``, rule 8):

- Stage ``collect``:
  - Fast Pass-1-only collection of all 23 Nemotron MoE layer states (``reader_all23.pt``).
  - Exact windowed prefix-honest collection of 9 Qwen MoE depths + ``pre_moe_in`` at L35/L47
    for downstream Rung-2 direct expert dispatch (``donor_all9.pt``).
- Stage ``train``:
  - Eigendecomposition-accelerated WP4 closed-form ridge fits across all 23 x 9 layer pairs
    strictly on ``fit`` sources, wrapped in memory-efficient on-the-fly ``SlotProjector``s.
  - Trains 5 independent multi-layer routers simultaneously (symmetric ``null_bias_init=4.0`` so
    any uneven layer-1..layer-51 depth curve is 100% learned by gradient descent):
    1. ``moe_cum_all23_safe``:       ALL 23 MoE layers, 100% routed MoE (cum_moe), p_wrong=0.15
    2. ``moe_cum_all23_content``:    ALL 23 MoE layers, 100% routed MoE (cum_moe), p_wrong=0.0
    3. ``moe_cum_all22_nofinal_safe``: L1..L49 ONLY (no final L51), 100% routed MoE, p_wrong=0.15
    4. ``moe_single_all23_safe``:    ALL 23 MoE layers, 100% SINGLE-layer routed MoE (no cum sum), p_wrong=0.15
    5. ``resid_all23_safe``:         ALL 23 MoE layers, full Qwen residual control, p_wrong=0.15
  - Evaluates all 5 against ``base``, ``mean_donor``, and ``wrong_donor`` on untouched
    ``virgin_test`` and ``std_eval``, recording the complete 23-layer sharing depth curve and
    23 x 9 cross-architecture depth alignment heatmap.
- Stage ``ablate``:
  - Causal depth-band ablation (``only_{early,mid,late,final}`` and ``drop_{early,mid,late,final}``)
    via zero-copy ``MaskedRouterView`` on ``virgin_test`` and ``std_eval``.
- Stage ``shift``:
  - Definitive 3-space cross-tokenizer partner-shift evaluation (``blammoe/pilot/shift.py``)
    with concrete flip examples on ``virgin_test`` and ``std_eval``.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_all_layers.py configs/pilot_qn.yaml probe_nq_zh2 --stage all
"""
from __future__ import annotations

import argparse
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
from blammoe.pilot import midprobe, midrouter, probe, shift
from blammoe.pilot import vocab_bridge as vb
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import (
    _auto_bw,
    _split_train_sources,
    _window_inputs,
)
from scripts.pilot_midrouter import _ci, _routing_telemetry
from scripts.pilot_midrouter_shift import _extract_examples, _partner_eval_ruler
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits
from scripts.pilot_probe_bridge import known_bytes

LN2 = math.log(2.0)
DEFAULT_DONOR_LAYERS = [1, 7, 11, 17, 23, 29, 35, 41, 47]
PRE_MOE_CAPTURE_LAYERS = [35, 47]


def _slot_sets(d_layers: list[int]) -> dict[str, list[str]]:
    return {
        "moe_cum": [f"qL{dl}_cum_moe" for dl in d_layers],
        "moe_band": [f"qL{dl}_band_moe" for dl in d_layers],
        "moe_single": [f"qL{dl}_moe_sum" for dl in d_layers],
        "resid": [f"qL{dl}_resid" for dl in d_layers[:-1]] + ["qFinal_resid_norm"],
    }


def _stack_family_raw(D_sp: dict, d_layers: list[int], family: str) -> torch.Tensor:
    """Stack raw donor features ``[N, K, D_in]`` in bf16 for one slot family."""
    L = D_sp["layers"]
    if family == "moe_cum":
        cols = [L[dl]["cum_moe_sum"] for dl in d_layers]
    elif family == "moe_band":
        if any(a >= b for a, b in zip(d_layers, d_layers[1:])):
            raise ValueError(f"moe_band requires strictly ascending unique d_layers, got {d_layers}")
        cums = [L[dl]["cum_moe_sum"].float() for dl in d_layers]
        cols = [cums[0]] + [cums[k] - cums[k - 1] for k in range(1, len(cums))]
    elif family == "moe_single":
        cols = [L[dl]["moe_sum"] for dl in d_layers]
    elif family == "resid":
        cols = [L[dl]["resid"] for dl in d_layers[:-1]] + [D_sp["resid_norm"]]
    else:
        raise ValueError(f"unknown family {family!r}")
    return torch.stack(cols, dim=1).to(torch.bfloat16)


def _fit_family_projectors(
    MD: dict,
    MR: dict,
    r_layers: list[int],
    d_layers: list[int],
    fit_i: list[int],
    val_i: list[int],
    vir_i: list[int],
    vir_wt: torch.Tensor,
    ev_wt: torch.Tensor,
    dev: torch.device,
    families: list[str] = ("moe_cum", "moe_single", "resid"),
) -> tuple[dict, dict]:
    """Fit all ``len(r_layers) x len(d_layers)`` WP4 ridge maps per family via eigendecomposition
    on ``fit_i``, returning ``(projectors_by_family, ridge_r2_tables)``.

    ``W_eff`` and ``b_eff`` are stored in bf16 directly on ``dev`` so on-the-fly batch projection
    is zero-copy and takes ~40 us per layer."""
    y_fit = {l: MR["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    y_val = {l: MR["train"]["layers"][l]["x"][val_i] for l in r_layers}
    ssets = _slot_sets(d_layers)

    projectors: dict[str, dict[str, midrouter.SlotProjector]] = {}
    r2_tables: dict[str, dict[str, dict[str, float]]] = {}
    t_fit = time.time()
    for fam in families:
        H_tr_all = _stack_family_raw(MD["train"], d_layers, fam)  # [N_tr, K, D_in] bf16 CPU
        H_ev_all = _stack_family_raw(MD["eval"], d_layers, fam)   # [N_ev, K, D_in] bf16 CPU
        K = H_tr_all.shape[1]
        slot_names = ssets[fam]

        W_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in r_layers}
        b_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in r_layers}
        r2_fam: dict[str, dict[str, float]] = {str(l): {} for l in r_layers}
        for ki in range(K):
            hf = H_tr_all[fit_i, ki].to(device=dev, dtype=torch.float32)
            hv = H_tr_all[val_i, ki].to(device=dev, dtype=torch.float32)
            aff_l, st_l = midprobe.fit_mid_ridge_multi(
                hf, y_fit, hv, y_val,
                lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
            )
            for l in r_layers:
                Wl, bl = aff_l[l]
                W_by_l[l].append(Wl.to(torch.bfloat16))
                b_by_l[l].append(bl.to(torch.bfloat16))
                r2_fam[str(l)][slot_names[ki]] = round(st_l[l]["val_r2"], 4)
            del hf, hv
        W_eff = {l: torch.stack(W_by_l[l], dim=0).to(dev) for l in r_layers}
        b_eff = {l: torch.stack(b_by_l[l], dim=0).to(dev) for l in r_layers}
        H_fit = H_tr_all[fit_i].contiguous()
        H_mean = H_fit.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
        H_vir = H_tr_all[vir_i].contiguous()
        projectors[fam] = {
            "fit": midrouter.SlotProjector(H_fit, W_eff, b_eff),
            "val_all": midrouter.SlotProjector(H_tr_all[val_i].contiguous(), W_eff, b_eff),
            "virgin_ok": midrouter.SlotProjector(H_vir, W_eff, b_eff),
            "virgin_mean": midrouter.SlotProjector(H_mean, W_eff, b_eff, is_constant=True),
            "virgin_wrong": midrouter.SlotProjector(H_vir, W_eff, b_eff, index_map=vir_wt),
            "eval_ok": midrouter.SlotProjector(H_ev_all.contiguous(), W_eff, b_eff),
            "eval_mean": midrouter.SlotProjector(H_mean, W_eff, b_eff, is_constant=True),
            "eval_wrong": midrouter.SlotProjector(H_ev_all.contiguous(), W_eff, b_eff, index_map=ev_wt),
        }
        r2_tables[fam] = r2_fam
        del H_tr_all
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Fitted {len(families) * len(d_layers) * len(r_layers)} WP4 ridge maps in {time.time() - t_fit:.1f}s", flush=True)
    return projectors, r2_tables


def _variant_specs(r_layers: list[int], p_wrong: float) -> list[tuple[str, str, list[int], float]]:
    """(variant_name, family, active_reader_layers, p_wrong)"""
    return [
        ("moe_cum_all23_safe", "moe_cum", r_layers, p_wrong),
        ("moe_cum_all23_content", "moe_cum", r_layers, 0.0),
        ("moe_cum_all22_nofinal_safe", "moe_cum", r_layers[:-1], p_wrong),
        ("moe_single_all23_safe", "moe_single", r_layers, p_wrong),
        ("resid_all23_safe", "resid", r_layers, p_wrong),
    ]


def _depth_bands(r_layers: list[int]) -> dict[str, list[int]]:
    """Partition reader MoE layers cleanly into early / mid / late / final bands by relative depth."""
    final_l = r_layers[-1]
    body = r_layers[:-1]
    denom = max(final_l, 1)
    return {
        "early": [l for l in body if l / denom <= 0.35],
        "mid": [l for l in body if 0.35 < l / denom <= 0.72],
        "late": [l for l in body if l / denom > 0.72],
        "final": [final_l],
    }


def stage_collect(cfg: PilotConfig, spec, all_dir: Path, P: dict, d_layers: list[int], dev: torch.device,
                  *, reader_stride: int = 1) -> None:
    all_dir.mkdir(parents=True, exist_ok=True)
    reader_p = all_dir / "reader_all23.pt"
    donor_p = all_dir / "donor_all9.pt"
    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    sp = splits(cfg, spec)

    need_reader = True
    if reader_p.exists():
        hdr = torch.load(reader_p, map_location="cpu", weights_only=False)
        if hdr.get("stamp", {}).get("plan_hash") == P["hash"]:
            print(f"[collect] Using cached {reader_p} (layers={hdr['layers']})", flush=True)
            need_reader = False
        del hdr

    if need_reader:
        t0 = time.time()
        print(f"[collect] Loading reader ({spec.reader}) to capture MoE layers (stride={reader_stride})...", flush=True)
        stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
        all_moe = sorted(stack.moe.keys())
        if reader_stride > 1:
            r_layers = sorted(set(all_moe[reader_stride - 1::reader_stride] + [all_moe[-1]]))
        else:
            r_layers = all_moe
        tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
        pad = pad_id(tok_r)
        tr_views = load_views(views_path(sp["train"][0], spec.reader))
        ev_views = load_views(views_path(sp["eval"][0], spec.reader))
        tr_rows, tr_pos, tr_tgts = _window_inputs(tr_wins, tr_views)
        ev_rows, ev_pos, ev_tgts = _window_inputs(ev_wins, ev_views)
        print(f"  Capturing {len(r_layers)} MoE layers: {r_layers}", flush=True)
        tr_out = midprobe.collect_mid_states_only(
            stack, tr_rows, tr_pos, tr_tgts, r_layers, pad,
            batch_windows=16, store_dtype=torch.bfloat16, progress_every=400,
        )
        ev_out = midprobe.collect_mid_states_only(
            stack, ev_rows, ev_pos, ev_tgts, r_layers, pad,
            batch_windows=16, store_dtype=torch.bfloat16, progress_every=32,
        )
        torch.save({
            "stamp": {"plan_hash": P["hash"], "reader": spec.reader},
            "layers": r_layers,
            "d": stack.d_model,
            "n_blocks": stack.n_blocks,
            "train": tr_out,
            "eval": ev_out,
        }, reader_p)
        print(f"[collect] Saved {reader_p} in {time.time() - t0:.1f}s", flush=True)
        del stack, tr_out, ev_out
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    need_donor = True
    if donor_p.exists():
        hdr = torch.load(donor_p, map_location="cpu", weights_only=False)
        if hdr.get("stamp", {}).get("plan_hash") == P["hash"] and list(hdr.get("layers", [])) == d_layers:
            print(f"[collect] Using cached {donor_p} (layers={hdr['layers']})", flush=True)
            need_donor = False
        del hdr

    if need_donor:
        t0 = time.time()
        print(f"[collect] Loading donor ({spec.donor}) to capture {len(d_layers)} MoE layers {d_layers} "
              f"(+ pre_moe_in at {PRE_MOE_CAPTURE_LAYERS})...", flush=True)
        stack = HFStack(load_quantized(cfg.models[spec.donor], dev))
        tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
        pad = pad_id(tok_d)
        cap_pre = [l for l in PRE_MOE_CAPTURE_LAYERS if l in set(d_layers)]
        out_d = {"stamp": {"plan_hash": P["hash"], "donor": spec.donor}, "layers": d_layers,
                 "pre_moe_layers": cap_pre, "d": stack.d_model, "n_blocks": stack.n_blocks}
        for sp_name, wins_s in (("train", tr_wins), ("eval", ev_wins)):
            jl, _, texts_s, _ = sp[sp_name]
            views_d = load_views(views_path(jl, spec.donor))
            full_rows = [views_d[r["window"]].ids for r in wins_s]
            win_of, pre_rows = [], []
            for wi, r in enumerate(wins_s):
                txt = texts_s[r["window"]]
                for x in r["samples"]:
                    win_of.append(wi)
                    pre_rows.append(probe.prefix_ids(tok_d, txt, x[1]))
            res = midprobe.collect_donor_multi_windowed(
                stack, full_rows, win_of, pre_rows, d_layers, pad,
                win_batch=16, prefix_batch=24, store_dtype=torch.bfloat16,
                progress_every=400 if sp_name == "train" else 32,
                capture_pre_moe_layers=cap_pre,
            )
            out_d[sp_name] = res
            hit = 1.0 - res["n_tail"] / max(1, res["n_total"])
            print(f"  [{sp_name}] exact-prefix cache hit: {hit:.1%} (tail={res['n_tail']}/{res['n_total']})", flush=True)
        torch.save(out_d, donor_p)
        print(f"[collect] Saved {donor_p} in {time.time() - t0:.1f}s", flush=True)
        del stack, out_d
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def _prepare_splits_and_projectors(cfg: PilotConfig, spec, all_dir: Path, P: dict, dev: torch.device):
    MR = torch.load(all_dir / "reader_all23.pt", map_location="cpu", weights_only=False)
    MD = torch.load(all_dir / "donor_all9.pt", map_location="cpu", weights_only=False)
    assert MR["stamp"]["plan_hash"] == P["hash"] and MD["stamp"]["plan_hash"] == P["hash"]
    r_layers = list(MR["layers"])
    d_layers = list(MD["layers"])

    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i, vir_i = ssp["fit"], ssp["val"], ssp["virgin"]
    fit_wins = [tr_wins[i] for i in wsp["fit"]]
    val_wins = [tr_wins[i] for i in wsp["val"]]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]

    sp = splits(cfg, spec)
    tr_views = load_views(views_path(sp["train"][0], spec.reader))
    ev_views = load_views(views_path(sp["eval"][0], spec.reader))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, tr_views)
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

    projectors, r2_tables = _fit_family_projectors(
        MD, MR, r_layers, d_layers, fit_i, val_i, vir_i, vir_wt, ev_wt, dev
    )
    x_fit_by_l = {l: MR["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    d_model = MR["d"]
    resid_norm_vir = MD["train"]["resid_norm"][vir_i].clone()
    resid_norm_ev = MD["eval"]["resid_norm"].clone()
    del MR, MD
    gc.collect()
    return {
        "r_layers": r_layers, "d_layers": d_layers, "d_model": d_model,
        "fit_wins": fit_wins, "val_wins": val_wins, "vir_wins": vir_wins, "ev_wins": ev_wins,
        "fit_i": fit_i, "val_i": val_i, "vir_i": vir_i,
        "tr_views": tr_views, "ev_views": ev_views, "sp": sp,
        "fit_rows": fit_rows, "fit_pos": fit_pos, "fit_tgts": fit_tgts,
        "vir_rows": vir_rows, "vir_pos": vir_pos, "vir_tgts": vir_tgts,
        "ev_rows": ev_rows, "ev_pos": ev_pos, "ev_tgts": ev_tgts,
        "vir_srcs": vir_srcs, "ev_srcs": ev_srcs,
        "vir_clusters": vir_clusters, "ev_clusters": ev_clusters,
        "projectors": projectors, "r2_tables": r2_tables, "x_fit_by_l": x_fit_by_l,
        "resid_norm_vir": resid_norm_vir, "resid_norm_ev": resid_norm_ev,
    }


def stage_train(cfg: PilotConfig, spec, all_dir: Path, ctx: dict, stack: HFStack, pad: int, args) -> dict:
    r_layers = ctx["r_layers"]
    d_layers = ctx["d_layers"]
    ssets = _slot_sets(d_layers)
    vspecs = _variant_specs(r_layers, args.p_wrong)
    projectors = ctx["projectors"]

    # Track validation subset during training
    n_va_tr = min(args.val_windows_track, len(ctx["val_wins"]))
    va_tr_wins = ctx["val_wins"][:n_va_tr]
    n_va_tr_samp = sum(len(r["samples"]) for r in va_tr_wins)
    va_tr_rows, va_tr_pos, va_tr_tgts = _window_inputs(va_tr_wins, ctx["tr_views"])
    va_proj_tr = {
        fam: midrouter.SlotProjector(
            projectors[fam]["val_all"].H[:n_va_tr_samp],
            projectors[fam]["val_all"].W_eff,
            projectors[fam]["val_all"].b_eff,
        )
        for fam in ("moe_cum", "moe_single", "resid")
    }

    torch.manual_seed(args.seed)
    routers: dict[str, midrouter.MultiLayerMidRouter] = {}
    p_wrong_map: dict[str, float] = {}
    tr_preds: dict[str, midrouter.SlotProjector] = {}
    va_preds: dict[str, midrouter.SlotProjector] = {}
    for vn, fam, act_layers, pw in vspecs:
        rtr = midrouter.MultiLayerMidRouter(
            act_layers, ctx["d_model"], n_slots=len(ssets[fam]),
            geom_only=False, d_proj=args.d_proj, dropout=args.dropout,
            null_bias_init=args.null_bias_init,
        )
        rtr.set_x_rms(ctx["x_fit_by_l"])
        routers[vn] = rtr
        p_wrong_map[vn] = pw
        tr_preds[vn] = projectors[fam]["fit"]
        va_preds[vn] = va_proj_tr[fam]
        n_par = sum(p.numel() for p in rtr.parameters())
        print(f"  router {vn:28s}: {n_par:,} params | L={len(act_layers)} ({act_layers[0]}..{act_layers[-1]}) "
              f"| fam={fam} | p_wrong={pw:.2f}", flush=True)

    print(f"\n[train] Training {len(routers)} all-layer routers simultaneously ({args.steps} steps, "
          f"bw={args.batch_windows}, lr={args.lr}, geom_lr_mult={args.geom_lr_mult}, "
          f"null_bias_init={args.null_bias_init}, ckpt={args.use_checkpoint})...", flush=True)
    t0 = time.time()
    hist = midrouter.train_mid_routers(
        stack, routers,
        ctx["fit_rows"], ctx["fit_pos"], ctx["fit_tgts"], tr_preds,
        va_tr_rows, va_tr_pos, va_tr_tgts, va_preds,
        r_layers, pad,
        steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=8,
        lr=args.lr, geom_lr_mult=args.geom_lr_mult, weight_decay=args.weight_decay,
        warmup=min(20, args.steps // 5), val_every=args.val_every, seed=args.seed,
        p_wrong=p_wrong_map, use_checkpoint=args.use_checkpoint,
    )
    print(f"[train] Finished training in {time.time() - t0:.1f}s", flush=True)

    # Evaluate all 5 trained routers against base, mean_donor, wrong_donor on virgin_test + std_eval
    results = {
        "probe": spec.name,
        "reader_layers": r_layers,
        "donor_layers": d_layers,
        "slot_sets": ssets,
        "depth_bands": _depth_bands(r_layers),
        "train_args": vars(args),
        "train_hist": hist,
        "ridge_val_r2": ctx["r2_tables"],
        "splits": {},
    }
    for sp_name, wins_s, rows_s, pos_s, tgts_s, srcs_s, cl_s, key_pref in [
        ("virgin_test", ctx["vir_wins"], ctx["vir_rows"], ctx["vir_pos"], ctx["vir_tgts"], ctx["vir_srcs"], ctx["vir_clusters"], "virgin"),
        ("std_eval", ctx["ev_wins"], ctx["ev_rows"], ctx["ev_pos"], ctx["ev_tgts"], ctx["ev_srcs"], ctx["ev_clusters"], "eval"),
    ]:
        r_map, p_map = {}, {}
        for vn, fam, _, _ in vspecs:
            for suf, pkey in (("", f"{key_pref}_ok"), ("_mean", f"{key_pref}_mean"), ("_wrong", f"{key_pref}_wrong")):
                r_map[f"{vn}{suf}"] = routers[vn]
                p_map[f"{vn}{suf}"] = projectors[fam][pkey]
        bw = _auto_bw(wins_s, max_samples=100)
        print(f"\n[eval] {sp_name} ({len(p_map)} conds across all {len(r_layers)} layers, bw={bw})...", flush=True)
        r_nats, r_w = midrouter.eval_mid_routers(
            stack, r_map, rows_s, pos_s, tgts_s, r_layers, p_map, pad,
            batch_windows=bw, cond_batch=6,
        )
        base_n = r_nats["base"]
        solo_bits = base_n / LN2
        sp_out = {
            "n": len(base_n),
            "n_sources": len(set(srcs_s)),
            "base_bits": float(solo_bits.mean()),
            "variants": {},
        }
        print(f"=== {sp_name} (n={len(base_n)}, src={len(set(srcs_s))}, base={sp_out['base_bits']:.4f} b/t) ===", flush=True)
        for vn, fam, act_layers, _ in vspecs:
            ok_n, mn_n, wr_n = r_nats[vn], r_nats[f"{vn}_mean"], r_nats[f"{vn}_wrong"]
            ci_b = _ci(ok_n, base_n, srcs_s)
            ci_m = _ci(ok_n, mn_n, srcs_s)
            ci_w = _ci(ok_n, wr_n, cl_s)
            ci_mb = _ci(mn_n, base_n, srcs_s)
            ci_wb = _ci(wr_n, base_n, cl_s)
            tel_ok = _routing_telemetry(r_w[vn], solo_bits, ssets[fam])
            tel_wr = _routing_telemetry(r_w[f"{vn}_wrong"], solo_bits, ssets[fam])
            sp_out["variants"][vn] = {
                "best_step": hist["best_step"][vn],
                "active_layers": act_layers,
                "ok-base": ci_b, "ok-mean": ci_m, "ok-wrong": ci_w,
                "mean-base": ci_mb, "wrong-base": ci_wb,
                "telemetry_ok": tel_ok, "telemetry_wrong": tel_wr,
            }
            opens_ok = [tel_ok[str(l)]["mean_open"] for l in act_layers]
            opens_wr = [tel_wr[str(l)]["mean_open"] for l in act_layers]
            print(f"  {vn:28s}: -base={ci_b['diff']:+.4f} [{ci_b['lo']:+.4f},{ci_b['hi']:+.4f}] | "
                  f"-mean={ci_m['diff']:+.4f} | wr-base={ci_wb['diff']:+.4f} | "
                  f"open sum={sum(opens_ok):.2f} (wr={sum(opens_wr):.2f}) L1={opens_ok[0]:.4f} max={max(opens_ok):.3f}",
                  flush=True)
        results["splits"][sp_name] = sp_out

    (all_dir / "all_layers.json").write_text(json.dumps(results, indent=2))
    torch.save({
        "reader_layers": r_layers,
        "donor_layers": d_layers,
        "d_model": ctx["d_model"],
        "slot_sets": ssets,
        "train_args": vars(args),
        "variant_specs": [(vn, fam, act, pw) for vn, fam, act, pw in vspecs],
        "routers": {vn: {k: v.detach().cpu() for k, v in r.state_dict().items()} for vn, r in routers.items()},
    }, all_dir / "all_layers_ckpt.pt")
    print(f"[train] Saved {all_dir / 'all_layers.json'} and all_layers_ckpt.pt", flush=True)
    return routers


def _load_trained_routers(all_dir: Path, dev: torch.device) -> tuple[dict[str, midrouter.MultiLayerMidRouter], dict]:
    ckpt = torch.load(all_dir / "all_layers_ckpt.pt", map_location="cpu", weights_only=False)
    ssets = ckpt["slot_sets"]
    targs = ckpt["train_args"]
    routers = {}
    for vn, fam, act_layers, _ in ckpt["variant_specs"]:
        rtr = midrouter.MultiLayerMidRouter(
            act_layers, ckpt["d_model"], n_slots=len(ssets[fam]),
            geom_only=False, d_proj=targs["d_proj"], dropout=targs["dropout"],
            null_bias_init=targs["null_bias_init"],
        )
        rtr.load_state_dict(ckpt["routers"][vn])
        rtr.to(dev).eval()
        routers[vn] = rtr
    return routers, ckpt


def stage_ablate(all_dir: Path, ctx: dict, stack: HFStack, pad: int, routers: dict, ckpt: dict) -> None:
    """Causal depth-band ablation: evaluate only_{early,mid,late,final} and drop_{early,mid,late,final}."""
    r_layers = ctx["r_layers"]
    bands = _depth_bands(r_layers)
    vmap = {vn: fam for vn, fam, _, _ in ckpt["variant_specs"]}
    target_variants = [vn for vn in ("moe_cum_all23_safe", "moe_single_all23_safe", "resid_all23_safe") if vn in routers]
    projectors = ctx["projectors"]

    masks: dict[str, list[int]] = {"full": r_layers}
    for bname, blayers in bands.items():
        masks[f"only_{bname}"] = blayers
        masks[f"drop_{bname}"] = [l for l in r_layers if l not in set(blayers)]

    out = {"reader_layers": r_layers, "depth_bands": bands, "splits": {}}
    for sp_name, wins_s, rows_s, pos_s, tgts_s, srcs_s, key_pref in [
        ("virgin_test", ctx["vir_wins"], ctx["vir_rows"], ctx["vir_pos"], ctx["vir_tgts"], ctx["vir_srcs"], "virgin"),
        ("std_eval", ctx["ev_wins"], ctx["ev_rows"], ctx["ev_pos"], ctx["ev_tgts"], ctx["ev_srcs"], "eval"),
    ]:
        bw = _auto_bw(wins_s, max_samples=100)
        r_map, p_map = {}, {}
        for vn in target_variants:
            fam = vmap[vn]
            for mname, m_layers in masks.items():
                ckey = f"{vn}__{mname}"
                r_map[ckey] = routers[vn].masked_view(m_layers)
                p_map[ckey] = projectors[fam][f"{key_pref}_ok"]
        print(f"\n[ablate] {sp_name} ({len(r_map)} causal depth-band masks, bw={bw})...", flush=True)
        nats, _ = midrouter.eval_mid_routers(
            stack, r_map, rows_s, pos_s, tgts_s, r_layers, p_map, pad,
            batch_windows=bw, cond_batch=9,
        )
        base_n = nats["base"]
        sp_out = {"n": len(base_n), "n_sources": len(set(srcs_s)), "variants": {}}
        for vn in target_variants:
            full_n = nats[f"{vn}__full"]
            v_out = {}
            print(f"  === {sp_name} causal depth-band ablation: {vn} ===", flush=True)
            for mname, m_layers in masks.items():
                mn = nats[f"{vn}__{mname}"]
                ci_b = _ci(mn, base_n, srcs_s)
                ci_f = _ci(mn, full_n, srcs_s) if mname != "full" else None
                v_out[mname] = {"layers": m_layers, "vs_base": ci_b, "vs_full": ci_f}
                f_str = f" | vs_full={ci_f['diff']:+.4f} [{ci_f['lo']:+.4f},{ci_f['hi']:+.4f}]" if ci_f else ""
                print(f"    {mname:12s} ({len(m_layers):2d}L): vs_base={ci_b['diff']:+.4f} [{ci_b['lo']:+.4f},{ci_b['hi']:+.4f}]{f_str}",
                      flush=True)
            sp_out["variants"][vn] = v_out
        out["splits"][sp_name] = sp_out

    (all_dir / "all_layers_ablate.json").write_text(json.dumps(out, indent=2))
    print(f"[ablate] Saved {all_dir / 'all_layers_ablate.json'}", flush=True)


@torch.no_grad()
def stage_shift(cfg: PilotConfig, spec, all_dir: Path, ctx: dict, stack: HFStack, pad: int,
                routers: dict, ckpt: dict, dev: torch.device) -> None:
    """Definitive 3-space cross-tokenizer partner-shift evaluation for all trained 23-layer routers."""
    r_layers = ctx["r_layers"]
    vspecs = ckpt["variant_specs"]
    projectors = ctx["projectors"]

    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    q_dense = torch.load(Path(cfg.models[spec.donor]) / "dense.pt", map_location="cpu", weights_only=True)
    q_head_w = q_dense["lm_head.weight"]
    n_head_r = json.loads((Path(cfg.models[spec.reader]) / "config.json").read_text())["vocab_size"]
    spell_r = vb.vocab_bytes(tok_r, n_head_r)
    spell_d = vb.vocab_bytes(tok_d, q_head_w.shape[0])

    tr_jl, _, tr_texts, _ = ctx["sp"]["train"]
    ev_jl, _, ev_texts, _ = ctx["sp"]["eval"]
    tr_vd = load_views(views_path(tr_jl, spec.donor))
    ev_vd = load_views(views_path(ev_jl, spec.donor))
    kb_vir = known_bytes(ctx["vir_wins"], tr_texts, ctx["tr_views"], tr_vd, spell_r, spell_d)["fresh"]
    kb_ev = known_bytes(ctx["ev_wins"], ev_texts, ctx["ev_views"], ev_vd, spell_r, spell_d)["fresh"]

    print("[shift] Building exact Qwen eval rulers...", flush=True)
    ruler_vir = _partner_eval_ruler(ctx["resid_norm_vir"], q_head_w, spell_r, spell_d, kb_vir, dev)
    ruler_ev = _partner_eval_ruler(ctx["resid_norm_ev"], q_head_w, spell_r, spell_d, kb_ev, dev)
    del q_dense, q_head_w
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    min_l = r_layers[0]
    out = {"probe": spec.name, "reader_layers": r_layers, "donor_layers": ctx["d_layers"], "splits": {}}
    for sp_name, wins_s, texts_s, rows_s, pos_s, tgts_s, srcs_s, cl_s, kb_s, ruler_s, key_pref in [
        ("virgin_test", ctx["vir_wins"], tr_texts, ctx["vir_rows"], ctx["vir_pos"], ctx["vir_tgts"],
         ctx["vir_srcs"], ctx["vir_clusters"], kb_vir, ruler_vir, "virgin"),
        ("std_eval", ctx["ev_wins"], ev_texts, ctx["ev_rows"], ctx["ev_pos"], ctx["ev_tgts"],
         ctx["ev_srcs"], ctx["ev_clusters"], kb_ev, ruler_ev, "eval"),
    ]:
        top_i_d, top_p_d, p_byte_d, table_s = ruler_s
        donor_top1 = top_i_d[:, 0].tolist()
        tgts_flat = [t for ts in tgts_s for t in ts]
        accs = {
            vn: shift.ShiftAccumulator(spell_r, spell_d, kb_s, top_i_d, top_p_d, p_byte_d, table_s)
            for vn, _, _, _ in vspecs
        }
        w_ok_store: dict[str, dict[int, list[torch.Tensor]]] = {
            vn: {l: [] for l in r_layers} for vn, _, _, _ in vspecs
        }

        nonempty = [(r, ps, ts) for r, ps, ts in zip(rows_s, pos_s, tgts_s, strict=True) if ps]
        bw = _auto_bw(wins_s, max_samples=100)
        print(f"\n[shift] Streaming {sp_name} ({len(tgts_flat)} pos, bw={bw}) through {len(vspecs)} all-layer routers...",
              flush=True)
        offset = 0
        for s in range(0, len(nonempty), bw):
            chunk = nonempty[s:s + bw]
            rows_b = [c[0] for c in chunk]
            pos_b = [c[1] for c in chunk]
            M = sum(len(p) for p in pos_b)
            sl = slice(offset, offset + M)

            x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                stack, rows_b, pos_b, [min_l], min_l + 1, pad
            )
            base_h = x_clean[min_l]
            hb = base_h.unsqueeze(0)
            for li in range(min_l + 1, stack.n_blocks):
                hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
            logits_solo = stack.head(hb[0]).float()
            del hb

            # Precompute per-family ok/mean/wrong predictions once for this minibatch
            p_cache: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
            for fam in ("moe_cum", "moe_single", "resid"):
                for suf in ("ok", "mean", "wrong"):
                    p_cache[(fam, suf)] = projectors[fam][f"{key_pref}_{suf}"].for_batch(
                        r_layers, sl, dev, base_h.dtype
                    )

            for vn, fam, _, _ in vspecs:
                rtr = routers[vn]
                h_cm, w_acc = midrouter._propagate_routers_batch(
                    stack, [rtr, rtr, rtr], base_h, past, win_idx, pos_idx,
                    [p_cache[(fam, "ok")], p_cache[(fam, "mean")], p_cache[(fam, "wrong")]],
                    r_layers, return_weights=True,
                )
                l_ok = stack.head(h_cm[0]).float()
                l_mn = stack.head(h_cm[1]).float()
                l_wr = stack.head(h_cm[2]).float()
                accs[vn].update(logits_solo, l_ok, l_mn, l_wr)
                for l in r_layers:
                    w_ok_store[vn][l].append(w_acc[l][0])
                del h_cm, w_acc, l_ok, l_mn, l_wr
            del logits_solo, p_cache, past, x_clean, base_h
            offset += M

        sp_out = {}
        print(f"=== DEFINITIVE PARTNER SHIFT ({sp_name}) ===", flush=True)
        for vn, _, _, _ in vspecs:
            sm, raw = accs[vn].finalize(srcs_s, cl_s, targets=tgts_flat)
            w_cat = {l: torch.cat(w_ok_store[vn][l]) for l in r_layers}
            sm["examples"] = _extract_examples(
                raw, w_cat, wins_s, texts_s, spell_r, spell_d, kb_s, donor_top1, tgts_flat, r_layers, max_examples=10
            )
            sp_out[vn] = sm
            v = sm["verdict"]
            ts, bs, cc = sm["token_space"], sm["byte_space"], sm["continuation_compat"]
            print(f"  {vn:28s}: DEF={v['DEFINITIVE_PARTNER_SHIFT']} | JS={ts['js_shift']['diff']:.4f} "
                  f"flip={ts['top1_flip']['diff']*100:.2f}% | byte_attr={bs['attraction']['diff']:+.4f} "
                  f"(net_m={bs['net_attraction_vs_mean']['diff']:+.4f} [{bs['net_attraction_vs_mean']['lo']:+.4f},{bs['net_attraction_vs_mean']['hi']:+.4f}]) | "
                  f"t1_comp_g={cc['top1_compat_gain_vs_solo']['diff']*100:+.2f}% | "
                  f"adopt={cc['top1_adopt_on_disagree_merged']*100:.2f}% (m={cc['top1_adopt_on_disagree_mean']*100:.2f}%)",
                  flush=True)
        out["splits"][sp_name] = sp_out

    (all_dir / "all_layers_shift.json").write_text(json.dumps(out, indent=2))
    print(f"[shift] Saved {all_dir / 'all_layers_shift.json'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="All-23-MoE-Layer Sharing: collect, train, ablate, shift.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--stage", choices=["collect", "train", "ablate", "shift", "all"], default="all")
    ap.add_argument("--donor-layers", default=",".join(map(str, DEFAULT_DONOR_LAYERS)))
    ap.add_argument("--reader-stride", type=int, default=1)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-windows", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=40)
    ap.add_argument("--val-windows-track", type=int, default=120)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--geom-lr-mult", type=float, default=10.0)
    ap.add_argument("--null-bias-init", type=float, default=4.0)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--weight-decay", type=float, default=0.08)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--d-proj", type=int, default=16)
    ap.add_argument("--use-checkpoint", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t_all = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    all_dir = out / "all_layers"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    d_layers = [int(x) for x in args.donor_layers.split(",") if x.strip()]

    if args.stage in ("collect", "all"):
        stage_collect(cfg, spec, all_dir, P, d_layers, dev, reader_stride=args.reader_stride)
        if args.stage == "collect":
            return 0

    ctx = _prepare_splits_and_projectors(cfg, spec, all_dir, P, dev)
    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    pad = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))

    routers = None
    ckpt = None
    if args.stage in ("train", "all"):
        routers = stage_train(cfg, spec, all_dir, ctx, stack, pad, args)
        ckpt = torch.load(all_dir / "all_layers_ckpt.pt", map_location="cpu", weights_only=False)
    else:
        routers, ckpt = _load_trained_routers(all_dir, dev)

    if args.stage in ("ablate", "all"):
        stage_ablate(all_dir, ctx, stack, pad, routers, ckpt)

    if args.stage in ("shift", "all"):
        stage_shift(cfg, spec, all_dir, ctx, stack, pad, routers, ckpt, dev)

    print(f"\nALL-LAYERS COMPLETE ({args.stage}) in {time.time() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
