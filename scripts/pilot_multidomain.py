"""Unified 5-Domain Bidirectional All-Layer MoE Sharing (Claude §2.2 + Codex §2).

Trains ONE unified all-layer cross-model router per direction across ALL 5 domains
(``en, code, maths, de, zh``) with ZERO domain labels at inference:
- ``--direction nq``: Frozen Nemotron-30B (all 23 MoE layers ``L1..L51``) reading Qwen-30B's
  9 evenly spaced routed-only MoE depths (``Q1..Q47``).
- ``--direction qn``: Frozen Qwen-30B (24 MoE layers ``Q1, Q3, ..., Q47``) reading Nemotron-30B's
  9 evenly spaced routed-only MoE depths (``N1..N51``, strictly excluding Nemotron's shared expert).

Key design (incorporating both adversarial reviews):
1. **Sealed 5-domain test split:** strictly source-disjoint ``fit / val / sealed_test`` across all
   5 domains (prioritizing never-previously-evaluated sources for ``sealed_test``), plus all 5
   standard eval files (``prose_2026, code_repo, maths, de, zh``) and untouched ``code_tf2026``.
2. **Domain-balanced WP4 ridge + pooled-vs-single diagnostic:** equal domain weights in centering
   and Gram covariance, selecting ``lambda`` by domain-macro validation R²; directly compares
   pooled R² against single-domain ridge R² on every domain.
3. **Causal partner-confidence gating (``extra_gate_dim=3``):** feeds standardized causal donor
   ``[entropy_bits, max_prob, top1_top2_margin]`` into the gate so the reader knows when its
   partner is confident vs uncertain without any domain label.
4. **Confirmatory 3-seed protocol:** pre-registered primary variant ``moe_cum_conf_safe``
   (100% routed MoE + partner confidence + cross-domain ``p_wrong=0.15``), alongside exact ablation
   ``moe_cum_noconf_safe`` and ``resid_conf_safe``, trained with domain-balanced batches and
   domain-macro validation checkpointing across 3 seeds, scored with per-domain ``dommean``
   controls and seed+document bootstrap CIs.

Usage:
    # Stage 1: CPU plan (15s)
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python scripts/pilot_multidomain.py \\
      configs/pilot_qn.yaml --direction nq --stage plan
    # Stage 2+3: GPU collect + 3-seed train (run nq on GPU 0 and qn on GPU 1 in parallel!)
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python -u \\
      scripts/pilot_multidomain.py configs/pilot_qn.yaml --direction nq --stage all --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_controller as lc, midprobe, midrouter, multidomain as md, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_cross_domain import _sample_eval_domain
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)
EVAL_TO_FIT_DOM = {
    "prose_2026": "en",
    "code_repo": "code",
    "code_tf2026": "code",
    "maths": "maths",
    "de": "de",
    "zh": "zh",
}


def _direction_cfg(direction: str) -> tuple[str, str, list[int], int]:
    """Return ``(reader_key, donor_key, donor_layers, reader_stride)``."""
    if direction == "nq":
        return "n", "q", [1, 7, 11, 17, 23, 29, 35, 41, 47], 1
    if direction == "qn":
        return "q", "n", [1, 6, 13, 20, 27, 34, 40, 45, 51], 2
    raise ValueError(f"direction must be 'nq' or 'qn', got {direction!r}")


def _existing_probe_sources(out_root: Path) -> set[str]:
    """Collect sources previously touched by exploratory single-domain probes so sealed_test avoids them."""
    used: set[str] = set()
    for pdir in out_root.glob("probe_*"):
        plan_p = pdir / "plan.json"
        if not plan_p.exists():
            continue
        try:
            P = json.loads(plan_p.read_text())
            for r in P.get("train", []):
                used.add(r["source"])
        except Exception:
            continue
    return used


def _existing_v1_sources(out_root: Path) -> set[str]:
    """Collect sources touched in v1 multidomain_{nq,qn} plans so sealed_v2 avoids 100% of them."""
    used: set[str] = set()
    for name in ("multidomain_nq", "multidomain_qn"):
        plan_p = out_root / name / "plan.json"
        if not plan_p.exists():
            continue
        try:
            P = json.loads(plan_p.read_text())
            for rows in P.get("splits", {}).values():
                for r in rows:
                    used.add(r["source"])
        except Exception:
            continue
    return used


def stage_plan(cfg: PilotConfig, out_dir: Path, reader: str, donor: str, args) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_p = out_dir / "plan.json"
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[donor]))
    avoid = _existing_probe_sources(Path(cfg.out_dir))
    avoid_hard = _existing_v1_sources(Path(cfg.out_dir)) if args.tag else set()
    shared_srcs = None
    if args.shared_plan_from:
        other = json.loads(Path(args.shared_plan_from).read_text())
        shared_srcs = other["split_sources"]
        print(f"[plan] Sharing canonical fit/val/sealed sources from {args.shared_plan_from}!", flush=True)
    print(
        f"[plan] Building balanced 5-domain plan ({reader} <- {donor}, tag={args.tag or 'v1'}), "
        f"avoiding {len(avoid_hard)} v1 sources (hard) & {len(avoid)} prior probe sources...",
        flush=True,
    )
    plan = md.build_multidomain_plan(
        train_jl,
        views_path(train_jl, reader),
        views_path(train_jl, donor),
        reader, donor, tok_d,
        n_fit_per_dom=args.n_fit_per_dom,
        n_val_per_dom=args.n_val_per_dom,
        n_sealed_per_dom=args.n_sealed_per_dom,
        k_per_win=args.k_per_win,
        seed=args.plan_seed,
        avoid_sealed_sources=avoid,
        avoid_sealed_hard=avoid_hard,
        shared_split_sources=shared_srcs,
        content_dedup_span=args.dedup_span,
    )
    plan_p.write_text(json.dumps(plan, indent=2))
    print(f"[plan] Saved {plan_p}:", flush=True)
    for d, c in plan["counts"].items():
        print(
            f"  {d:8s}: fit={c['fit']['positions']:4d} | val={c['val']['positions']:4d} | "
            f"sealed={c['sealed_test']['positions']:4d} "
            f"(fresh_vs_v1={c.get('fresh_from_hard_in_sealed', '?')}, untouched_all={c['untouched_in_sealed']})",
            flush=True,
        )
    return plan


def _collect_eval_set(eval_dir: Path, reader: str, donor: str, tok_d, n_per_win: int = 24, seed: int = 0) -> dict:
    eval_domains = ["prose_2026", "code_repo", "maths", "de", "zh", "code_tf2026"]
    out = {}
    for d in eval_domains:
        if (eval_dir / f"{d}.jsonl").exists():
            out[d] = _sample_eval_domain(eval_dir, d, reader, donor, tok_d, n_per_win=n_per_win, seed=seed)
    return out


def stage_collect(cfg: PilotConfig, out_dir: Path, plan: dict, reader: str, donor: str, d_layers: list[int],
                  r_stride: int, dev: torch.device, args) -> None:
    r_p = out_dir / "reader_all.pt"
    d_p = out_dir / "donor_all.pt"
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    eval_dir = Path(cfg.eval_dir)

    all_wins = plan["splits"]["fit"] + plan["splits"]["val"] + plan["splits"]["sealed_test"]
    split_lens = {
        k: sum(len(r["samples"]) for r in plan["splits"][k])
        for k in ("fit", "val", "sealed_test")
    }

    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[donor]))
    eval_pack = _collect_eval_set(eval_dir, reader, donor, tok_d, n_per_win=args.eval_per_win, seed=0)

    if not r_p.exists():
        t0 = time.time()
        print(f"[collect] Loading reader ({reader}) for 5-domain train/val/sealed ({sum(split_lens.values())} pos)...", flush=True)
        stack = HFStack(load_quantized(cfg.models[reader], dev))
        all_moe = sorted(stack.moe.keys())
        if r_stride > 1:
            r_layers = sorted(set(all_moe[r_stride - 1::r_stride] + [all_moe[-1]]))
        else:
            r_layers = all_moe
        pad_r = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[reader])))
        vr = load_views(views_path(train_jl, reader))
        rows_r, pos_r, tgts_r = _window_inputs(all_wins, vr)
        tr_out = midprobe.collect_mid_states_only(
            stack, rows_r, pos_r, tgts_r, r_layers, pad_r,
            batch_windows=16, store_dtype=torch.bfloat16, progress_every=500,
        )
        torch.save({
            "reader": reader, "layers": r_layers, "d": stack.d_model,
            "split_lens": split_lens, "all": tr_out,
        }, r_p)
        print(f"[collect] Saved {r_p} in {time.time() - t0:.1f}s (L={len(r_layers)})", flush=True)
        del stack, tr_out
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"[collect] Using cached {r_p}", flush=True)

    if not d_p.exists():
        t0 = time.time()
        print(f"[collect] Loading donor ({donor}) to collect {len(d_layers)} depths + causal donor confidence across train + 6 eval domains...", flush=True)
        stack = HFStack(load_quantized(cfg.models[donor], dev))
        pad_d = pad_id(tok_d)
        vd = load_views(views_path(train_jl, donor))
        with train_jl.open() as f:
            texts_tr = [json.loads(ln)["text"] for ln in f if ln.strip()]
        full_rows = [vd[r["window"]].ids for r in all_wins]
        win_of, pre_rows = [], []
        for wi, r in enumerate(all_wins):
            txt = texts_tr[r["window"]]
            for s in r["samples"]:
                win_of.append(wi)
                pre_rows.append(probe.prefix_ids(tok_d, txt, s[1]))
        col_all = midprobe.collect_donor_multi_windowed(
            stack, full_rows, win_of, pre_rows, d_layers, pad_d,
            win_batch=16, prefix_batch=24, store_dtype=torch.bfloat16, progress_every=500,
        )
        col_all["conf"] = md.compute_donor_confidence(stack, col_all["resid_norm"])
        hit_tr = 1.0 - col_all["n_tail"] / max(1, col_all["n_total"])
        print(f"  [train/val/sealed] cache hit={hit_tr:.1%} (tail={col_all['n_tail']}/{col_all['n_total']})", flush=True)

        eval_cols = {}
        for dom_ev, dd in eval_pack.items():
            fr_e = [dd["vd"][r["window"]].ids for r in dd["wins"]]
            wo_e, pr_e = [], []
            for wi, plist in enumerate(dd["prefixes_by_win"]):
                for pre in plist:
                    wo_e.append(wi)
                    pr_e.append(pre)
            ce = midprobe.collect_donor_multi_windowed(
                stack, fr_e, wo_e, pr_e, d_layers, pad_d,
                win_batch=16, prefix_batch=24, store_dtype=torch.bfloat16,
            )
            ce["conf"] = md.compute_donor_confidence(stack, ce["resid_norm"])
            eval_cols[dom_ev] = ce
            he = 1.0 - ce["n_tail"] / max(1, ce["n_total"])
            print(f"  [eval {dom_ev:12s}] n={ce['n_total']:4d}, cache hit={he:.1%}", flush=True)

        torch.save({
            "donor": donor, "layers": d_layers, "d": stack.d_model,
            "split_lens": split_lens, "all": col_all, "eval": eval_cols,
        }, d_p)
        print(f"[collect] Saved {d_p} in {time.time() - t0:.1f}s", flush=True)
        del stack, col_all, eval_cols
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        print(f"[collect] Using cached {d_p}", flush=True)


def _seed_doc_ci(a_by_seed: list[torch.Tensor], b_by_seed: list[torch.Tensor], groups: list[str]) -> dict:
    """Paired seed+document bootstrap CI in bits/token across seeds."""
    return probe.seed_doc_bootstrap(torch.stack(a_by_seed, dim=0), torch.stack(b_by_seed, dim=0), groups)


def stage_train(cfg: PilotConfig, out_dir: Path, plan: dict, reader: str, donor: str, d_layers: list[int],
                dev: torch.device, args) -> None:
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    r_layers = list(MR["layers"])
    d_model = MR["d"]
    sl = MR["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    fit_sl = slice(0, n_fit)
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)

    fit_wins = plan["splits"]["fit"]
    val_wins = plan["splits"]["val"]
    seal_wins = plan["splits"]["sealed_test"]
    dom_fit = [r["domain"] for r in fit_wins for _ in r["samples"]]
    dom_val = [r["domain"] for r in val_wins for _ in r["samples"]]
    dom_seal = [r["domain"] for r in seal_wins for _ in r["samples"]]
    fit_win_doms = [r["domain"] for r in fit_wins]
    seal_srcs = [r["source"] for r in seal_wins for _ in r["samples"]]

    # Wrong-donor pairs on sealed_test (cross-window & cross-source)
    seal_wlist = [r["window"] for r in seal_wins for _ in r["samples"]]
    seal_wr, seal_cl = probe.pair_partner(seal_wlist, {r["window"]: r["source"] for r in seal_wins}, seed=7)
    seal_wt = torch.tensor(seal_wr, dtype=torch.long)
    seal_wr_xdom_frac = sum(1 for i, j in enumerate(seal_wr) if dom_seal[i] != dom_seal[j]) / max(1, len(seal_wr))

    # Standardize causal donor confidence strictly on fit
    conf_all = MD["all"]["conf"]
    conf_mu, conf_sd, [conf_fit, conf_val, conf_seal] = md.standardize_extra(
        conf_all[fit_sl], conf_all[val_sl], conf_all[seal_sl]
    )
    conf_ev = {
        d_ev: (MD["eval"][d_ev]["conf"].float() - conf_mu) / conf_sd
        for d_ev in MD["eval"]
    }
    conf_dom_means = {
        d: conf_fit[[i for i, x in enumerate(dom_fit) if x == d]].mean(dim=0, keepdim=True)
        for d in md.DOMAINS_5
    }

    # Variant specifications: (name, family, extra_gate_dim, p_wrong, arch)
    if args.mode == "vertical":
        fams = ("moe_cum",)
        vspecs = [
            ("indep_noconf", "moe_cum", 0, args.p_wrong, "indep"),
            ("vgru_reset", "moe_cum", 0, args.p_wrong, "vgru_reset"),
            ("vgru_vertical", "moe_cum", 0, args.p_wrong, "vgru_vertical"),
            ("indep_conf_fixed", "moe_cum", 3, args.p_wrong, "indep"),
        ]
        primary_variant = "vgru_vertical"
    else:
        fams = ("moe_cum", "resid")
        vspecs = [
            ("moe_cum_conf_safe", "moe_cum", 3, args.p_wrong, "indep"),
            ("moe_cum_noconf_safe", "moe_cum", 0, args.p_wrong, "indep"),
            ("resid_conf_safe", "resid", 3, args.p_wrong, "indep"),
        ]
        primary_variant = "moe_cum_conf_safe"

    # Fit domain-balanced pooled WP4 ridges + compare against single-domain WP4 ridges!
    y_fit = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}
    y_val = {l: MR["all"]["layers"][l]["x"][val_sl] for l in r_layers}
    x_fit_by_l = y_fit
    W_fam, b_fam, H_all_fam, H_ev_fam = {}, {}, {}, {}
    ridge_diag = {}
    t_fit = time.time()
    for fam in fams:
        H_tr = _stack_family_raw(MD["all"], d_layers, fam)
        H_all_fam[fam] = H_tr
        H_ev_fam[fam] = {d_ev: _stack_family_raw(MD["eval"][d_ev], d_layers, fam) for d_ev in MD["eval"]}
        K = H_tr.shape[1]
        Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
        fam_stats = {}
        for ki, dl in enumerate(d_layers):
            aff_l, st_l = md.fit_mid_ridge_balanced(
                H_tr[fit_sl, ki].to(dev, torch.float32), y_fit, dom_fit,
                H_tr[val_sl, ki].to(dev, torch.float32), y_val, dom_val,
            )
            for l in r_layers:
                Wb[l].append(aff_l[l][0].to(torch.bfloat16))
                bb[l].append(aff_l[l][1].to(torch.bfloat16))
            fam_stats[f"dL{dl}"] = st_l
        W_fam[fam] = {l: torch.stack(Wb[l], dim=0).to(dev) for l in r_layers}
        b_fam[fam] = {l: torch.stack(bb[l], dim=0).to(dev) for l in r_layers}

        # Diagnostic: compare pooled vs single-domain ridge R² at mid/late hub layer on top donor slot
        hub_l = r_layers[len(r_layers) * 2 // 3]
        top_ki = K - 2
        single_r2 = {}
        for d in md.DOMAINS_5:
            fi_d = [i for i, x in enumerate(dom_fit) if x == d]
            vi_d = [i for i, x in enumerate(dom_val) if x == d]
            _, st_d = midprobe.fit_mid_ridge_multi(
                H_tr[fit_sl][fi_d, top_ki].to(dev, torch.float32), {hub_l: y_fit[hub_l][fi_d]},
                H_tr[val_sl][vi_d, top_ki].to(dev, torch.float32), {hub_l: y_val[hub_l][vi_d]},
            )
            single_r2[d] = round(st_d[hub_l]["val_r2"], 4)
        pooled_r2 = fam_stats[f"dL{d_layers[top_ki]}"][hub_l]["per_domain_val_r2"]
        ridge_diag[fam] = {
            "hub_reader_layer": hub_l,
            "donor_layer": d_layers[top_ki],
            "pooled_per_domain_r2": pooled_r2,
            "single_per_domain_r2": single_r2,
            "ratio_pooled_over_single": {
                d: round(pooled_r2[d] / max(1e-6, single_r2[d]), 3) for d in md.DOMAINS_5
            },
        }
        print(f"[ridge {fam:7s}] L{hub_l} <- dL{d_layers[top_ki]} | pooled={pooled_r2} | single={single_r2} | ratio={ridge_diag[fam]['ratio_pooled_over_single']}", flush=True)
    print(f"[ridge] Fitted balanced 5-domain WP4 ridges in {time.time() - t_fit:.1f}s", flush=True)

    # Build train/val projectors
    # Val track subset: balanced 30 windows/domain = 150 windows (900 pos)
    va_track_idx = []
    for d in md.DOMAINS_5:
        ids_d = [i for i, r in enumerate(val_wins) if r["domain"] == d][:30]
        va_track_idx.extend(ids_d)
    va_track_wins = [val_wins[i] for i in va_track_idx]
    va_win_offsets = []
    o = 0
    for r in val_wins:
        va_win_offsets.append((o, o + len(r["samples"])))
        o += len(r["samples"])
    va_samp_idx = torch.tensor([j for wi in va_track_idx for j in range(*va_win_offsets[wi])], dtype=torch.long)
    va_track_doms = [r["domain"] for r in va_track_wins for _ in r["samples"]]

    tr_projs, va_projs = {}, {}
    for vn, fam, eg_dim, _, _ in vspecs:
        tr_projs[vn] = midrouter.SlotProjector(
            H_all_fam[fam][fit_sl].contiguous(), W_fam[fam], b_fam[fam],
            extra_gate=conf_fit if eg_dim > 0 else None,
        )
        va_projs[vn] = midrouter.SlotProjector(
            H_all_fam[fam][val_sl][va_samp_idx].contiguous(), W_fam[fam], b_fam[fam],
            extra_gate=conf_val[va_samp_idx] if eg_dim > 0 else None,
        )

    # Free raw reader cache before loading frozen 30B reader
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, reader))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, vr)
    va_rows, va_pos, va_tgts = _window_inputs(va_track_wins, vr)
    seal_rows, seal_pos, seal_tgts = _window_inputs(seal_wins, vr)
    del MR, y_fit, y_val
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    stack = HFStack(load_quantized(cfg.models[reader], dev))
    pad_r = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[reader])))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[donor]))
    eval_pack = _collect_eval_set(Path(cfg.eval_dir), reader, donor, tok_d, n_per_win=args.eval_per_win, seed=0)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    has_vgru = any(arch == "vgru_vertical" for _, _, _, _, arch in vspecs)
    seal_nats_by_seed = {vn: [] for vn, _, _, _, _ in vspecs}
    seal_dm_by_seed = {vn: [] for vn, _, _, _, _ in vspecs}
    seal_wr_by_seed = {vn: [] for vn, _, _, _, _ in vspecs}
    seal_open_by_seed = {vn: [] for vn, _, _, _, _ in vspecs}
    seal_tokshuf_by_seed: list[torch.Tensor] = []
    seal_base_nats = None

    ev_nats_by_seed = {d_ev: {vn: [] for vn, _, _, _, _ in vspecs} for d_ev in eval_pack}
    ev_dm_by_seed = {d_ev: {vn: [] for vn, _, _, _, _ in vspecs} for d_ev in eval_pack}
    ev_wr_by_seed = {d_ev: {vn: [] for vn, _, _, _, _ in vspecs} for d_ev in eval_pack}
    ev_open_by_seed = {d_ev: {vn: [] for vn, _, _, _, _ in vspecs} for d_ev in eval_pack}
    ev_tokshuf_by_seed = {d_ev: [] for d_ev in eval_pack}
    ev_base_nats = {}

    train_hists = {}
    all_seed_routers: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    # Prebuild fit-only per-domain mean H (used causally on BOTH sealed_test AND std_eval; fixes A11!)
    dom_mu_h_fam = {}
    seal_dommean_H = {}
    seal_dommean_conf = torch.cat([conf_dom_means[d] for d in dom_seal], dim=0)
    for fam in fams:
        dom_mu_h = {
            d: H_all_fam[fam][fit_sl][[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16)
            for d in md.DOMAINS_5
        }
        dom_mu_h_fam[fam] = dom_mu_h
        seal_dommean_H[fam] = torch.cat([dom_mu_h[d] for d in dom_seal], dim=0).contiguous()

    for sd in seeds:
        print(f"\n========== UNIFIED 5-DOMAIN ({reader} <- {donor}, mode={args.mode}) SEED {sd} ==========", flush=True)
        torch.manual_seed(sd)
        routers, pw_map = {}, {}
        for vn, fam, eg_dim, pw, arch in vspecs:
            if arch in ("vgru_vertical", "vgru_reset"):
                rtr = lc.VerticalGRURouter(
                    r_layers, d_model, n_slots=len(d_layers),
                    geom_only=False, d_proj=args.d_proj, dropout=args.dropout,
                    null_bias_init=args.null_bias_init, extra_gate_dim=eg_dim,
                    d_ctrl=args.d_ctrl, d_layer_emb=args.d_layer_emb,
                    reset_state=(arch == "vgru_reset"),
                )
            else:
                rtr = midrouter.MultiLayerMidRouter(
                    r_layers, d_model, n_slots=len(d_layers),
                    geom_only=False, d_proj=args.d_proj, dropout=args.dropout,
                    null_bias_init=args.null_bias_init, extra_gate_dim=eg_dim,
                )
            rtr.set_x_rms(x_fit_by_l)
            routers[vn] = rtr
            pw_map[vn] = pw

        hist = midrouter.train_mid_routers(
            stack, routers,
            fit_rows, fit_pos, fit_tgts, tr_projs,
            va_rows, va_pos, va_tgts, va_projs,
            r_layers, pad_r,
            steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=10,
            lr=args.lr, geom_lr_mult=args.geom_lr_mult, weight_decay=args.weight_decay,
            warmup=min(25, args.steps // 5), val_every=args.val_every, seed=sd,
            p_wrong=pw_map, use_checkpoint=True,
            tr_domains=fit_win_doms, va_domains=va_track_doms,
        )
        train_hists[str(sd)] = hist

        # Evaluate on sealed_test (all 5 domains at once!)
        r_map, p_map = {}, {}
        for vn, fam, eg_dim, _, arch in vspecs:
            Hs = H_all_fam[fam][seal_sl].contiguous()
            p_ok = midrouter.SlotProjector(Hs, W_fam[fam], b_fam[fam], extra_gate=conf_seal if eg_dim > 0 else None)
            p_dm = midrouter.SlotProjector(seal_dommean_H[fam], W_fam[fam], b_fam[fam], extra_gate=seal_dommean_conf if eg_dim > 0 else None)
            p_wr = midrouter.SlotProjector(Hs, W_fam[fam], b_fam[fam], index_map=seal_wt, extra_gate=conf_seal if eg_dim > 0 else None)
            for suf, pr in (("", p_ok), ("_dommean", p_dm), ("_wrong", p_wr)):
                r_map[f"{vn}{suf}"] = routers[vn]
                p_map[f"{vn}{suf}"] = pr
            if arch == "vgru_vertical":
                r_map["vgru_tokshuf"] = lc.ShuffledStateView(routers[vn], roll_shift=-1)
                p_map["vgru_tokshuf"] = p_ok
        bw_s = _auto_bw(seal_wins, max_samples=100)
        snats, sw = midrouter.eval_mid_routers(
            stack, r_map, seal_rows, seal_pos, seal_tgts, r_layers, p_map, pad_r,
            batch_windows=bw_s, cond_batch=6,
        )
        if seal_base_nats is None:
            seal_base_nats = snats["base"]
        for vn, _, _, _, _ in vspecs:
            seal_nats_by_seed[vn].append(snats[vn])
            seal_dm_by_seed[vn].append(snats[f"{vn}_dommean"])
            seal_wr_by_seed[vn].append(snats[f"{vn}_wrong"])
            open_pos = sum(1.0 - sw[vn][l][:, 0] for l in r_layers)
            seal_open_by_seed[vn].append(open_pos)
        if has_vgru:
            seal_tokshuf_by_seed.append(snats["vgru_tokshuf"])

        # Evaluate on all 6 std_eval domains using strictly FIT-ONLY domain means (fixes Audit A11!)
        for d_ev, dd in eval_pack.items():
            rm_e, pm_e = {}, {}
            fit_dom = EVAL_TO_FIT_DOM[d_ev]
            for vn, fam, eg_dim, _, arch in vspecs:
                He = H_ev_fam[fam][d_ev]
                He_dm = dom_mu_h_fam[fam][fit_dom]
                ce_dm = conf_dom_means[fit_dom]
                p_ok = midrouter.SlotProjector(He, W_fam[fam], b_fam[fam], extra_gate=conf_ev[d_ev] if eg_dim > 0 else None)
                p_dm = midrouter.SlotProjector(He_dm, W_fam[fam], b_fam[fam], is_constant=True, extra_gate=ce_dm if eg_dim > 0 else None)
                p_wr = midrouter.SlotProjector(He, W_fam[fam], b_fam[fam], index_map=dd["wrong_t"], extra_gate=conf_ev[d_ev] if eg_dim > 0 else None)
                for suf, pr in (("", p_ok), ("_dommean", p_dm), ("_wrong", p_wr)):
                    rm_e[f"{vn}{suf}"] = routers[vn]
                    pm_e[f"{vn}{suf}"] = pr
                if arch == "vgru_vertical":
                    rm_e["vgru_tokshuf"] = lc.ShuffledStateView(routers[vn], roll_shift=-1)
                    pm_e["vgru_tokshuf"] = p_ok
            bw_e = _auto_bw(dd["wins"], max_samples=100)
            enats, ew = midrouter.eval_mid_routers(
                stack, rm_e, dd["rows_r"], dd["pos_r"], dd["tgts_r"], r_layers, pm_e, pad_r,
                batch_windows=bw_e, cond_batch=6,
            )
            if d_ev not in ev_base_nats:
                ev_base_nats[d_ev] = enats["base"]
            for vn, _, _, _, _ in vspecs:
                ev_nats_by_seed[d_ev][vn].append(enats[vn])
                ev_dm_by_seed[d_ev][vn].append(enats[f"{vn}_dommean"])
                ev_wr_by_seed[d_ev][vn].append(enats[f"{vn}_wrong"])
                ev_open_by_seed[d_ev][vn].append(sum(1.0 - float(ew[vn][l][:, 0].mean()) for l in r_layers))
            if has_vgru:
                ev_tokshuf_by_seed[d_ev].append(enats["vgru_tokshuf"])

        # Save EVERY seed's router weights (fixes Audit E3!)
        sd_state = {vn: {k: v.detach().cpu() for k, v in routers[vn].state_dict().items()} for vn in routers}
        all_seed_routers[str(sd)] = sd_state
        if sd == seeds[0]:
            torch.save({
                "direction": args.direction, "reader": reader, "donor": donor,
                "mode": args.mode, "reader_layers": r_layers, "donor_layers": d_layers,
                "d_model": d_model, "variant_specs": vspecs,
                "conf_mu": conf_mu, "conf_sd": conf_sd,
                "train_args": vars(args),
                "routers": sd_state,
            }, out_dir / "multidomain_seed0_ckpt.pt")

    torch.save({
        "direction": args.direction, "reader": reader, "donor": donor,
        "mode": args.mode, "seeds": seeds,
        "reader_layers": r_layers, "donor_layers": d_layers,
        "d_model": d_model, "variant_specs": vspecs,
        "conf_mu": conf_mu, "conf_sd": conf_sd,
        "train_args": vars(args),
        "routers_by_seed": all_seed_routers,
    }, out_dir / "multidomain_all_seeds_ckpt.pt")

    # Persist per-position sealed_test nats for independent auditability (fixes Audit E3!)
    sealed_nats_payload = {
        "seeds": seeds,
        "dom_seal": dom_seal,
        "seal_srcs": seal_srcs,
        "seal_cl": seal_cl,
        "base": seal_base_nats,
        "variants": {
            vn: {
                "ok": torch.stack(seal_nats_by_seed[vn], dim=0),
                "dommean": torch.stack(seal_dm_by_seed[vn], dim=0),
                "wrong": torch.stack(seal_wr_by_seed[vn], dim=0),
                "open_sum": torch.stack(seal_open_by_seed[vn], dim=0),
            }
            for vn, _, _, _, _ in vspecs
        },
    }
    if has_vgru:
        sealed_nats_payload["vgru_tokshuf"] = torch.stack(seal_tokshuf_by_seed, dim=0)
    torch.save(sealed_nats_payload, out_dir / "sealed_nats.pt")

    # Aggregate 3-seed seed+doc bootstrap CIs across all 5 sealed_test domains + 6 std_eval domains
    summary = {
        "direction": args.direction, "reader": reader, "donor": donor,
        "mode": args.mode, "tag": args.tag,
        "reader_layers": r_layers, "donor_layers": d_layers,
        "seeds": seeds, "primary_variant": primary_variant,
        "sealed_wrong_cross_domain_frac": round(seal_wr_xdom_frac, 4),
        "ridge_diag": ridge_diag, "train_hists": train_hists,
        "sealed_test": {"domains": {}, "macro_5dom": {}, "paired_contrasts": {}},
        "std_eval": {"domains": {}},
    }

    print(f"\n==================== SEALED TEST 3-SEED SUMMARY ({reader} <- {donor}, mode={args.mode}) ====================", flush=True)
    for d in md.DOMAINS_5:
        idx_d = [i for i, x in enumerate(dom_seal) if x == d]
        srcs_d = [seal_srcs[i] for i in idx_d]
        cl_d = [seal_cl[i] for i in idx_d]
        base_d = seal_base_nats[idx_d]
        d_res = {"n": len(idx_d), "n_sources": len(set(srcs_d)), "base_bits": round(float((base_d / LN2).mean()), 4), "variants": {}}
        print(f"\n--- sealed_test [{d}] (n={len(idx_d)}, src={d_res['n_sources']}, base={d_res['base_bits']:.4f} b/t) ---", flush=True)
        for vn, _, _, _, _ in vspecs:
            ok_s = [t[idx_d] for t in seal_nats_by_seed[vn]]
            dm_s = [t[idx_d] for t in seal_dm_by_seed[vn]]
            wr_s = [t[idx_d] for t in seal_wr_by_seed[vn]]
            ci_b = _seed_doc_ci(ok_s, [base_d] * len(seeds), srcs_d)
            ci_dm = _seed_doc_ci(ok_s, dm_s, srcs_d)
            ci_wr = _seed_doc_ci(wr_s, [base_d] * len(seeds), cl_d)
            open_m = sum(float(t[idx_d].mean()) for t in seal_open_by_seed[vn]) / len(seeds)
            d_res["variants"][vn] = {"ok-base": ci_b, "ok-dommean": ci_dm, "wrong-base": ci_wr, "open_sum": round(open_m, 4)}
            print(f"  {vn:22s}: -base={ci_b['diff']:+.4f} [{ci_b['lo']:+.4f},{ci_b['hi']:+.4f}] | "
                  f"-dommean={ci_dm['diff']:+.4f} | wr-base={ci_wr['diff']:+.4f} | open={open_m:.3f}", flush=True)
        if has_vgru:
            ts_s = [t[idx_d] for t in seal_tokshuf_by_seed]
            ci_ts = _seed_doc_ci(ts_s, [base_d] * len(seeds), srcs_d)
            d_res["variants"]["vgru_tokshuf"] = {"ok-base": ci_ts}
            print(f"  {'vgru_tokshuf':22s}: -base={ci_ts['diff']:+.4f} [{ci_ts['lo']:+.4f},{ci_ts['hi']:+.4f}]", flush=True)
        summary["sealed_test"]["domains"][d] = d_res

    for vn, _, _, _, _ in vspecs:
        macro_b = sum(summary["sealed_test"]["domains"][d]["variants"][vn]["ok-base"]["diff"] for d in md.DOMAINS_5) / len(md.DOMAINS_5)
        worst_harm = max(summary["sealed_test"]["domains"][d]["variants"][vn]["ok-base"]["diff"] for d in md.DOMAINS_5)
        worst_ci_hi = max(summary["sealed_test"]["domains"][d]["variants"][vn]["ok-base"]["hi"] for d in md.DOMAINS_5)
        pooled_ci = _seed_doc_ci(seal_nats_by_seed[vn], [seal_base_nats] * len(seeds), seal_srcs)
        summary["sealed_test"]["macro_5dom"][vn] = {
            "macro_ok_minus_base": round(macro_b, 4),
            "pooled_ok_minus_base": pooled_ci,
            "worst_domain_delta": round(worst_harm, 4),
            "worst_domain_ci_hi": round(worst_ci_hi, 4),
            "no_harm_point_0p005": bool(worst_harm <= 0.005),
            "no_harm_ci_hi_0p005": bool(worst_ci_hi <= 0.005),
        }

    # Direct paired 3-seed+doc bootstrap contrasts on sealed_test
    contrast_pairs = []
    if args.mode == "vertical":
        contrast_pairs = [
            ("vgru_vertical_minus_vgru_reset", seal_nats_by_seed["vgru_vertical"], seal_nats_by_seed["vgru_reset"]),
            ("vgru_vertical_minus_indep_noconf", seal_nats_by_seed["vgru_vertical"], seal_nats_by_seed["indep_noconf"]),
            ("vgru_vertical_minus_tokshuf", seal_nats_by_seed["vgru_vertical"], seal_tokshuf_by_seed),
            ("indep_conf_fixed_minus_indep_noconf", seal_nats_by_seed["indep_conf_fixed"], seal_nats_by_seed["indep_noconf"]),
        ]
    elif "moe_cum_conf_safe" in seal_nats_by_seed and "moe_cum_noconf_safe" in seal_nats_by_seed:
        contrast_pairs = [
            ("conf_minus_noconf", seal_nats_by_seed["moe_cum_conf_safe"], seal_nats_by_seed["moe_cum_noconf_safe"]),
        ]
    if contrast_pairs:
        print(f"\n--- PAIRED 3-SEED CONTRASTS ON SEALED_TEST ({reader} <- {donor}) ---", flush=True)
        for cname, a_s, b_s in contrast_pairs:
            pooled = _seed_doc_ci(a_s, b_s, seal_srcs)
            by_dom = {}
            for d in md.DOMAINS_5:
                idx_d = [i for i, x in enumerate(dom_seal) if x == d]
                srcs_d = [seal_srcs[i] for i in idx_d]
                by_dom[d] = _seed_doc_ci([t[idx_d] for t in a_s], [t[idx_d] for t in b_s], srcs_d)
            summary["sealed_test"]["paired_contrasts"][cname] = {"pooled_5dom": pooled, "per_domain": by_dom}
            print(f"  {cname:36s}: pooled={pooled['diff']:+.4f} [{pooled['lo']:+.4f},{pooled['hi']:+.4f}]", flush=True)

    print(f"\n==================== STD_EVAL 3-SEED SUMMARY ({reader} <- {donor}, fit-only dommean) ====================", flush=True)
    for d_ev, dd in eval_pack.items():
        base_e = ev_base_nats[d_ev]
        e_res = {"n": len(base_e), "n_sources": len(set(dd["srcs"])), "base_bits": round(float((base_e / LN2).mean()), 4), "variants": {}}
        print(f"\n--- std_eval [{d_ev}] (n={len(base_e)}, src={e_res['n_sources']}, base={e_res['base_bits']:.4f} b/t) ---", flush=True)
        for vn, _, _, _, _ in vspecs:
            ci_b = _seed_doc_ci(ev_nats_by_seed[d_ev][vn], [base_e] * len(seeds), dd["srcs"])
            ci_dm = _seed_doc_ci(ev_nats_by_seed[d_ev][vn], ev_dm_by_seed[d_ev][vn], dd["srcs"])
            ci_wr = _seed_doc_ci(ev_wr_by_seed[d_ev][vn], [base_e] * len(seeds), dd["clusters"])
            open_m = sum(ev_open_by_seed[d_ev][vn]) / len(seeds)
            e_res["variants"][vn] = {"ok-base": ci_b, "ok-dommean": ci_dm, "wrong-base": ci_wr, "open_sum": round(open_m, 4)}
            print(f"  {vn:22s}: -base={ci_b['diff']:+.4f} [{ci_b['lo']:+.4f},{ci_b['hi']:+.4f}] | "
                  f"-dommean={ci_dm['diff']:+.4f} | wr-base={ci_wr['diff']:+.4f} | open={open_m:.3f}", flush=True)
        if has_vgru:
            ci_ts = _seed_doc_ci(ev_tokshuf_by_seed[d_ev], [base_e] * len(seeds), dd["srcs"])
            e_res["variants"]["vgru_tokshuf"] = {"ok-base": ci_ts}
            print(f"  {'vgru_tokshuf':22s}: -base={ci_ts['diff']:+.4f} [{ci_ts['lo']:+.4f},{ci_ts['hi']:+.4f}]", flush=True)
        summary["std_eval"]["domains"][d_ev] = e_res

    out_p = out_dir / "multidomain_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nMULTIDOMAIN COMPLETE ({args.direction}, mode={args.mode}, tag={args.tag or 'v1'}) -> {out_p}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified 5-domain bidirectional all-layer MoE sharing.")
    ap.add_argument("config")
    ap.add_argument("--direction", choices=("nq", "qn"), required=True)
    ap.add_argument("--stage", choices=("plan", "collect", "train", "all"), default="all")
    ap.add_argument("--tag", default="", help="Optional run tag (e.g. 'v2' -> multidomain_v2_{nq,qn})")
    ap.add_argument("--mode", choices=("v1", "vertical"), default="v1")
    ap.add_argument("--shared-plan-from", default="", help="Path to other direction's plan.json to share fit/val/sealed sources")
    ap.add_argument("--dedup-span", type=int, default=200, help="Alignment-invariant content dedup span (chars)")
    ap.add_argument("--n-fit-per-dom", type=int, default=700)
    ap.add_argument("--n-val-per-dom", type=int, default=150)
    ap.add_argument("--n-sealed-per-dom", type=int, default=150)
    ap.add_argument("--k-per-win", type=int, default=6)
    ap.add_argument("--eval-per-win", type=int, default=24)
    ap.add_argument("--plan-seed", type=int, default=2026)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-windows", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--geom-lr-mult", type=float, default=8.0)
    ap.add_argument("--weight-decay", type=float, default=0.08)
    ap.add_argument("--d-proj", type=int, default=16)
    ap.add_argument("--d-ctrl", type=int, default=24)
    ap.add_argument("--d-layer-emb", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--null-bias-init", type=float, default=4.0)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()

    cfg = PilotConfig.from_yaml(args.config)
    reader, donor, d_layers, r_stride = _direction_cfg(args.direction)
    sub = f"multidomain_{args.tag}_{args.direction}" if args.tag else f"multidomain_{args.direction}"
    out_dir = Path(cfg.out_dir) / sub
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stage in ("plan", "all"):
        if not (out_dir / "plan.json").exists() or args.stage == "plan":
            plan = stage_plan(cfg, out_dir, reader, donor, args)
        else:
            plan = json.loads((out_dir / "plan.json").read_text())
    else:
        plan = json.loads((out_dir / "plan.json").read_text())

    if args.stage in ("collect", "all"):
        stage_collect(cfg, out_dir, plan, reader, donor, d_layers, r_stride, dev, args)
    if args.stage in ("train", "all"):
        stage_train(cfg, out_dir, plan, reader, donor, d_layers, dev, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
