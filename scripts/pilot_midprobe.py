"""Fresh mid-layer injection probe with downstream propagation (Opus 5.5 review §4; CLAUDE.md rules 7-8).

Tests whether Qwen's fresh routed-only MoE expert slots (already cached in ``donor.pt``, rule 8)
transfer useful next-token information when linearly mapped and injected into Nemotron's mid-layer
residual stream ``x_l += delta`` and propagated through Nemotron's frozen upper layers (Mamba2 +
full attention + 4-bit quantized MoE).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_midprobe.py configs/pilot_qn.yaml probe_nq_zh2 collect
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_midprobe.py configs/pilot_qn.yaml probe_nq_zh2 run

Stages:
- ``collect``: runs Nemotron once over ``plan.json``'s train and eval windows to cache clean mid-layer
  states ``x_l`` and exact prefix-honest ``-dCE(t)/dx_l[t]`` at ``depths`` (default 0.25, 0.50, 0.75)
  into ``<out_dir>/<probe>/midprobe/mid_reader.pt``.
- ``run``: splits ``plan.json["train"]`` strictly by source into ``fit / val / virgin_test`` (zero
  overlap with each other or with ``eval``), fits closed-form WP4 ridge maps on ``fit``, selects
  ``lambda`` (val MSE) and relative perturbation scale ``s`` (real propagated val CE) strictly on
  ``val``, and evaluates ALL donor/control conditions with real upper-layer propagation on BOTH
  ``virgin_test`` (untouched held-out sources) and ``std_eval`` (standard eval sources) ->
  ``midprobe.json`` + ``midprobe_nats.pt``.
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
from blammoe.pilot import midprobe, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_probe import _check_data, _donor_final_norm, _rows, _stamp, hf_id_of, splits

LN2 = math.log(2.0)
GRAD_SCALES = (0.005, 0.01, 0.02, 0.04, 0.08, 0.14, 0.22)
X_SCALES = (0.01, 0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25)
ORACLE_REL_SCALE = 0.02


def _parse_depths(s: str) -> list[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def _window_inputs(wins: list[dict], views) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    rows = [views[r["window"]].ids for r in wins]
    pos = [[x[0] for x in r["samples"]] for r in wins]
    tgts = [[views[r["window"]].ids[t + 1] for t in ps] for r, ps in zip(wins, pos)]
    return rows, pos, tgts


def _auto_bw(wins: list[dict], max_samples: int = 160) -> int:
    if not wins:
        return 1
    avg = max(1.0, sum(len(r["samples"]) for r in wins) / len(wins))
    return max(1, int(max_samples // avg))


def collect(cfg: PilotConfig, spec, out: Path, depths: list[float], max_samples: int = 160) -> None:
    from blammoe.models.loader import load_quantized
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    tok = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    pad = pad_id(tok)
    layers = [nearest_moe_block(stack, d) for d in depths]
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    stamp = _stamp(cfg, spec, P, "reader", tok) | {"depths": depths, "layers": layers}
    print(f"midprobe collect reader={spec.reader} loaded in {time.time() - t0:.1f}s, "
          f"depths={depths} -> layers={layers}", flush=True)

    store_dtype = torch.bfloat16 if next(stack.lm.parameters()).dtype == torch.bfloat16 else None
    res: dict = {"stamp": stamp, "depths": depths, "layers": layers, "d": stack.d_model}
    sp = splits(cfg, spec)
    for k in ("train", "eval"):
        jl = sp[k][0]
        views = load_views(views_path(jl, spec.reader))
        wins = _rows(P, k)
        rows, pos, tgts = _window_inputs(wins, views)
        bw = _auto_bw(wins, max_samples=max_samples)
        t1 = time.time()
        print(f"collecting {k}: {len(wins)} windows, {sum(len(p) for p in pos)} samples (bw={bw})...", flush=True)
        col = midprobe.collect_mid_states_and_grads(
            stack, rows, pos, tgts, layers, pad,
            batch_windows=bw, store_dtype=store_dtype, progress_every=max(bw * 10, 100),
        )
        diff = (col["solo_nats"] - col["step_nats"]).abs()
        print(f"  {k} done in {time.time() - t1:.1f}s | step-solo mean={(col['step_nats'] - col['solo_nats']).mean():+.5f} "
              f"med={diff.median():.5f} max={diff.max():.5f}", flush=True)
        res[k] = col
    mid_dir = out / "midprobe"
    mid_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res, mid_dir / "mid_reader.pt")
    if dev.type == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    print(f"MIDPROBE-COLLECT-DONE {spec.name} {time.time() - t0:.1f}s", flush=True)


def _split_train_sources(tr_wins: list[dict], seed: int, val_frac: float, virgin_frac: float):
    """Partition ``tr_wins`` strictly by source into disjoint ``(fit, val, virgin)`` window indices
    and sample indices."""
    srcs = list(dict.fromkeys(r["source"] for r in tr_wins))
    n_src = len(srcs)
    n_val = max(2, round(val_frac * n_src))
    n_vir = max(2, round(virgin_frac * n_src))
    if n_val + n_vir >= n_src:
        raise ValueError(f"Not enough train sources ({n_src}) for val={n_val} + virgin={n_vir}")
    perm = torch.randperm(n_src, generator=torch.Generator().manual_seed(seed)).tolist()
    val_src = {srcs[i] for i in perm[:n_val]}
    vir_src = {srcs[i] for i in perm[n_val:n_val + n_vir]}
    fit_src = {srcs[i] for i in perm[n_val + n_vir:]}
    assert not (val_src & vir_src) and not (val_src & fit_src) and not (vir_src & fit_src)

    win_idx = {"fit": [], "val": [], "virgin": []}
    samp_idx = {"fit": [], "val": [], "virgin": []}
    off = 0
    for wi, r in enumerate(tr_wins):
        ns = len(r["samples"])
        bucket = "val" if r["source"] in val_src else ("virgin" if r["source"] in vir_src else "fit")
        win_idx[bucket].append(wi)
        samp_idx[bucket].extend(range(off, off + ns))
        off += ns
    return win_idx, {k: torch.tensor(v, dtype=torch.long) for k, v in samp_idx.items()}


def _build_donor_feats(D_split: dict, n_experts: int, donor_norm, *, shuffle_seed: int | None = None) -> dict[str, torch.Tensor]:
    out = {}
    for st in ("fresh", "stale"):
        d = D_split[st]
        out[f"{st}_slots"] = midprobe.slot_features(d["slots"], d["idx"], n_experts, with_ids=False)
        out[f"{st}_slots_id"] = midprobe.slot_features(d["slots"], d["idx"], n_experts, with_ids=True)
        r_h = d["resid_norm"].float() if "resid_norm" in d else d["resid"].float()
        if "resid_norm" not in d and donor_norm is not None:
            r_h = donor_norm(r_h)
        out[f"{st}_resid"] = r_h
    if shuffle_seed is not None:
        df = D_split["fresh"]
        perm = torch.randperm(df["idx"].shape[0], generator=torch.Generator().manual_seed(shuffle_seed))
        out["fresh_slots_id_shuf"] = midprobe.slot_features(df["slots"], df["idx"][perm], n_experts, with_ids=True)
    return out


def _ci(x: torch.Tensor, y: torch.Tensor, groups: list[str], keep: list[int] | None = None) -> dict:
    return probe.seed_doc_bootstrap(x[None], y[None], groups, keep=keep)


def _summarize_split(
    nats: dict[str, torch.Tensor],
    wins: list[dict],
    clusters: list[str],
    model_names: list[str],
    ref_reader_nats: torch.Tensor | None = None,
) -> dict:
    sources = [r["source"] for r in wins for _ in r["samples"]]
    ages = [s[3] for r in wins for s in r["samples"]]
    stale_keep = [i for i, a in enumerate(ages) if a > 0]
    base = nats["base"]
    out: dict = {
        "n": len(base),
        "n_sources": len(set(sources)),
        "n_stale": len(stale_keep),
        "bits": {k: float(v.mean()) / LN2 for k, v in nats.items()},
        "diffs_all": {},
        "diffs_stale": {},
    }
    if ref_reader_nats is not None:
        dref = (base - ref_reader_nats.double())
        out["base_vs_reader_pt"] = {
            "mean_nats": float(dref.mean()),
            "median_abs_nats": float(dref.abs().median()),
            "max_abs_nats": float(dref.abs().max()),
        }
    pairs: list[tuple[str, str, bool]] = []
    for name in model_names:
        if name not in nats:
            continue
        pairs.append((name, "base", False))
        if f"{name}_mean" in nats:
            pairs.append((name, f"{name}_mean", False))
        if f"{name}_wrong" in nats:
            pairs.append((name, f"{name}_wrong", True))
        if name != "reader_only_grad" and "reader_only_grad" in nats:
            pairs.append((name, "reader_only_grad", False))
    for fr, st in (
        ("fresh_slots_grad", "stale_slots_grad"),
        ("fresh_resid_grad", "stale_resid_grad"),
        ("fresh_slots_x", "stale_slots_x"),
        ("fresh_resid_x", "stale_resid_x"),
    ):
        if fr in nats and st in nats:
            pairs.append((fr, st, False))
    if "fresh_slots_id_grad" in nats and "fresh_slots_id_grad_shuf" in nats:
        pairs.append(("fresh_slots_id_grad", "fresh_slots_id_grad_shuf", False))
    if "fresh_slots_id_grad" in nats and "fresh_slots_grad" in nats:
        pairs.append(("fresh_slots_id_grad", "fresh_slots_grad", False))
    if "oracle_grad" in nats:
        pairs.append(("oracle_grad", "base", False))

    for a, b, use_cl in pairs:
        grp = clusters if use_cl else sources
        key = f"{a}-{b}"
        out["diffs_all"][key] = _ci(nats[a], nats[b], grp)
        if stale_keep:
            out["diffs_stale"][key] = _ci(nats[a], nats[b], grp, keep=stale_keep)
    return out


def run(
    cfg: PilotConfig, spec, out: Path, depths: list[float], *,
    val_frac: float = 0.1, virgin_frac: float = 0.1, max_samples: int = 160, cond_batch: int = 12,
    stack=None,
) -> dict:
    from blammoe.models.loader import load_quantized
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    mid_dir = out / "midprobe"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    D = torch.load(out / "donor.pt", map_location="cpu", weights_only=False)
    M = torch.load(mid_dir / "mid_reader.pt", map_location="cpu", weights_only=False)
    R_ref = torch.load(out / "reader.pt", map_location="cpu", weights_only=False) if (out / "reader.pt").exists() else None

    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    if D.get("stamp") != _stamp(cfg, spec, P, "donor", tok_d):
        raise SystemExit("donor.pt stamp mismatch with current plan/model")
    if M.get("stamp", {}).get("plan_hash") != P["hash"]:
        raise SystemExit("mid_reader.pt plan_hash mismatch with current plan.json")

    pad = pad_id(tok_r)
    if stack is None:
        stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    layers = [nearest_moe_block(stack, d) for d in depths]
    for l in layers:
        if l not in M["train"]["layers"]:
            raise SystemExit(f"layer {l} missing from mid_reader.pt (has {sorted(M['train']['layers'])})")

    donor_norm = None if "resid_norm" in D["train"]["fresh"] else _donor_final_norm(cfg.models[spec.donor], torch.device("cpu"))
    tr_wins = _rows(P, "train")
    ev_wins = _rows(P, "eval")
    win_split, samp_split = _split_train_sources(tr_wins, spec.seed, val_frac, virgin_frac)

    # Assert 0 source overlap between all 4 buckets (fit, val, virgin, eval)
    ev_srcs = {r["source"] for r in ev_wins}
    tr_split_srcs = {k: {tr_wins[i]["source"] for i in idxs} for k, idxs in win_split.items()}
    for k, sset in tr_split_srcs.items():
        assert not (sset & ev_srcs), f"{k} overlaps eval!"

    sp = splits(cfg, spec)
    tr_views = load_views(views_path(sp["train"][0], spec.reader))
    ev_views = load_views(views_path(sp["eval"][0], spec.reader))
    val_wins = [tr_wins[i] for i in win_split["val"]]
    vir_wins = [tr_wins[i] for i in win_split["virgin"]]
    val_rows, val_pos, val_tgts = _window_inputs(val_wins, tr_views)
    vir_rows, vir_pos, vir_tgts = _window_inputs(vir_wins, tr_views)
    ev_rows, ev_pos, ev_tgts = _window_inputs(ev_wins, ev_views)

    # Disjoint source-pair wrong-donor maps for virgin_test and std_eval
    vir_wlist = [r["window"] for r in vir_wins for _ in r["samples"]]
    vir_wrong, vir_clusters = probe.pair_partner(vir_wlist, {r["window"]: r["source"] for r in vir_wins}, spec.pair_seeds[0])
    ev_wlist = [r["window"] for r in ev_wins for _ in r["samples"]]
    ev_wrong, ev_clusters = probe.pair_partner(ev_wlist, {r["window"]: r["source"] for r in ev_wins}, spec.pair_seeds[0])
    vir_wt = torch.tensor(vir_wrong, dtype=torch.long)
    ev_wt = torch.tensor(ev_wrong, dtype=torch.long)

    # Build donor features on CPU (bf16 -> fp32)
    n_exp = D["n_experts"]
    df_tr_all = _build_donor_feats(D["train"], n_exp, donor_norm, shuffle_seed=spec.seed + 777)
    df_ev = _build_donor_feats(D["eval"], n_exp, donor_norm, shuffle_seed=spec.seed + 888)
    fit_i, val_i, vir_i = samp_split["fit"], samp_split["val"], samp_split["virgin"]
    df_fit = {k: v[fit_i] for k, v in df_tr_all.items()}
    df_val = {k: v[val_i] for k, v in df_tr_all.items()}
    df_vir = {k: v[vir_i] for k, v in df_tr_all.items()}
    # Re-shuffle fresh_slots_id strictly within virgin_test for clean within-split ID shuffle
    df_vir["fresh_slots_id_shuf"] = midprobe.slot_features(
        D["train"]["fresh"]["slots"][vir_i],
        D["train"]["fresh"]["idx"][vir_i][torch.randperm(len(vir_i), generator=torch.Generator().manual_seed(spec.seed + 777))],
        n_exp, with_ids=True,
    )

    print(f"midprobe run: fit={len(fit_i)} ({len(tr_split_srcs['fit'])} src), "
          f"val={len(val_i)} ({len(tr_split_srcs['val'])} src), "
          f"virgin={len(vir_i)} ({len(tr_split_srcs['virgin'])} src), "
          f"std_eval={len(df_ev['fresh_slots'])} ({len(ev_srcs)} src)", flush=True)

    results: dict = {
        "probe": spec.name,
        "reader": spec.reader,
        "donor": spec.donor,
        "donor_layer": D["layer"],
        "depths": depths,
        "layers": layers,
        "splits": {
            "fit": {"n": len(fit_i), "n_sources": len(tr_split_srcs["fit"])},
            "val": {"n": len(val_i), "n_sources": len(tr_split_srcs["val"])},
            "virgin_test": {"n": len(vir_i), "n_sources": len(tr_split_srcs["virgin"])},
            "std_eval": {"n": len(df_ev["fresh_slots"]), "n_sources": len(ev_srcs)},
        },
        "by_layer": {},
    }
    all_nats = {}

    for depth, ell in zip(depths, layers):
        tl = time.time()
        print(f"\n=== Depth {depth:.2f} (Nemotron layer {ell}) ===", flush=True)
        x_tr_all = M["train"]["layers"][ell]["x"].float()
        g_tr_all = M["train"]["layers"][ell]["grad"].float()
        x_fit, x_val, x_vir = x_tr_all[fit_i], x_tr_all[val_i], x_tr_all[vir_i]
        g_fit, g_val, g_vir = g_tr_all[fit_i], g_tr_all[val_i], g_tr_all[vir_i]
        x_ev = M["eval"]["layers"][ell]["x"].float()
        g_ev = M["eval"]["layers"][ell]["grad"].float()
        x_val_norm = float(x_val.norm(dim=-1).mean())

        # Fit reader-only ridge FIRST so we can also compute residual target g - pred_reader_only(x)
        fit_dev = dev
        def _fit_one(h_f, y_f, h_v, y_v):
            mod, st = midprobe.fit_mid_ridge(h_f.to(fit_dev), y_f.to(fit_dev), h_v.to(fit_dev), y_v.to(fit_dev))
            return {k: v.cpu() for k, v in mod.items()}, st

        models: dict[str, dict] = {}
        fit_stats: dict[str, dict] = {}
        # Model specs: (name, target_kind, feat_key, is_joint)
        # First fit reader_only_grad to construct orthogonal residual target
        m_ro, s_ro = _fit_one(x_fit, g_fit, x_val, g_val)
        models["reader_only_grad"], fit_stats["reader_only_grad"] = m_ro, s_ro
        g_fit_orth = g_fit - midprobe.predict_mid_ridge(m_ro, x_fit)
        g_val_orth = g_val - midprobe.predict_mid_ridge(m_ro, x_val)

        specs = [
            ("fresh_slots_grad", "grad", "fresh_slots", False, g_fit, g_val),
            ("fresh_slots_id_grad", "grad", "fresh_slots_id", False, g_fit, g_val),
            ("fresh_resid_grad", "grad", "fresh_resid", False, g_fit, g_val),
            ("stale_slots_grad", "grad", "stale_slots", False, g_fit, g_val),
            ("stale_resid_grad", "grad", "stale_resid", False, g_fit, g_val),
            ("fresh_slots_orth_grad", "grad", "fresh_slots", False, g_fit_orth, g_val_orth),
            ("fresh_resid_orth_grad", "grad", "fresh_resid", False, g_fit_orth, g_val_orth),
            ("joint_slots_grad", "grad", "fresh_slots", True, g_fit, g_val),
            ("joint_resid_grad", "grad", "fresh_resid", True, g_fit, g_val),
            ("fresh_slots_x", "x", "fresh_slots", False, x_fit, x_val),
            ("fresh_resid_x", "x", "fresh_resid", False, x_fit, x_val),
            ("stale_slots_x", "x", "stale_slots", False, x_fit, x_val),
            ("stale_resid_x", "x", "stale_resid", False, x_fit, x_val),
        ]
        spec_meta = {"reader_only_grad": ("grad", None, False)}
        for name, kind, fkey, is_joint, yf, yv in specs:
            hf = torch.cat([x_fit, df_fit[fkey]], dim=-1) if is_joint else df_fit[fkey]
            hv = torch.cat([x_val, df_val[fkey]], dim=-1) if is_joint else df_val[fkey]
            models[name], fit_stats[name] = _fit_one(hf, yf, hv, yv)
            spec_meta[name] = (kind, fkey, is_joint)
        model_names = ["reader_only_grad"] + [s[0] for s in specs]

        def _base_delta(name: str, x_s: torch.Tensor, df_s: dict[str, torch.Tensor], *,
                        override_feat: torch.Tensor | None = None) -> torch.Tensor:
            kind, fkey, is_joint = spec_meta[name]
            if fkey is None:
                h_in = x_s
            else:
                fd = df_s[fkey] if override_feat is None else override_feat
                h_in = torch.cat([x_s, fd], dim=-1) if is_joint else fd
            pred = midprobe.predict_mid_ridge(models[name], h_in)
            return pred if kind == "grad" else (pred - x_s)

        # Normalize grad deltas by val norm ratio so relative scale s is dimensionless across layers
        norm_ratio: dict[str, float] = {}
        val_deltas: dict[str, torch.Tensor] = {}
        for name in model_names:
            kind, _, _ = spec_meta[name]
            d_val = _base_delta(name, x_val, df_val)
            if kind == "grad":
                r = x_val_norm / max(float(d_val.norm(dim=-1).mean()), 1e-8)
                scales = GRAD_SCALES
            else:
                r = 1.0
                scales = X_SCALES
            norm_ratio[name] = r
            for sc in scales:
                val_deltas[f"{name}@{sc}"] = (sc * r) * d_val

        # Select optimal scale s* for EVERY model strictly on val via real upper-layer propagation
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        print(f"  val scale sweep ({len(val_deltas)} conds on {len(val_i)} samples)...", flush=True)
        val_nats = midprobe.eval_mid_injections(
            stack, val_rows, val_pos, val_tgts, ell, val_deltas, pad,
            batch_windows=_auto_bw(val_wins, max_samples=max_samples), cond_batch=cond_batch,
        )
        del val_deltas
        val_base_mean = float(val_nats["base"].mean())
        chosen: dict[str, dict] = {}
        for name in model_names:
            kind = spec_meta[name][0]
            scales = GRAD_SCALES if kind == "grad" else X_SCALES
            curve = {"0.0": 0.0}
            best_s, best_m = 0.0, val_base_mean
            for sc in scales:
                m_sc = float(val_nats[f"{name}@{sc}"].mean())
                curve[str(sc)] = (m_sc - val_base_mean) / LN2
                if m_sc < best_m:
                    best_s, best_m = sc, m_sc
            chosen[name] = {
                "scale_rel": best_s,
                "alpha_raw": best_s * norm_ratio[name],
                "val_gain_bits": (best_m - val_base_mean) / LN2,
                "val_curve_bits": curve,
                "ridge": fit_stats[name],
            }
            print(f"    {name:24s} lam={fit_stats[name]['lambda']:7.0f} R2={fit_stats[name]['val_r2']:+.4f} "
                  f"cos={fit_stats[name]['val_cos']:+.4f} -> s*={best_s:.3f} val={chosen[name]['val_gain_bits']:+.4f} b/t",
                  flush=True)

        # Build test deltas (correct, mean_donor, wrong_donor, id_shuf, oracle) for BOTH virgin_test & std_eval
        def _eval_split(split_name: str, wins_s, rows_s, pos_s, tgts_s, x_s, g_s, df_s, wt_s, cl_s, ref_nats):
            deltas_s: dict[str, torch.Tensor] = {}
            zero_conds: list[str] = []
            for name in model_names:
                sc = chosen[name]["scale_rel"]
                alpha = chosen[name]["alpha_raw"]
                kind, fkey, _ = spec_meta[name]
                if sc == 0.0:
                    zero_conds.append(name)
                    if fkey is not None:
                        zero_conds.extend([f"{name}_mean", f"{name}_wrong"])
                    if name == "fresh_slots_id_grad":
                        zero_conds.append(f"{name}_shuf")
                    continue
                deltas_s[name] = alpha * _base_delta(name, x_s, df_s)
                if fkey is not None:
                    h_mean = df_fit[fkey].mean(0, keepdim=True).expand_as(df_s[fkey])
                    deltas_s[f"{name}_mean"] = alpha * _base_delta(name, x_s, df_s, override_feat=h_mean)
                    deltas_s[f"{name}_wrong"] = alpha * _base_delta(name, x_s, df_s, override_feat=df_s[fkey][wt_s])
                if name == "fresh_slots_id_grad":
                    deltas_s[f"{name}_shuf"] = alpha * _base_delta(name, x_s, df_s, override_feat=df_s["fresh_slots_id_shuf"])
            # Oracle sanity check: true -dCE/dx_l direction scaled to ORACLE_REL_SCALE of ||x_l||
            or_r = float(x_s.norm(dim=-1).mean()) / max(float(g_s.norm(dim=-1).mean()), 1e-8)
            deltas_s["oracle_grad"] = (ORACLE_REL_SCALE * or_r) * g_s
            print(f"  evaluating {split_name} ({len(deltas_s)} active conds, {len(zero_conds)} s*=0 conds, "
                  f"{len(x_s)} samples)...", flush=True)
            nats_s = midprobe.eval_mid_injections(
                stack, rows_s, pos_s, tgts_s, ell, deltas_s, pad,
                batch_windows=_auto_bw(wins_s, max_samples=max_samples), cond_batch=cond_batch,
            )
            for zc in zero_conds:
                nats_s[zc] = nats_s["base"].clone()
            summary = _summarize_split(nats_s, wins_s, cl_s, model_names, ref_reader_nats=ref_nats)
            return nats_s, summary

        ref_vir = None if R_ref is None else R_ref["train"]["solo_nats"][vir_i]
        ref_ev = None if R_ref is None else R_ref["eval"]["solo_nats"]
        vir_nats, vir_sum = _eval_split(
            "virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, x_vir, g_vir, df_vir, vir_wt, vir_clusters, ref_vir
        )
        ev_nats, ev_sum = _eval_split(
            "std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, x_ev, g_ev, df_ev, ev_wt, ev_clusters, ref_ev
        )

        results["by_layer"][str(ell)] = {
            "depth": depth,
            "layer": ell,
            "x_val_norm": x_val_norm,
            "grad_val_norm": float(g_val.norm(dim=-1).mean()),
            "models": chosen,
            "virgin_test": vir_sum,
            "std_eval": ev_sum,
        }
        all_nats[ell] = {"virgin_test": vir_nats, "std_eval": ev_nats}

        # Print concise high-signal summary for this depth
        for sp_name, sm in (("virgin_test", vir_sum), ("std_eval", ev_sum)):
            da = sm["diffs_all"]
            def _f(k):
                return f"{da[k]['diff']:+.4f} [{da[k]['lo']:+.4f},{da[k]['hi']:+.4f}]" if k in da else "n/a"
            print(f"  [{sp_name:11s}] base={sm['bits']['base']:.4f} | oracle={_f('oracle_grad-base')} | "
                  f"reader_only={_f('reader_only_grad-base')}", flush=True)
            for m in ("fresh_slots_grad", "fresh_slots_id_grad", "fresh_slots_orth_grad", "joint_slots_grad",
                      "fresh_slots_x", "fresh_resid_grad", "fresh_resid_orth_grad", "joint_resid_grad", "fresh_resid_x",
                      "stale_slots_grad", "stale_resid_grad"):
                print(f"    {m:22s}: -base {_f(f'{m}-base')} | -mean {_f(f'{m}-{m}_mean')} | -ro {_f(f'{m}-reader_only_grad')}",
                      flush=True)
        print(f"  layer {ell} finished in {time.time() - tl:.1f}s", flush=True)
        # Incremental save after each layer so partial progress is never lost
        (mid_dir / "midprobe.json").write_text(json.dumps(results, indent=2))

    torch.save(all_nats, mid_dir / "midprobe_nats.pt")
    if dev.type == "cuda":
        print(f"\npeak VRAM {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    print(f"MIDPROBE-RUN-DONE {spec.name} {time.time() - t0:.1f}s", flush=True)
    return results


def collect_donor(
    cfg: PilotConfig, spec, out: Path, donor_depths: list[float], *,
    win_batch: int = 16, prefix_batch: int = 24,
) -> None:
    """Collect multi-depth fresh donor states (routed-only ``moe_sum``, unweighted ``slots_mean``,
    cumulative routed-only ``cum_moe_sum``, full ``resid``, ``idx``, and final ``resid_norm``) across
    all train + eval samples using exact windowed prefix sharing."""
    from blammoe.models.loader import load_quantized
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    stack = HFStack(load_quantized(cfg.models[spec.donor], dev))
    tok = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    pad = pad_id(tok)
    layers = [nearest_moe_block(stack, d) for d in donor_depths]
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    stamp = _stamp(cfg, spec, P, "donor", tok) | {"donor_depths": donor_depths, "donor_layers": layers}
    print(f"midprobe collect_donor donor={spec.donor} loaded in {time.time() - t0:.1f}s, "
          f"depths={donor_depths} -> layers={layers}", flush=True)

    store_dtype = torch.bfloat16 if next(stack.lm.parameters()).dtype == torch.bfloat16 else None
    res: dict = {"stamp": stamp, "depths": donor_depths, "layers": layers, "d": stack.d_model, "n_experts": stack.n_experts}
    sp = splits(cfg, spec)
    for k in ("train", "eval"):
        jl, _, texts, _ = sp[k]
        views = load_views(views_path(jl, spec.donor))
        wins = _rows(P, k)
        full_rows = [views[r["window"]].ids for r in wins]
        win_of, prefixes = [], []
        for wi, r in enumerate(wins):
            txt = texts[r["window"]]
            for x in r["samples"]:
                win_of.append(wi)
                prefixes.append(probe.prefix_ids(tok, txt, x[1]))
        t1 = time.time()
        print(f"collecting donor {k}: {len(wins)} windows, {len(prefixes)} samples...", flush=True)
        col = midprobe.collect_donor_multi_windowed(
            stack, full_rows, win_of, prefixes, layers, pad,
            win_batch=win_batch, prefix_batch=prefix_batch, store_dtype=store_dtype,
            progress_every=max(win_batch * 15, 64),
        )
        print(f"  donor {k} done in {time.time() - t1:.1f}s | tail={col['n_tail']}/{col['n_total']} "
              f"({col['n_tail'] / max(1, col['n_total']):.1%})", flush=True)
        res[k] = col
    mid_dir = out / "midprobe"
    mid_dir.mkdir(parents=True, exist_ok=True)
    torch.save(res, mid_dir / "mid_donor.pt")
    if dev.type == "cuda":
        print(f"peak VRAM {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    print(f"MIDPROBE-COLLECT-DONOR-DONE {spec.name} {time.time() - t0:.1f}s", flush=True)


def _donor_multi_carriers(D_sp: dict, d_layers: list[int]) -> dict[str, torch.Tensor]:
    """Build the 2x2+ donor feature dictionary from one split of ``mid_donor.pt``."""
    L = D_sp["layers"]
    out: dict[str, torch.Tensor] = {}
    for dl in d_layers:
        out[f"qL{dl}_moe_sum"] = L[dl]["moe_sum"].float()
        out[f"qL{dl}_cum_moe"] = L[dl]["cum_moe_sum"].float()
        out[f"qL{dl}_resid"] = L[dl]["resid"].float()
    # Unweighted slots_mean at the upper two donor layers (matches legacy donor.pt pooling)
    for dl in d_layers[-2:]:
        out[f"qL{dl}_slots_mean"] = L[dl]["slots_mean"].float()
    # Concatenated routed-only MoE outputs across all 4 sampled depths (100% rule 8)
    out["qALL_moe_cat"] = torch.cat([L[dl]["moe_sum"].float() for dl in d_layers], dim=-1)
    out["qFinal_resid_norm"] = D_sp["resid_norm"].float()
    return out


def run_multi(
    cfg: PilotConfig, spec, out: Path, depths: list[float], *,
    val_frac: float = 0.1, virgin_frac: float = 0.1, max_samples: int = 140, cond_batch: int = 10,
    stack=None,
) -> dict:
    """Multi-depth 2x2 donor matrix (routed-only MoE vs cumulative MoE vs residual across donor
    depths) AND simultaneous multi-layer injection stacking (L13 + L24 + L38 together)."""
    from blammoe.models.loader import load_quantized
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    mid_dir = out / "midprobe"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)
    MD = torch.load(mid_dir / "mid_donor.pt", map_location="cpu", weights_only=False)
    MR = torch.load(mid_dir / "mid_reader.pt", map_location="cpu", weights_only=False)
    if MD.get("stamp", {}).get("plan_hash") != P["hash"] or MR.get("stamp", {}).get("plan_hash") != P["hash"]:
        raise SystemExit("mid_donor.pt or mid_reader.pt plan_hash mismatch with plan.json")

    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    pad = pad_id(tok_r)
    if stack is None:
        stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    r_layers = [nearest_moe_block(stack, d) for d in depths]
    d_layers = list(MD["layers"])

    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    win_split, samp_split = _split_train_sources(tr_wins, spec.seed, val_frac, virgin_frac)
    fit_i, val_i, vir_i = samp_split["fit"], samp_split["val"], samp_split["virgin"]
    val_wins = [tr_wins[i] for i in win_split["val"]]
    vir_wins = [tr_wins[i] for i in win_split["virgin"]]

    sp = splits(cfg, spec)
    tr_views = load_views(views_path(sp["train"][0], spec.reader))
    ev_views = load_views(views_path(sp["eval"][0], spec.reader))
    val_rows, val_pos, val_tgts = _window_inputs(val_wins, tr_views)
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
    c_fit = {k: v[fit_i] for k, v in c_tr_all.items()}
    c_val = {k: v[val_i] for k, v in c_tr_all.items()}
    c_vir = {k: v[vir_i] for k, v in c_tr_all.items()}
    carrier_names = list(c_fit.keys())
    print(f"midprobe run_multi: donor_layers={d_layers}, reader_layers={r_layers}, "
          f"carriers={len(carrier_names)} ({carrier_names})", flush=True)

    results: dict = {
        "probe": spec.name,
        "donor_depths": MD["depths"],
        "donor_layers": d_layers,
        "reader_depths": depths,
        "reader_layers": r_layers,
        "carriers": carrier_names,
        "by_layer": {},
        "multi_layer": {},
    }
    all_nats: dict = {"by_layer": {}, "multi_layer": {}}
    # Keep fitted models & val-selected scales across layers for Experiment B (multi-layer stacking)
    saved_models: dict[tuple[int, str], dict] = {}
    saved_scales: dict[tuple[int, str], float] = {}

    # === Experiment A: 2x2+ donor matrix at every Nemotron depth ===
    for depth, ell in zip(depths, r_layers):
        tl = time.time()
        print(f"\n=== [Exp A] Nemotron L{ell} (depth {depth:.2f}) ===", flush=True)
        x_tr = MR["train"]["layers"][ell]["x"].float()
        x_fit, x_val, x_vir = x_tr[fit_i], x_tr[val_i], x_tr[vir_i]
        x_ev = MR["eval"]["layers"][ell]["x"].float()

        models_l, stats_l = {}, {}
        for cname in carrier_names:
            mod, st = midprobe.fit_mid_ridge(
                c_fit[cname].to(dev), x_fit.to(dev), c_val[cname].to(dev), x_val.to(dev),
                lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0),
            )
            models_l[cname] = {k: v.cpu() for k, v in mod.items()}
            stats_l[cname] = st
            saved_models[(ell, cname)] = models_l[cname]
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Val scale sweep for all carriers
        val_deltas = {}
        for cname in carrier_names:
            pv = midprobe.predict_mid_ridge(models_l[cname], c_val[cname])
            dv = pv - x_val
            for sc in X_SCALES:
                val_deltas[f"{cname}@{sc}"] = sc * dv
        print(f"  val scale sweep ({len(val_deltas)} conds on {len(val_i)} samples)...", flush=True)
        vn = midprobe.eval_mid_injections(
            stack, val_rows, val_pos, val_tgts, ell, val_deltas, pad,
            batch_windows=_auto_bw(val_wins, max_samples=max_samples), cond_batch=cond_batch,
        )
        del val_deltas
        vb = float(vn["base"].mean())
        chosen = {}
        for cname in carrier_names:
            curve = {"0.0": 0.0}
            best_s, best_m = 0.0, vb
            for sc in X_SCALES:
                ms = float(vn[f"{cname}@{sc}"].mean())
                curve[str(sc)] = (ms - vb) / LN2
                if ms < best_m:
                    best_s, best_m = sc, ms
            saved_scales[(ell, cname)] = best_s
            chosen[cname] = {
                "scale": best_s,
                "val_gain_bits": (best_m - vb) / LN2,
                "val_curve_bits": curve,
                "ridge": stats_l[cname],
            }
            print(f"    {cname:18s} lam={stats_l[cname]['lambda']:7.0f} R2={stats_l[cname]['val_r2']:+.4f} "
                  f"cos={stats_l[cname]['val_cos']:+.4f} -> s*={best_s:.2f} val={chosen[cname]['val_gain_bits']:+.4f} b/t",
                  flush=True)

        def _eval_a(sp_name, wins_s, rows_s, pos_s, tgts_s, x_s, c_s, wt_s, cl_s):
            deltas_s, zeros = {}, []
            for cname in carrier_names:
                sc = chosen[cname]["scale"]
                if sc == 0.0:
                    zeros.extend([cname, f"{cname}_mean", f"{cname}_wrong"])
                    continue
                mod = models_l[cname]
                deltas_s[cname] = sc * (midprobe.predict_mid_ridge(mod, c_s[cname]) - x_s)
                hm = c_fit[cname].mean(0, keepdim=True).expand_as(c_s[cname])
                deltas_s[f"{cname}_mean"] = sc * (midprobe.predict_mid_ridge(mod, hm) - x_s)
                deltas_s[f"{cname}_wrong"] = sc * (midprobe.predict_mid_ridge(mod, c_s[cname][wt_s]) - x_s)
            print(f"  evaluating {sp_name} ({len(deltas_s)} active, {len(zeros)} s*=0)...", flush=True)
            ns = midprobe.eval_mid_injections(
                stack, rows_s, pos_s, tgts_s, ell, deltas_s, pad,
                batch_windows=_auto_bw(wins_s, max_samples=max_samples), cond_batch=cond_batch,
            )
            for z in zeros:
                ns[z] = ns["base"].clone()
            return ns, _summarize_split(ns, wins_s, cl_s, carrier_names)

        vir_n, vir_s = _eval_a("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, x_vir, c_vir, vir_wt, vir_clusters)
        ev_n, ev_s = _eval_a("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, x_ev, c_ev, ev_wt, ev_clusters)
        results["by_layer"][str(ell)] = {
            "depth": depth, "layer": ell, "carriers": chosen, "virgin_test": vir_s, "std_eval": ev_s,
        }
        all_nats["by_layer"][ell] = {"virgin_test": vir_n, "std_eval": ev_n}
        for sp_name, sm in (("virgin_test", vir_s), ("std_eval", ev_s)):
            da = sm["diffs_all"]
            print(f"  [{sp_name:11s}] base={sm['bits']['base']:.4f}", flush=True)
            for cn in carrier_names:
                b_ci = da[f"{cn}-base"]
                m_ci = da[f"{cn}-{cn}_mean"]
                print(f"    {cn:18s}: -base {b_ci['diff']:+.4f} [{b_ci['lo']:+.4f},{b_ci['hi']:+.4f}] | "
                      f"-mean {m_ci['diff']:+.4f} [{m_ci['lo']:+.4f},{m_ci['hi']:+.4f}]", flush=True)
        print(f"  layer {ell} finished in {time.time() - tl:.1f}s", flush=True)
        (mid_dir / "midprobe_multi.json").write_text(json.dumps(results, indent=2))

    # === Experiment B: Simultaneous multi-layer stacking (L13 + L24 + L38 together) ===
    if len(r_layers) >= 2:
        tb = time.time()
        print(f"\n=== [Exp B] Simultaneous Multi-Layer Injection ({r_layers}) ===", flush=True)
        # Define 4 multi-layer bus families mapping each reader layer to its donor carrier:
        # 1) matched_resid: qL11->L13, qL23->L24, qL35->L38
        # 2) matched_cum_moe: qL11_cum_moe->L13, qL23_cum_moe->L24, qL35_cum_moe->L38 (100% routed-only MoE!)
        # 3) final_resid_all: qFinal_resid_norm -> L13, L24, L38
        # 4) best_cum_moe_all: qL47_cum_moe -> L13, L24, L38 (100% routed-only MoE!)
        families = {
            "matched_resid": {r_layers[i]: f"qL{d_layers[i]}_resid" for i in range(len(r_layers))},
            "matched_moe_sum": {r_layers[i]: f"qL{d_layers[i]}_moe_sum" for i in range(len(r_layers))},
            "matched_cum_moe": {r_layers[i]: f"qL{d_layers[i]}_cum_moe" for i in range(len(r_layers))},
            "final_resid_all": {ell: "qFinal_resid_norm" for ell in r_layers},
            "all_cum_moe_L47": {ell: f"qL{d_layers[-1]}_cum_moe" for ell in r_layers},
            "all_4moe_cat": {ell: "qALL_moe_cat" for ell in r_layers},
        }
        # Precompute unit deltas (pred - x_l) on val, virgin, eval for each (ell, carrier) used
        needed = {(ell, cn) for fam in families.values() for ell, cn in fam.items()}
        unit_val, unit_vir, unit_ev = {}, {}, {}
        unit_vir_mean, unit_ev_mean, unit_vir_wrong, unit_ev_wrong = {}, {}, {}, {}
        for ell, cn in needed:
            x_tr = MR["train"]["layers"][ell]["x"].float()
            x_v, x_vi = x_tr[val_i], x_tr[vir_i]
            x_e = MR["eval"]["layers"][ell]["x"].float()
            mod = saved_models[(ell, cn)]
            unit_val[(ell, cn)] = midprobe.predict_mid_ridge(mod, c_val[cn]) - x_v
            unit_vir[(ell, cn)] = midprobe.predict_mid_ridge(mod, c_vir[cn]) - x_vi
            unit_ev[(ell, cn)] = midprobe.predict_mid_ridge(mod, c_ev[cn]) - x_e
            hm_v = c_fit[cn].mean(0, keepdim=True).expand_as(c_vir[cn])
            hm_e = c_fit[cn].mean(0, keepdim=True).expand_as(c_ev[cn])
            unit_vir_mean[(ell, cn)] = midprobe.predict_mid_ridge(mod, hm_v) - x_vi
            unit_ev_mean[(ell, cn)] = midprobe.predict_mid_ridge(mod, hm_e) - x_e
            unit_vir_wrong[(ell, cn)] = midprobe.predict_mid_ridge(mod, c_vir[cn][vir_wt]) - x_vi
            unit_ev_wrong[(ell, cn)] = midprobe.predict_mid_ridge(mod, c_ev[cn][ev_wt]) - x_e

        # Candidate joint weight profiles (relative to each layer's individual s*, plus gentle early-layer weights)
        def _fam_profiles(fam: dict[int, str]) -> dict[str, dict[int, float]]:
            # Individual best single-layer scales (with small nonzero fallback for early layers to test stacking)
            s_ind = {ell: saved_scales[(ell, cn)] for ell, cn in fam.items()}
            profs: dict[str, dict[int, float]] = {}
            for ell in r_layers:
                if s_ind[ell] > 0:
                    profs[f"only_L{ell}"] = {ell: s_ind[ell]}
            # Stack combinations: full individual s*, dampened (0.7x, 0.5x), and gentle early+strong late
            if len(r_layers) == 3:
                l0, l1, l2 = r_layers
                s0, s1, s2 = s_ind[l0], s_ind[l1], s_ind[l2]
                for tag, (w0, w1, w2) in (
                    ("stack_1x", (s0, s1, s2)),
                    ("stack_07x", (0.7 * s0, 0.7 * s1, 0.7 * s2)),
                    ("stack_05x", (0.5 * s0, 0.5 * s1, 0.5 * s2)),
                    ("stack_taperA", (max(s0, 0.04), max(s1, 0.10), max(s2, 0.20))),
                    ("stack_taperB", (0.04, 0.12, 0.25)),
                    ("stack_taperC", (0.08, 0.18, 0.25)),
                    ("stack_top2", (0.0, max(s1, 0.12), max(s2, 0.22))),
                ):
                    d = {l: w for l, w in ((l0, w0), (l1, w1), (l2, w2)) if w > 0}
                    if len(d) >= 2:
                        profs[tag] = d
            return profs

        val_multi_d: dict[str, dict[int, torch.Tensor]] = {}
        fam_profs = {fn: _fam_profiles(fam) for fn, fam in families.items()}
        for fn, profs in fam_profs.items():
            fam = families[fn]
            for pname, wmap in profs.items():
                val_multi_d[f"{fn}:{pname}"] = {ell: w * unit_val[(ell, fam[ell])] for ell, w in wmap.items()}
        print(f"  val multi-layer sweep ({len(val_multi_d)} profiles on {len(val_i)} samples)...", flush=True)
        vm_nats = midprobe.eval_mid_multi_injections(
            stack, val_rows, val_pos, val_tgts, r_layers, val_multi_d, pad,
            batch_windows=_auto_bw(val_wins, max_samples=max_samples), cond_batch=cond_batch,
        )
        del val_multi_d
        vmb = float(vm_nats["base"].mean())

        # Pick best single layer & best multi-layer stack per family strictly on val
        chosen_multi = {}
        for fn, profs in fam_profs.items():
            best_single_k, best_single_m = None, vmb
            best_stack_k, best_stack_m = None, vmb
            val_scores = {}
            for pname in profs:
                m = float(vm_nats[f"{fn}:{pname}"].mean())
                val_scores[pname] = (m - vmb) / LN2
                if pname.startswith("only_"):
                    if m < best_single_m:
                        best_single_k, best_single_m = pname, m
                else:
                    if m < best_stack_m:
                        best_stack_k, best_stack_m = pname, m
            chosen_multi[fn] = {
                "mapping": {str(k): v for k, v in families[fn].items()},
                "best_single": None if best_single_k is None else {"profile": best_single_k, "weights": profs[best_single_k], "val_gain_bits": (best_single_m - vmb) / LN2},
                "best_stack": None if best_stack_k is None else {"profile": best_stack_k, "weights": profs[best_stack_k], "val_gain_bits": (best_stack_m - vmb) / LN2},
                "val_scores": val_scores,
            }
            print(f"    {fn:18s}: best_single={best_single_k} ({(best_single_m - vmb)/LN2:+.4f}) | "
                  f"best_stack={best_stack_k} ({(best_stack_m - vmb)/LN2:+.4f})", flush=True)

        # Evaluate best_single + best_stack (+ mean & wrong controls for best_stack) on virgin_test & std_eval
        def _eval_b(sp_name, wins_s, rows_s, pos_s, tgts_s, u_ok, u_mn, u_wr, srcs_s, cl_s):
            dd = {}
            for fn, info in chosen_multi.items():
                fam = families[fn]
                if info["best_single"] is not None:
                    wmap = info["best_single"]["weights"]
                    dd[f"{fn}:single"] = {ell: w * u_ok[(ell, fam[ell])] for ell, w in wmap.items()}
                if info["best_stack"] is not None:
                    wmap = info["best_stack"]["weights"]
                    dd[f"{fn}:stack"] = {ell: w * u_ok[(ell, fam[ell])] for ell, w in wmap.items()}
                    dd[f"{fn}:stack_mean"] = {ell: w * u_mn[(ell, fam[ell])] for ell, w in wmap.items()}
                    dd[f"{fn}:stack_wrong"] = {ell: w * u_wr[(ell, fam[ell])] for ell, w in wmap.items()}
            print(f"  evaluating multi-layer {sp_name} ({len(dd)} conds)...", flush=True)
            ns = midprobe.eval_mid_multi_injections(
                stack, rows_s, pos_s, tgts_s, r_layers, dd, pad,
                batch_windows=_auto_bw(wins_s, max_samples=max_samples), cond_batch=cond_batch,
            )
            sm = {"base_bits": float(ns["base"].mean()) / LN2, "families": {}}
            for fn in chosen_multi:
                fres = {}
                if f"{fn}:single" in ns:
                    fres["single-base"] = _ci(ns[f"{fn}:single"], ns["base"], srcs_s)
                if f"{fn}:stack" in ns:
                    fres["stack-base"] = _ci(ns[f"{fn}:stack"], ns["base"], srcs_s)
                    fres["stack-mean"] = _ci(ns[f"{fn}:stack"], ns[f"{fn}:stack_mean"], srcs_s)
                    fres["stack-wrong"] = _ci(ns[f"{fn}:stack"], ns[f"{fn}:stack_wrong"], cl_s)
                    if f"{fn}:single" in ns:
                        fres["stack-single"] = _ci(ns[f"{fn}:stack"], ns[f"{fn}:single"], srcs_s)
                sm["families"][fn] = fres
                if "stack-base" in fres:
                    sb = fres["stack-base"]
                    smn = fres["stack-mean"]
                    ss = fres.get("stack-single")
                    ss_str = f" | -single {ss['diff']:+.4f} [{ss['lo']:+.4f},{ss['hi']:+.4f}]" if ss else ""
                    print(f"    [{sp_name:11s}] {fn:18s}: stack-base {sb['diff']:+.4f} [{sb['lo']:+.4f},{sb['hi']:+.4f}] | "
                          f"-mean {smn['diff']:+.4f} [{smn['lo']:+.4f},{smn['hi']:+.4f}]{ss_str}", flush=True)
            return ns, sm

        vir_mn, vir_ms = _eval_b("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts,
                                 unit_vir, unit_vir_mean, unit_vir_wrong, vir_srcs, vir_clusters)
        ev_mn, ev_ms = _eval_b("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts,
                               unit_ev, unit_ev_mean, unit_ev_wrong, ev_srcs, ev_clusters)
        results["multi_layer"] = {"chosen": chosen_multi, "virgin_test": vir_ms, "std_eval": ev_ms}
        all_nats["multi_layer"] = {"virgin_test": vir_mn, "std_eval": ev_mn}
        print(f"  Exp B finished in {time.time() - tb:.1f}s", flush=True)

    (mid_dir / "midprobe_multi.json").write_text(json.dumps(results, indent=2))
    torch.save(all_nats, mid_dir / "midprobe_multi_nats.pt")
    if dev.type == "cuda":
        print(f"\npeak VRAM {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    print(f"MIDPROBE-RUN-MULTI-DONE {spec.name} {time.time() - t0:.1f}s", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser(description="Fresh mid-layer downstream-propagation probe.")
    ap.add_argument("config", help="Path to pilot YAML config")
    ap.add_argument("probe", help="Probe name in config")
    ap.add_argument("stage", choices=("collect", "run", "collect_donor", "run_multi"))
    ap.add_argument("--depths", default="0.25,0.5,0.75", help="Comma-separated reader relative depths")
    ap.add_argument("--donor-depths", default="0.25,0.5,0.75,1.0", help="Comma-separated donor relative depths")
    ap.add_argument("--max-samples", type=int, default=160, help="Target samples per window batch")
    ap.add_argument("--cond-batch", type=int, default=12, help="Conditions propagated together in eval")
    ap.add_argument("--win-batch", type=int, default=16, help="Windows per batch for donor collect")
    ap.add_argument("--prefix-batch", type=int, default=24, help="Tail prefixes per batch for donor collect")
    ap.add_argument("--val-frac", type=float, default=0.1, help="Fraction of train sources for val")
    ap.add_argument("--virgin-frac", type=float, default=0.1, help="Fraction of train sources for untouched virgin test")
    args = ap.parse_args()

    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    depths = _parse_depths(args.depths)
    if args.stage == "collect":
        collect(cfg, spec, out, depths, max_samples=args.max_samples)
    elif args.stage == "collect_donor":
        collect_donor(cfg, spec, out, _parse_depths(args.donor_depths),
                      win_batch=args.win_batch, prefix_batch=args.prefix_batch)
    elif args.stage == "run":
        run(cfg, spec, out, depths, val_frac=args.val_frac, virgin_frac=args.virgin_frac,
            max_samples=args.max_samples, cond_batch=args.cond_batch)
    else:
        run_multi(cfg, spec, out, depths, val_frac=args.val_frac, virgin_frac=args.virgin_frac,
                  max_samples=args.max_samples, cond_batch=args.cond_batch)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
