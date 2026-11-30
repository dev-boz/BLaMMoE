"""Self-donor & capacity-matched constant-adapter controls (Claude Opus 5.5 audit controls #1 & C7).

Separates true cross-model partner knowledge from:
1. ``self_all9_safe`` / ``self_all9_content``: **extra compute / recurrent self-lookahead** —
   the frozen reader reading 9 evenly spaced layers of its OWN clean residual states
   (including its own final layer fed back into earlier layers, zero future leak), with
   the exact same WP4 ridge fit, router capacity, ``p_wrong``, and training budget as
   ``pilot_all_layers.py``.
2. ``const_trained_all23``: **capacity-matched domain adapter** — an identical
   ``MultiLayerMidRouter`` trained directly on a constant donor feature vector (``H_mean``)
   with the exact same training budget, testing how much gain comes purely from a learned
   domain-specific constant shift rather than per-token partner content.

Evaluates all 3 controls side-by-side with the saved real cross-model routers
(``moe_cum_all23_safe``, ``moe_cum_all22_nofinal_safe``, ``resid_all23_safe``) on the
exact same ``virgin_test`` and ``std_eval`` positions, producing paired document-bootstrap
CIs for ``real_partner - self_donor`` and ``real_partner - const_trained``.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_self_donor.py configs/pilot_qn.yaml probe_nq_zh2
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
from blammoe.pilot import midprobe, midrouter, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _fit_family_projectors, _load_trained_routers
from scripts.pilot_midprobe import _auto_bw, _split_train_sources, _window_inputs
from scripts.pilot_midrouter import _ci, _routing_telemetry
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits

LN2 = math.log(2.0)


def _pick_even_layers(r_layers: list[int], k: int = 9) -> list[int]:
    if len(r_layers) <= k:
        return list(r_layers)
    idxs = [round(i * (len(r_layers) - 1) / (k - 1)) for i in range(k)]
    return [r_layers[i] for i in idxs]


def main() -> int:
    ap = argparse.ArgumentParser(description="Self-donor and capacity-matched constant-adapter controls.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-windows", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--geom-lr-mult", type=float, default=8.0)
    ap.add_argument("--weight-decay", type=float, default=0.08)
    ap.add_argument("--d-proj", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--null-bias-init", type=float, default=4.0)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--val-every", type=int, default=40)
    ap.add_argument("--val-windows-track", type=int, default=120)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use-checkpoint", action="store_true", default=True)
    ap.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    all_dir = out / "all_layers"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)

    MR = torch.load(all_dir / "reader_all23.pt", map_location="cpu", weights_only=False)
    MD = torch.load(all_dir / "donor_all9.pt", map_location="cpu", weights_only=False)
    r_layers = list(MR["layers"])
    d_layers = list(MD["layers"])
    self_layers = _pick_even_layers(r_layers, k=len(d_layers))
    self_slot_names = [f"selfL{sl}" for sl in self_layers]
    print(f"[self_donor] probe={spec.name} reader={spec.reader} donor={spec.donor} "
          f"| r_layers={len(r_layers)} | self_slots={self_layers}", flush=True)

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

    # 1) Refit real cross-model projectors (moe_cum, resid) so paired eval uses exact saved checkpoints
    real_projs, _ = _fit_family_projectors(
        MD, MR, r_layers, d_layers, fit_i, val_i, vir_i, vir_wt, ev_wt, dev, families=("moe_cum", "resid")
    )

    # 2) Fit self-donor WP4 ridge maps: 9 evenly spaced layers of reader's OWN clean residual states
    y_fit = {l: MR["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    y_val = {l: MR["train"]["layers"][l]["x"][val_i] for l in r_layers}
    H_self_tr = torch.stack([MR["train"]["layers"][sl]["x"] for sl in self_layers], dim=1).to(torch.bfloat16)
    H_self_ev = torch.stack([MR["eval"]["layers"][sl]["x"] for sl in self_layers], dim=1).to(torch.bfloat16)
    W_by_l = {l: [] for l in r_layers}
    b_by_l = {l: [] for l in r_layers}
    self_r2 = {str(l): {} for l in r_layers}
    t_fit = time.time()
    for ki, sl in enumerate(self_layers):
        hf = H_self_tr[fit_i, ki].to(device=dev, dtype=torch.float32)
        hv = H_self_tr[val_i, ki].to(device=dev, dtype=torch.float32)
        aff_l, st_l = midprobe.fit_mid_ridge_multi(
            hf, y_fit, hv, y_val,
            lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
        )
        for l in r_layers:
            W_by_l[l].append(aff_l[l][0].to(torch.bfloat16))
            b_by_l[l].append(aff_l[l][1].to(torch.bfloat16))
            self_r2[str(l)][self_slot_names[ki]] = round(st_l[l]["val_r2"], 4)
        del hf, hv
    W_self = {l: torch.stack(W_by_l[l], dim=0).to(dev) for l in r_layers}
    b_self = {l: torch.stack(b_by_l[l], dim=0).to(dev) for l in r_layers}
    H_self_fit = H_self_tr[fit_i].contiguous()
    H_self_mean = H_self_fit.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
    H_self_vir = H_self_tr[vir_i].contiguous()

    n_va_tr = min(args.val_windows_track, len(val_wins))
    va_tr_wins = val_wins[:n_va_tr]
    n_va_tr_samp = sum(len(r["samples"]) for r in va_tr_wins)
    va_tr_rows, va_tr_pos, va_tr_tgts = _window_inputs(va_tr_wins, tr_views)

    self_proj = {
        "fit": midrouter.SlotProjector(H_self_fit, W_self, b_self),
        "va": midrouter.SlotProjector(H_self_tr[val_i[:n_va_tr_samp]].contiguous(), W_self, b_self),
        "virgin_ok": midrouter.SlotProjector(H_self_vir, W_self, b_self),
        "virgin_mean": midrouter.SlotProjector(H_self_mean, W_self, b_self, is_constant=True),
        "virgin_wrong": midrouter.SlotProjector(H_self_vir, W_self, b_self, index_map=vir_wt),
        "eval_ok": midrouter.SlotProjector(H_self_ev.contiguous(), W_self, b_self),
        "eval_mean": midrouter.SlotProjector(H_self_mean, W_self, b_self, is_constant=True),
        "eval_wrong": midrouter.SlotProjector(H_self_ev.contiguous(), W_self, b_self, index_map=ev_wt),
    }

    # 3) Constant-donor projector (exact same moe_cum ridge, constant mean donor H_mean!)
    const_proj = {
        "fit": midrouter.SlotProjector(real_projs["moe_cum"]["virgin_mean"].H, real_projs["moe_cum"]["fit"].W_eff, real_projs["moe_cum"]["fit"].b_eff, is_constant=True),
        "va": midrouter.SlotProjector(real_projs["moe_cum"]["virgin_mean"].H, real_projs["moe_cum"]["fit"].W_eff, real_projs["moe_cum"]["fit"].b_eff, is_constant=True),
        "virgin_ok": real_projs["moe_cum"]["virgin_mean"],
        "eval_ok": real_projs["moe_cum"]["eval_mean"],
    }
    print(f"[self_donor] Fitted {len(self_layers) * len(r_layers)} self-donor WP4 ridges in {time.time() - t_fit:.1f}s", flush=True)

    d_model = MR["d"]
    x_fit_by_l = {l: MR["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    del MR, MD, y_fit, y_val, H_self_tr
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 4) Load frozen reader once; train 3 control routers simultaneously
    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    pad = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))

    torch.manual_seed(args.seed)
    ctrl_specs = [
        ("self_all9_safe", self_proj, args.p_wrong),
        ("self_all9_content", self_proj, 0.0),
        ("const_trained_all23", const_proj, 0.0),
    ]
    ctrl_routers, p_wrong_map, tr_preds, va_preds = {}, {}, {}, {}
    for vn, pr, pw in ctrl_specs:
        rtr = midrouter.MultiLayerMidRouter(
            r_layers, d_model, n_slots=len(self_layers),
            geom_only=False, d_proj=args.d_proj, dropout=args.dropout,
            null_bias_init=args.null_bias_init,
        )
        rtr.set_x_rms(x_fit_by_l)
        ctrl_routers[vn] = rtr
        p_wrong_map[vn] = pw
        tr_preds[vn] = pr["fit"]
        va_preds[vn] = pr["va"]

    print(f"\n[self_donor] Training 3 matched controls ({args.steps} steps, bw={args.batch_windows})...", flush=True)
    t_tr = time.time()
    hist = midrouter.train_mid_routers(
        stack, ctrl_routers,
        fit_rows, fit_pos, fit_tgts, tr_preds,
        va_tr_rows, va_tr_pos, va_tr_tgts, va_preds,
        r_layers, pad,
        steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=8,
        lr=args.lr, geom_lr_mult=args.geom_lr_mult, weight_decay=args.weight_decay,
        warmup=min(20, args.steps // 5), val_every=args.val_every, seed=args.seed,
        p_wrong=p_wrong_map, use_checkpoint=args.use_checkpoint,
    )
    print(f"[self_donor] Trained controls in {time.time() - t_tr:.1f}s", flush=True)

    # 5) Load saved real cross-model routers for exact paired comparison on virgin_test + std_eval
    saved_routers, _ = _load_trained_routers(all_dir, dev)
    real_variants = [
        ("real_moe_cum_all23_safe", "moe_cum_all23_safe", "moe_cum"),
        ("real_moe_cum_all22_nofinal_safe", "moe_cum_all22_nofinal_safe", "moe_cum"),
        ("real_resid_all23_safe", "resid_all23_safe", "resid"),
    ]

    results = {
        "probe": spec.name,
        "reader": spec.reader,
        "donor": spec.donor,
        "reader_layers": r_layers,
        "self_slot_layers": self_layers,
        "train_hist": hist,
        "self_ridge_val_r2": self_r2,
        "splits": {},
    }

    for sp_name, wins_s, rows_s, pos_s, tgts_s, srcs_s, cl_s, key_pref in [
        ("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, vir_srcs, vir_clusters, "virgin"),
        ("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, ev_srcs, ev_clusters, "eval"),
    ]:
        r_map, p_map = {}, {}
        for vn, pr, _ in ctrl_specs:
            r_map[vn] = ctrl_routers[vn]
            p_map[vn] = pr[f"{key_pref}_ok"]
            if vn.startswith("self_"):
                r_map[f"{vn}_wrong"] = ctrl_routers[vn]
                p_map[f"{vn}_wrong"] = pr[f"{key_pref}_wrong"]
        for alias, orig_vn, fam in real_variants:
            if orig_vn in saved_routers:
                r_map[alias] = saved_routers[orig_vn]
                p_map[alias] = real_projs[fam][f"{key_pref}_ok"]

        bw = _auto_bw(wins_s, max_samples=100)
        nats, ws = midrouter.eval_mid_routers(
            stack, r_map, rows_s, pos_s, tgts_s, r_layers, p_map, pad,
            batch_windows=bw, cond_batch=6,
        )
        base_n = nats["base"]
        solo_bits = base_n / LN2
        sp_out = {
            "n": len(base_n),
            "n_sources": len(set(srcs_s)),
            "base_bits": round(float(solo_bits.mean()), 4),
            "vs_base": {},
            "paired_real_minus_control": {},
            "telemetry": {},
        }
        print(f"\n=== SELF-DONOR & CONST-ADAPTER CONTROL: {sp_name} (n={len(base_n)}, base={sp_out['base_bits']:.4f} b/t) ===", flush=True)
        for k in list(r_map.keys()):
            if k.endswith("_wrong"):
                ci = _ci(nats[k], base_n, cl_s)
            else:
                ci = _ci(nats[k], base_n, srcs_s)
            sp_out["vs_base"][k] = ci
            open_sum = sum(1.0 - float(ws[k][l][:, 0].mean()) for l in ws[k])
            print(f"  {k:34s}: -base={ci['diff']:+.4f} [{ci['lo']:+.4f},{ci['hi']:+.4f}] | open_sum={open_sum:.3f}", flush=True)
            if k in ("self_all9_safe", "self_all9_content", "const_trained_all23"):
                sp_out["telemetry"][k] = _routing_telemetry(ws[k], solo_bits, self_slot_names)

        print("  --- Paired Real Partner MINUS Control (negative = real partner wins) ---", flush=True)
        for real_k in ("real_moe_cum_all23_safe", "real_moe_cum_all22_nofinal_safe", "real_resid_all23_safe"):
            if real_k not in nats:
                continue
            for ctrl_k in ("self_all9_safe", "self_all9_content", "const_trained_all23"):
                pair_name = f"{real_k}__minus__{ctrl_k}"
                ci_p = _ci(nats[real_k], nats[ctrl_k], srcs_s)
                sp_out["paired_real_minus_control"][pair_name] = ci_p
                print(f"  {pair_name:56s}: {ci_p['diff']:+.4f} [{ci_p['lo']:+.4f},{ci_p['hi']:+.4f}]", flush=True)
        results["splits"][sp_name] = sp_out

    out_p = all_dir / "self_donor_control.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nSELF-DONOR CONTROL COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
