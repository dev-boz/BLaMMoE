"""Controlled Parameter-Scaling Curve for 30B `LatentDecisionTransformer` (ALL 23 Nemotron MoE Layers).

Holds architecture family, optimizer, data, minibatch sequence, and converged step budget (1,500 steps)
strictly identical across a 6-point log-spaced parameter ladder (~32k -> ~7.24M trainable params),
plus a capacity-matched `XL_const` control at the largest size to catch 21k-fit-token overfitting:
  - `XXS` (~32k,  2L 1+1, d=32, geom_only=True — pure geometric/conf cues, leaner than 37k vGRU!)
  - `XS`  (~68k,  2L 1+1, d=16, r=8)
  - `S`   (~143k, 2L 1+1, d=32, r=16)
  - `M`   (~430k, 4L 2+2, d=64, r=32 — baseline, now trained to full convergence!)
  - `L`   (~1.65M, 6L 3+3, d=128, r=64)
  - `XL`  (~7.24M, 8L 4+4, d=256, r=128)
  - `XL_const` (~7.24M capacity-matched constant-donor control)

Supports splitting tiers across two CMP 170HX GPUs in parallel (e.g. `--tiers XXS,XS,S,M --out-tag low`
on GPU 0 and `--tiers L,XL,XL_const --out-tag high` on GPU 1) with BIT-FOR-BIT identical minibatch
sampling per step!

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_latent_dt_scale.py configs/pilot_qn.yaml --tiers XXS,XS,S,M --out-tag low --seeds 0 --steps 1500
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
from blammoe.pilot import (
    latent_translator as lt,
    midprobe,
    multidomain as md,
    probe,
    shift,
    vocab_bridge as vb,
)
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_midrouter_shift import _partner_eval_ruler
from scripts.pilot_multidomain_shift import _slice_acc_finalize
from scripts.pilot_probe import hf_id_of
from scripts.pilot_probe_bridge import known_bytes

LN2 = math.log(2.0)

TIER_SPECS: dict[str, dict] = {
    "XXS":       dict(d_lat=32,  n_heads=4, n_enc=1, n_dec=1, d_ff=64,  d_recv_proj=0,   geom_only=True,  reset_vertical=False, is_const=False),
    "XXS_reset": dict(d_lat=32,  n_heads=4, n_enc=1, n_dec=1, d_ff=64,  d_recv_proj=0,   geom_only=True,  reset_vertical=True,  is_const=False),
    "M_geom":    dict(d_lat=64,  n_heads=4, n_enc=2, n_dec=2, d_ff=128, d_recv_proj=0,   geom_only=True,  reset_vertical=False, is_const=False),
    "L_geom":    dict(d_lat=128, n_heads=4, n_enc=3, n_dec=3, d_ff=256, d_recv_proj=0,   geom_only=True,  reset_vertical=False, is_const=False),
    "XS":        dict(d_lat=16,  n_heads=2, n_enc=1, n_dec=1, d_ff=32,  d_recv_proj=8,   geom_only=False, reset_vertical=False, is_const=False),
    "S":         dict(d_lat=32,  n_heads=4, n_enc=1, n_dec=1, d_ff=64,  d_recv_proj=16,  geom_only=False, reset_vertical=False, is_const=False),
    "M":         dict(d_lat=64,  n_heads=4, n_enc=2, n_dec=2, d_ff=128, d_recv_proj=32,  geom_only=False, reset_vertical=False, is_const=False),
    "L":         dict(d_lat=128, n_heads=4, n_enc=3, n_dec=3, d_ff=256, d_recv_proj=64,  geom_only=False, reset_vertical=False, is_const=False),
    "XL":        dict(d_lat=256, n_heads=8, n_enc=4, n_dec=4, d_ff=512, d_recv_proj=128, geom_only=False, reset_vertical=False, is_const=False),
    "XL_const":  dict(d_lat=256, n_heads=8, n_enc=4, n_dec=4, d_ff=512, d_recv_proj=128, geom_only=False, reset_vertical=False, is_const=True),
}


def _bootstrap_domain_breakdown(nats_a: torch.Tensor, nats_b: torch.Tensor, srcs: list[str], doms: list[str]) -> dict:
    out = {"pooled": probe.seed_doc_bootstrap(nats_a, nats_b, srcs)}
    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(doms) if x == d]
        out[d] = probe.seed_doc_bootstrap(nats_a[:, ix], nats_b[:, ix], [srcs[i] for i in ix])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled Parameter-Scaling Curve for 30B LatentDecisionTransformer")
    ap.add_argument("config")
    ap.add_argument("--tiers", default="XXS,XS,S,M")
    ap.add_argument("--out-tag", default="low")
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-windows", type=int, default=12)
    ap.add_argument("--max-samples", type=int, default=72)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--p-wrong", type=float, default=0.20)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--reader", default="n", choices=("n", "q"))
    ap.add_argument("--donor", default="q", choices=("q", "n"))
    ap.add_argument("--family", default="moe_cum", choices=("moe_cum", "moe_band", "moe_single"))
    args = ap.parse_args()

    t0 = time.time()
    tiers = [t.strip() for t in args.tiers.split(",") if t.strip()]
    for t in tiers:
        assert t in TIER_SPECS, f"Unknown tier {t!r}"
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / f"multidomain_{args.tag}_{args.reader}{args.donor}"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plan = json.loads((out_dir / "plan.json").read_text())
    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    d_layers = list(MD["layers"])
    r_layers = list(MR["layers"])
    sl = MD["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    fit_sl = slice(0, n_fit)
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)

    x_fit_rms = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}

    ridge_p = out_dir / f"ridges_{args.family}.pt"
    if ridge_p.exists():
        rg = torch.load(ridge_p, map_location="cpu", weights_only=False)
    else:
        print(f"[dt_scale:{args.out_tag}] Fitting WP4 {args.family} ridges for {args.donor}->{args.reader} ({len(r_layers)} reader x {len(d_layers)} donor layers)...", flush=True)
        H_tmp = _stack_family_raw(MD["all"], d_layers, args.family)
        y_fit_r = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}
        y_val_r = {l: MR["all"]["layers"][l]["x"][val_sl] for l in r_layers}
        W_by_l = {l: [] for l in r_layers}
        b_by_l = {l: [] for l in r_layers}
        for ki in range(H_tmp.shape[1]):
            hf = H_tmp[fit_sl, ki].to(device=dev, dtype=torch.float32)
            hv = H_tmp[val_sl, ki].to(device=dev, dtype=torch.float32)
            aff_l, _ = midprobe.fit_mid_ridge_multi(hf, y_fit_r, hv, y_val_r, lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0))
            for l in r_layers:
                Wl, bl = aff_l[l]
                W_by_l[l].append(Wl.to(torch.bfloat16).cpu())
                b_by_l[l].append(bl.to(torch.bfloat16).cpu())
            del hf, hv
        rg = {
            "family": args.family,
            "W_eff": {l: torch.stack(W_by_l[l], dim=0) for l in r_layers},
            "b_eff": {l: torch.stack(b_by_l[l], dim=0) for l in r_layers},
        }
        torch.save(rg, ridge_p)
        del H_tmp, y_fit_r, y_val_r
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    del MR

    fit_wins = plan["splits"]["fit"]
    val_wins = plan["splits"]["val"]
    seal_wins = plan["splits"]["sealed_test"]
    dom_fit = [r["domain"] for r in fit_wins for _ in r["samples"]]
    dom_val = [r["domain"] for r in val_wins for _ in r["samples"]]
    dom_seal = [r["domain"] for r in seal_wins for _ in r["samples"]]
    fit_win_doms = [r["domain"] for r in fit_wins]
    seal_srcs = [r["source"] for r in seal_wins for _ in r["samples"]]
    seal_wlist = [r["window"] for r in seal_wins for _ in r["samples"]]
    seal_wr, seal_cl = probe.pair_partner(seal_wlist, {r["window"]: r["source"] for r in seal_wins}, seed=7)
    seal_wt = torch.tensor(seal_wr, dtype=torch.long)

    H_raw_all = _stack_family_raw(MD["all"], d_layers, args.family)
    conf_raw_all = MD["all"]["conf"].float()
    resid_norm_seal = MD["all"]["resid_norm"][seal_sl].clone()
    del MD
    gc.collect()

    hf_f = H_raw_all[fit_sl].float()
    h_mu = hf_f.mean(dim=0, keepdim=True)
    h_rms = hf_f.sub(h_mu).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
    H_norm_all = ((H_raw_all.float() - h_mu) / h_rms).to(torch.bfloat16).contiguous()
    del hf_f

    conf_mu = conf_raw_all[fit_sl].mean(dim=0, keepdim=True)
    conf_sd = conf_raw_all[fit_sl].std(dim=0, keepdim=True).clamp_min(1e-5)
    C_norm_all = ((conf_raw_all - conf_mu) / conf_sd).to(torch.float32).contiguous()
    del conf_raw_all

    H_fit_n, H_val_n, H_seal_n = H_norm_all[fit_sl], H_norm_all[val_sl], H_norm_all[seal_sl]
    H_fit_r, H_val_r, H_seal_r = H_raw_all[fit_sl], H_raw_all[val_sl], H_raw_all[seal_sl]
    C_fit_n, C_val_n, C_seal_n = C_norm_all[fit_sl], C_norm_all[val_sl], C_norm_all[seal_sl]

    H_const_n1 = H_fit_n.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
    H_const_r1 = H_fit_r.float().mean(dim=0, keepdim=True).to(torch.bfloat16)
    C_const_1 = C_fit_n.mean(dim=0, keepdim=True)
    H_fit_cn = H_const_n1.expand(n_fit, -1, -1).contiguous()
    H_val_cn = H_const_n1.expand(n_val, -1, -1).contiguous()
    H_seal_cn = H_const_n1.expand(n_seal, -1, -1).contiguous()
    H_fit_cr = H_const_r1.expand(n_fit, -1, -1).contiguous()
    H_val_cr = H_const_r1.expand(n_val, -1, -1).contiguous()
    H_seal_cr = H_const_r1.expand(n_seal, -1, -1).contiguous()
    C_fit_c = C_const_1.expand(n_fit, -1).contiguous()
    C_val_c = C_const_1.expand(n_val, -1).contiguous()
    C_seal_c = C_const_1.expand(n_seal, -1).contiguous()

    dom_hn_mu = {d: H_fit_n[[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16) for d in md.DOMAINS_5}
    dom_hr_mu = {d: H_fit_r[[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16) for d in md.DOMAINS_5}
    dom_c_mu = {d: C_fit_n[[i for i, x in enumerate(dom_fit) if x == d]].mean(0, keepdim=True) for d in md.DOMAINS_5}
    H_seal_dmn = torch.cat([dom_hn_mu[d] for d in dom_seal], dim=0).contiguous()
    H_seal_dmr = torch.cat([dom_hr_mu[d] for d in dom_seal], dim=0).contiguous()
    C_seal_dm = torch.cat([dom_c_mu[d] for d in dom_seal], dim=0).contiguous()
    H_seal_wrn = H_seal_n[seal_wt].contiguous()
    H_seal_wrr = H_seal_r[seal_wt].contiguous()
    C_seal_wr = C_seal_n[seal_wt].contiguous()

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    with train_jl.open() as f:
        texts_tr = [json.loads(ln)["text"] for ln in f if ln.strip()]
    vr = load_views(views_path(train_jl, args.reader))
    vd = load_views(views_path(train_jl, args.donor))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, vr)
    val_rows, val_pos, val_tgts = _window_inputs(val_wins, vr)
    seal_rows, seal_pos, seal_tgts = _window_inputs(seal_wins, vr)
    seal_tgts_flat = [t for ts in seal_tgts for t in ts]

    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[args.reader]))
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[args.donor]))
    pad = pad_id(tok_n)

    d_dense = torch.load(Path(cfg.models[args.donor]) / "dense.pt", map_location="cpu", weights_only=True)
    d_head_w = d_dense["lm_head.weight"]
    n_head_r = json.loads((Path(cfg.models[args.reader]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_r)
    spell_q = vb.vocab_bytes(tok_q, d_head_w.shape[0])
    kb_seal = known_bytes(seal_wins, texts_tr, vr, vd, spell_n, spell_q)["fresh"]
    top_i_d, top_p_d, p_byte_d, table_s = _partner_eval_ruler(resid_norm_seal, d_head_w, spell_n, spell_q, kb_seal, dev)
    del d_dense, d_head_w, resid_norm_seal, texts_tr, vd
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[dt_scale:{args.out_tag}] Loading frozen reader={args.reader} (donor={args.donor}) on {dev} | tiers={tiers} | steps={args.steps} | bw={args.batch_windows}...", flush=True)
    lm_n = load_quantized(cfg.models[args.reader], dev)
    lm_n.eval()
    for p in lm_n.parameters():
        p.requires_grad_(False)
    stack_n = HFStack(lm_n)
    d_reader = stack_n.d_model
    d_donor = int(H_fit_n.shape[-1])
    K = int(H_fit_n.shape[1])
    W_eff_23 = {l: rg["W_eff"][l].to(torch.bfloat16) for l in r_layers}
    b_eff_23 = {l: rg["b_eff"][l].to(torch.bfloat16) for l in r_layers}
    del rg
    gc.collect()
    bw = min(args.batch_windows, _auto_bw(fit_wins, max_samples=args.max_samples))

    param_counts: dict[str, int] = {}
    sealed_nats: dict[str, list[torch.Tensor]] = {"base": []}
    for t in tiers:
        if TIER_SPECS[t]["is_const"]:
            sealed_nats[t] = []
        else:
            for suf in ("real", "dm", "wr"):
                sealed_nats[f"{t}_{suf}"] = []

    train_logs: dict[str, dict] = {}
    gates_by_seed: dict[str, dict] = {}
    shift_by_seed: dict[str, dict] = {}
    slot_attn_by_seed: dict[str, dict] = {}
    ckpts_by_seed: dict[str, dict] = {}

    # Save compact donor stats for this family so live chat can load checkpoints directly.
    stats_p = out_dir / f"donor_stats_{args.family}.pt"
    torch.save({
        "reader": args.reader, "donor": args.donor, "family": args.family,
        "reader_layers": r_layers, "donor_layers": d_layers,
        "d_reader": d_reader, "d_donor": d_donor, "n_slots": K, "conf_dim": 3,
        "h_mu": h_mu, "h_rms": h_rms, "conf_mu": conf_mu, "conf_sd": conf_sd,
        "H_const_n1": H_const_n1, "H_const_r1": H_const_r1, "C_const_1": C_const_1,
    }, stats_p)

    for sd in seeds:
        ts = time.time()
        trs: dict[str, lt.LatentDecisionTransformer] = {}
        for t in tiers:
            sp = TIER_SPECS[t]
            torch.manual_seed(sd + 200)
            m = lt.LatentDecisionTransformer(
                r_layers, d_reader, d_donor, K, W_eff_23, b_eff_23,
                d_lat=sp["d_lat"], n_heads=sp["n_heads"], n_enc=sp["n_enc"], n_dec=sp["n_dec"],
                d_ff=sp["d_ff"], d_recv_proj=sp["d_recv_proj"], conf_dim=3,
                dropout=args.dropout, null_bias_init=2.2, reset_vertical=sp["reset_vertical"], geom_only=sp["geom_only"],
            )
            m.set_x_rms(x_fit_rms)
            trs[t] = m.to(dev)
            param_counts[t] = sum(p.numel() for p in m.parameters() if p.requires_grad)

        print(f"[dt_scale:{args.out_tag} seed {sd}] Params: " + " | ".join(f"{t}={param_counts[t]:,}" for t in tiers), flush=True)

        tr_res = lt.train_translators_ce(
            stack_n, trs,
            fit_rows, fit_pos, fit_tgts, fit_win_doms,
            val_rows, val_pos, val_tgts, dom_val, r_layers,
            {t: (H_fit_cn if TIER_SPECS[t]["is_const"] else H_fit_n) for t in tiers},
            {t: (C_fit_c if TIER_SPECS[t]["is_const"] else C_fit_n) for t in tiers},
            {t: (H_val_cn if TIER_SPECS[t]["is_const"] else H_val_n) for t in tiers},
            {t: (C_val_c if TIER_SPECS[t]["is_const"] else C_val_n) for t in tiers},
            {t: (0.0 if TIER_SPECS[t]["is_const"] else args.p_wrong) for t in tiers},
            pad,
            H_fit_raw={t: (H_fit_cr if TIER_SPECS[t]["is_const"] else H_fit_r) for t in tiers},
            H_val_raw={t: (H_val_cr if TIER_SPECS[t]["is_const"] else H_val_r) for t in tiers},
            steps=args.steps, batch_windows=bw, lr=args.lr, weight_decay=args.weight_decay,
            val_every=args.val_every, seed=sd,
        )
        train_logs[str(sd)] = tr_res

        eval_mods, eval_H, eval_Hr, eval_C = {}, {}, {}, {}
        for t in tiers:
            if TIER_SPECS[t]["is_const"]:
                eval_mods[t] = trs[t]; eval_H[t] = H_seal_cn; eval_Hr[t] = H_seal_cr; eval_C[t] = C_seal_c
            else:
                eval_mods[f"{t}_real"] = trs[t]; eval_H[f"{t}_real"] = H_seal_n;   eval_Hr[f"{t}_real"] = H_seal_r;   eval_C[f"{t}_real"] = C_seal_n
                eval_mods[f"{t}_dm"]   = trs[t]; eval_H[f"{t}_dm"]   = H_seal_dmn; eval_Hr[f"{t}_dm"]   = H_seal_dmr; eval_C[f"{t}_dm"]   = C_seal_dm
                eval_mods[f"{t}_wr"]   = trs[t]; eval_H[f"{t}_wr"]   = H_seal_wrn; eval_Hr[f"{t}_wr"]   = H_seal_wrr; eval_C[f"{t}_wr"]   = C_seal_wr

        ev_s = lt.eval_translators(
            stack_n, eval_mods, seal_rows, seal_pos, seal_tgts, r_layers,
            eval_H, eval_C, pad, donor_raw_tensors=eval_Hr, batch_windows=bw, cond_batch=4,
        )
        sealed_nats["base"].append(ev_s["nats"]["base"])
        for k in eval_mods:
            sealed_nats[k].append(ev_s["nats"][k])
        gates_by_seed[str(sd)] = {"mean_gate": ev_s["mean_gate"]}
        ckpts_by_seed[str(sd)] = {
            t: {pn: pv.detach().cpu().clone() for pn, pv in trs[t].state_dict().items() if not pn.startswith(("W_", "b_"))}
            for t in tiers
        }

        # 3-space Partner Shift + exact R x K slot-attention routing matrix for non-const tiers
        real_tiers = [t for t in tiers if not TIER_SPECS[t]["is_const"]]
        accs_sd = {t: shift.ShiftAccumulator(spell_n, spell_q, kb_seal, top_i_d, top_p_d, p_byte_d, table_s) for t in real_tiers}
        slot_sum_sd = {t: torch.zeros(len(r_layers), K, dtype=torch.float64) for t in real_tiers}
        slot_n_sd = {t: 0 for t in real_tiers}
        min_l = r_layers[0]
        off = 0
        with torch.no_grad():
            for i0 in range(0, len(seal_rows), bw):
                sr, sp = seal_rows[i0 : i0 + bw], seal_pos[i0 : i0 + bw]
                xc, past, base_fin, wi, pi = midprobe._clean_pass_with_past(stack_n, sr, sp, [min_l], min_l + 1, pad)
                bh = xc[min_l]
                M = bh.shape[0]
                sl_b = slice(off, off + M); off += M
                lb = stack_n.head(base_fin).float()
                for t in real_tiers:
                    seen_slot: dict[str, torch.Tensor] = {}
                    call_cnt: dict[int, int] = {}
                    tr_t = trs[t]
                    h_sh = tr_t.slot_head.register_forward_hook(lambda _m, _i, o: seen_slot.__setitem__("sh", o.detach()))
                    h_sg = tr_t.slot_geom.register_forward_hook(lambda _m, _i, o: seen_slot.__setitem__("sg", o.detach()))
                    orig_step = tr_t.step_layer

                    def _rec_step(layer: int, x_in: torch.Tensor, st_in: dict, _orig=orig_step, _tr=tr_t, _t=t, _seen=seen_slot, _cc=call_cnt):
                        _seen.clear()
                        xo, g = _orig(layer, x_in, st_in)
                        ci = _cc.get(layer, 0)
                        _cc[layer] = ci + 1
                        if ci % 3 == 0 and "sh" in _seen and "sg" in _seen:  # ci == 0 is the real-donor condition!
                            ri = _tr._layer_idx[layer]
                            a = torch.softmax(_tr.slot_bias[ri][None, :] + _seen["sg"].squeeze(-1) + _seen["sh"], dim=-1)
                            slot_sum_sd[_t][ri] += a.sum(dim=0).double().cpu()
                        return xo, g

                    tr_t.step_layer = _rec_step  # type: ignore[method-assign]
                    try:
                        h_cm, _ = lt.propagate_translators_batch(
                            stack_n, [tr_t, tr_t, tr_t], bh, past, wi, pi,
                            [H_seal_n[sl_b].to(dev), H_seal_dmn[sl_b].to(dev), H_seal_wrn[sl_b].to(dev)],
                            [C_seal_n[sl_b].to(dev), C_seal_dm[sl_b].to(dev), C_seal_wr[sl_b].to(dev)],
                            r_layers,
                            h_donors_raw=[H_seal_r[sl_b].to(dev), H_seal_dmr[sl_b].to(dev), H_seal_wrr[sl_b].to(dev)],
                            return_gates=False, use_checkpoint=False,
                        )
                    finally:
                        del tr_t.step_layer
                        h_sh.remove()
                        h_sg.remove()
                    slot_n_sd[t] += M
                    accs_sd[t].update(lb, stack_n.head(h_cm[0]).float(), stack_n.head(h_cm[1]).float(), stack_n.head(h_cm[2]).float())
                    del h_cm
                del lb, xc, past, base_fin

        sd_slots = {}
        for t in real_tiers:
            mat = slot_sum_sd[t] / max(1, slot_n_sd[t])  # [R, K]
            mean_k = mat.mean(dim=0)
            layer_ent = [float(-(row.clamp_min(1e-12) * row.clamp_min(1e-12).log()).sum() / LN2) for row in mat]
            mean_ent = sum(layer_ent) / max(1, len(layer_ent))
            top_per_l = {str(r_layers[ri]): int(d_layers[int(mat[ri].argmax())]) for ri in range(len(r_layers))}
            n_distinct_top = len(set(top_per_l.values()))
            sd_slots[t] = {
                "donor_layers": d_layers,
                "reader_layers": r_layers,
                "mean_by_slot": [round(float(x), 4) for x in mean_k.tolist()],
                "mean_layer_entropy_bits": round(mean_ent, 4),
                "eff_slots": round(2.0 ** mean_ent, 3),
                "n_distinct_top_slots": n_distinct_top,
                "top_slot_by_reader_layer": top_per_l,
                "matrix": [[round(float(x), 4) for x in row] for row in mat.tolist()],
            }
        slot_attn_by_seed[str(sd)] = sd_slots

        sd_shift = {}
        for t in real_tiers:
            sm, _ = accs_sd[t].finalize(seal_srcs, seal_cl, targets=seal_tgts_flat)
            sd_shift[t] = {
                "DEF": sm["verdict"]["DEFINITIVE_PARTNER_SHIFT"],
                "byte_net_m": sm["byte_space"]["net_attraction_vs_mean"],
                "pw_adopt_diff": sm["continuation_compat"]["adopt_on_partner_wrong_diff_vs_mean"],
            }
        shift_by_seed[str(sd)] = sd_shift

        b_base = float(ev_s["nats"]["base"].mean().item() / LN2)
        print(f"\n[dt_scale:{args.out_tag} seed {sd} | {time.time() - ts:.1f}s] sealed_v2 base={b_base:.4f}:", flush=True)
        for t in tiers:
            if TIER_SPECS[t]["is_const"]:
                db = float(ev_s["nats"][t].mean() / LN2) - b_base
                print(f"  {t:10s} ({param_counts[t]:>9,d}) | best_step={tr_res['best_step'][t]:4d} | sealed_vs_base={db:+.5f} | g={ev_s['mean_gate'][t]:.3f}", flush=True)
            else:
                dr = float(ev_s["nats"][f"{t}_real"].mean() / LN2) - b_base
                dm = float(ev_s["nats"][f"{t}_dm"].mean() / LN2) - b_base
                dw = float(ev_s["nats"][f"{t}_wr"].mean() / LN2) - b_base
                sh = sd_shift[t]
                sl_info = sd_slots[t]
                print(
                    f"  {t:10s} ({param_counts[t]:>9,d}) | best_step={tr_res['best_step'][t]:4d} | "
                    f"sealed={dr:+.5f} (dm={dm:+.5f}, wr={dw:+.5f}) | g={ev_s['mean_gate'][f'{t}_real']:.3f} | "
                    f"DEF={sh['DEF']} pw={sh['pw_adopt_diff']['diff']*100:+.2f}% | "
                    f"eff_slots={sl_info['eff_slots']:.2f} (top_uniq={sl_info['n_distinct_top_slots']}/{K})",
                    flush=True,
                )

    nats_t = {k: torch.stack(v, dim=0) for k, v in sealed_nats.items()}
    torch.save(nats_t, out_dir / f"latent_dt_scale_{args.out_tag}_nats.pt")
    torch.save({
        "family": args.family, "reader": args.reader, "donor": args.donor,
        "reader_layers": r_layers, "donor_layers": d_layers,
        "tiers": tiers, "param_counts": param_counts, "ckpts_by_seed": ckpts_by_seed, "train_args": vars(args),
    }, out_dir / f"latent_dt_scale_{args.out_tag}_ckpt.pt")

    contrasts = {}
    for t in tiers:
        if TIER_SPECS[t]["is_const"]:
            contrasts[f"{t}_vs_base"] = _bootstrap_domain_breakdown(nats_t[t], nats_t["base"], seal_srcs, dom_seal)
        else:
            contrasts[f"{t}_real_vs_base"] = _bootstrap_domain_breakdown(nats_t[f"{t}_real"], nats_t["base"], seal_srcs, dom_seal)
            contrasts[f"{t}_real_vs_dm"] = _bootstrap_domain_breakdown(nats_t[f"{t}_real"], nats_t[f"{t}_dm"], seal_srcs, dom_seal)
            contrasts[f"{t}_real_vs_wr"] = _bootstrap_domain_breakdown(nats_t[f"{t}_real"], nats_t[f"{t}_wr"], seal_srcs, dom_seal)
            contrasts[f"{t}_wr_vs_base"] = _bootstrap_domain_breakdown(nats_t[f"{t}_wr"], nats_t["base"], seal_srcs, dom_seal)

    summary = {
        "out_tag": args.out_tag, "family": args.family, "tiers": tiers, "param_counts": param_counts,
        "seeds": seeds, "train_args": vars(args), "batch_windows_eff": bw,
        "sealed_bpt_mean": {k: round(float(v.mean().item() / LN2), 5) for k, v in nats_t.items()},
        "contrasts_bpt": contrasts,
        "shift_by_seed": shift_by_seed,
        "slot_attn_by_seed": slot_attn_by_seed,
        "gates_by_seed": gates_by_seed,
        "train_logs": train_logs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / f"latent_dt_scale_{args.out_tag}_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
