"""30B Per-Expert Selection, Causal Expert Attribution, and ``cum_attn`` vs ``cum_moe`` Control.

Implements the Claude Opus 5.5 + Codex GPT architectural blueprint (2026-11-30):
- Stage ``collect``:
  - Captures Nemotron clean residuals ``x[l]`` AND routed-only MoE writes ``moe_write[l]`` at
    hub layers ``[22, 29, 34, 36, 38]`` (``reader_writes.pt``).
  - Captures Qwen's 8 individual active routed expert outputs ``slots [N, 8, 2048]``, native
    weights ``top_w [N, 8]``, expert IDs ``idx [N, 8]``, AND exact residual decomposition
    ``resid = embed + cum_attn + cum_moe`` at ``[35, 41, 47]`` (``donor_slots3.pt``).
- Stage ``decomp`` (``cum_moe`` vs ``cum_attn`` vs ``embed`` vs ``resid``):
  - Directly tests whether Qwen's transferable knowledge lives specifically in routed MoE writes
    (``cum_moe``) vs attention writes (``cum_attn``) vs token embeddings (``embed``).
- Stage ``select`` (write-to-write additive per-expert selection across 3 seeds):
  - Fits shared linear write-to-write ridge ``T_{l,d}: Qwen moe_sum_d -> Nemotron moe_write[l]``.
  - Trains 4 additive routers across ``seeds`` (default 3 seeds, 360 steps > 1 full epoch):
    ``C0_native`` (Qwen native top-8 weights), ``C1_uniform`` (1/8 uniform),
    ``C2_learned_dense`` (softmax over 24 active individual Qwen experts),
    ``C2_learned_sparse6`` (discrete top-6 of 24).
  - Evaluates all causal controls on ``virgin_test`` + ``std_eval`` with multi-seed document
    bootstrap: ``C3_shuf_id``, ``C4_shuf_w``, ``C5_hide_top4`` vs ``C5_hide_bot4``,
    exposure-normalized 128-expert enrichment + 3-seed Jaccard stability, and leave-one-expert-out
    causal ΔCE correlation (Spearman) on ``Q_L41``.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_expert_select.py configs/pilot_qn.yaml probe_nq_zh2 --stage all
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
from blammoe.pilot import expert_router as er
from blammoe.pilot import midprobe, midrouter, probe, xcall
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import _auto_bw, _split_train_sources, _window_inputs
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits

LN2 = math.log(2.0)
READER_HUB_LAYERS = [22, 29, 34, 36, 38]
DONOR_SLOT_LAYERS = [35, 41, 47]


def _spearman(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    def _ranks(vals):
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        for pos, idx in enumerate(order):
            r[idx] = float(pos)
        return r
    rx, ry = torch.tensor(_ranks(xs)), torch.tensor(_ranks(ys))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    den = float(rx.norm() * ry.norm())
    return float((rx * ry).sum() / den) if den > 1e-12 else 0.0


def stage_collect(cfg: PilotConfig, spec, exp_dir: Path, P: dict, dev: torch.device,
                  reader_layers: list[int] | None = None) -> None:
    r_layers = list(reader_layers) if reader_layers else list(READER_HUB_LAYERS)
    exp_dir.mkdir(parents=True, exist_ok=True)
    rw_p = exp_dir / "reader_writes.pt"
    ds_p = exp_dir / "donor_slots3.pt"
    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    sp = splits(cfg, spec)

    need_rw = True
    if rw_p.exists():
        hdr = torch.load(rw_p, map_location="cpu", weights_only=False)
        if hdr.get("stamp", {}).get("plan_hash") == P["hash"] and list(hdr.get("layers", [])) == r_layers:
            print(f"[collect] Using cached {rw_p}", flush=True)
            need_rw = False
        del hdr
    if need_rw:
        t0 = time.time()
        print(f"[collect] Loading reader ({spec.reader}) to capture x + routed moe_write at {r_layers}...", flush=True)
        stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
        pad = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))
        tr_vr = load_views(views_path(sp["train"][0], spec.reader))
        ev_vr = load_views(views_path(sp["eval"][0], spec.reader))
        tr_r, tr_p, tr_t = _window_inputs(tr_wins, tr_vr)
        ev_r, ev_p, ev_t = _window_inputs(ev_wins, ev_vr)
        tr_out = er.collect_reader_writes_and_states(
            stack, tr_r, tr_p, tr_t, r_layers, pad, batch_windows=16, store_dtype=torch.bfloat16, progress_every=400
        )
        ev_out = er.collect_reader_writes_and_states(
            stack, ev_r, ev_p, ev_t, r_layers, pad, batch_windows=16, store_dtype=torch.bfloat16, progress_every=32
        )
        torch.save({
            "stamp": {"plan_hash": P["hash"], "reader": spec.reader},
            "layers": r_layers, "d": stack.d_model, "train": tr_out, "eval": ev_out,
        }, rw_p)
        print(f"[collect] Saved {rw_p} in {time.time() - t0:.1f}s", flush=True)
        del stack, tr_out, ev_out
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    need_ds = True
    if ds_p.exists():
        hdr = torch.load(ds_p, map_location="cpu", weights_only=False)
        if hdr.get("stamp", {}).get("plan_hash") == P["hash"]:
            print(f"[collect] Using cached {ds_p}", flush=True)
            need_ds = False
        del hdr
    if need_ds:
        t0 = time.time()
        print(f"[collect] Loading donor ({spec.donor}) to capture 8 individual slots + embed/cum_attn/cum_moe at {DONOR_SLOT_LAYERS}...",
              flush=True)
        stack = HFStack(load_quantized(cfg.models[spec.donor], dev))
        tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
        pad = pad_id(tok_d)
        out_d = {"stamp": {"plan_hash": P["hash"], "donor": spec.donor}, "layers": DONOR_SLOT_LAYERS,
                 "d": stack.d_model, "n_experts": stack.n_experts, "top_k": stack.top_k}
        for sp_name, wins_s in (("train", tr_wins), ("eval", ev_wins)):
            jl, _, texts_s, _ = sp[sp_name]
            vd = load_views(views_path(jl, spec.donor))
            full_rows = [vd[r["window"]].ids for r in wins_s]
            win_of, pre_rows = [], []
            for wi, r in enumerate(wins_s):
                txt = texts_s[r["window"]]
                for x in r["samples"]:
                    win_of.append(wi)
                    pre_rows.append(probe.prefix_ids(tok_d, txt, x[1]))
            res = er.collect_donor_slots_windowed(
                stack, full_rows, win_of, pre_rows, DONOR_SLOT_LAYERS, pad,
                win_batch=16, prefix_batch=24, store_dtype=torch.bfloat16,
                progress_every=400 if sp_name == "train" else 32,
            )
            out_d[sp_name] = res
            hit = 1.0 - res["n_tail"] / max(1, res["n_total"])
            print(f"  [{sp_name}] cache hit={hit:.1%} (tail={res['n_tail']}/{res['n_total']})", flush=True)
        torch.save(out_d, ds_p)
        print(f"[collect] Saved {ds_p} in {time.time() - t0:.1f}s", flush=True)
        del stack, out_d
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()


def stage_decomp(cfg: PilotConfig, spec, exp_dir: Path, P: dict, stack: HFStack, pad: int, dev: torch.device, args) -> None:
    """Head-to-head residual decomposition control: cum_moe vs cum_attn vs embed vs resid at hub layers."""
    RW = torch.load(exp_dir / "reader_writes.pt", map_location="cpu", weights_only=False)
    DS = torch.load(exp_dir / "donor_slots3.pt", map_location="cpu", weights_only=False)
    r_layers = RW["layers"]
    d_layers = DS["layers"]

    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i, vir_i = ssp["fit"], ssp["val"], ssp["virgin"]
    fit_wins = [tr_wins[i] for i in wsp["fit"]]
    val_wins = [tr_wins[i] for i in wsp["val"]]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]
    va_tr_wins = val_wins[:min(120, len(val_wins))]
    n_va_tr = sum(len(r["samples"]) for r in va_tr_wins)

    sp = splits(cfg, spec)
    tr_vr = load_views(views_path(sp["train"][0], spec.reader))
    ev_vr = load_views(views_path(sp["eval"][0], spec.reader))
    fit_r, fit_p, fit_t = _window_inputs(fit_wins, tr_vr)
    va_r, va_p, va_t = _window_inputs(va_tr_wins, tr_vr)
    vir_r, vir_p, vir_t = _window_inputs(vir_wins, tr_vr)
    ev_r, ev_p, ev_t = _window_inputs(ev_wins, ev_vr)
    vir_srcs = [r["source"] for r in vir_wins for _ in r["samples"]]
    ev_srcs = [r["source"] for r in ev_wins for _ in r["samples"]]
    vir_wlist = [r["window"] for r in vir_wins for _ in r["samples"]]
    ev_wlist = [r["window"] for r in ev_wins for _ in r["samples"]]
    vir_wr, vir_cl = probe.pair_partner(vir_wlist, {r["window"]: r["source"] for r in vir_wins}, spec.pair_seeds[0])
    ev_wr, ev_cl = probe.pair_partner(ev_wlist, {r["window"]: r["source"] for r in ev_wins}, spec.pair_seeds[0])
    vir_wt, ev_wt = torch.tensor(vir_wr, dtype=torch.long), torch.tensor(ev_wr, dtype=torch.long)

    # Exact decomposition: resid[d] = embed + cum_attn[d] + cum_moe[d]
    def _build_fam(D_sp, fam: str) -> torch.Tensor:
        if fam == "cum_moe":
            return torch.stack([D_sp["layers"][d]["cum_moe_sum"] for d in d_layers], dim=1).to(torch.bfloat16)
        if fam == "cum_attn":
            return torch.stack([D_sp["layers"][d]["cum_attn_sum"] for d in d_layers], dim=1).to(torch.bfloat16)
        if fam == "embed":
            return D_sp["embed"].unsqueeze(1).to(torch.bfloat16)
        if fam == "resid":
            return torch.stack([D_sp["layers"][d]["resid"] for d in d_layers[:-1]] + [D_sp["resid_norm"]], dim=1).to(torch.bfloat16)
        raise ValueError(fam)

    fams = ["cum_moe", "cum_attn", "embed", "resid"]
    y_fit = {l: RW["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    y_val = {l: RW["train"]["layers"][l]["x"][val_i] for l in r_layers}
    projs, r2_sum = {}, {}
    for fam in fams:
        H_tr = _build_fam(DS["train"], fam)
        H_ev = _build_fam(DS["eval"], fam)
        K = H_tr.shape[1]
        Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
        r2_f = {}
        for ki in range(K):
            aff, st = midprobe.fit_mid_ridge_multi(
                H_tr[fit_i, ki].to(dev, torch.float32), y_fit,
                H_tr[val_i, ki].to(dev, torch.float32), y_val,
                lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
            )
            for l in r_layers:
                Wb[l].append(aff[l][0].to(torch.bfloat16))
                bb[l].append(aff[l][1].to(torch.bfloat16))
            r2_f[str(ki)] = {str(l): round(st[l]["val_r2"], 4) for l in r_layers}
        We = {l: torch.stack(Wb[l], dim=0).to(dev) for l in r_layers}
        be = {l: torch.stack(bb[l], dim=0).to(dev) for l in r_layers}
        Hm = H_tr[fit_i].float().mean(0, keepdim=True).to(torch.bfloat16)
        projs[fam] = {
            "fit": midrouter.SlotProjector(H_tr[fit_i].contiguous(), We, be),
            "va": midrouter.SlotProjector(H_tr[val_i[:n_va_tr]].contiguous(), We, be),
            "vir_ok": midrouter.SlotProjector(H_tr[vir_i].contiguous(), We, be),
            "vir_mn": midrouter.SlotProjector(Hm, We, be, is_constant=True),
            "vir_wr": midrouter.SlotProjector(H_tr[vir_i].contiguous(), We, be, index_map=vir_wt),
            "ev_ok": midrouter.SlotProjector(H_ev.contiguous(), We, be),
            "ev_mn": midrouter.SlotProjector(Hm, We, be, is_constant=True),
            "ev_wr": midrouter.SlotProjector(H_ev.contiguous(), We, be, index_map=ev_wt),
        }
        r2_sum[fam] = r2_f
    x_fit_l = {l: RW["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    d_model = RW["d"]
    del RW, DS
    gc.collect()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"\n[decomp] Training cum_moe vs cum_attn vs embed vs resid (p_wrong=0.15, {args.decomp_steps} steps, seeds={seeds}, 5 hub layers)...", flush=True)
    split_specs = [
        ("virgin_test", vir_wins, vir_r, vir_p, vir_t, vir_srcs, vir_cl, "vir"),
        ("std_eval", ev_wins, ev_r, ev_p, ev_t, ev_srcs, ev_cl, "ev"),
    ]
    nats_acc = {sp_name: {f"{fam}{suf}": [] for fam in fams for suf in ("", "_mn", "_wr")} for sp_name, *_ in split_specs}
    open_acc = {sp_name: {fam: [] for fam in fams} for sp_name, *_ in split_specs}
    base_by_sp = {}

    for sd in seeds:
        print(f"  [decomp seed {sd}]", flush=True)
        torch.manual_seed(sd)
        routers = {}
        for fam in fams:
            rtr = midrouter.MultiLayerMidRouter(
                r_layers, d_model, n_slots=projs[fam]["fit"].H.shape[1],
                geom_only=False, d_proj=16, dropout=0.15, null_bias_init=2.8,
            )
            rtr.set_x_rms(x_fit_l)
            routers[fam] = rtr
        midrouter.train_mid_routers(
            stack, routers,
            fit_r, fit_p, fit_t, {f: projs[f]["fit"] for f in fams},
            va_r, va_p, va_t, {f: projs[f]["va"] for f in fams},
            r_layers, pad, steps=args.decomp_steps, batch_windows=10, val_batch_windows=10,
            lr=2e-3, geom_lr_mult=8.0, weight_decay=0.08, warmup=20, val_every=60, seed=sd,
            p_wrong={f: 0.15 for f in fams},
        )
        for sp_name, wins_s, rs, ps, ts, srcs, cls, pref in split_specs:
            bw = _auto_bw(wins_s, max_samples=120)
            rm, pm = {}, {}
            for fam in fams:
                for suf, pk in (("", f"{pref}_ok"), ("_mn", f"{pref}_mn"), ("_wr", f"{pref}_wr")):
                    rm[f"{fam}{suf}"] = routers[fam]
                    pm[f"{fam}{suf}"] = projs[fam][pk]
            nats, ws = midrouter.eval_mid_routers(stack, rm, rs, ps, ts, r_layers, pm, pad, batch_windows=bw, cond_batch=6)
            if sp_name not in base_by_sp:
                base_by_sp[sp_name] = nats["base"]
            for fam in fams:
                for suf in ("", "_mn", "_wr"):
                    nats_acc[sp_name][f"{fam}{suf}"].append(nats[f"{fam}{suf}"])
                open_acc[sp_name][fam].append(sum(1.0 - float(ws[fam][l][:, 0].mean()) for l in r_layers))

    out = {"reader_layers": r_layers, "donor_layers": d_layers, "seeds": seeds, "ridge_val_r2": r2_sum, "splits": {}}
    for sp_name, wins_s, rs, ps, ts, srcs, cls, pref in split_specs:
        base_n = base_by_sp[sp_name]
        base_s = torch.stack([base_n] * len(seeds), dim=0)
        sp_out = {"base_bits": float((base_n / LN2).mean()), "families": {}, "contrasts": {}}
        print(f"\n=== RESIDUAL DECOMPOSITION CONTROL ({sp_name}, seeds={seeds}, base={sp_out['base_bits']:.4f} b/t) ===", flush=True)
        for fam in fams:
            ok_s = torch.stack(nats_acc[sp_name][fam], dim=0)
            mn_s = torch.stack(nats_acc[sp_name][f"{fam}_mn"], dim=0)
            wr_s = torch.stack(nats_acc[sp_name][f"{fam}_wr"], dim=0)
            c_b = probe.seed_doc_bootstrap(ok_s, base_s, srcs)
            c_m = probe.seed_doc_bootstrap(ok_s, mn_s, srcs)
            c_w = probe.seed_doc_bootstrap(wr_s, base_s, cls)
            op = sum(open_acc[sp_name][fam]) / len(seeds)
            sp_out["families"][fam] = {"ok-base": c_b, "ok-mean": c_m, "wr-base": c_w, "open_sum": round(op, 4)}
            print(f"  {fam:10s}: -base={c_b['diff']:+.4f} [{c_b['lo']:+.4f},{c_b['hi']:+.4f}] | "
                  f"-mean={c_m['diff']:+.4f} | wr-base={c_w['diff']:+.4f} | open_sum={op:.3f}", flush=True)
        for a, b in (("cum_moe", "cum_attn"), ("cum_moe", "embed"), ("cum_attn", "embed"), ("resid", "cum_moe")):
            ci = probe.seed_doc_bootstrap(
                torch.stack(nats_acc[sp_name][a], dim=0),
                torch.stack(nats_acc[sp_name][b], dim=0),
                srcs,
            )
            sp_out["contrasts"][f"{a}_minus_{b}"] = ci
            print(f"  CONTRAST {a:8s} - {b:8s}: {ci['diff']:+.4f} [{ci['lo']:+.4f},{ci['hi']:+.4f}]", flush=True)
        out["splits"][sp_name] = sp_out

    (exp_dir / "decomp_control.json").write_text(json.dumps(out, indent=2))
    print(f"[decomp] Saved {exp_dir / 'decomp_control.json'}", flush=True)


def stage_select(cfg: PilotConfig, spec, exp_dir: Path, P: dict, stack: HFStack, pad: int, dev: torch.device, args) -> None:
    """Write-to-write additive per-expert routing over 24 active Qwen experts across 3 seeds + causal controls."""
    RW = torch.load(exp_dir / "reader_writes.pt", map_location="cpu", weights_only=False)
    DS = torch.load(exp_dir / "donor_slots3.pt", map_location="cpu", weights_only=False)
    r_layers = RW["layers"]
    d_layers = DS["layers"]
    n_experts = DS["n_experts"]
    top_k = DS["top_k"]
    D_L = len(d_layers)
    d_model = RW["d"]

    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i, vir_i = ssp["fit"], ssp["val"], ssp["virgin"]
    fit_wins = [tr_wins[i] for i in wsp["fit"]]
    val_wins = [tr_wins[i] for i in wsp["val"]]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]
    va_tr_wins = val_wins[:min(120, len(val_wins))]
    n_va_tr = sum(len(r["samples"]) for r in va_tr_wins)

    sp = splits(cfg, spec)
    tr_vr = load_views(views_path(sp["train"][0], spec.reader))
    ev_vr = load_views(views_path(sp["eval"][0], spec.reader))
    fit_r, fit_p, fit_t = _window_inputs(fit_wins, tr_vr)
    va_r, va_p, va_t = _window_inputs(va_tr_wins, tr_vr)
    vir_r, vir_p, vir_t = _window_inputs(vir_wins, tr_vr)
    ev_r, ev_p, ev_t = _window_inputs(ev_wins, ev_vr)
    vir_srcs = [r["source"] for r in vir_wins for _ in r["samples"]]
    ev_srcs = [r["source"] for r in ev_wins for _ in r["samples"]]
    vir_wlist = [r["window"] for r in vir_wins for _ in r["samples"]]
    ev_wlist = [r["window"] for r in ev_wins for _ in r["samples"]]
    vir_wr, vir_cl = probe.pair_partner(vir_wlist, {r["window"]: r["source"] for r in vir_wins}, spec.pair_seeds[0])
    ev_wr, ev_cl = probe.pair_partner(ev_wlist, {r["window"]: r["source"] for r in ev_wins}, spec.pair_seeds[0])
    vir_wt, ev_wt = torch.tensor(vir_wr, dtype=torch.long), torch.tensor(ev_wr, dtype=torch.long)

    # Fit ONE shared write-to-write WP4 ridge per (reader_layer l, donor_layer d):
    # Qwen moe_sum_d -> Nemotron routed-only moe_write[l]!
    y_fit_m = {l: RW["train"]["layers"][l]["moe_write"][fit_i] for l in r_layers}
    y_val_m = {l: RW["train"]["layers"][l]["moe_write"][val_i] for l in r_layers}
    Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
    w2w_r2 = {}
    for dl in d_layers:
        h_tr = DS["train"]["layers"][dl]["moe_sum"]
        aff, st = midprobe.fit_mid_ridge_multi(
            h_tr[fit_i].to(dev, torch.float32), y_fit_m,
            h_tr[val_i].to(dev, torch.float32), y_val_m,
            lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
        )
        for l in r_layers:
            Wb[l].append(aff[l][0].to(torch.bfloat16))
            bb[l].append(aff[l][1].to(torch.bfloat16))
        w2w_r2[f"Q{dl}"] = {str(l): round(st[l]["val_r2"], 4) for l in r_layers}
        print(f"  [write-to-write ridge Q{dl} -> Nemotron moe_write] val R2: {w2w_r2[f'Q{dl}']}", flush=True)
    W_eff = {l: torch.stack(Wb[l], dim=0).to(dev) for l in r_layers}  # [D_L, 2048, 2688]
    b_eff = {l: torch.stack(bb[l], dim=0).to(dev) for l in r_layers}  # [D_L, 2688]

    def _pack_slots(D_sp, idx_sel=None):
        sl = torch.stack([D_sp["layers"][d]["slots"] for d in d_layers], dim=1)     # [N, D_L, 8, D_d]
        tw = torch.stack([D_sp["layers"][d]["top_w"] for d in d_layers], dim=1)     # [N, D_L, 8]
        ei = torch.stack([D_sp["layers"][d]["idx"] for d in d_layers], dim=1)       # [N, D_L, 8]
        if idx_sel is not None:
            sl, tw, ei = sl[idx_sel], tw[idx_sel], ei[idx_sel]
        return sl.to(torch.bfloat16).contiguous(), tw.float().contiguous(), ei.long().contiguous()

    sl_fit, tw_fit, ei_fit = _pack_slots(DS["train"], fit_i)
    sl_va, tw_va, ei_va = _pack_slots(DS["train"], val_i[:n_va_tr])
    sl_vir, tw_vir, ei_vir = _pack_slots(DS["train"], vir_i)
    sl_ev, tw_ev, ei_ev = _pack_slots(DS["eval"])

    # Constant mean-donor slot projector (mean moe_sum broadcast across slots)
    sl_mean = torch.stack([DS["train"]["layers"][d]["moe_sum"][fit_i].float().mean(0) for d in d_layers], dim=0)
    sl_mean = sl_mean.view(1, D_L, 1, -1).expand(1, D_L, top_k, -1).to(torch.bfloat16).contiguous()
    tw_mean = torch.full((1, D_L, top_k), 1.0 / top_k)
    ei_mean = torch.zeros(1, D_L, top_k, dtype=torch.long)

    p_fit = er.ExpertSlotProjector(sl_fit, tw_fit, ei_fit, W_eff, b_eff)
    p_va = er.ExpertSlotProjector(sl_va, tw_va, ei_va, W_eff, b_eff)
    p_vir_ok = er.ExpertSlotProjector(sl_vir, tw_vir, ei_vir, W_eff, b_eff)
    p_vir_mn = er.ExpertSlotProjector(sl_mean, tw_mean, ei_mean, W_eff, b_eff, is_constant=True)
    p_vir_wr = er.ExpertSlotProjector(sl_vir, tw_vir, ei_vir, W_eff, b_eff, index_map=vir_wt)
    p_ev_ok = er.ExpertSlotProjector(sl_ev, tw_ev, ei_ev, W_eff, b_eff)
    p_ev_mn = er.ExpertSlotProjector(sl_mean, tw_mean, ei_mean, W_eff, b_eff, is_constant=True)
    p_ev_wr = er.ExpertSlotProjector(sl_ev, tw_ev, ei_ev, W_eff, b_eff, index_map=ev_wt)
    x_fit_l = {l: RW["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    del RW, DS
    gc.collect()

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    id_perm = xcall.make_derangement(n_experts, seed=41)
    w_perm = xcall.make_derangement(D_L * top_k, seed=42)

    cond_keys = [
        "C0_native", "C0_native_mn", "C0_native_wr",
        "C1_uniform",
        "C2_learned", "C2_learned_mn", "C2_learned_wr",
        "C3_shuf_id", "C4_shuf_w", "C5_hide_top4", "C5_hide_bot4",
        "C2_sparse6", "C2_sparse6_mn", "C2_sparse6_wr", "C5_sp_hide_top2", "C5_sp_hide_bot2",
    ]
    nats_by_split: dict[str, dict[str, list[torch.Tensor]]] = {
        spn: {"base": []} | {ck: [] for ck in cond_keys} for spn in ("virgin_test", "std_eval")
    }
    enr_top10_by_seed: list[set[int]] = []
    seed0_routers = None
    seed0_enr_q41 = None
    seed_hists = {}

    for sd in seeds:
        print(f"\n=== [select] Training 4 additive per-expert routers (seed={sd}, {args.steps} steps) ===", flush=True)
        torch.manual_seed(sd)
        rtrs = {
            "C0_native": er.MultiLayerExpertRouter(r_layers, d_model, D_L, top_k, n_experts, mode="native", gate_bias_init=-2.5),
            "C1_uniform": er.MultiLayerExpertRouter(r_layers, d_model, D_L, top_k, n_experts, mode="uniform", gate_bias_init=-2.5),
            "C2_learned": er.MultiLayerExpertRouter(r_layers, d_model, D_L, top_k, n_experts, mode="learned", d_proj=24, dropout=0.15, gate_bias_init=-2.5),
            "C2_sparse6": er.MultiLayerExpertRouter(r_layers, d_model, D_L, top_k, n_experts, mode="learned", d_proj=24, dropout=0.15, gate_bias_init=-2.5, sparse_top_r=6),
        }
        for r in rtrs.values():
            r.set_x_rms(x_fit_l)
        hist = er.train_expert_routers(
            stack, rtrs, fit_r, fit_p, fit_t, p_fit, va_r, va_p, va_t, p_va, r_layers, pad,
            steps=args.steps, batch_windows=10, val_batch_windows=10, lr=2e-3, fast_lr_mult=6.0,
            weight_decay=0.05, expert_bias_wd=0.1, warmup=20, val_every=60, seed=sd,
            p_wrong={"C0_native": 0.15, "C1_uniform": 0.15, "C2_learned": 0.15, "C2_sparse6": 0.15},
        )
        seed_hists[str(sd)] = hist

        for sp_name, wins_s, rs, ps, ts, p_ok, p_mn, p_wr, tw_s, ei_s in [
            ("virgin_test", vir_wins, vir_r, vir_p, vir_t, p_vir_ok, p_vir_mn, p_vir_wr, tw_vir, ei_vir),
            ("std_eval", ev_wins, ev_r, ev_p, ev_t, p_ev_ok, p_ev_mn, p_ev_wr, tw_ev, ei_ev),
        ]:
            bw = _auto_bw(wins_s, max_samples=120)
            conds = {
                "C0_native": {"router": rtrs["C0_native"], "proj": p_ok},
                "C0_native_mn": {"router": rtrs["C0_native"], "proj": p_mn},
                "C0_native_wr": {"router": rtrs["C0_native"], "proj": p_wr},
                "C1_uniform": {"router": rtrs["C1_uniform"], "proj": p_ok},
                "C2_learned": {"router": rtrs["C2_learned"], "proj": p_ok},
                "C2_learned_mn": {"router": rtrs["C2_learned"], "proj": p_mn},
                "C2_learned_wr": {"router": rtrs["C2_learned"], "proj": p_wr},
                "C3_shuf_id": {"router": rtrs["C2_learned"], "proj": p_ok, "kw": {"shuffle_ids_perm": id_perm}},
                "C4_shuf_w": {"router": rtrs["C2_learned"], "proj": p_ok, "kw": {"shuffle_weights_perm": w_perm}},
                "C5_hide_top4": {"router": rtrs["C2_learned"], "proj": p_ok, "kw": {"hide_mode": "top_k", "hide_k": 4}},
                "C5_hide_bot4": {"router": rtrs["C2_learned"], "proj": p_ok, "kw": {"hide_mode": "bottom_k", "hide_k": 4}},
                "C2_sparse6": {"router": rtrs["C2_sparse6"], "proj": p_ok},
                "C2_sparse6_mn": {"router": rtrs["C2_sparse6"], "proj": p_mn},
                "C2_sparse6_wr": {"router": rtrs["C2_sparse6"], "proj": p_wr},
                "C5_sp_hide_top2": {"router": rtrs["C2_sparse6"], "proj": p_ok, "kw": {"hide_mode": "top_k", "hide_k": 2}},
                "C5_sp_hide_bot2": {"router": rtrs["C2_sparse6"], "proj": p_ok, "kw": {"hide_mode": "bottom_k", "hide_k": 2}},
            }
            nats, _, aw = er.eval_expert_routers(stack, conds, rs, ps, ts, r_layers, pad, batch_windows=bw, cond_batch=8)
            nats_by_split[sp_name]["base"].append(nats["base"])
            for ck in cond_keys:
                nats_by_split[sp_name][ck].append(nats[ck])
            if sp_name == "virgin_test":
                # Enrichment on Q_L41 (donor index 1) averaged over hub layers L34+L36
                aw_q41 = 0.5 * (aw["C2_learned"][34][:, 1, :] + aw["C2_learned"][36][:, 1, :])
                enr = er.expert_enrichment(aw_q41, tw_s[:, 1, :], ei_s[:, 1, :], n_experts)
                top10 = {row["eid"] for row in enr[:10]}
                enr_top10_by_seed.append(top10)
                if sd == seeds[0]:
                    seed0_enr_q41 = enr
                    seed0_routers = rtrs

    # Seed-stability Jaccard overlap of top-10 enriched Q_L41 experts across seeds
    jaccards = []
    for i in range(len(enr_top10_by_seed)):
        for j in range(i + 1, len(enr_top10_by_seed)):
            u = len(enr_top10_by_seed[i] | enr_top10_by_seed[j])
            jaccards.append(round(len(enr_top10_by_seed[i] & enr_top10_by_seed[j]) / max(u, 1), 4))

    # Leave-one-expert-out causal ΔCE test on Q_L41 (top-15 enriched + bottom-15 enriched = 30 experts, seed 0!)
    loo_rows = []
    loo_spearman = 0.0
    if seed0_routers is not None and seed0_enr_q41 is not None:
        # Filter to experts with >= 50 exposures so ΔCE is measurable
        elig = [r for r in seed0_enr_q41 if r["count"] >= 50]
        test_eids = elig[:15] + elig[-15:]
        print(f"\n[LOO] Causal leave-one-expert-out on {len(test_eids)} Q_L41 experts (top-15 vs bottom-15 enriched)...", flush=True)
        loo_conds = {"full": {"router": seed0_routers["C2_learned"], "proj": p_vir_ok}}
        for row in test_eids:
            mask = torch.zeros(D_L, n_experts, dtype=torch.bool)
            mask[1, row["eid"]] = True
            loo_conds[f"hide_{row['eid']}"] = {
                "router": seed0_routers["C2_learned"], "proj": p_vir_ok, "kw": {"hide_global_mask": mask}
            }
        bw_v = _auto_bw(vir_wins, max_samples=120)
        loo_nats, _, _ = er.eval_expert_routers(stack, loo_conds, vir_r, vir_p, vir_t, r_layers, pad, batch_windows=bw_v, cond_batch=10)
        full_n = loo_nats["full"]
        for row in test_eids:
            dce = float((loo_nats[f"hide_{row['eid']}"] - full_n).mean()) / LN2  # positive = hiding HURTS
            loo_rows.append(row | {"causal_delta_ce_bits": round(dce, 6)})
        loo_spearman = round(_spearman([r["enrichment_vs_native"] for r in loo_rows], [r["causal_delta_ce_bits"] for r in loo_rows]), 4)
        top15_m = sum(r["causal_delta_ce_bits"] for r in loo_rows[:15]) / 15.0
        bot15_m = sum(r["causal_delta_ce_bits"] for r in loo_rows[-15:]) / 15.0
        print(f"  [LOO Q_L41] Spearman(enrichment, causal ΔCE) = {loo_spearman:+.4f} | "
              f"mean ΔCE hide top-15={top15_m:+.6f} vs bot-15={bot15_m:+.6f}", flush=True)

    # Summarize pooled 3-seed bootstrap CIs
    out = {
        "probe": spec.name, "reader_layers": r_layers, "donor_layers": d_layers, "seeds": seeds,
        "w2w_ridge_val_r2": w2w_r2, "seed_hists": seed_hists,
        "q41_top10_jaccard_pairs": jaccards, "q41_enrichment_top15": seed0_enr_q41[:15] if seed0_enr_q41 else [],
        "q41_loo_spearman": loo_spearman, "q41_loo_rows": loo_rows, "splits": {},
    }
    for sp_name, srcs, cls in [("virgin_test", vir_srcs, vir_cl), ("std_eval", ev_srcs, ev_cl)]:
        nb = {k: torch.stack(v, dim=0) for k, v in nats_by_split[sp_name].items()}  # [S, N]
        sp_out = {"base_bits": float((nb["base"].mean() / LN2)), "conds": {}, "contrasts": {}}
        print(f"\n=== 3-SEED ADDITIVE PER-EXPERT SELECTION ({sp_name}, base={sp_out['base_bits']:.4f} b/t) ===", flush=True)
        for ck in cond_keys:
            grp = cls if ck.endswith("_wr") else srcs
            ci = probe.seed_doc_bootstrap(nb[ck], nb["base"], grp)
            sp_out["conds"][ck] = ci
            print(f"  {ck:18s}: -base={ci['diff']:+.4f} [{ci['lo']:+.4f},{ci['hi']:+.4f}] (per_seed={[round(x,4) for x in ci['per_seed']]})", flush=True)
        for a, b in [
            ("C2_learned", "C0_native"), ("C2_learned", "C1_uniform"),
            ("C2_learned", "C2_learned_mn"), ("C2_learned", "C3_shuf_id"), ("C2_learned", "C4_shuf_w"),
            ("C5_hide_top4", "C5_hide_bot4"),
            ("C2_sparse6", "C0_native"), ("C2_sparse6", "C2_sparse6_mn"),
            ("C5_sp_hide_top2", "C5_sp_hide_bot2"),
        ]:
            ci = probe.seed_doc_bootstrap(nb[a], nb[b], srcs)
            sp_out["contrasts"][f"{a}_minus_{b}"] = ci
            print(f"  CONTRAST {a:16s} - {b:16s}: {ci['diff']:+.4f} [{ci['lo']:+.4f},{ci['hi']:+.4f}]", flush=True)
        out["splits"][sp_name] = sp_out

    (exp_dir / "expert_select.json").write_text(json.dumps(out, indent=2))
    print(f"\n[select] Saved {exp_dir / 'expert_select.json'}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="30B Per-Expert Selection, Causal Attribution & cum_attn Control.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--stage", choices=["collect", "decomp", "select", "all"], default="all")
    ap.add_argument("--reader-layers", default=",".join(str(x) for x in READER_HUB_LAYERS))
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--decomp-steps", type=int, default=240)
    ap.add_argument("--seeds", default="0,1,2")
    args = ap.parse_args()
    r_layers = [int(x) for x in args.reader_layers.split(",") if x.strip()]

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    exp_dir = out / "expert_select"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)

    if args.stage in ("collect", "all"):
        stage_collect(cfg, spec, exp_dir, P, dev, reader_layers=r_layers)
        if args.stage == "collect":
            return 0

    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    pad = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))

    if args.stage in ("decomp", "all"):
        stage_decomp(cfg, spec, exp_dir, P, stack, pad, dev, args)
    if args.stage in ("select", "all"):
        stage_select(cfg, spec, exp_dir, P, stack, pad, dev, args)

    print(f"\nEXPERT-SELECT COMPLETE ({args.stage}) in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
