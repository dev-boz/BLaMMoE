"""Definitive 3-space Partner-Shift + ``adopt_on_partner_wrong`` evaluation on Unified 5-Domain
Bidirectional routers (``multidomain_nq`` and ``multidomain_qn``) across all 5 ``sealed_test`` domains.

Uses ``blammoe/pilot/shift.py`` (``ShiftAccumulator``) to measure token-space JS/TV/top-1 flip,
exact 256-way next-byte attraction (``byte_attr``, ``net_vs_mean``), continuation compatibility,
partner adoption on disagree, AND ``adopt_on_partner_wrong`` (strictly where partner != ground
truth) across ALL 4,500 sealed positions AND per domain (``en, code, maths, de, zh``).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python -u \\
      scripts/pilot_multidomain_shift.py configs/pilot_qn.yaml --direction nq
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import midprobe, midrouter, multidomain as md, probe, shift, vocab_bridge as vb
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_midrouter_shift import _partner_eval_ruler
from scripts.pilot_probe import hf_id_of
from scripts.pilot_probe_bridge import known_bytes


def _slice_acc_finalize(acc: shift.ShiftAccumulator, idx: list[int], srcs: list[str], clusters: list[str],
                        targets: list[int]) -> dict:
    """Run exact ``ShiftAccumulator.finalize`` on a domain subset ``idx``."""
    sub = object.__new__(shift.ShiftAccumulator)
    sub.spell_r = acc.spell_r
    sub.spell_d = acc.spell_d
    sub.known = [acc.known[i] for i in idx]
    sub.donor_top1 = [acc.donor_top1[i] for i in idx]
    sub.partner_byte = acc.partner_byte[idx]
    sub.mass_table = acc.mass_table
    sub.byte_id_r = acc.byte_id_r
    sub.has_byte_r = acc.has_byte_r
    sub.aligned = [acc.aligned[i] for i in idx]
    sub.offset = len(idx)
    full_cat = {k: torch.cat(v) for k, v in acc.buf.items()}
    sub.buf = {k: [v[idx]] for k, v in full_cat.items()}
    sm, _ = sub.finalize([srcs[i] for i in idx], [clusters[i] for i in idx], targets=[targets[i] for i in idx])
    return sm


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description="Definitive 3-space partner-shift on unified 5-domain sealed_test.")
    ap.add_argument("config")
    ap.add_argument("--direction", choices=("nq", "qn"), required=True)
    ap.add_argument("--variants", default="moe_cum_noconf_safe,moe_cum_conf_safe,resid_conf_safe")
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / f"multidomain_{args.direction}"
    ckpt = torch.load(out_dir / "multidomain_seed0_ckpt.pt", map_location="cpu", weights_only=False)
    reader, donor = ckpt["reader"], ckpt["donor"]
    r_layers, d_layers = list(ckpt["reader_layers"]), list(ckpt["donor_layers"])
    ta = ckpt["train_args"]
    want = [v.strip() for v in args.variants.split(",") if v.strip()]
    vspecs = [v for v in ckpt["variant_specs"] if v[0] in set(want)]

    plan = json.loads((out_dir / "plan.json").read_text())
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    sl = MR["split_lens"]
    fit_sl = slice(0, sl["fit"])
    val_sl = slice(sl["fit"], sl["fit"] + sl["val"])
    seal_sl = slice(sl["fit"] + sl["val"], sl["fit"] + sl["val"] + sl["sealed_test"])

    fit_wins = plan["splits"]["fit"]
    val_wins = plan["splits"]["val"]
    seal_wins = plan["splits"]["sealed_test"]
    dom_fit = [r["domain"] for r in fit_wins for _ in r["samples"]]
    dom_val = [r["domain"] for r in val_wins for _ in r["samples"]]
    dom_seal = [r["domain"] for r in seal_wins for _ in r["samples"]]
    seal_srcs = [r["source"] for r in seal_wins for _ in r["samples"]]
    seal_wlist = [r["window"] for r in seal_wins for _ in r["samples"]]
    seal_wr, seal_cl = probe.pair_partner(seal_wlist, {r["window"]: r["source"] for r in seal_wins}, seed=7)
    seal_wt = torch.tensor(seal_wr, dtype=torch.long)

    conf_mu, conf_sd = ckpt["conf_mu"], ckpt["conf_sd"]
    conf_fit = (MD["all"]["conf"][fit_sl].float() - conf_mu) / conf_sd
    conf_seal = (MD["all"]["conf"][seal_sl].float() - conf_mu) / conf_sd
    conf_dom_means = {
        d: conf_fit[[i for i, x in enumerate(dom_fit) if x == d]].mean(dim=0, keepdim=True)
        for d in md.DOMAINS_5
    }
    seal_dommean_conf = torch.cat([conf_dom_means[d] for d in dom_seal], dim=0)

    # Fit exact balanced 5-domain WP4 ridges
    y_fit = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}
    y_val = {l: MR["all"]["layers"][l]["x"][val_sl] for l in r_layers}
    fams = sorted({v[1] for v in vspecs})
    projs = {}
    for fam in fams:
        H_tr = _stack_family_raw(MD["all"], d_layers, fam)
        Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
        for ki in range(H_tr.shape[1]):
            aff_l, _ = md.fit_mid_ridge_balanced(
                H_tr[fit_sl, ki].to(dev, torch.float32), y_fit, dom_fit,
                H_tr[val_sl, ki].to(dev, torch.float32), y_val, dom_val,
            )
            for l in r_layers:
                Wb[l].append(aff_l[l][0].to(torch.bfloat16))
                bb[l].append(aff_l[l][1].to(torch.bfloat16))
        W_e = {l: torch.stack(Wb[l], dim=0).to(dev) for l in r_layers}
        b_e = {l: torch.stack(bb[l], dim=0).to(dev) for l in r_layers}
        H_s = H_tr[seal_sl].contiguous()
        dom_mu_h = {
            d: H_tr[fit_sl][[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16)
            for d in md.DOMAINS_5
        }
        H_dm = torch.cat([dom_mu_h[d] for d in dom_seal], dim=0).contiguous()
        projs[fam] = {
            "ok": midrouter.SlotProjector(H_s, W_e, b_e, extra_gate=conf_seal),
            "mean": midrouter.SlotProjector(H_dm, W_e, b_e, extra_gate=seal_dommean_conf),
            "wrong": midrouter.SlotProjector(H_s, W_e, b_e, index_map=seal_wt, extra_gate=conf_seal),
        }

    resid_norm_seal = MD["all"]["resid_norm"][seal_sl].clone()
    del MR, MD, y_fit, y_val
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Exact donor partner ruler from dense.pt lm_head (no full donor load needed!)
    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[donor]))
    d_dense = torch.load(Path(cfg.models[donor]) / "dense.pt", map_location="cpu", weights_only=True)
    d_head_w = d_dense["lm_head.weight"]
    n_head_r = json.loads((Path(cfg.models[reader]) / "config.json").read_text())["vocab_size"]
    spell_r = vb.vocab_bytes(tok_r, n_head_r)
    spell_d = vb.vocab_bytes(tok_d, d_head_w.shape[0])

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    with train_jl.open() as f:
        texts_tr = [json.loads(ln)["text"] for ln in f if ln.strip()]
    vr = load_views(views_path(train_jl, reader))
    vd = load_views(views_path(train_jl, donor))
    kb_seal = known_bytes(seal_wins, texts_tr, vr, vd, spell_r, spell_d)["fresh"]

    print(f"[md_shift] Building exact donor ({donor}) ruler on {len(seal_srcs)} sealed positions...", flush=True)
    top_i_d, top_p_d, p_byte_d, table_s = _partner_eval_ruler(
        resid_norm_seal, d_head_w, spell_r, spell_d, kb_seal, dev
    )
    del d_dense, d_head_w, resid_norm_seal
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Load frozen reader & trained routers
    print(f"[md_shift] Loading reader ({reader}) & streaming {len(vspecs)} unified 5-domain routers...", flush=True)
    stack = HFStack(load_quantized(cfg.models[reader], dev))
    pad_r = pad_id(tok_r)
    seal_rows, seal_pos, seal_tgts = _window_inputs(seal_wins, vr)
    seal_tgts_flat = [t for ts in seal_tgts for t in ts]

    routers = {}
    for vn, fam, eg_dim, _ in vspecs:
        rtr = midrouter.MultiLayerMidRouter(
            r_layers, ckpt["d_model"], n_slots=len(d_layers),
            geom_only=False, d_proj=ta["d_proj"], dropout=ta["dropout"],
            null_bias_init=ta["null_bias_init"], extra_gate_dim=eg_dim,
        )
        rtr.load_state_dict(ckpt["routers"][vn])
        rtr.to(dev).eval()
        routers[vn] = rtr

    accs = {
        vn: shift.ShiftAccumulator(spell_r, spell_d, kb_seal, top_i_d, top_p_d, p_byte_d, table_s)
        for vn, _, _, _ in vspecs
    }
    min_l = r_layers[0]
    nonempty = [(r, ps, ts) for r, ps, ts in zip(seal_rows, seal_pos, seal_tgts, strict=True) if ps]
    bw = _auto_bw(seal_wins, max_samples=100)
    offset = 0
    for s in range(0, len(nonempty), bw):
        chunk = nonempty[s:s + bw]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        M = sum(len(p) for p in pos_b)
        sl_b = slice(offset, offset + M)

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad_r
        )
        base_h = x_clean[min_l]
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        logits_solo = stack.head(hb[0]).float()
        del hb

        p_cache = {}
        e_cache = {}
        for fam in fams:
            for suf in ("ok", "mean", "wrong"):
                p_cache[(fam, suf)] = projs[fam][suf].for_batch(r_layers, sl_b, dev, base_h.dtype)
                e_cache[(fam, suf)] = projs[fam][suf].for_batch_extra(sl_b, dev)

        for vn, fam, eg_dim, _ in vspecs:
            rtr = routers[vn]
            eb = [e_cache[(fam, "ok")], e_cache[(fam, "mean")], e_cache[(fam, "wrong")]] if eg_dim > 0 else None
            h_cm, _ = midrouter._propagate_routers_batch(
                stack, [rtr, rtr, rtr], base_h, past, win_idx, pos_idx,
                [p_cache[(fam, "ok")], p_cache[(fam, "mean")], p_cache[(fam, "wrong")]],
                r_layers, return_weights=False, extra_batch=eb,
            )
            accs[vn].update(logits_solo, stack.head(h_cm[0]).float(), stack.head(h_cm[1]).float(), stack.head(h_cm[2]).float())
            del h_cm
        del logits_solo, p_cache, e_cache, past, x_clean, base_h
        offset += M

    out = {"direction": args.direction, "reader": reader, "donor": donor, "pooled_5dom": {}, "per_domain": {}}
    print(f"\n=== UNIFIED 5-DOMAIN PARTNER SHIFT: POOLED SEALED_TEST ({reader} <- {donor}, n={len(seal_srcs)}) ===", flush=True)
    for vn, _, _, _ in vspecs:
        sm, _ = accs[vn].finalize(seal_srcs, seal_cl, targets=seal_tgts_flat)
        out["pooled_5dom"][vn] = sm
        v = sm["verdict"]
        ts, bs, cc = sm["token_space"], sm["byte_space"], sm["continuation_compat"]
        pw = cc["adopt_on_partner_wrong_diff_vs_mean"]
        print(f"  {vn:22s}: DEF={v['DEFINITIVE_PARTNER_SHIFT']} | flip={ts['top1_flip']['diff']*100:.2f}% | "
              f"byte_net_m={bs['net_attraction_vs_mean']['diff']:+.4f} [{bs['net_attraction_vs_mean']['lo']:+.4f},{bs['net_attraction_vs_mean']['hi']:+.4f}] | "
              f"adopt={cc['top1_adopt_on_disagree_merged']*100:.2f}% (m={cc['top1_adopt_on_disagree_mean']*100:.2f}%) | "
              f"pw={cc['adopt_on_partner_wrong_merged']*100:.2f}% vs {cc['adopt_on_partner_wrong_mean']*100:.2f}% "
              f"({pw['diff']*100:+.2f}% [{pw['lo']*100:+.2f},{pw['hi']*100:+.2f}])", flush=True)

    for d in md.DOMAINS_5:
        idx_d = [i for i, x in enumerate(dom_seal) if x == d]
        out["per_domain"][d] = {}
        print(f"\n--- sealed_test [{d}] (n={len(idx_d)}) ---", flush=True)
        for vn, _, _, _ in vspecs:
            sm = _slice_acc_finalize(accs[vn], idx_d, seal_srcs, seal_cl, seal_tgts_flat)
            out["per_domain"][d][vn] = sm
            v = sm["verdict"]
            bs, cc = sm["byte_space"], sm["continuation_compat"]
            pw = cc["adopt_on_partner_wrong_diff_vs_mean"]
            print(f"  {vn:22s}: DEF={v['DEFINITIVE_PARTNER_SHIFT']} | "
                  f"byte_net_m={bs['net_attraction_vs_mean']['diff']:+.4f} [{bs['net_attraction_vs_mean']['lo']:+.4f},{bs['net_attraction_vs_mean']['hi']:+.4f}] | "
                  f"adopt={cc['top1_adopt_on_disagree_merged']*100:.2f}% (m={cc['top1_adopt_on_disagree_mean']*100:.2f}%) | "
                  f"pw={cc['adopt_on_partner_wrong_merged']*100:.2f}% ({pw['diff']*100:+.2f}%)", flush=True)

    out_p = out_dir / "multidomain_shift.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\nMULTIDOMAIN SHIFT COMPLETE ({args.direction}) in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
