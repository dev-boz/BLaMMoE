"""Zero-shot cross-domain safety & generalization check for a trained all-layer router.

Addresses the Claude Opus 5.5 + Codex GPT audit control: what happens when a router trained on
one domain (e.g. ``zh`` or ``de``) is left turned ON across ALL 5 eval domains
(``zh, maths, de, prose_2026, code_repo``), including domains where the donor is weaker?

For each eval domain:
- Samples ``n_per_win`` prefix-honest positions across all eval windows (exact ``probe.sample_positions``);
- Collects live causal donor features via ``collect_donor_multi_windowed``;
- Evaluates the trained all-layer routers (``ok``, per-domain ``mean``, ``train_mean``, and
  disjoint-source ``wrong``) against frozen ``base`` on every domain, reporting paired
  document-bootstrap CIs and mean gate openness per domain.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_cross_domain.py configs/pilot_qn.yaml probe_nq_zh2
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
from scripts.pilot_all_layers import _load_trained_routers, _stack_family_raw
from scripts.pilot_midprobe import _auto_bw, _split_train_sources
from scripts.pilot_midrouter import _ci
from scripts.pilot_probe import _check_data, _rows, hf_id_of

LN2 = math.log(2.0)
DEFAULT_DOMAINS = ["zh", "maths", "de", "prose_2026", "code_repo"]


def _sample_eval_domain(
    eval_dir: Path, domain: str, reader: str, donor: str, tok_d, *, n_per_win: int = 32, skip_chars: int = 64, seed: int = 0
) -> dict:
    jl = eval_dir / f"{domain}.jsonl"
    recs = [json.loads(ln) for ln in jl.read_text().splitlines() if ln.strip()]
    vr = load_views(views_path(jl, reader))
    vd = load_views(views_path(jl, donor))
    gen = torch.Generator().manual_seed(seed)
    wins, rows_r, pos_r, tgts_r, srcs, wlist, prefixes_by_win = [], [], [], [], [], [], []
    for wi, rec in enumerate(recs):
        samps = probe.sample_positions(vr[wi], vd[wi], skip_chars, n_per_win, gen)
        if not samps:
            continue
        txt = rec["text"]
        kept_s, kept_p = [], []
        for s in samps:
            try:
                kept_p.append(probe.prefix_ids(tok_d, txt, s.p))
                kept_s.append(s)
            except ValueError:
                continue
        if not kept_s:
            continue
        ids = vr[wi].ids
        wins.append({"window": wi, "source": rec["source"], "samples": kept_s})
        rows_r.append(ids)
        pos_r.append([s.t for s in kept_s])
        tgts_r.append([ids[s.t + 1] for s in kept_s])
        prefixes_by_win.append(kept_p)
        for _ in kept_s:
            srcs.append(rec["source"])
            wlist.append(wi)
    wrong_i, clusters = probe.pair_partner(wlist, {r["window"]: r["source"] for r in wins}, seed)
    return {
        "domain": domain,
        "texts": [r["text"] for r in recs],
        "vd": vd,
        "wins": wins,
        "prefixes_by_win": prefixes_by_win,
        "rows_r": rows_r,
        "pos_r": pos_r,
        "tgts_r": tgts_r,
        "srcs": srcs,
        "wrong_t": torch.tensor(wrong_i, dtype=torch.long),
        "clusters": clusters,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-shot cross-domain safety evaluation for all-layer routers.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--domains", default=",".join(DEFAULT_DOMAINS))
    ap.add_argument("--variants", default="moe_cum_all23_safe,moe_cum_all22_nofinal_safe,resid_all23_safe")
    ap.add_argument("--n-per-win", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    all_dir = out / "all_layers"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    want_variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    eval_dir = Path(cfg.eval_dir)

    routers_all, ckpt = _load_trained_routers(all_dir, dev)
    r_layers = ckpt["reader_layers"]
    d_layers = ckpt["donor_layers"]
    vspecs = [v for v in ckpt["variant_specs"] if v[0] in set(want_variants)]
    families = sorted({v[1] for v in vspecs})
    routers = {v[0]: routers_all[v[0]] for v in vspecs}

    # 1) Refit WP4 ridge maps from the training probe's fit split (exact same maps used in training!)
    tr_wins = _rows(P, "train")
    _, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i = ssp["fit"], ssp["val"]
    MR = torch.load(all_dir / "reader_all23.pt", map_location="cpu", weights_only=False)
    MD = torch.load(all_dir / "donor_all9.pt", map_location="cpu", weights_only=False)
    y_fit = {l: MR["train"]["layers"][l]["x"][fit_i] for l in r_layers}
    y_val = {l: MR["train"]["layers"][l]["x"][val_i] for l in r_layers}
    W_fam, b_fam, H_tr_mean = {}, {}, {}
    for fam in families:
        H_tr = _stack_family_raw(MD["train"], d_layers, fam)
        W_by_l, b_by_l = {l: [] for l in r_layers}, {l: [] for l in r_layers}
        for ki in range(H_tr.shape[1]):
            hf = H_tr[fit_i, ki].to(device=dev, dtype=torch.float32)
            hv = H_tr[val_i, ki].to(device=dev, dtype=torch.float32)
            aff_l, _ = midprobe.fit_mid_ridge_multi(
                hf, y_fit, hv, y_val, lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0)
            )
            for l in r_layers:
                W_by_l[l].append(aff_l[l][0].to(torch.bfloat16))
                b_by_l[l].append(aff_l[l][1].to(torch.bfloat16))
            del hf, hv
        W_fam[fam] = {l: torch.stack(W_by_l[l], dim=0).to(dev) for l in r_layers}
        b_fam[fam] = {l: torch.stack(b_by_l[l], dim=0).to(dev) for l in r_layers}
        H_tr_mean[fam] = H_tr[fit_i].float().mean(0, keepdim=True).to(torch.bfloat16)
    del MR, MD, y_fit, y_val
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2) Sample all 5 eval domains & collect causal donor features in ONE donor load
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    pad_d = pad_id(tok_d)
    dom_data = {
        d: _sample_eval_domain(eval_dir, d, spec.reader, spec.donor, tok_d, n_per_win=args.n_per_win, seed=args.seed)
        for d in domains
    }
    print(f"[xdom] Loading donor ({spec.donor}) to collect features across {domains}...", flush=True)
    d_stack = HFStack(load_quantized(cfg.models[spec.donor], dev))
    dom_H: dict[str, dict[str, torch.Tensor]] = {d: {} for d in domains}
    dom_hit: dict[str, float] = {}
    for d in domains:
        dd = dom_data[d]
        full_rows = [dd["vd"][r["window"]].ids for r in dd["wins"]]
        win_of, prefixes = [], []
        for wi, plist in enumerate(dd["prefixes_by_win"]):
            for pre in plist:
                win_of.append(wi)
                prefixes.append(pre)
        col = midprobe.collect_donor_multi_windowed(
            d_stack, full_rows, win_of, prefixes, d_layers, pad_d,
            win_batch=16, prefix_batch=24, store_dtype=torch.bfloat16,
        )
        dom_hit[d] = round(1.0 - col["n_tail"] / max(1, col["n_total"]), 4)
        for fam in families:
            dom_H[d][fam] = _stack_family_raw(col, d_layers, fam)
        print(f"  [{d:10s}] collected {col['n_total']} pos ({len(set(dd['srcs']))} src), cache hit={dom_hit[d]*100:.1f}%",
              flush=True)
    del d_stack
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 3) Load frozen reader once and evaluate every variant zero-shot across ALL 5 domains!
    print(f"[xdom] Loading reader ({spec.reader}) to evaluate {len(vspecs)} routers across {domains}...", flush=True)
    r_stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    pad_r = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))

    results = {"probe": spec.name, "train_domain": spec.domain, "reader": spec.reader, "donor": spec.donor,
               "domains": {}, "cache_hit": dom_hit}
    for d in domains:
        dd = dom_data[d]
        bw = _auto_bw(dd["wins"], max_samples=100)
        r_map, p_map = {}, {}
        for vn, fam, _, _ in vspecs:
            Hd = dom_H[d][fam]
            H_dom_mean = Hd.float().mean(0, keepdim=True).to(torch.bfloat16)
            p_ok = midrouter.SlotProjector(Hd, W_fam[fam], b_fam[fam])
            p_dm = midrouter.SlotProjector(H_dom_mean, W_fam[fam], b_fam[fam], is_constant=True)
            p_tm = midrouter.SlotProjector(H_tr_mean[fam], W_fam[fam], b_fam[fam], is_constant=True)
            p_wr = midrouter.SlotProjector(Hd, W_fam[fam], b_fam[fam], index_map=dd["wrong_t"])
            for suf, pr in (("", p_ok), ("_dommean", p_dm), ("_trmean", p_tm), ("_wrong", p_wr)):
                r_map[f"{vn}{suf}"] = routers[vn]
                p_map[f"{vn}{suf}"] = pr
        nats, ws = midrouter.eval_mid_routers(
            r_stack, r_map, dd["rows_r"], dd["pos_r"], dd["tgts_r"], r_layers, p_map, pad_r,
            batch_windows=bw, cond_batch=6,
        )
        base_n = nats["base"]
        base_bits = float((base_n / LN2).mean())
        d_out = {"n": len(base_n), "n_sources": len(set(dd["srcs"])), "base_bits": round(base_bits, 4), "variants": {}}
        print(f"\n=== ZERO-SHOT CROSS-DOMAIN: {d} (n={len(base_n)}, src={d_out['n_sources']}, base={base_bits:.4f} b/t) ===", flush=True)
        for vn, _, act_layers, _ in vspecs:
            ci_b = _ci(nats[vn], base_n, dd["srcs"])
            ci_dm = _ci(nats[vn], nats[f"{vn}_dommean"], dd["srcs"])
            ci_tm = _ci(nats[vn], nats[f"{vn}_trmean"], dd["srcs"])
            ci_wb = _ci(nats[f"{vn}_wrong"], base_n, dd["clusters"])
            open_ok = sum(1.0 - float(ws[vn][l][:, 0].mean()) for l in act_layers)
            open_wr = sum(1.0 - float(ws[f"{vn}_wrong"][l][:, 0].mean()) for l in act_layers)
            d_out["variants"][vn] = {
                "ok-base": ci_b, "ok-dommean": ci_dm, "ok-trmean": ci_tm, "wrong-base": ci_wb,
                "open_sum_ok": round(open_ok, 4), "open_sum_wrong": round(open_wr, 4),
            }
            print(f"  {vn:28s}: -base={ci_b['diff']:+.4f} [{ci_b['lo']:+.4f},{ci_b['hi']:+.4f}] | "
                  f"-dommean={ci_dm['diff']:+.4f} | wr-base={ci_wb['diff']:+.4f} | open={open_ok:.3f} (wr={open_wr:.3f})",
                  flush=True)
        results["domains"][d] = d_out

    out_p = all_dir / "cross_domain_safety.json"
    out_p.write_text(json.dumps(results, indent=2))
    print(f"\nCROSS-DOMAIN SAFETY COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
