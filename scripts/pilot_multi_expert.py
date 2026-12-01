"""Multi-Domain Learned Per-Expert Selection & Causal Double-Dissociation (Round-3 Leap B).

Implements the Round-3 audited Leap B blueprint (Claude §2 Leap B + Codex #5–6) on the canonical
5-domain ``sealed_v2`` split (``multidomain_v2_nq``) strictly obeying CLAUDE.md Rule 8 (100%
routed-only active expert outputs):

- Stage ``collect``:
  - Captures Qwen3-30B unweighted active routed-only expert outputs ``slots [30000, 6, 8, 2048]``,
    native normalized weights ``top_w [30000, 6, 8]``, expert IDs ``idx [30000, 6, 8]``, and
    ``moe_sum [30000, 6, 2048]`` across 6 mid/late depths ``[17, 23, 29, 35, 41, 47]`` (48 active
    experts/token) via prefix-honest windowed collection.
  - Verifies numeric parity ``sum_k top_w * slots == moe_sum`` and saves ``expert_slots6.pt``.

- Stage ``train``:
  - Reuses cached Nemotron hidden states ``reader_all.pt`` at the 5 proven hub layers
    ``[22, 29, 34, 36, 47]``.
  - Fits balanced 5-domain WP4 ridges ``W_eff[l]: [6, 2048, 2688]`` strictly on ``fit / val``.
  - Fits unsupervised k-means(5) centroids strictly on ``fit`` multi-layer routing histograms
    (ZERO domain labels) for ``C4_cluster_ctrl``.
  - Trains ALL 7 matched arms across 3 seeds (``0, 1, 2``) with domain-balanced batches, 100%
    cross-domain ``p_wrong=0.15``, and domain-macro val early stopping:
    ``C0_native, C1_uniform, C2_content_only, C3_id_aware, C3_id_no_native, C4_cluster_ctrl,
    C5_shuf_id_train``.
  - Evaluates all 7 arms on ``sealed_v2`` (real, fit-only ``dommean``, cross-source ``wrong``)
    with 3-seed+doc paired bootstrap CIs overall & per-domain.
  - Runs **Causal Expert Hiding & Cross-Domain Double-Dissociation** strictly on ``sealed_v2``
    with specialist sets (``zh_top16``, ``maths_top16``, ``eid_top16``) and frequency+norm-matched
    random controls (``matched_random_expert_subset``) selected strictly on ``fit``.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_multi_expert.py configs/pilot_qn.yaml --stage all --seeds 0,1,2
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
    expert_router as er,
    multi_expert as me,
    multidomain as md,
    probe,
)
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)
R_LAYERS_DEFAULT = [22, 29, 34, 36, 47]
D_LAYERS_DEFAULT = [17, 23, 29, 35, 41, 47]
ARM_SPECS = [
    ("C0_native", "native"),
    ("C1_uniform", "uniform"),
    ("C2_content_only", "content_only"),
    ("C3_id_aware", "id_aware"),
    ("C3_id_no_native", "id_no_native"),
    ("C4_cluster_ctrl", "cluster_ctrl"),
    ("C5_shuf_id_train", "shuf_id_train"),
]


def _seed_doc_ci(a_by_seed: list[torch.Tensor], b_by_seed: list[torch.Tensor], groups: list[str]) -> dict:
    return probe.seed_doc_bootstrap(torch.stack(a_by_seed, dim=0), torch.stack(b_by_seed, dim=0), groups)


def _jaccard_mean(sets: list[set[int]]) -> float:
    if len(sets) < 2:
        return 1.0
    vals = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            u = len(sets[i] | sets[j])
            vals.append(len(sets[i] & sets[j]) / max(1, u))
    return sum(vals) / len(vals)


def _cluster_domain_table(clusters: torch.Tensor, doms: list[str], n_clusters: int = 5) -> dict:
    tbl = {str(c): {d: 0 for d in md.DOMAINS_5} for c in range(n_clusters)}
    for c, d in zip(clusters.tolist(), doms, strict=True):
        tbl[str(int(c))][d] += 1
    # Purity = mean over clusters of dominant domain fraction weighted by cluster size
    tot = len(doms)
    purity = sum(max(row.values()) for row in tbl.values()) / max(1, tot)
    return {"counts": tbl, "purity": round(purity, 4)}


def stage_collect(cfg: PilotConfig, out_dir: Path, plan: dict, d_layers: list[int], dev: torch.device) -> None:
    sp = out_dir / "expert_slots6.pt"
    if sp.exists():
        hdr = torch.load(sp, map_location="cpu", weights_only=False)
        if list(hdr.get("d_layers", [])) == d_layers:
            print(f"[collect] Using cached {sp} (d_layers={d_layers})", flush=True)
            del hdr
            return
        del hdr

    t0 = time.time()
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    all_wins = plan["splits"]["fit"] + plan["splits"]["val"] + plan["splits"]["sealed_test"]
    split_lens = {k: sum(len(r["samples"]) for r in plan["splits"][k]) for k in ("fit", "val", "sealed_test")}

    print(f"[collect] Loading donor (q) to capture 8 active routed slots at {d_layers} ({sum(split_lens.values())} pos)...", flush=True)
    stack = HFStack(load_quantized(cfg.models["q"], dev))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    pad_d = pad_id(tok_d)
    vd = load_views(views_path(train_jl, "q"))
    with train_jl.open() as f:
        texts_tr = [json.loads(ln)["text"] for ln in f if ln.strip()]
    full_rows = [vd[r["window"]].ids for r in all_wins]
    win_of, pre_rows = [], []
    for wi, r in enumerate(all_wins):
        txt = texts_tr[r["window"]]
        for s in r["samples"]:
            win_of.append(wi)
            pre_rows.append(probe.prefix_ids(tok_d, txt, s[1]))

    res = er.collect_donor_slots_windowed(
        stack, full_rows, win_of, pre_rows, d_layers, pad_d,
        win_batch=16, prefix_batch=24, store_dtype=torch.bfloat16, progress_every=500,
    )
    hit = 1.0 - res["n_tail"] / max(1, res["n_total"])
    print(f"[collect] Done in {time.time() - t0:.1f}s | cache hit={hit:.1%} (tail={res['n_tail']}/{res['n_total']})", flush=True)

    # Pack compactly (drop cum_attn/cum_moe/resid/embed to keep disk ~6.6 GB!)
    slots = torch.stack([res["layers"][d]["slots"] for d in d_layers], dim=1).to(torch.bfloat16).contiguous()
    top_w = torch.stack([res["layers"][d]["top_w"] for d in d_layers], dim=1).float().contiguous()
    idx = torch.stack([res["layers"][d]["idx"] for d in d_layers], dim=1).to(torch.int16).contiguous()
    moe_sum = torch.stack([res["layers"][d]["moe_sum"] for d in d_layers], dim=1).to(torch.bfloat16).contiguous()

    # Exact Rule-8 reconstruction verification on first 256 samples
    recon = (top_w[:256].unsqueeze(-1) * slots[:256].float()).sum(dim=2)
    rel_err = float((recon - moe_sum[:256].float()).norm() / moe_sum[:256].float().norm().clamp_min(1e-8))
    print(f"[collect] Rule-8 slot reconstruction rel_err={rel_err:.6f} (slots={tuple(slots.shape)})", flush=True)

    torch.save({
        "donor": "q",
        "d_layers": d_layers,
        "n_experts": int(res["n_experts"]),
        "top_k": int(res["top_k"]),
        "d": int(res["d"]),
        "split_lens": split_lens,
        "recon_rel_err": rel_err,
        "slots": slots,
        "top_w": top_w,
        "idx": idx,
        "moe_sum": moe_sum,
    }, sp)
    print(f"[collect] Saved {sp} ({sp.stat().st_size / 1e9:.2f} GB)", flush=True)
    del stack, res, slots, top_w, idx, moe_sum
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()


@torch.no_grad()
def _select_fit_specialists(
    rtr_c3: me.MultiDomainExpertRouter,
    x_fit_by_l: dict[int, torch.Tensor],
    slots_fit: torch.Tensor,  # [N_fit, D_L, k, D_d]
    top_w_fit: torch.Tensor,  # [N_fit, D_L, k]
    idx_fit: torch.Tensor,    # [N_fit, D_L, k]
    dom_fit: list[str],
    r_layers: list[int],
    n_experts: int,
    top_n: int,
    dev: torch.device,
    seed: int,
) -> dict[str, dict[int, list[int]]]:
    """Select specialist expert subsets STRICTLY on ``fit`` (ZERO sealed_v2 leakage!):
    - ``zh_top`` / ``maths_top``: top-N experts per donor layer by domain-specific C3 weight mass
      ``mass_C3[dom, d, e] - mean_{dom' != dom} mass_C3[dom', d, e]``
    - ``zh_rand`` / ``maths_rand``: disjoint frequency+norm-matched random-N on ``fit[dom]``
    - ``eid_top`` / ``eid_rand``: top-N experts per donor layer by mean learned ``eid_bias`` across
      reader layers + disjoint frequency+norm-matched random-N on all ``fit``."""
    N_fit, D_L, k, _ = slots_fit.shape
    rtr_c3.eval()
    dom_to_i = {d: i for i, d in enumerate(md.DOMAINS_5)}
    dom_ids = torch.tensor([dom_to_i[d] for d in dom_fit], dtype=torch.long)
    dom_counts = torch.tensor([(dom_ids == i).sum().item() for i in range(len(md.DOMAINS_5))], dtype=torch.float64)

    # Accumulate C3 effective weight mass per (domain, donor_layer, expert_id) averaged over r_layers
    mass_c3 = torch.zeros((len(md.DOMAINS_5), D_L, n_experts), dtype=torch.float64)
    chunk = 512
    for s in range(0, N_fit, chunk):
        e = min(N_fit, s + chunk)
        sl_b = slots_fit[s:e].to(dev, torch.bfloat16)
        tw_b = top_w_fit[s:e].to(dev, torch.float32)
        id_b = idx_fit[s:e].to(dev, torch.long)
        w_avg = torch.zeros((e - s, D_L, k), dtype=torch.float32, device=dev)
        for l in r_layers:
            xl = x_fit_by_l[l][s:e].to(dev, torch.bfloat16)
            w_avg = w_avg + rtr_c3.expert_weights(l, xl, sl_b, tw_b, id_b)
        w_avg = (w_avg / len(r_layers)).cpu().double()
        id_cpu = idx_fit[s:e].long()
        d_cpu = dom_ids[s:e]
        for di in range(len(md.DOMAINS_5)):
            m = d_cpu == di
            if not m.any():
                continue
            for dl_i in range(D_L):
                mass_c3[di, dl_i].scatter_add_(0, id_cpu[m, dl_i].reshape(-1), w_avg[m, dl_i].reshape(-1))
    mass_c3 = mass_c3 / dom_counts[:, None, None].clamp_min(1.0)

    out: dict[str, dict[int, list[int]]] = {
        "zh_top": {}, "zh_rand": {},
        "maths_top": {}, "maths_rand": {},
        "eid_top": {}, "eid_rand": {},
    }
    mean_eid = rtr_c3.eid_bias.detach().cpu().float().mean(dim=0)  # [D_L, E]
    for dl_i in range(D_L):
        # Domain-specific top-N for zh and maths
        for dom_name in ("zh", "maths"):
            di = dom_to_i[dom_name]
            other = [j for j in range(len(md.DOMAINS_5)) if j != di]
            spec = mass_c3[di, dl_i] - mass_c3[other, dl_i].mean(dim=0)
            top_eids = torch.topk(spec, k=top_n).indices.tolist()
            m_dom = dom_ids == di
            rand_eids = me.matched_random_expert_subset(
                top_eids, idx_fit[m_dom, dl_i], slots_fit[m_dom, dl_i],
                n_experts=n_experts, seed=seed * 100 + dl_i * 7 + di,
            )
            out[f"{dom_name}_top"][dl_i] = top_eids
            out[f"{dom_name}_rand"][dl_i] = rand_eids

        # Global learned eid_bias top-N
        eid_top = torch.topk(mean_eid[dl_i], k=top_n).indices.tolist()
        eid_rand = me.matched_random_expert_subset(
            eid_top, idx_fit[:, dl_i], slots_fit[:, dl_i],
            n_experts=n_experts, seed=seed * 100 + dl_i * 7 + 99,
        )
        out["eid_top"][dl_i] = eid_top
        out["eid_rand"][dl_i] = eid_rand
    return out


def _mask_dict(eids_by_d: dict[int, list[int]], n_experts: int, dev: torch.device) -> dict[int, torch.Tensor]:
    out = {}
    for dl_i, eids in eids_by_d.items():
        b = torch.zeros(n_experts, dtype=torch.bool, device=dev)
        b[torch.tensor(eids, dtype=torch.long, device=dev)] = True
        out[dl_i] = b
    return out


def stage_train(cfg: PilotConfig, out_dir: Path, plan: dict, r_layers: list[int], d_layers: list[int],
                dev: torch.device, args) -> None:
    t_all = time.time()
    print(f"[train] Loading reader_all.pt (slicing hub layers {r_layers}) + expert_slots6.pt...", flush=True)
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    d_model = int(MR["d"])
    sl = MR["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    fit_sl = slice(0, n_fit)
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)
    y_fit = {l: MR["all"]["layers"][l]["x"][fit_sl].clone() for l in r_layers}
    y_val = {l: MR["all"]["layers"][l]["x"][val_sl].clone() for l in r_layers}
    del MR
    gc.collect()

    ES = torch.load(out_dir / "expert_slots6.pt", map_location="cpu", weights_only=False)
    assert list(ES["d_layers"]) == d_layers
    n_experts, top_k, d_donor = int(ES["n_experts"]), int(ES["top_k"]), int(ES["d"])
    D_L = len(d_layers)
    slots_all = ES["slots"]      # [30000, D_L, 8, 2048] bf16
    top_w_all = ES["top_w"]      # [30000, D_L, 8] fp32
    idx_all = ES["idx"]          # [30000, D_L, 8] int16
    moe_sum_all = ES["moe_sum"]  # [30000, D_L, 2048] bf16
    recon_err = float(ES.get("recon_rel_err", -1.0))
    del ES
    gc.collect()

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

    # 1) Balanced 5-domain WP4 ridges strictly on fit/val: Qwen moe_sum_d -> Nemotron hub x[l]
    t_r = time.time()
    Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
    ridge_stats = {}
    for di, dl in enumerate(d_layers):
        aff_l, st_l = md.fit_mid_ridge_balanced(
            moe_sum_all[fit_sl, di].to(dev, torch.float32), y_fit, dom_fit,
            moe_sum_all[val_sl, di].to(dev, torch.float32), y_val, dom_val,
        )
        for l in r_layers:
            Wb[l].append(aff_l[l][0].to(torch.bfloat16))
            bb[l].append(aff_l[l][1].to(torch.bfloat16))
        ridge_stats[f"Q{dl}"] = {str(l): round(st_l[l]["macro_val_r2"], 4) for l in r_layers}
        print(f"  [ridge Q{dl} -> hub x] macro val R2: {ridge_stats[f'Q{dl}']}", flush=True)
    W_eff = {l: torch.stack(Wb[l], dim=0).to(dev) for l in r_layers}
    b_eff = {l: torch.stack(bb[l], dim=0).to(dev) for l in r_layers}
    print(f"[ridge] Fitted 5x6 balanced WP4 ridges in {time.time() - t_r:.1f}s", flush=True)

    # 2) Fit unsupervised k-means(5) routing clusters STRICTLY on fit (ZERO domain labels!)
    centroids = me.fit_routing_kmeans(idx_all[fit_sl], n_experts=n_experts, n_clusters=5, seed=0, iters=30)
    cl_fit = me.assign_routing_clusters(idx_all[fit_sl], centroids, n_experts=n_experts)
    cl_val = me.assign_routing_clusters(idx_all[val_sl], centroids, n_experts=n_experts)
    cl_seal = me.assign_routing_clusters(idx_all[seal_sl], centroids, n_experts=n_experts)
    cl_diag_fit = _cluster_domain_table(cl_fit, dom_fit, 5)
    cl_diag_seal = _cluster_domain_table(cl_seal, dom_seal, 5)
    print(f"[kmeans(5) fit-only] purity fit={cl_diag_fit['purity']:.3f} | sealed_v2={cl_diag_seal['purity']:.3f}", flush=True)

    # 3) Fit-only per-domain mean slots for exact dommean control across ALL 7 arms!
    dom_to_i = {d: i for i, d in enumerate(md.DOMAINS_5)}
    dm_slots_list, dm_cl_list = [], []
    for d in md.DOMAINS_5:
        m_d = [i for i, x in enumerate(dom_fit) if x == d]
        mu_d = moe_sum_all[fit_sl][m_d].float().mean(0)  # [D_L, D_donor]
        # Repeat mu_d across all k slots so ANY simplex weight vector recovers exact mu_d!
        dm_slots_list.append(mu_d[:, None, :].expand(D_L, top_k, d_donor).to(torch.bfloat16))
        # Mode cluster on fit for this domain
        c_mode = int(torch.bincount(cl_fit[m_d], minlength=5).argmax().item())
        dm_cl_list.append(c_mode)
    dm_slots = torch.stack(dm_slots_list, dim=0).contiguous()  # [5, D_L, k, D_donor]
    dm_tw = torch.full((5, D_L, top_k), 1.0 / top_k, dtype=torch.float32)
    dm_idx = torch.zeros((5, D_L, top_k), dtype=torch.int16)
    dm_cl = torch.tensor(dm_cl_list, dtype=torch.long)
    seal_dom_idx = torch.tensor([dom_to_i[d] for d in dom_seal], dtype=torch.long)

    # Balanced val_track subset (30 windows/domain = 150 windows = 900 pos)
    va_track_idx = []
    for d in md.DOMAINS_5:
        va_track_idx.extend([i for i, r in enumerate(val_wins) if r["domain"] == d][:30])
    va_track_wins = [val_wins[i] for i in va_track_idx]
    va_win_offsets, o = [], 0
    for r in val_wins:
        va_win_offsets.append((o, o + len(r["samples"])))
        o += len(r["samples"])
    va_samp_idx = torch.tensor([j for wi in va_track_idx for j in range(*va_win_offsets[wi])], dtype=torch.long)
    va_track_doms = [r["domain"] for r in va_track_wins for _ in r["samples"]]

    # Slice projectors (free moe_sum_all and y_val before loading 30B Nemotron!)
    slots_fit, tw_fit, idx_fit = slots_all[fit_sl].contiguous(), top_w_all[fit_sl].contiguous(), idx_all[fit_sl].contiguous()
    slots_va = slots_all[val_sl][va_samp_idx].contiguous()
    tw_va = top_w_all[val_sl][va_samp_idx].contiguous()
    idx_va = idx_all[val_sl][va_samp_idx].contiguous()
    cl_va_tr = cl_val[va_samp_idx].contiguous()
    slots_seal = slots_all[seal_sl].contiguous()
    tw_seal = top_w_all[seal_sl].contiguous()
    idx_seal = idx_all[seal_sl].contiguous()
    del slots_all, top_w_all, idx_all, moe_sum_all, y_val
    gc.collect()

    p_fit = me.ExpertBatchProjector(slots_fit, tw_fit, idx_fit, W_eff, b_eff, cluster_id=cl_fit)
    p_va = me.ExpertBatchProjector(slots_va, tw_va, idx_va, W_eff, b_eff, cluster_id=cl_va_tr)
    p_seal_ok = me.ExpertBatchProjector(slots_seal, tw_seal, idx_seal, W_eff, b_eff, cluster_id=cl_seal)
    p_seal_dm = me.ExpertBatchProjector(dm_slots, dm_tw, dm_idx, W_eff, b_eff, cluster_id=dm_cl, index_map=seal_dom_idx)
    p_seal_wr = me.ExpertBatchProjector(slots_seal, tw_seal, idx_seal, W_eff, b_eff, cluster_id=cl_seal, index_map=seal_wt)

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, "n"))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, vr)
    va_rows, va_pos, va_tgts = _window_inputs(va_track_wins, vr)
    seal_rows, seal_pos, seal_tgts = _window_inputs(seal_wins, vr)

    print("[train] Loading frozen Nemotron-30B reader (n)...", flush=True)
    stack = HFStack(load_quantized(cfg.models["n"], dev))
    pad_r = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"])))

    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    arm_names = [a for a, _ in ARM_SPECS]
    seal_nats: dict[str, list[torch.Tensor]] = {a: [] for a in arm_names}
    seal_dm: dict[str, list[torch.Tensor]] = {a: [] for a in arm_names}
    seal_wr_nats: dict[str, list[torch.Tensor]] = {a: [] for a in arm_names}
    seal_open: dict[str, list[float]] = {a: [] for a in arm_names}
    seal_base = None

    # Causal hiding accumulators across all 3 seeds (both C3_id_aware & C0_native!)
    hide_keys = ["zh_top", "zh_rand", "maths_top", "maths_rand", "eid_top", "eid_rand"]
    hide_nats: dict[str, list[torch.Tensor]] = {
        f"{arm}_{hk}": [] for arm in ("C3_id_aware", "C0_native") for hk in hide_keys
    }
    spec_sets_by_seed: dict[str, list[set[int]]] = {k: [] for k in ("zh_top", "maths_top", "eid_top")}
    train_hists = {}
    all_seed_ckpts: dict[str, dict[str, dict[str, torch.Tensor]]] = {}

    bw_s = _auto_bw(seal_wins, max_samples=100)

    for sd in seeds:
        print(f"\n========== MULTI-DOMAIN PER-EXPERT ROUTING (seed={sd}, {args.steps} steps, 7 arms) ==========", flush=True)
        torch.manual_seed(sd)
        routers = {}
        for aname, mode in ARM_SPECS:
            rtr = me.MultiDomainExpertRouter(
                r_layers, d_model, d_donor, D_L, n_experts=n_experts,
                mode=mode, d_exp_proj=args.d_exp_proj, d_proj=args.d_proj,
                dropout=args.dropout, null_bias_init=args.null_bias_init, n_clusters=5,
            )
            rtr.set_x_rms(y_fit)
            routers[aname] = rtr

        hist = me.train_expert_routers(
            stack, routers,
            fit_rows, fit_pos, fit_tgts, p_fit,
            va_rows, va_pos, va_tgts, p_va,
            r_layers, pad_r,
            steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=10,
            lr=args.lr, geom_lr_mult=args.geom_lr_mult, weight_decay=args.weight_decay,
            warmup=min(25, args.steps // 5), val_every=args.val_every, seed=sd,
            p_wrong=args.p_wrong, tr_domains=fit_win_doms, va_domains=va_track_doms,
        )
        train_hists[str(sd)] = hist

        # Evaluate all 7 arms (real, dommean, wrong) on sealed_v2
        rm, pm = {}, {}
        for aname in arm_names:
            for suf, pr in (("", p_seal_ok), ("_dm", p_seal_dm), ("_wr", p_seal_wr)):
                rm[f"{aname}{suf}"] = routers[aname]
                pm[f"{aname}{suf}"] = pr
        sn, sw = me.eval_expert_routers(
            stack, rm, seal_rows, seal_pos, seal_tgts, r_layers, pm, pad_r,
            batch_windows=bw_s, cond_batch=7,
        )
        if seal_base is None:
            seal_base = sn["base"]
        for aname in arm_names:
            seal_nats[aname].append(sn[aname])
            seal_dm[aname].append(sn[f"{aname}_dm"])
            seal_wr_nats[aname].append(sn[f"{aname}_wr"])
            seal_open[aname].append(sum(1.0 - float(sw[aname][l][:, 0].mean()) for l in r_layers))

        # Quick seed print on sealed_v2
        parts = [f"{a}={float((sn[a] - sn['base']).mean()) / LN2:+.4f}" for a in arm_names]
        print(f"  [sealed_v2 seed {sd}] " + " | ".join(parts), flush=True)

        # Causal Expert Hiding & Cross-Domain Double-Dissociation (fit-selected specialists!)
        specs_sd = _select_fit_specialists(
            routers["C3_id_aware"], y_fit, slots_fit, tw_fit, idx_fit, dom_fit,
            r_layers, n_experts, top_n=args.hide_top_n, dev=dev, seed=sd,
        )
        for sk in ("zh_top", "maths_top", "eid_top"):
            # Track layer-tagged expert IDs across all 6 donor layers for 3-seed Jaccard
            spec_sets_by_seed[sk].append({dl_i * 1000 + e for dl_i, es in specs_sd[sk].items() for e in es})

        hm_rm, hm_pm, hm_masks = {}, {}, {}
        for arm in ("C3_id_aware", "C0_native"):
            for hk in hide_keys:
                ck = f"{arm}_{hk}"
                hm_rm[ck] = routers[arm]
                hm_pm[ck] = p_seal_ok
                hm_masks[ck] = _mask_dict(specs_sd[hk], n_experts, dev)
        hn, _ = me.eval_expert_routers(
            stack, hm_rm, seal_rows, seal_pos, seal_tgts, r_layers, hm_pm, pad_r,
            hide_masks=hm_masks, batch_windows=bw_s, cond_batch=6,
        )
        for ck in hm_rm:
            hide_nats[ck].append(hn[ck])
        all_seed_ckpts[str(sd)] = {
            a: {k: v.detach().cpu() for k, v in routers[a].state_dict().items()}
            for a in arm_names
        }

    # --- Summarize ALL 3-seed + document paired bootstrap results on sealed_v2 ---
    base_list = [seal_base] * len(seeds)
    dom_idx = {d: [i for i, x in enumerate(dom_seal) if x == d] for d in md.DOMAINS_5}
    dom_srcs = {d: [seal_srcs[i] for i in dom_idx[d]] for d in md.DOMAINS_5}

    print(f"\n================ LEAP B: MULTI-DOMAIN PER-EXPERT ROUTING (sealed_v2, seeds={seeds}) ================", flush=True)
    arms_out = {}
    for a in arm_names:
        c_b = _seed_doc_ci(seal_nats[a], base_list, seal_srcs)
        c_d = _seed_doc_ci(seal_nats[a], seal_dm[a], seal_srcs)
        c_w = _seed_doc_ci(seal_wr_nats[a], base_list, seal_cl)
        per_dom = {}
        for d in md.DOMAINS_5:
            ix = dom_idx[d]
            per_dom[d] = {
                "ok-base": _seed_doc_ci([t[ix] for t in seal_nats[a]], [t[ix] for t in base_list], dom_srcs[d]),
                "ok-dommean": _seed_doc_ci([t[ix] for t in seal_nats[a]], [t[ix] for t in seal_dm[a]], dom_srcs[d]),
            }
        arms_out[a] = {
            "ok-base": c_b, "ok-dommean": c_d, "wr-base": c_w,
            "open_sum": round(sum(seal_open[a]) / len(seeds), 4),
            "per_domain": per_dom,
        }
        print(
            f"  {a:18s} | -base={c_b['diff']:+.4f} [{c_b['lo']:+.4f},{c_b['hi']:+.4f}] "
            f"| -dommean={c_d['diff']:+.4f} [{c_d['lo']:+.4f},{c_d['hi']:+.4f}] "
            f"| wr-base={c_w['diff']:+.4f} | open={arms_out[a]['open_sum']:.2f}",
            flush=True,
        )

    contrast_pairs = [
        ("C0_native", "C1_uniform"),
        ("C2_content_only", "C0_native"),
        ("C3_id_aware", "C0_native"),
        ("C3_id_aware", "C1_uniform"),
        ("C3_id_aware", "C2_content_only"),
        ("C3_id_aware", "C4_cluster_ctrl"),
        ("C3_id_aware", "C5_shuf_id_train"),
        ("C3_id_no_native", "C1_uniform"),
        ("C3_id_no_native", "C0_native"),
        ("C4_cluster_ctrl", "C0_native"),
    ]
    contrasts_out = {}
    print("\n--- Pre-Registered Head-to-Head Contrasts (sealed_v2, negative = A better than B) ---", flush=True)
    for a, b in contrast_pairs:
        ci_all = _seed_doc_ci(seal_nats[a], seal_nats[b], seal_srcs)
        by_d = {}
        for d in md.DOMAINS_5:
            ix = dom_idx[d]
            by_d[d] = _seed_doc_ci([t[ix] for t in seal_nats[a]], [t[ix] for t in seal_nats[b]], dom_srcs[d])
        contrasts_out[f"{a}_minus_{b}"] = {"all": ci_all, "per_domain": by_d}
        dstr = " ".join(f"{d}={by_d[d]['diff']:+.4f}" for d in md.DOMAINS_5)
        print(f"  {a:16s} - {b:16s}: {ci_all['diff']:+.4f} [{ci_all['lo']:+.4f},{ci_all['hi']:+.4f}] | {dstr}", flush=True)

    # --- Causal Expert Hiding & Cross-Domain Double-Dissociation ---
    print(f"\n--- Causal Expert Hiding & Cross-Domain Double-Dissociation (top-{args.hide_top_n} vs freq+norm-matched rand-{args.hide_top_n}) ---", flush=True)
    hiding_out = {
        "top_n_per_layer": args.hide_top_n,
        "jaccard_3seed": {sk: round(_jaccard_mean(spec_sets_by_seed[sk]), 4) for sk in spec_sets_by_seed},
        "effects": {},
    }
    print(f"  3-seed specialist Jaccard: {hiding_out['jaccard_3seed']}", flush=True)
    for arm in ("C3_id_aware", "C0_native"):
        arm_h = {}
        # Positive delta = hiding HURTS CE (higher loss when hidden!)
        for test_name, top_k_name, rand_k_name, eval_doms in (
            ("zh_spec_on_zh", "zh_top", "zh_rand", ["zh"]),
            ("zh_spec_on_maths", "zh_top", "zh_rand", ["maths"]),
            ("maths_spec_on_maths", "maths_top", "maths_rand", ["maths"]),
            ("maths_spec_on_zh", "maths_top", "maths_rand", ["zh"]),
            ("eid_top_on_all", "eid_top", "eid_rand", list(md.DOMAINS_5)),
        ):
            ix = [i for i, d in enumerate(dom_seal) if d in eval_doms]
            srcs_e = [seal_srcs[i] for i in ix]
            c_top_vs_ok = _seed_doc_ci([t[ix] for t in hide_nats[f"{arm}_{top_k_name}"]], [t[ix] for t in seal_nats[arm]], srcs_e)
            c_rnd_vs_ok = _seed_doc_ci([t[ix] for t in hide_nats[f"{arm}_{rand_k_name}"]], [t[ix] for t in seal_nats[arm]], srcs_e)
            c_top_vs_rnd = _seed_doc_ci([t[ix] for t in hide_nats[f"{arm}_{top_k_name}"]], [t[ix] for t in hide_nats[f"{arm}_{rand_k_name}"]], srcs_e)
            arm_h[test_name] = {
                "hide_top_minus_unhidden": c_top_vs_ok,
                "hide_rand_minus_unhidden": c_rnd_vs_ok,
                "hide_top_minus_hide_rand": c_top_vs_rnd,
            }
            print(
                f"  [{arm:11s}] {test_name:20s}: Δhide_top={c_top_vs_ok['diff']:+.4f} | "
                f"Δhide_rand={c_rnd_vs_ok['diff']:+.4f} | "
                f"(top-rand)={c_top_vs_rnd['diff']:+.4f} [{c_top_vs_rnd['lo']:+.4f},{c_top_vs_rnd['hi']:+.4f}]",
                flush=True,
            )
        hiding_out["effects"][arm] = arm_h

    summary = {
        "reader": "n", "donor": "q",
        "reader_layers": r_layers, "donor_layers": d_layers,
        "n_experts": n_experts, "top_k": top_k,
        "seeds": seeds,
        "recon_rel_err": recon_err,
        "train_args": {
            "steps": args.steps, "batch_windows": args.batch_windows, "lr": args.lr,
            "geom_lr_mult": args.geom_lr_mult, "weight_decay": args.weight_decay,
            "d_proj": args.d_proj, "d_exp_proj": args.d_exp_proj, "dropout": args.dropout,
            "null_bias_init": args.null_bias_init, "p_wrong": args.p_wrong,
            "hide_top_n": args.hide_top_n,
        },
        "ridge_macro_val_r2": ridge_stats,
        "kmeans5_fit_only": {"fit": cl_diag_fit, "sealed_v2": cl_diag_seal},
        "train_hists": train_hists,
        "sealed_v2": {
            "base_bits": float((seal_base / LN2).mean()),
            "arms": arms_out,
            "contrasts": contrasts_out,
        },
        "causal_hiding": hiding_out,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (out_dir / "multi_expert_summary.json").write_text(json.dumps(summary, indent=2))
    torch.save({
        "base": seal_base.cpu(),
        "arms": {a: torch.stack(seal_nats[a], dim=0).cpu() for a in arm_names},
        "dommean": {a: torch.stack(seal_dm[a], dim=0).cpu() for a in arm_names},
        "wrong": {a: torch.stack(seal_wr_nats[a], dim=0).cpu() for a in arm_names},
        "hide": {k: torch.stack(v, dim=0).cpu() for k, v in hide_nats.items()},
        "dom_seal": dom_seal,
        "seal_srcs": seal_srcs,
    }, out_dir / "multi_expert_nats.pt")
    torch.save({
        "reader_layers": r_layers, "donor_layers": d_layers, "d_model": d_model,
        "d_donor": d_donor, "n_experts": n_experts, "top_k": top_k,
        "arm_specs": ARM_SPECS, "train_args": summary["train_args"],
        "centroids": centroids.cpu(),
        "routers_by_seed": all_seed_ckpts,
    }, out_dir / "multi_expert_all_seeds_ckpt.pt")
    print(f"\n[done] Saved multi_expert_summary.json + nats + ckpts in {out_dir} ({time.time() - t_all:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Leap B: Multi-domain per-expert routing & causal double-dissociation")
    ap.add_argument("config")
    ap.add_argument("--stage", choices=["collect", "train", "all"], default="all")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-windows", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--geom-lr-mult", type=float, default=8.0)
    ap.add_argument("--weight-decay", type=float, default=0.08)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--d-proj", type=int, default=16)
    ap.add_argument("--d-exp-proj", type=int, default=24)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--null-bias-init", type=float, default=3.2)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--hide-top-n", type=int, default=16)
    args = ap.parse_args()

    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / f"multidomain_{args.tag}_nq"
    plan = json.loads((out_dir / "plan.json").read_text())
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stage in ("collect", "all"):
        stage_collect(cfg, out_dir, plan, D_LAYERS_DEFAULT, dev)
    if args.stage in ("train", "all"):
        stage_train(cfg, out_dir, plan, R_LAYERS_DEFAULT, D_LAYERS_DEFAULT, dev, args)


if __name__ == "__main__":
    main()
