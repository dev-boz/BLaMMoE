"""Stage 2b — End-to-End Additive Low-Rank Cross-Model Translator + 5-Fold CV LateFusion (Round-4 C2+C3).

Directly answers the Round-4 Claude Opus + Codex audit ("settle channel vs information on 30B"):
1. **Fixes C3 (5-fold source-disjoint cross-fitted `LateFusion_cv`):** computes strictly out-of-sample
   `fit` WP4 ridge predictions via 5 source-disjoint folds so `LateFusionByteHead` sees identically
   distributed Qwen features on `fit`, `val`, and `sealed_v2`.
2. **Fixes C2 (Additive Low-Rank Operator with ZERO MSE Ridge Bottleneck):** replaces the convex MSE-ridge
   blend `x + sum w_k (p_k - x)` with purely additive `x_l' = x_l + g_l(x_l) * U_l(GELU(V_l(u_l)))`
   (rank 64, zero-init `U_l`, `g_init ~= 0.18`) over raw fit-standardized 9-depth Qwen routed-only
   `moe_cum` states across 8 Nemotron mid/late MoE layers `[20, 24, 29, 34, 38, 43, 47, 51]`.
3. **Fixes C2 optimization & val noise:** uses `batch_windows=16` (~94 aligned bytes/step), `lr=1e-3`,
   and early-stops on **ALL 4,420 exact aligned `val` positions** (zero 900-token val spikes!).
4. **Fixes C1 parity & C5 naming:** scores live `solo_gate`, `add_poe_real`, conservative domain-labeled
   `add_poe_const`, `add_poe_real_dm`, and `add_poe_real_wr` in identical batches.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_poe_stage2b.py configs/pilot_qn.yaml --seeds 0,1,2 --steps 400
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
from blammoe.pilot import (
    multidomain as md,
    poe_synergy as ps,
    probe,
    vocab_bridge as vb,
)
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_poe_stage2 import _precompute_frozen_gate_params
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)
R_LAYERS_2B = [20, 24, 29, 34, 38, 43, 47, 51]


def _run_cv_late_fusion(
    C: dict,
    G: dict,
    H_all: torch.Tensor,      # [30000, K, 2048]
    y_last_all: torch.Tensor, # [30000, 2688] Nemotron L51 hidden state
    fit_wins: list[dict],
    dom_fit_all: list[str],
    dom_val_all: list[str],
    dom_seal_all: list[str],
    seeds: list[int],
    dev: torch.device,
) -> dict:
    """Build 5-fold source-disjoint cross-fitted WP4 ridge predictions on `fit` and train
    regularized `LateFusionByteHead` (Claude C3 fix)."""
    t0 = time.time()
    sl = C["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    fit_sl = slice(0, n_fit)
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)
    K = H_all.shape[1]
    D_r = y_last_all.shape[-1]

    # Assign fit sources into 5 stratified folds by domain
    src_to_fold: dict[str, int] = {}
    for d in md.DOMAINS_5:
        srcs_d = sorted({r["source"] for r in fit_wins if r["domain"] == d})
        for si, src in enumerate(srcs_d):
            src_to_fold[src] = si % 5
    fold_of_pos = torch.tensor(
        [src_to_fold[r["source"]] for r in fit_wins for _ in r["samples"]], dtype=torch.long
    )

    # 5-fold out-of-sample fit predictions + full-fit val/sealed predictions
    q_fit_cv = torch.empty((n_fit, K, D_r), dtype=torch.bfloat16)
    q_val_oos = torch.empty((n_val, K, D_r), dtype=torch.bfloat16)
    q_seal_oos = torch.empty((n_seal, K, D_r), dtype=torch.bfloat16)

    yf_all = y_last_all[fit_sl]
    yv_all = y_last_all[val_sl]
    with torch.no_grad():
        for ki in range(K):
            Xk_fit = H_all[fit_sl, ki]
            Xk_val = H_all[val_sl, ki]
            Xk_seal = H_all[seal_sl, ki]
            aff_full, _ = md.fit_mid_ridge_balanced(
                Xk_fit.to(dev, torch.float32), {51: yf_all}, dom_fit_all,
                Xk_val.to(dev, torch.float32), {51: yv_all}, dom_val_all,
            )
            Wf, bf = aff_full[51][0].to(dev, torch.float32), aff_full[51][1].to(dev, torch.float32)
            q_val_oos[:, ki] = (Xk_val.to(dev, torch.float32) @ Wf + bf).to(torch.bfloat16).cpu()
            q_seal_oos[:, ki] = (Xk_seal.to(dev, torch.float32) @ Wf + bf).to(torch.bfloat16).cpu()

            for f in range(5):
                m_ho = fold_of_pos == f
                m_tr = ~m_ho
                tr_idx = torch.nonzero(m_tr, as_tuple=False).squeeze(-1)
                ho_idx = torch.nonzero(m_ho, as_tuple=False).squeeze(-1)
                dom_tr = [dom_fit_all[i] for i in tr_idx.tolist()]
                dom_ho = [dom_fit_all[i] for i in ho_idx.tolist()]
                aff_f, _ = md.fit_mid_ridge_balanced(
                    Xk_fit[tr_idx].to(dev, torch.float32), {51: yf_all[tr_idx]}, dom_tr,
                    Xk_fit[ho_idx].to(dev, torch.float32), {51: yf_all[ho_idx]}, dom_ho,
                )
                W_fold, b_fold = aff_f[51][0].to(dev, torch.float32), aff_f[51][1].to(dev, torch.float32)
                q_fit_cv[ho_idx, ki] = (Xk_fit[ho_idx].to(dev, torch.float32) @ W_fold + b_fold).to(torch.bfloat16).cpu()

    print(f"[stage2b CV] Built 5-fold source-disjoint cross-fitted Q preds in {time.time() - t0:.1f}s", flush=True)

    # Filter to aligned positions
    idx_fit = torch.nonzero(C["valid_pos"][fit_sl], as_tuple=False).squeeze(-1)
    idx_val = torch.nonzero(C["valid_pos"][val_sl], as_tuple=False).squeeze(-1)
    idx_seal = torch.nonzero(C["valid_pos"][seal_sl], as_tuple=False).squeeze(-1)

    dom_f = [dom_fit_all[i] for i in idx_fit.tolist()]
    dom_v = [dom_val_all[i] for i in idx_val.tolist()]
    seal_srcs = [C["seal_srcs"][i] for i in idx_seal.tolist()]

    y_f, y_v, y_s = C["b_tgt"][fit_sl][idx_fit], C["b_tgt"][val_sl][idx_val], C["b_tgt"][seal_sl][idx_seal]
    lq_f, lq_v, lq_s = C["log_p_q"][fit_sl][idx_fit], C["log_p_q"][val_sl][idx_val], C["log_p_q"][seal_sl][idx_seal]
    ln_f, ln_v, ln_s = C["log_p_n_solo"][fit_sl][idx_fit], C["log_p_n_solo"][val_sl][idx_val], C["log_p_n_solo"][seal_sl][idx_seal]
    hn_f, hn_v, hn_s = C["h_n_final"][fit_sl][idx_fit], C["h_n_final"][val_sl][idx_val], C["h_n_final"][seal_sl][idx_seal]
    qp_f, qp_v, qp_s = q_fit_cv[idx_fit], q_val_oos[idx_val], q_seal_oos[idx_seal]

    ff_raw = ps.pair_byte_features(ln_f, lq_f)
    fv_raw = ps.pair_byte_features(ln_v, lq_v)
    fs_raw = ps.pair_byte_features(ln_s, lq_s)
    _, _, [ff, fv, fs] = md.standardize_extra(ff_raw, fv_raw, fs_raw)

    lf_nats_s, sg_nats_s = [], []
    val_logs = {}
    for sd in seeds:
        g_ent = G["gates_by_seed"][str(sd)]
        # Regularized LateFusion_cv (d_bottleneck=32, dropout=0.3, weight_decay=0.15, lr=1e-3)
        lf = ps.LateFusionByteHead(D_r, K, feat_dim=10, d_bottleneck=32, dropout=0.30)
        lf.gate_head.load_state_dict(g_ent["state"])
        data = {
            "fit": (ln_f, lq_f, ff, hn_f, qp_f),
            "val": (ln_v, lq_v, fv, hn_v, qp_v),
            "seal": (ln_s, lq_s, fs, hn_s, qp_s),
        }
        def _fwd(sp, idx, d):
            a, b, c, h, q = data[sp]
            return lf(a[idx].to(d), b[idx].to(d), c[idx].to(d), h[idx].to(d), q[idx].to(d))
        st = ps.train_byte_head(
            lf, _fwd, y_f, y_v, dom_f, dom_v,
            steps=400, batch_size=256, lr=1e-3, weight_decay=0.15, val_every=25, seed=sd, device=dev,
        )
        val_logs[str(sd)] = st
        with torch.no_grad():
            lf.eval()
            logp_lf = lf(ln_s.to(dev), lq_s.to(dev), fs.to(dev), hn_s.to(dev), qp_s.to(dev)).cpu()
            lf_nats_s.append(F.nll_loss(logp_lf, y_s, reduction="none"))
            sg = ps.BytePoEGateHead(in_dim=10, hidden=64, dropout=0.15).to(dev).eval()
            sg.load_state_dict(g_ent["state"])
            logp_sg = sg(ln_s.to(dev), lq_s.to(dev), fs.to(dev)).cpu()
            sg_nats_s.append(F.nll_loss(logp_sg, y_s, reduction="none"))
        print(f"  [LateFusion_cv seed {sd}] best_step={st['best_step']} val={st['best_val_bpb']:.5f} | seal={float(lf_nats_s[-1].mean()/LN2):.5f} (SoloGate={float(sg_nats_s[-1].mean()/LN2):.5f})", flush=True)

    lf_t = torch.stack(lf_nats_s, dim=0)
    sg_t = torch.stack(sg_nats_s, dim=0)
    ci = probe.seed_doc_bootstrap(lf_t, sg_t, seal_srcs)
    print(f"[LateFusion_cv] sealed_v2={float((lf_t/LN2).mean()):.5f} vs SoloGate={float((sg_t/LN2).mean()):.5f} | diff={ci['diff']:+.5f} [{ci['lo']:+.5f},{ci['hi']:+.5f}]", flush=True)
    return {
        "late_fusion_cv_bpb": round(float((lf_t / LN2).mean()), 5),
        "solo_gate_cached_bpb": round(float((sg_t / LN2).mean()), 5),
        "late_fusion_cv_minus_solo_gate": ci,
        "val_logs": val_logs,
        "nats_tensor": lf_t,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2b: End-to-End Additive Low-Rank PoE Translator + 5-Fold CV LateFusion")
    ap.add_argument("config")
    ap.add_argument("--variant", default="vgru_vertical")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-windows", type=int, default=16)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / "multidomain_v2_nq"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    C = torch.load(out_dir / f"poe_byte_cache_{args.variant}.pt", map_location="cpu", weights_only=False)
    G = torch.load(out_dir / f"solo_poe_gate_{args.variant}.pt", map_location="cpu", weights_only=False)
    plan = json.loads((out_dir / "plan.json").read_text())
    sl = C["split_lens"]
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
    seal_srcs_all = [r["source"] for r in seal_wins for _ in r["samples"]]

    ckpt_v2 = torch.load(out_dir / "multidomain_all_seeds_ckpt.pt", map_location="cpu", weights_only=False)
    d_layers = list(ckpt_v2["donor_layers"])
    d_model = int(ckpt_v2["d_model"])
    del ckpt_v2

    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    H_raw_all = _stack_family_raw(MD["all"], d_layers, "moe_cum")  # [30000, 9, 2048] bf16
    del MD
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    y_last_all = MR["all"]["layers"][51]["x"].clone()
    del MR
    gc.collect()

    # Part A: 5-fold cross-fitted LateFusion_cv (Claude C3 fix!)
    cv_lf = _run_cv_late_fusion(C, G, H_raw_all, y_last_all, fit_wins, dom_fit, dom_val, dom_seal, seeds, dev)
    del y_last_all
    gc.collect()

    # Standardize raw Qwen moe_cum strictly on fit (per-slot RMS + zero mean) so additive low-rank V_l is well-conditioned!
    h_fit_f = H_raw_all[fit_sl].float()
    h_mu = h_fit_f.mean(dim=0, keepdim=True)  # [1, K, D_d]
    h_rms = h_fit_f.sub(h_mu).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)  # [1, K, 1]
    H_norm_all = ((H_raw_all.float() - h_mu) / h_rms).to(torch.bfloat16).contiguous()
    del H_raw_all, h_fit_f

    # Conservative domain-labeled fit-only constant donor null (`add_poe_const`)
    dom_mu_n = {
        d: H_norm_all[fit_sl][[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16)
        for d in md.DOMAINS_5
    }
    H_const_all = torch.cat([dom_mu_n[d] for d in C["dom_all"]], dim=0).contiguous()

    seal_wlist = [r["window"] for r in seal_wins for _ in r["samples"]]
    seal_wr, seal_cl_all = probe.pair_partner(seal_wlist, {r["window"]: r["source"] for r in seal_wins}, seed=7)
    seal_wt = torch.tensor(seal_wr, dtype=torch.long)

    H_fit_real, H_fit_const = H_norm_all[fit_sl].contiguous(), H_const_all[fit_sl].contiguous()
    H_val_real, H_val_const = H_norm_all[val_sl].contiguous(), H_const_all[val_sl].contiguous()
    H_seal_real, H_seal_const = H_norm_all[seal_sl].contiguous(), H_const_all[seal_sl].contiguous()
    H_seal_wr = H_seal_real[seal_wt].contiguous()
    d_donor = H_fit_real.shape[-1]
    n_slots = H_fit_real.shape[1]
    del H_norm_all, H_const_all
    gc.collect()

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, "n"))
    fit_rows, fit_pos, _ = _window_inputs(fit_wins, vr)
    val_rows, val_pos, _ = _window_inputs(val_wins, vr)
    seal_rows, seal_pos, _ = _window_inputs(seal_wins, vr)

    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_n = pad_id(tok_n)
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_n)
    eos_n = {int(tok_n.eos_token_id)} if tok_n.eos_token_id is not None else set()
    bproj_n = ps.ByteBucketProjector(spell_n, eos_ids=eos_n)

    print(f"\n[stage2b] Loading frozen Nemotron-30B reader (n) for additive low-rank PoE (layers={R_LAYERS_2B}, rank={args.rank}, full val=4420, {args.steps} steps)...", flush=True)
    stack = HFStack(load_quantized(cfg.models["n"], dev))

    idx_seal = torch.nonzero(C["valid_pos"][seal_sl], as_tuple=False).squeeze(-1)
    dom_seal_v = [dom_seal[i] for i in idx_seal.tolist()]
    seal_srcs_v = [seal_srcs_all[i] for i in idx_seal.tolist()]
    seal_cl_v = [seal_cl_all[i] for i in idx_seal.tolist()]
    lq_seal_v = C["log_p_q"][seal_sl][idx_seal]

    poe_keys = ["solo_gate", "add_poe_real", "add_poe_const", "add_poe_real_dm", "add_poe_real_wr"]
    poe_nats_s: dict[str, list[torch.Tensor]] = {k: [] for k in poe_keys}
    solo_nats_s: dict[str, list[torch.Tensor]] = {k: [] for k in ["n_solo", "add_poe_real", "add_poe_const", "add_poe_real_wr"]}
    gate_s: dict[str, list[float]] = {"add_poe_real": [], "add_poe_const": []}
    js_diag: dict[str, list[float]] = {"add_poe_real_vs_q": [], "add_poe_const_vs_q": []}
    train_hists = {}
    all_seed_ckpts = {}

    bw_s = _auto_bw(seal_wins, max_samples=100)
    bw_v = _auto_bw(val_wins, max_samples=100)

    for sd in seeds:
        print(f"\n========== STAGE 2b ADDITIVE LOW-RANK PoE (seed={sd}, rank={args.rank}, {args.steps} steps) ==========", flush=True)
        al_all, be_all, wl_all = _precompute_frozen_gate_params(
            G["gates_by_seed"][str(sd)], C["log_p_n_solo"], C["log_p_q"], dev
        )
        tr_pack = {
            "log_p_q": C["log_p_q"][fit_sl], "alpha": al_all[fit_sl], "beta": be_all[fit_sl],
            "w_lin": wl_all[fit_sl], "b_tgt": C["b_tgt"][fit_sl], "valid_pos": C["valid_pos"][fit_sl],
        }
        va_pack = {
            "log_p_q": C["log_p_q"][val_sl], "alpha": al_all[val_sl], "beta": be_all[val_sl],
            "w_lin": wl_all[val_sl], "b_tgt": C["b_tgt"][val_sl], "valid_pos": C["valid_pos"][val_sl],
        }
        se_pack = {
            "log_p_q": C["log_p_q"][seal_sl], "alpha": al_all[seal_sl], "beta": be_all[seal_sl],
            "w_lin": wl_all[seal_sl], "b_tgt": C["b_tgt"][seal_sl], "valid_pos": C["valid_pos"][seal_sl],
        }

        torch.manual_seed(sd)
        r_real = ps.AdditiveLowRankPoERouter(R_LAYERS_2B, d_model, d_donor, n_slots, rank=args.rank, dropout=0.15)
        r_const = ps.AdditiveLowRankPoERouter(R_LAYERS_2B, d_model, d_donor, n_slots, rank=args.rank, dropout=0.15)
        r_const.load_state_dict(r_real.state_dict())

        routers = {"add_poe_real": r_real, "add_poe_const": r_const}
        hist = ps.train_additive_poe_routers(
            stack, routers,
            fit_rows, fit_pos, {"add_poe_real": H_fit_real, "add_poe_const": H_fit_const}, tr_pack,
            val_rows, val_pos, {"add_poe_real": H_val_real, "add_poe_const": H_val_const}, va_pack,
            R_LAYERS_2B, bproj_n, pad_n,
            steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=bw_v,
            lr=args.lr, weight_decay=args.weight_decay, warmup=min(30, args.steps // 5),
            val_every=args.val_every, seed=sd,
            p_wrong={"add_poe_real": args.p_wrong, "add_poe_const": 0.0},
            tr_domains=fit_win_doms, va_domains=dom_val,
        )
        train_hists[str(sd)] = hist

        ev_r = {
            "add_poe_real": r_real, "add_poe_const": r_const,
            "add_poe_real_dm": r_real, "add_poe_real_wr": r_real,
        }
        ev_d = {
            "add_poe_real": H_seal_real, "add_poe_const": H_seal_const,
            "add_poe_real_dm": H_seal_const, "add_poe_real_wr": H_seal_wr,
        }
        ev_se = ps.eval_additive_poe_routers(
            stack, ev_r, seal_rows, seal_pos, R_LAYERS_2B, ev_d, bproj_n, se_pack,
            pad_n, batch_windows=bw_s, cond_batch=4, return_logp=True,
        )
        for k in poe_keys:
            poe_nats_s[k].append(ev_se["poe_nats"][k][idx_seal])
        for k in ("n_solo", "add_poe_real", "add_poe_const", "add_poe_real_wr"):
            solo_nats_s[k].append(ev_se["solo_byte_nats"][k][idx_seal])
        for k in ("add_poe_real", "add_poe_const"):
            gate_s[k].append(sum(float(ev_se["gates"][k][l].mean()) for l in R_LAYERS_2B) / len(R_LAYERS_2B))
            js_diag[f"{k}_vs_q"].append(float(ps.pair_byte_features(ev_se["log_p_n"][k][idx_seal], lq_seal_v)[:, 6].mean()))

        d_rc = float((poe_nats_s["add_poe_real"][-1] - poe_nats_s["add_poe_const"][-1]).mean()) / LN2
        d_rg = float((poe_nats_s["add_poe_real"][-1] - poe_nats_s["solo_gate"][-1]).mean()) / LN2
        d_so = float((solo_nats_s["add_poe_real"][-1] - solo_nats_s["n_solo"][-1]).mean()) / LN2
        print(f"  [sealed_v2 seed {sd}] real-const={d_rc:+.5f} | real-SoloGate={d_rg:+.5f} | solo(real-base)={d_so:+.5f}", flush=True)
        all_seed_ckpts[str(sd)] = {
            k: {pn: pv.detach().cpu() for pn, pv in routers[k].state_dict().items()}
            for k in ("add_poe_real", "add_poe_const")
        }

    arms = {k: torch.stack(poe_nats_s[k], dim=0) for k in poe_keys}
    arms["solo_n_base"] = torch.stack(solo_nats_s["n_solo"], dim=0)
    arms["solo_n_add_real"] = torch.stack(solo_nats_s["add_poe_real"], dim=0)
    arms["solo_n_add_const"] = torch.stack(solo_nats_s["add_poe_const"], dim=0)
    arms["solo_n_add_wr"] = torch.stack(solo_nats_s["add_poe_real_wr"], dim=0)

    contrasts = [
        ("PRIMARY_add_real_minus_add_const", "add_poe_real", "add_poe_const", seal_srcs_v),
        ("PRIMARY_add_real_minus_solo_gate", "add_poe_real", "solo_gate", seal_srcs_v),
        ("add_const_minus_solo_gate", "add_poe_const", "solo_gate", seal_srcs_v),
        ("PRIMARY_add_real_minus_real_dm", "add_poe_real", "add_poe_real_dm", seal_srcs_v),
        ("SAFETY_add_real_wr_minus_solo_gate", "add_poe_real_wr", "solo_gate", seal_cl_v),
        ("SOLO_add_real_minus_n_base", "solo_n_add_real", "solo_n_base", seal_srcs_v),
        ("SOLO_add_real_minus_add_const", "solo_n_add_real", "solo_n_add_const", seal_srcs_v),
    ]

    summary = {
        "layers": R_LAYERS_2B, "rank": args.rank, "seeds": seeds, "steps": args.steps,
        "batch_windows": args.batch_windows, "lr": args.lr, "p_wrong": args.p_wrong,
        "late_fusion_cv": {k: v for k, v in cv_lf.items() if k != "nats_tensor"},
        "mean_gate": {k: round(sum(v) / len(v), 4) for k, v in gate_s.items()},
        "js_vs_q_bits": {k: round(sum(v) / len(v), 5) for k, v in js_diag.items()},
        "sealed_bpb": {k: round(float((v / LN2).mean()), 5) for k, v in arms.items()},
        "pooled_contrasts": {},
        "per_domain_contrasts": {},
        "train_hists": train_hists,
        "elapsed_s": round(time.time() - t0, 1),
    }

    print(f"\n==================== STAGE 2b ADDITIVE LOW-RANK SEALED_V2 (n={len(idx_seal)} aligned first-bytes, 3 seeds) ====================", flush=True)
    for k, v in summary["sealed_bpb"].items():
        print(f"  {k:22s}: {v:.5f} bits/byte", flush=True)
    print(f"  mean_gate={summary['mean_gate']} | JS(N, Q)={summary['js_vs_q_bits']}", flush=True)
    print("\n--- PAIRED 3-SEED+DOC CONTRASTS ON SEALED_V2 (identical live batches, bits/byte) ---", flush=True)
    for cname, a, b, grps in contrasts:
        ci = probe.seed_doc_bootstrap(arms[a], arms[b], grps)
        summary["pooled_contrasts"][cname] = ci
        print(f"  {cname:38s}: {ci['diff']:+.5f} [{ci['lo']:+.5f},{ci['hi']:+.5f}] seeds={[round(x, 5) for x in ci['per_seed']]}", flush=True)

    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(dom_seal_v) if x == d]
        srcs_d = [seal_srcs_v[i] for i in ix]
        cl_d = [seal_cl_v[i] for i in ix]
        d_out = {"n": len(ix), "bpb": {k: round(float((v[:, ix] / LN2).mean()), 5) for k, v in arms.items()}, "contrasts": {}}
        for cname, a, b, grps in contrasts:
            g_d = cl_d if grps is seal_cl_v else srcs_d
            d_out["contrasts"][cname] = probe.seed_doc_bootstrap(arms[a][:, ix], arms[b][:, ix], g_d)
        summary["per_domain_contrasts"][d] = d_out

    out_p = out_dir / "poe_stage2b_add_lr.json"
    out_p.write_text(json.dumps(summary, indent=2))
    torch.save({"arms": {k: v.cpu() for k, v in arms.items()}, "late_fusion_cv": cv_lf["nats_tensor"].cpu()}, out_dir / "poe_stage2b_add_lr_nats.pt")
    torch.save({"layers": R_LAYERS_2B, "rank": args.rank, "h_mu": h_mu.cpu(), "h_rms": h_rms.cpu(), "routers_by_seed": all_seed_ckpts}, out_dir / "poe_stage2b_add_lr_ckpt.pt")
    print(f"\nSTAGE 2b COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
