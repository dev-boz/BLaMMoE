"""Stage 2 — Differentiable 256-Way Byte-PoE Complementarity Router Training (Round-3 Leap A).

Trains TWO matched 23-layer routed-only MoE routers side-by-side on ``multidomain_v2_nq``
(3 seeds ``0, 1, 2``, 500 steps, domain-balanced batches, domain-macro Byte-PoE val early-stopping)
directly minimizing exact 256-way Byte-PoE cross-entropy against frozen ``Q_solo`` using the
frozen Stage-1b ``SoloPoE_gate`` ``(alpha_t, beta_t, w_lin_t)``:

1. ``poe_real``: reads Qwen3-30B's 9 routed-only ``moe_cum`` depths (with cross-domain ``p_wrong=0.15``).
2. ``poe_const`` (Claude's mandatory Stage-2 null!): identical 23-layer router trained under the
   EXACT same Byte-PoE loss with fit-only per-domain constant ``H_dommean`` (zero live Q signal!).

Pre-registered primary contrasts on ``sealed_v2`` (3-seed + doc paired bootstrap CIs, exact aligned bytes):
- ``poe_real − poe_const`` (proves genuine live-partner complementarity vs static N-adapter bias!)
- ``poe_real − SoloPoE_gate`` (beats capacity-matched dynamic Solo-PoE?)
- ``poe_real − LateFusion_matched`` (beats Claude's matched-input late output fusion?)
- ``poe_real − Stage1b_fused_gate`` (beats CE-trained internal fusion?)
- ``poe_real − poe_real_dommean`` & ``poe_real_wrong − SoloPoE_gate`` (wrong-donor safety!)
- Also reports solo ``N_poe_real`` vs ``N_solo`` bpb AND JS-divergence between ``N_poe_real`` and
  ``Q_solo`` vs Stage-1b ``N_fused_ce`` and ``Q_solo`` (de-correlation / complementarity diagnostic!).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_poe_stage2.py configs/pilot_qn.yaml --variant vgru_vertical --seeds 0,1,2 --steps 500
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
    latent_controller as lc,
    midrouter,
    multidomain as md,
    poe_synergy as ps,
    probe,
    vocab_bridge as vb,
)
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)


@torch.no_grad()
def _precompute_frozen_gate_params(
    gate_entry: dict,
    log_p_n_solo: torch.Tensor,
    log_p_q: torch.Tensor,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute frozen per-position ``(alpha_t, beta_t, w_lin_t)`` from Stage-1b ``SoloPoE_gate``."""
    head = ps.BytePoEGateHead(in_dim=10, hidden=64, dropout=0.15, scalar_only=False)
    head.load_state_dict(gate_entry["state"])
    head.to(dev).eval()
    mu = gate_entry["feat_mu"].to(dev)
    sd = gate_entry["feat_sd"].to(dev)

    N = len(log_p_n_solo)
    al_l, be_l, wl_l = [], [], []
    for s in range(0, N, 2048):
        ln = log_p_n_solo[s:s + 2048].to(dev, torch.float32)
        lq = log_p_q[s:s + 2048].to(dev, torch.float32)
        ft = (ps.pair_byte_features(ln, lq) - mu) / sd
        al, be, wl = head.params_for(ft)
        al_l.append(al.cpu())
        be_l.append(be.cpu())
        wl_l.append(wl.cpu())
    return torch.cat(al_l, dim=0), torch.cat(be_l, dim=0), torch.cat(wl_l, dim=0)


def _make_router(arch: str, r_layers: list[int], d_model: int, n_slots: int, ta: dict) -> torch.nn.Module:
    if arch in ("vgru_vertical", "vgru_reset"):
        return lc.VerticalGRURouter(
            r_layers, d_model, n_slots=n_slots,
            geom_only=False, d_proj=ta["d_proj"], dropout=ta["dropout"],
            null_bias_init=ta["null_bias_init"], extra_gate_dim=0,
            d_ctrl=ta.get("d_ctrl", 24), d_layer_emb=ta.get("d_layer_emb", 16),
            reset_state=(arch == "vgru_reset"),
        )
    return midrouter.MultiLayerMidRouter(
        r_layers, d_model, n_slots=n_slots,
        geom_only=False, d_proj=ta["d_proj"], dropout=ta["dropout"],
        null_bias_init=ta["null_bias_init"], extra_gate_dim=0,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Leap A Stage 2: Differentiable Byte-PoE Complementarity Training")
    ap.add_argument("config")
    ap.add_argument("--variant", default="vgru_vertical")
    ap.add_argument("--arch", choices=["vgru_vertical", "vgru_reset", "indep"], default="vgru_vertical")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-windows", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--geom-lr-mult", type=float, default=8.0)
    ap.add_argument("--weight-decay", type=float, default=0.08)
    ap.add_argument("--val-every", type=int, default=50)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--solo-reg", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / "multidomain_v2_nq"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    # Load Stage 1b artifacts + v2 metadata
    cache_p = out_dir / f"poe_byte_cache_{args.variant}.pt"
    gate_p = out_dir / f"solo_poe_gate_{args.variant}.pt"
    s1b_nats_p = out_dir / f"poe_stage1b_nats_{args.variant}.pt"
    ridge_p = out_dir / "ridges_moe_cum.pt"
    ckpt_v2 = torch.load(out_dir / "multidomain_all_seeds_ckpt.pt", map_location="cpu", weights_only=False)
    r_layers = list(ckpt_v2["reader_layers"])
    d_layers = list(ckpt_v2["donor_layers"])
    d_model = int(ckpt_v2["d_model"])
    ta = ckpt_v2["train_args"]

    print(f"[stage2] Loading cached byte distributions ({cache_p}) + frozen SoloPoE_gate ({gate_p})...", flush=True)
    C = torch.load(cache_p, map_location="cpu", weights_only=False)
    G = torch.load(gate_p, map_location="cpu", weights_only=False)
    S1B = torch.load(s1b_nats_p, map_location="cpu", weights_only=False) if s1b_nats_p.exists() else None
    RC = torch.load(ridge_p, map_location="cpu", weights_only=False)
    W_eff = {l: t.to(dev) for l, t in RC["W_eff"].items()}
    b_eff = {l: t.to(dev) for l, t in RC["b_eff"].items()}
    del RC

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
    dom_seal = [r["domain"] for r in seal_wins for _ in r["samples"]]
    fit_win_doms = [r["domain"] for r in fit_wins]
    seal_srcs_all = [r["source"] for r in seal_wins for _ in r["samples"]]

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

    # Load donor moe_cum (100% routed-only) + fit-only dommean + sealed wrong map
    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    H_all = _stack_family_raw(MD["all"], d_layers, "moe_cum")
    del MD
    dom_mu_h = {
        d: H_all[fit_sl][[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16)
        for d in md.DOMAINS_5
    }
    dom_all = C["dom_all"]
    H_dommean_all = torch.cat([dom_mu_h[d] for d in dom_all], dim=0).contiguous()

    # Exact within-sealed cross-source wrong-donor map (same seed=7 as Stage 1b!)
    seal_wlist = [r["window"] for r in seal_wins for _ in r["samples"]]
    seal_wr, seal_cl_all = probe.pair_partner(seal_wlist, {r["window"]: r["source"] for r in seal_wins}, seed=7)
    seal_wt = torch.tensor(seal_wr, dtype=torch.long)

    # Fit x_rms per layer from reader_all.pt (then immediately free reader_all.pt!)
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    x_fit_by_l = {l: MR["all"]["layers"][l]["x"][fit_sl].clone() for l in r_layers}
    del MR
    gc.collect()

    p_fit_real = midrouter.SlotProjector(H_all[fit_sl].contiguous(), W_eff, b_eff)
    p_fit_const = midrouter.SlotProjector(H_dommean_all[fit_sl].contiguous(), W_eff, b_eff)
    p_va_real = midrouter.SlotProjector(H_all[val_sl][va_samp_idx].contiguous(), W_eff, b_eff)
    p_va_const = midrouter.SlotProjector(H_dommean_all[val_sl][va_samp_idx].contiguous(), W_eff, b_eff)
    p_seal_real = midrouter.SlotProjector(H_all[seal_sl].contiguous(), W_eff, b_eff)
    p_seal_const = midrouter.SlotProjector(H_dommean_all[seal_sl].contiguous(), W_eff, b_eff)
    p_seal_wr = midrouter.SlotProjector(H_all[seal_sl].contiguous(), W_eff, b_eff, index_map=seal_wt)
    del H_all, H_dommean_all
    gc.collect()

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, "n"))
    fit_rows, fit_pos, _ = _window_inputs(fit_wins, vr)
    va_rows, va_pos, _ = _window_inputs(va_track_wins, vr)
    seal_rows, seal_pos, _ = _window_inputs(seal_wins, vr)

    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_n = pad_id(tok_n)
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_n)
    eos_n = {int(tok_n.eos_token_id)} if tok_n.eos_token_id is not None else set()
    bproj_n = ps.ByteBucketProjector(spell_n, eos_ids=eos_n)

    print(f"[stage2] Loading frozen Nemotron-30B reader (n) for {len(seeds)}-seed PoE complementarity training ({args.arch}, {args.steps} steps)...", flush=True)
    stack = HFStack(load_quantized(cfg.models["n"], dev))

    vm_seal = C["valid_pos"][seal_sl].bool()
    idx_seal = torch.nonzero(vm_seal, as_tuple=False).squeeze(-1)
    dom_seal_v = [dom_seal[i] for i in idx_seal.tolist()]
    seal_srcs_v = [seal_srcs_all[i] for i in idx_seal.tolist()]
    seal_cl_v = [seal_cl_all[i] for i in idx_seal.tolist()]

    lq_seal_v = C["log_p_q"][seal_sl][idx_seal]
    ln_solo_seal_v = C["log_p_n_solo"][seal_sl][idx_seal]

    poe_keys = ["solo_gate", "poe_real", "poe_const", "poe_real_dm", "poe_real_wr"]
    poe_nats_s: dict[str, list[torch.Tensor]] = {k: [] for k in poe_keys}
    poe50_nats_s: dict[str, list[torch.Tensor]] = {k: [] for k in ["solo_poe50", "poe_real", "poe_const"]}
    solo_nats_s: dict[str, list[torch.Tensor]] = {k: [] for k in ["n_solo", "poe_real", "poe_const", "poe_real_wr"]}
    open_s: dict[str, list[float]] = {"poe_real": [], "poe_const": []}
    js_diag: dict[str, list[float]] = {"n_solo_vs_q": [], "stage1b_ce_vs_q": [], "poe_real_vs_q": [], "poe_const_vs_q": []}
    train_hists = {}
    all_seed_ckpts = {}

    bw_s = _auto_bw(seal_wins, max_samples=100)

    for sd in seeds:
        print(f"\n========== STAGE 2 BYTE-POE COMPLEMENTARITY (arch={args.arch}, seed={sd}, {args.steps} steps) ==========", flush=True)
        # Precompute frozen per-position (alpha_t, beta_t, w_lin_t) from seed-matched Stage-1b SoloPoE_gate!
        al_all, be_all, wl_all = _precompute_frozen_gate_params(
            G["gates_by_seed"][str(sd)], C["log_p_n_solo"], C["log_p_q"], dev
        )
        tr_pack = {
            "log_p_q": C["log_p_q"][fit_sl], "alpha": al_all[fit_sl], "beta": be_all[fit_sl],
            "w_lin": wl_all[fit_sl], "b_tgt": C["b_tgt"][fit_sl], "valid_pos": C["valid_pos"][fit_sl],
        }
        va_pack = {
            "log_p_q": C["log_p_q"][val_sl][va_samp_idx], "alpha": al_all[val_sl][va_samp_idx],
            "beta": be_all[val_sl][va_samp_idx], "w_lin": wl_all[val_sl][va_samp_idx],
            "b_tgt": C["b_tgt"][val_sl][va_samp_idx], "valid_pos": C["valid_pos"][val_sl][va_samp_idx],
        }
        se_pack = {
            "log_p_q": C["log_p_q"][seal_sl], "alpha": al_all[seal_sl], "beta": be_all[seal_sl],
            "w_lin": wl_all[seal_sl], "b_tgt": C["b_tgt"][seal_sl], "valid_pos": C["valid_pos"][seal_sl],
        }

        torch.manual_seed(sd)
        r_real = _make_router(args.arch, r_layers, d_model, len(d_layers), ta)
        r_const = _make_router(args.arch, r_layers, d_model, len(d_layers), ta)
        r_real.set_x_rms(x_fit_by_l)
        r_const.set_x_rms(x_fit_by_l)
        # Guarantee identical initial weights between poe_real and poe_const!
        r_const.load_state_dict(r_real.state_dict())

        routers = {"poe_real": r_real, "poe_const": r_const}
        hist = ps.train_poe_routers(
            stack, routers,
            fit_rows, fit_pos, {"poe_real": p_fit_real, "poe_const": p_fit_const}, tr_pack,
            va_rows, va_pos, {"poe_real": p_va_real, "poe_const": p_va_const}, va_pack,
            r_layers, bproj_n, pad_n,
            steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=10,
            lr=args.lr, geom_lr_mult=args.geom_lr_mult, weight_decay=args.weight_decay,
            warmup=min(30, args.steps // 5), val_every=args.val_every, seed=sd,
            p_wrong={"poe_real": args.p_wrong, "poe_const": 0.0},
            solo_reg=args.solo_reg, tr_domains=fit_win_doms, va_domains=va_track_doms,
        )
        train_hists[str(sd)] = hist

        # Evaluate on sealed_v2 (real, const, real_dommean, real_wrong)
        ev_r = {
            "poe_real": r_real,
            "poe_const": r_const,
            "poe_real_dm": r_real,
            "poe_real_wr": r_real,
        }
        ev_p = {
            "poe_real": p_seal_real,
            "poe_const": p_seal_const,
            "poe_real_dm": p_seal_const,
            "poe_real_wr": p_seal_wr,
        }
        ev_se = ps.eval_poe_routers(
            stack, ev_r, seal_rows, seal_pos, r_layers, ev_p, bproj_n,
            se_pack["log_p_q"], se_pack["alpha"], se_pack["beta"], se_pack["w_lin"], se_pack["b_tgt"],
            pad_n, batch_windows=bw_s, cond_batch=4, return_logp=True,
        )
        for k in poe_keys:
            poe_nats_s[k].append(ev_se["poe_nats"][k][idx_seal])
        for k in ("solo_poe50", "poe_real", "poe_const"):
            poe50_nats_s[k].append(ev_se["poe50_nats"][k][idx_seal])
        for k in ("n_solo", "poe_real", "poe_const", "poe_real_wr"):
            solo_nats_s[k].append(ev_se["solo_byte_nats"][k][idx_seal])
        for k in ("poe_real", "poe_const"):
            open_s[k].append(sum(1.0 - float(ev_se["weights"][k][l][:, 0].mean()) for l in r_layers))

        # Complementarity diagnostic: mean JS divergence (bits) between N variants and Q_solo on sealed_v2!
        js_diag["n_solo_vs_q"].append(float(ps.pair_byte_features(ln_solo_seal_v, lq_seal_v)[:, 6].mean()))
        js_diag["poe_real_vs_q"].append(float(ps.pair_byte_features(ev_se["log_p_n"]["poe_real"][idx_seal], lq_seal_v)[:, 6].mean()))
        js_diag["poe_const_vs_q"].append(float(ps.pair_byte_features(ev_se["log_p_n"]["poe_const"][idx_seal], lq_seal_v)[:, 6].mean()))
        if sd in C["log_p_n_fused"]:
            ln_ce_v = C["log_p_n_fused"][sd][seal_sl][idx_seal]
            js_diag["stage1b_ce_vs_q"].append(float(ps.pair_byte_features(ln_ce_v, lq_seal_v)[:, 6].mean()))

        d_rc = float((poe_nats_s["poe_real"][-1] - poe_nats_s["poe_const"][-1]).mean()) / LN2
        d_rg = float((poe_nats_s["poe_real"][-1] - poe_nats_s["solo_gate"][-1]).mean()) / LN2
        d_solo = float((solo_nats_s["poe_real"][-1] - solo_nats_s["n_solo"][-1]).mean()) / LN2
        print(
            f"  [sealed_v2 seed {sd}] poe_real-poe_const={d_rc:+.5f} | poe_real-SoloGate={d_rg:+.5f} | "
            f"solo(poe_real-N_solo)={d_solo:+.5f} bpb",
            flush=True,
        )
        all_seed_ckpts[str(sd)] = {
            k: {pn: pv.detach().cpu() for pn, pv in routers[k].state_dict().items()}
            for k in ("poe_real", "poe_const")
        }

    # --- Summarize 3-seed + doc paired bootstrap CIs on sealed_v2 ---
    arms: dict[str, torch.Tensor] = {
        f"poe_{k}" if k != "solo_gate" else "solo_gate": torch.stack(poe_nats_s[k], dim=0)
        for k in poe_keys
    }
    arms["poe50_solo"] = torch.stack(poe50_nats_s["solo_poe50"], dim=0)
    arms["poe50_real"] = torch.stack(poe50_nats_s["poe_real"], dim=0)
    arms["poe50_const"] = torch.stack(poe50_nats_s["poe_const"], dim=0)
    arms["solo_n_base"] = torch.stack(solo_nats_s["n_solo"], dim=0)
    arms["solo_n_poe_real"] = torch.stack(solo_nats_s["poe_real"], dim=0)
    arms["solo_n_poe_const"] = torch.stack(solo_nats_s["poe_const"], dim=0)
    arms["solo_n_poe_real_wr"] = torch.stack(solo_nats_s["poe_real_wr"], dim=0)

    # Pull Stage-1b LateFusion_matched & Stage-1b fused_gate if exact seed/index match!
    if S1B is not None and list(S1B["seeds"]) == seeds and S1B["arms"]["solo_gate"].shape == arms["solo_gate"].shape:
        arms["s1b_late_fusion"] = S1B["arms"]["late_fusion_matched"]
        arms["s1b_fused_gate"] = S1B["arms"]["fused_gate"]
        arms["s1b_n_fused_solo"] = S1B["arms"]["n_fused"]
        # Sanity check exact parity between Stage 1b solo_gate and Stage 2 solo_gate!
        max_gate_diff = float((arms["solo_gate"] - S1B["arms"]["solo_gate"]).abs().max())
        print(f"\n[parity check] max |Stage2 solo_gate - Stage1b solo_gate| = {max_gate_diff:.6f} nats", flush=True)

    contrasts = [
        ("PRIMARY_poe_real_minus_poe_const", "poe_poe_real", "poe_poe_const", seal_srcs_v),
        ("PRIMARY_poe_real_minus_solo_gate", "poe_poe_real", "solo_gate", seal_srcs_v),
        ("poe_const_minus_solo_gate", "poe_poe_const", "solo_gate", seal_srcs_v),
        ("PRIMARY_poe_real_minus_real_dm", "poe_poe_real", "poe_poe_real_dm", seal_srcs_v),
        ("SAFETY_poe_real_wr_minus_solo_gate", "poe_poe_real_wr", "solo_gate", seal_cl_v),
        ("poe50_real_minus_poe50_const", "poe50_real", "poe50_const", seal_srcs_v),
        ("poe50_real_minus_poe50_solo", "poe50_real", "poe50_solo", seal_srcs_v),
        ("SOLO_n_poe_real_minus_n_base", "solo_n_poe_real", "solo_n_base", seal_srcs_v),
        ("SOLO_n_poe_const_minus_n_base", "solo_n_poe_const", "solo_n_base", seal_srcs_v),
        ("SOLO_n_poe_real_minus_poe_const", "solo_n_poe_real", "solo_n_poe_const", seal_srcs_v),
    ]
    if "s1b_late_fusion" in arms:
        contrasts.extend([
            ("PRIMARY_poe_real_minus_late_fusion", "poe_poe_real", "s1b_late_fusion", seal_srcs_v),
            ("PRIMARY_poe_real_minus_s1b_fused_gate", "poe_poe_real", "s1b_fused_gate", seal_srcs_v),
            ("poe_const_minus_late_fusion", "poe_poe_const", "s1b_late_fusion", seal_srcs_v),
        ])

    summary = {
        "variant": args.variant, "arch": args.arch, "seeds": seeds,
        "steps": args.steps, "p_wrong": args.p_wrong, "solo_reg": args.solo_reg,
        "n_aligned_sealed": len(idx_seal),
        "open_sum": {k: round(sum(v) / len(v), 4) for k, v in open_s.items()},
        "js_vs_q_bits": {k: round(sum(v) / len(v), 5) for k, v in js_diag.items() if v},
        "sealed_bpb": {k: round(float((v / LN2).mean()), 5) for k, v in arms.items()},
        "pooled_contrasts": {},
        "per_domain_contrasts": {},
        "train_hists": train_hists,
        "elapsed_s": round(time.time() - t0, 1),
    }

    print(f"\n==================== STAGE 2 SEALED_V2 SUMMARY ({args.arch}, n={len(idx_seal)} aligned bytes, 3 seeds) ====================", flush=True)
    for k, v in summary["sealed_bpb"].items():
        print(f"  {k:24s}: {v:.5f} bits/byte", flush=True)
    print(f"  open_sum={summary['open_sum']} | JS(N, Q) bits={summary['js_vs_q_bits']}", flush=True)
    print("\n--- PAIRED 3-SEED+DOC CONTRASTS ON SEALED_V2 (bits/byte) ---", flush=True)
    for cname, a, b, grps in contrasts:
        ci = probe.seed_doc_bootstrap(arms[a], arms[b], grps)
        summary["pooled_contrasts"][cname] = ci
        ps_s = [round(x, 5) for x in ci["per_seed"]]
        print(f"  {cname:40s}: {ci['diff']:+.5f} [{ci['lo']:+.5f},{ci['hi']:+.5f}] seeds={ps_s}", flush=True)

    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(dom_seal_v) if x == d]
        srcs_d = [seal_srcs_v[i] for i in ix]
        cl_d = [seal_cl_v[i] for i in ix]
        d_out = {
            "n": len(ix),
            "bpb": {k: round(float((v[:, ix] / LN2).mean()), 5) for k, v in arms.items()},
            "contrasts": {},
        }
        for cname, a, b, grps in contrasts:
            g_d = cl_d if grps is seal_cl_v else srcs_d
            d_out["contrasts"][cname] = probe.seed_doc_bootstrap(arms[a][:, ix], arms[b][:, ix], g_d)
        summary["per_domain_contrasts"][d] = d_out

    tag_s = f"{args.arch}_sr{args.solo_reg:g}" if args.solo_reg > 0 else args.arch
    out_p = out_dir / f"poe_stage2_{tag_s}.json"
    out_p.write_text(json.dumps(summary, indent=2))
    torch.save({"arms": {k: v.cpu() for k, v in arms.items()}, "seeds": seeds, "dom_seal": dom_seal_v}, out_dir / f"poe_stage2_nats_{tag_s}.pt")
    torch.save({
        "arch": args.arch, "reader_layers": r_layers, "donor_layers": d_layers,
        "d_model": d_model, "train_args": ta, "routers_by_seed": all_seed_ckpts,
    }, out_dir / f"poe_stage2_ckpt_{tag_s}.pt")
    print(f"\nSTAGE 2 COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
