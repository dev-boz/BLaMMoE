"""Rung 2: Direct Cross-Model Expert Dispatch (``blammoe/pilot/xcall.py``).

Extracts ONLY Qwen3-30B's frozen 4-bit MoE blocks at ``Q_L35`` and ``Q_L47`` (~0.7 GB VRAM —
NO Qwen 48-layer backbone runs at all!) and bolts them directly onto frozen Nemotron-30B at
``L24`` and ``L38`` via learned ``CrossModelExpertBridge`` translators.

Reuses ``all_layers/reader_all23.pt`` and ``all_layers/donor_all9.pt`` (which already caches
Qwen's normalized ``pre_moe_in`` at L35/L47). Trains 4 models simultaneously end-to-end through
Qwen's frozen 4-bit experts + Nemotron's frozen upper layers:
  1. ``xcall_native``:     Nemotron -> W_in -> Qwen native router + 128 frozen 4-bit experts -> W_out -> Nemotron
  2. ``xcall_learned``:    Nemotron -> W_in -> Learned cross-model expert router + Qwen 128 experts -> W_out -> Nemotron
  3. ``reader_only_silu``: Matched trainable-param control (F.silu(u_hat), ZERO Qwen experts)
  4. ``reader_only_lin``:  Matched linear control (u_hat, ZERO Qwen experts)

Evaluates on untouched ``virgin_test`` (360 NEW sources) and ``std_eval`` (64 sources) against
``base``, ``reader_only_*``, ``shuffled_experts`` (derangement of Qwen's 128 experts),
``constant_u`` (mean input to Qwen experts), and ``oracle_qwen_ids`` (routing headroom), plus
definitive cross-tokenizer partner-shift evaluation (``shift.py``).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_xcall.py configs/pilot_qn.yaml probe_nq_zh2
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
from blammoe.models.moe_record import RecordingMoE
from blammoe.models.quant import Packed4
from blammoe.pilot import midprobe, probe, shift, xcall
from blammoe.pilot import vocab_bridge as vb
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import _auto_bw, _split_train_sources, _window_inputs
from scripts.pilot_midrouter import _ci
from scripts.pilot_midrouter_shift import _partner_eval_ruler
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits
from scripts.pilot_probe_bridge import known_bytes

LN2 = math.log(2.0)


@torch.no_grad()
def _run_donor_moe_batched(moe: RecordingMoE, u: torch.Tensor, dev: torch.device, batch: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``u`` [N, d_d] through frozen ``moe`` (native router + 4-bit grouped experts),
    returning ``(y_q [N, d_d] fp32 CPU, top_idx [N, k] int16 CPU)``."""
    ys, idxs = [], []
    wd = moe.gate.weight.dtype
    for s in range(0, len(u), batch):
        ub = u[s:s + batch].to(device=dev, dtype=wd)
        logits = F.linear(ub, moe.gate.weight).float()
        probs = F.softmax(logits, dim=-1)
        top_w, idx = probs.topk(moe.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        slots_y = moe._experts_grouped(ub, idx)
        yb = (slots_y.float() * top_w.unsqueeze(-1)).sum(dim=1)
        ys.append(yb.cpu())
        idxs.append(idx.to(torch.int16).cpu())
    return torch.cat(ys), torch.cat(idxs)


def _topk_overlap(pred_idx: torch.Tensor, true_idx: torch.Tensor) -> float:
    """Mean fraction of predicted top-k expert IDs present in Qwen's true backbone top-k IDs."""
    # [N, k, 1] == [N, 1, k]
    hits = (pred_idx.unsqueeze(2) == true_idx.unsqueeze(1)).any(dim=2).float()
    return float(hits.mean())


def main() -> int:
    ap = argparse.ArgumentParser(description="Rung-2 direct cross-model expert dispatch (Nemotron -> Qwen 4-bit experts -> Nemotron).")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--pairs", default="24:35,38:47", help="Comma-separated reader_layer:donor_layer pairs")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-windows", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=40)
    ap.add_argument("--val-windows-track", type=int, default=120)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--gate-lr-mult", type=float, default=6.0)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    all_dir = out / "all_layers"
    xc_dir = out / "xcall"
    xc_dir.mkdir(parents=True, exist_ok=True)
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)

    pair_list = [(int(a), int(b)) for a, b in (p.split(":") for p in args.pairs.split(",") if p.strip())]
    r_layers = [rl for rl, _ in pair_list]
    d_layers = [dl for _, dl in pair_list]

    MR = torch.load(all_dir / "reader_all23.pt", map_location="cpu", weights_only=False)
    MD = torch.load(all_dir / "donor_all9.pt", map_location="cpu", weights_only=False)
    assert MR["stamp"]["plan_hash"] == P["hash"] and MD["stamp"]["plan_hash"] == P["hash"]
    for dl in d_layers:
        assert "pre_moe_in" in MD["train"]["layers"][dl], f"donor layer {dl} missing pre_moe_in in donor_all9.pt"

    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i, vir_i = ssp["fit"], ssp["val"], ssp["virgin"]
    fit_wins = [tr_wins[i] for i in wsp["fit"]]
    val_wins = [tr_wins[i] for i in wsp["val"]]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]
    n_va_tr = min(args.val_windows_track, len(val_wins))
    va_tr_wins = val_wins[:n_va_tr]

    sp = splits(cfg, spec)
    tr_vr = load_views(views_path(sp["train"][0], spec.reader))
    ev_vr = load_views(views_path(sp["eval"][0], spec.reader))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, tr_vr)
    va_tr_rows, va_tr_pos, va_tr_tgts = _window_inputs(va_tr_wins, tr_vr)
    vir_rows, vir_pos, vir_tgts = _window_inputs(vir_wins, tr_vr)
    ev_rows, ev_pos, ev_tgts = _window_inputs(ev_wins, ev_vr)
    vir_srcs = [r["source"] for r in vir_wins for _ in r["samples"]]
    ev_srcs = [r["source"] for r in ev_wins for _ in r["samples"]]

    # 1) Extract ONLY Qwen's target 4-bit MoE blocks (~0.35 GB each!) and free the rest of Qwen
    print(f"[xcall] Extracting ONLY Qwen 4-bit MoE blocks {d_layers} (no Qwen backbone will run!)...", flush=True)
    q_lm = load_quantized(cfg.models[spec.donor], torch.device("cpu"))
    q_stack = HFStack(q_lm)
    q_moes: dict[int, RecordingMoE] = {}
    for dl in d_layers:
        blk = q_stack.moe[dl]
        for p in blk.parameters():
            p.requires_grad_(False)
        blk.to(dev).eval()
        for k_p, p4 in list(blk.packed.items()):
            blk.packed[k_p] = Packed4(p4.codes.to(dev), p4.scale.to(dev), p4.minv.to(dev), p4.shape, p4.group)
        q_moes[dl] = blk
    n_experts = q_stack.n_experts
    d_donor = q_stack.d_model
    d_reader = MR["d"]
    del q_stack, q_lm
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        print(f"  Extracted {len(q_moes)} Qwen 128-expert 4-bit blocks ({torch.cuda.memory_allocated(dev) / 1e9:.2f} GB VRAM)",
              flush=True)

    # 2) Fit closed-form WP4 ridge warm-starts (W_in0: Nemotron x_l -> Qwen pre_moe_in;
    #    W_out0: Qwen_MoE(u_hat) -> Nemotron x_l) and measure step-0 alignment & routing overlap!
    diag = {}
    warm_xcall: dict[int, tuple] = {}
    warm_silu: dict[int, tuple] = {}
    warm_lin: dict[int, tuple] = {}
    const_u_map: dict[int, torch.Tensor] = {}
    oracle_vir: dict[int, torch.Tensor] = {}
    oracle_ev: dict[int, torch.Tensor] = {}

    for rl, dl in pair_list:
        x_tr = MR["train"]["layers"][rl]["x"].float()
        u_tr = MD["train"]["layers"][dl]["pre_moe_in"].float()
        y_true_tr = MD["train"]["layers"][dl]["moe_sum"].float()
        idx_true_tr = MD["train"]["layers"][dl]["idx"]
        oracle_vir[rl] = idx_true_tr[vir_i].long()
        oracle_ev[rl] = MD["eval"]["layers"][dl]["idx"].long()

        # Fit W_in0: x_l -> u_q
        mod_in, st_in = midprobe.fit_mid_ridge(
            x_tr[fit_i].to(dev), u_tr[fit_i].to(dev), x_tr[val_i].to(dev), u_tr[val_i].to(dev),
            lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
        )
        W_in0, b_in0 = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mod_in.items()})
        u_hat_fit = x_tr[fit_i] @ W_in0 + b_in0
        u_hat_val = x_tr[val_i] @ W_in0 + b_in0
        const_u_map[rl] = u_hat_fit.mean(0, keepdim=True).to(dev)

        # Pass Nemotron's translated u_hat directly through Qwen's REAL frozen 4-bit experts!
        y_hat_fit, idx_hat_fit = _run_donor_moe_batched(q_moes[dl], u_hat_fit, dev)
        y_hat_val, idx_hat_val = _run_donor_moe_batched(q_moes[dl], u_hat_val, dev)
        ov_val = _topk_overlap(idx_hat_val, idx_true_tr[val_i])
        y_cos_val = float(F.cosine_similarity(y_hat_val, y_true_tr[val_i], dim=-1).mean())
        top1_match = float((idx_hat_val[:, 0] == idx_true_tr[val_i, 0]).float().mean())

        # Fit W_out0 for real Qwen experts + matched reader_only controls
        mod_out, st_out = midprobe.fit_mid_ridge(
            y_hat_fit.to(dev), x_tr[fit_i].to(dev), y_hat_val.to(dev), x_tr[val_i].to(dev),
            lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
        )
        W_out0, b_out0 = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mod_out.items()})
        warm_xcall[rl] = (W_in0, b_in0, W_out0, b_out0, x_tr[fit_i])

        mod_silu, st_silu = midprobe.fit_mid_ridge(
            F.silu(u_hat_fit).to(dev), x_tr[fit_i].to(dev), F.silu(u_hat_val).to(dev), x_tr[val_i].to(dev),
            lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
        )
        W_s, b_s = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mod_silu.items()})
        warm_silu[rl] = (W_in0, b_in0, W_s, b_s, x_tr[fit_i])

        mod_lin, st_lin = midprobe.fit_mid_ridge(
            u_hat_fit.to(dev), x_tr[fit_i].to(dev), u_hat_val.to(dev), x_tr[val_i].to(dev),
            lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
        )
        W_l, b_l = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mod_lin.items()})
        warm_lin[rl] = (W_in0, b_in0, W_l, b_l, x_tr[fit_i])

        diag[f"L{rl}_to_Q{dl}"] = {
            "in_val_r2": round(st_in["val_r2"], 4),
            "in_val_cos": round(st_in["val_cos"], 4),
            "native_topk_overlap_vs_true_qwen": round(ov_val, 4),
            "chance_topk_overlap": round(q_moes[dl].top_k / n_experts, 4),
            "native_top1_exact_match": round(top1_match, 4),
            "qmoe_y_hat_cos_vs_true_qwen_moe": round(y_cos_val, 4),
            "out_val_r2_xcall": round(st_out["val_r2"], 4),
            "out_val_r2_silu": round(st_silu["val_r2"], 4),
            "out_val_r2_lin": round(st_lin["val_r2"], 4),
        }
        print(f"  [pair L{rl}->Q{dl}] u_hat R2={st_in['val_r2']:.3f} cos={st_in['val_cos']:.3f} | "
              f"Qwen top-8 routing overlap={ov_val*100:.1f}% (chance {q_moes[dl].top_k/n_experts*100:.1f}%, top1={top1_match*100:.1f}%) | "
              f"y_hat cos vs true Qwen MoE={y_cos_val:.3f}", flush=True)

    resid_norm_vir = MD["train"]["resid_norm"][vir_i].clone()
    resid_norm_ev = MD["eval"]["resid_norm"].clone()
    del MR, MD
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 3) Build 4 models: xcall_native, xcall_learned, reader_only_silu, reader_only_lin
    torch.manual_seed(args.seed)
    models: dict[str, xcall.MultiLayerXCall] = {}
    for name, mode, nonlin, wdict in [
        ("xcall_native", "native", "silu", warm_xcall),
        ("xcall_learned", "learned", "silu", warm_xcall),
        ("reader_only_silu", "reader_only", "silu", warm_silu),
        ("reader_only_lin", "reader_only", "none", warm_lin),
    ]:
        brs = {}
        for rl, dl in pair_list:
            br = xcall.CrossModelExpertBridge(
                d_reader, d_donor, None if mode == "reader_only" else q_moes[dl],
                router_mode=mode, rank_in=args.rank, rank_out=args.rank,
                dropout=args.dropout, gate_bias_init=-2.5, reader_only_nonlin=nonlin,
            )
            br.set_warmstart(*wdict[rl])
            brs[rl] = br
        models[name] = xcall.MultiLayerXCall(brs)
        n_par = sum(p.numel() for p in models[name].parameters())
        print(f"  model {name:18s}: {n_par:,} trainable params (frozen Qwen experts: "
              f"{'YES (2x128 4-bit)' if mode != 'reader_only' else 'NONE'})", flush=True)

    # 4) Load frozen 30B Nemotron once alongside the 0.7 GB Qwen 4-bit MoE blocks
    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    pad = pad_id(AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader])))

    print(f"\n[xcall] Training 4 bridges simultaneously ({args.steps} steps, bw={args.batch_windows}, "
          f"lr={args.lr}, gate_lr_mult={args.gate_lr_mult})...", flush=True)
    hist = xcall.train_xcall(
        stack, models,
        fit_rows, fit_pos, fit_tgts,
        va_tr_rows, va_tr_pos, va_tr_tgts,
        r_layers, pad,
        steps=args.steps, batch_windows=args.batch_windows, val_batch_windows=10,
        lr=args.lr, gate_lr_mult=args.gate_lr_mult, weight_decay=args.weight_decay,
        warmup=min(20, args.steps // 5), val_every=args.val_every, seed=args.seed,
    )

    # 5) Airtight causal evaluation on virgin_test (360 NEW sources) + std_eval (64 sources)
    perms = {rl: xcall.make_derangement(n_experts, seed=100 + rl) for rl in r_layers}
    results = {
        "probe": spec.name,
        "pairs": pair_list,
        "step0_diagnostics": diag,
        "train_args": vars(args),
        "train_hist": hist,
        "splits": {},
    }
    for sp_name, wins_s, rows_s, pos_s, tgts_s, srcs_s, ovr_s in [
        ("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, vir_srcs, oracle_vir),
        ("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, ev_srcs, oracle_ev),
    ]:
        bw = _auto_bw(wins_s, max_samples=140)
        conds = {
            "xcall_native": {"model": models["xcall_native"]},
            "xcall_native_shuf": {"model": models["xcall_native"], "perm": perms},
            "xcall_native_const": {"model": models["xcall_native"], "constant_u": const_u_map},
            "xcall_native_oracle": {"model": models["xcall_native"], "override_idx": ovr_s},
            "xcall_learned": {"model": models["xcall_learned"]},
            "xcall_learned_shuf": {"model": models["xcall_learned"], "perm": perms},
            "xcall_learned_const": {"model": models["xcall_learned"], "constant_u": const_u_map},
            "xcall_learned_oracle": {"model": models["xcall_learned"], "override_idx": ovr_s},
            "reader_only_silu": {"model": models["reader_only_silu"]},
            "reader_only_lin": {"model": models["reader_only_lin"]},
        }
        print(f"\n[xcall eval] {sp_name} ({len(conds)} conds, bw={bw})...", flush=True)
        nats, gates, eids = xcall.eval_xcall(
            stack, conds, rows_s, pos_s, tgts_s, r_layers, pad, batch_windows=bw, cond_batch=6,
        )
        base_n = nats["base"]
        sp_out = {
            "n": len(base_n),
            "n_sources": len(set(srcs_s)),
            "base_bits": float((base_n / LN2).mean()),
            "conds": {},
            "key_contrasts": {},
        }
        print(f"=== RUNG 2 DIRECT EXPERT CALLING: {sp_name} (n={len(base_n)}, base={sp_out['base_bits']:.4f} b/t) ===", flush=True)
        for ck in conds:
            ci_b = _ci(nats[ck], base_n, srcs_s)
            g_str = "/".join(f"{float(gates[ck][rl].mean()):.3f}" for rl in r_layers)
            ov_info = {}
            if eids[ck][r_layers[0]] is not None:
                for rl in r_layers:
                    ov_info[str(rl)] = round(_topk_overlap(eids[ck][rl], ovr_s[rl].to(eids[ck][rl].dtype)), 4)
            sp_out["conds"][ck] = {
                "vs_base": ci_b,
                "mean_gate": {str(rl): round(float(gates[ck][rl].mean()), 4) for rl in r_layers},
                "overlap_vs_true_qwen_ids": ov_info,
            }
            print(f"  {ck:22s}: -base={ci_b['diff']:+.4f} [{ci_b['lo']:+.4f},{ci_b['hi']:+.4f}] | gate={g_str} | ov={ov_info}", flush=True)

        # Key scientific contrasts (does REAL Qwen expert routing beat derangement AND reader-only?)
        for lhs, rhs in [
            ("xcall_native", "xcall_native_shuf"),
            ("xcall_native", "xcall_native_const"),
            ("xcall_native", "reader_only_silu"),
            ("xcall_native", "reader_only_lin"),
            ("xcall_learned", "xcall_learned_shuf"),
            ("xcall_learned", "xcall_learned_const"),
            ("xcall_learned", "reader_only_silu"),
            ("xcall_learned", "reader_only_lin"),
            ("xcall_learned", "xcall_native"),
            ("xcall_learned_oracle", "xcall_learned"),
        ]:
            ci = _ci(nats[lhs], nats[rhs], srcs_s)
            sp_out["key_contrasts"][f"{lhs}_minus_{rhs}"] = ci
            print(f"  CONTRAST {lhs:20s} - {rhs:20s}: {ci['diff']:+.4f} [{ci['lo']:+.4f},{ci['hi']:+.4f}]", flush=True)
        results["splits"][sp_name] = sp_out

    # 6) Definitive partner-shift evaluation for xcall_learned & xcall_native (using reader_only_silu as mean-like baseline + shuf as wrong!)
    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    q_dense = torch.load(Path(cfg.models[spec.donor]) / "dense.pt", map_location="cpu", weights_only=True)
    q_head_w = q_dense["lm_head.weight"]
    n_head_r = json.loads((Path(cfg.models[spec.reader]) / "config.json").read_text())["vocab_size"]
    spell_r = vb.vocab_bytes(tok_r, n_head_r)
    spell_d = vb.vocab_bytes(tok_d, q_head_w.shape[0])
    tr_jl, _, tr_texts, _ = sp["train"]
    ev_jl, _, ev_texts, _ = sp["eval"]
    tr_vd = load_views(views_path(tr_jl, spec.donor))
    ev_vd = load_views(views_path(ev_jl, spec.donor))
    kb_vir = known_bytes(vir_wins, tr_texts, tr_vr, tr_vd, spell_r, spell_d)["fresh"]
    kb_ev = known_bytes(ev_wins, ev_texts, ev_vr, ev_vd, spell_r, spell_d)["fresh"]
    ruler_vir = _partner_eval_ruler(resid_norm_vir, q_head_w, spell_r, spell_d, kb_vir, dev)
    ruler_ev = _partner_eval_ruler(resid_norm_ev, q_head_w, spell_r, spell_d, kb_ev, dev)
    del q_dense, q_head_w
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    min_l = r_layers[0]
    shift_out = {}
    for sp_name, wins_s, rows_s, pos_s, tgts_s, srcs_s, kb_s, ruler_s in [
        ("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, vir_srcs, kb_vir, ruler_vir),
        ("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, ev_srcs, kb_ev, ruler_ev),
    ]:
        top_i_d, top_p_d, p_byte_d, table_s = ruler_s
        accs = {
            vn: shift.ShiftAccumulator(spell_r, spell_d, kb_s, top_i_d, top_p_d, p_byte_d, table_s)
            for vn in ("xcall_native", "xcall_learned")
        }
        nonempty = [(r, ps, ts) for r, ps, ts in zip(rows_s, pos_s, tgts_s, strict=True) if ps]
        bw = _auto_bw(wins_s, max_samples=140)
        with torch.no_grad():
            for s in range(0, len(nonempty), bw):
                chunk = nonempty[s:s + bw]
                rows_b = [c[0] for c in chunk]
                pos_b = [c[1] for c in chunk]
                x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                    stack, rows_b, pos_b, [min_l], min_l + 1, pad
                )
                base_h = x_clean[min_l]
                hb = base_h.unsqueeze(0)
                for li in range(min_l + 1, stack.n_blocks):
                    hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
                l_solo = stack.head(hb[0]).float()
                del hb

                # Controls: reader_only_silu as matched non-Qwen baseline, shuffled Qwen experts as wrong-expert control
                h_ro, _, _ = xcall._propagate_xcall_batch(
                    stack, [models["reader_only_silu"]], base_h, past, win_idx, pos_idx, r_layers
                )
                l_ro = stack.head(h_ro[0]).float()
                del h_ro

                for vn in ("xcall_native", "xcall_learned"):
                    h_cm, _, _ = xcall._propagate_xcall_batch(
                        stack, [models[vn], models[vn]], base_h, past, win_idx, pos_idx, r_layers,
                        perms=[None, perms],
                    )
                    accs[vn].update(l_solo, stack.head(h_cm[0]).float(), l_ro, stack.head(h_cm[1]).float())
                    del h_cm
                del l_solo, l_ro, past, x_clean, base_h

        sp_sh = {}
        print(f"\n=== RUNG 2 PARTNER SHIFT vs reader_only_silu & shuffled_experts ({sp_name}) ===", flush=True)
        for vn in ("xcall_native", "xcall_learned"):
            sm, _ = accs[vn].finalize(srcs_s, srcs_s)
            sp_sh[vn] = sm
            v = sm["verdict"]
            ts, bs, cc = sm["token_space"], sm["byte_space"], sm["continuation_compat"]
            print(f"  {vn:16s}: DEF={v['DEFINITIVE_PARTNER_SHIFT']} (chg={v['output_changed']} spec={v['partner_specific']} pull={v['pulled_toward_partner']}) | "
                  f"JS={ts['js_shift']['diff']:.4f} flip={ts['top1_flip']['diff']*100:.2f}% | "
                  f"byte_attr={bs['attraction']['diff']:+.4f} (net_vs_ro={bs['net_attraction_vs_mean']['diff']:+.4f} "
                  f"[{bs['net_attraction_vs_mean']['lo']:+.4f},{bs['net_attraction_vs_mean']['hi']:+.4f}]) | "
                  f"adopt={cc['top1_adopt_on_disagree_merged']*100:.2f}% (ro={cc['top1_adopt_on_disagree_mean']*100:.2f}%, shuf={cc['top1_adopt_on_disagree_wrong']*100:.2f}%)",
                  flush=True)
        shift_out[sp_name] = sp_sh

    results["partner_shift_vs_reader_only_and_shuf"] = shift_out
    (xc_dir / "xcall.json").write_text(json.dumps(results, indent=2))
    torch.save({
        "pairs": pair_list,
        "train_args": vars(args),
        "models": {k: {pn: pv.detach().cpu() for pn, pv in m.state_dict().items()} for k, m in models.items()},
    }, xc_dir / "xcall_ckpt.pt")
    print(f"\nXCALL COMPLETE in {time.time() - t0:.1f}s -> {xc_dir / 'xcall.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
