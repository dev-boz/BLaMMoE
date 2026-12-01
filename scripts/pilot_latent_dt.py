"""30B Lean 4-Layer Vertically-Causal Latent Decision Transformer Benchmark (ALL 23 Nemotron MoE Layers).

Tests a genuine 4-layer activation-space **Latent Decision Transformer** (~320k params, 2-layer
Donor Latent Encoder + 2-layer Vertically-Causal Receiver Latent Decoder, zero residual memorizer,
zero text/vocab) head-to-head across ALL 23 Nemotron MoE layers on `multidomain_v2_nq` (`sealed_v2`,
3 seeds, 4,500 tokens):
  1. `latent_dt_4L`: full 4-layer Vertically-Causal Latent Decision Transformer (`reset_vertical=False`)
  2. `latent_dt_4L_reset`: exact vertical-memory ablation (`reset_vertical=True`, isolates vertical
     cross-layer Transformer self-attention!)
  3. `latent_dt_4L_const`: exact capacity-matched constant-donor control (trained on fit-mean donor)
  4. Exact paired 3-seed bootstrap against saved frozen-ridge `vgru_vertical` (`sealed_nats.pt`)!

Plus full 3-space `DEF_SHIFT` & `adopt_on_partner_wrong` across all 3 seeds and saved checkpoints
for live persistent-state generation (`scripts/pilot_live_latent.py`).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_latent_dt.py configs/pilot_qn.yaml --seeds 0,1,2 --steps 500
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


def _bootstrap_domain_breakdown(
    nats_a: torch.Tensor,
    nats_b: torch.Tensor,
    srcs: list[str],
    doms: list[str],
) -> dict:
    out = {"pooled": probe.seed_doc_bootstrap(nats_a, nats_b, srcs)}
    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(doms) if x == d]
        out[d] = probe.seed_doc_bootstrap(nats_a[:, ix], nats_b[:, ix], [srcs[i] for i in ix])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="30B 4-Layer Vertically-Causal Latent Decision Transformer (23 MoE layers)")
    ap.add_argument("config")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-windows", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--val-every", type=int, default=100)
    ap.add_argument("--p-wrong", type=float, default=0.20)
    ap.add_argument("--d-lat", type=int, default=64)
    ap.add_argument("--d-recv-proj", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / f"multidomain_{args.tag}_nq"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    plan = json.loads((out_dir / "plan.json").read_text())
    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    rg = torch.load(out_dir / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
    d_layers = list(MD["layers"])
    r_layers = list(MR["layers"])  # ALL 23 Nemotron MoE layers!
    sl = MD["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    fit_sl = slice(0, n_fit)
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)

    x_fit_rms = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}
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

    H_raw_all = _stack_family_raw(MD["all"], d_layers, "moe_cum")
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
    vr = load_views(views_path(train_jl, "n"))
    vd = load_views(views_path(train_jl, "q"))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, vr)
    val_rows, val_pos, val_tgts = _window_inputs(val_wins, vr)
    seal_rows, seal_pos, seal_tgts = _window_inputs(seal_wins, vr)
    seal_tgts_flat = [t for ts in seal_tgts for t in ts]

    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    pad = pad_id(tok_n)

    d_dense = torch.load(Path(cfg.models["q"]) / "dense.pt", map_location="cpu", weights_only=True)
    d_head_w = d_dense["lm_head.weight"]
    n_head_r = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_r)
    spell_q = vb.vocab_bytes(tok_q, d_head_w.shape[0])
    kb_seal = known_bytes(seal_wins, texts_tr, vr, vd, spell_n, spell_q)["fresh"]
    print(f"[latent_dt] Building exact Qwen evaluation ruler on {len(seal_srcs)} sealed tokens...", flush=True)
    top_i_d, top_p_d, p_byte_d, table_s = _partner_eval_ruler(
        resid_norm_seal, d_head_w, spell_n, spell_q, kb_seal, dev
    )
    del d_dense, d_head_w, resid_norm_seal, texts_tr, vd
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    print(f"[latent_dt] Loading frozen Nemotron-30B on {dev}...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev)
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
    bw = min(args.batch_windows, _auto_bw(fit_wins, max_samples=96))

    vgru_sealed_nats = None
    vgru_nats_p = out_dir / "sealed_nats.pt"
    if vgru_nats_p.exists():
        sn_saved = torch.load(vgru_nats_p, map_location="cpu", weights_only=False)
        v_var = sn_saved.get("variants", {}).get("vgru_vertical", {})
        if "ok" in v_var:
            vgru_sealed_nats = v_var["ok"]

    tmp_dt = lt.LatentDecisionTransformer(
        r_layers, d_reader, d_donor, K, W_eff_23, b_eff_23,
        d_lat=args.d_lat, n_heads=4, n_enc=2, n_dec=2, d_ff=2 * args.d_lat,
        d_recv_proj=args.d_recv_proj, conf_dim=3, dropout=args.dropout,
    )
    n_trainable = sum(p.numel() for p in tmp_dt.parameters() if p.requires_grad)
    del tmp_dt
    print(f"[latent_dt] ALL {len(r_layers)} Nemotron MoE layers | trainable_params={n_trainable:,} | seeds={seeds} | steps={args.steps} | lr={args.lr}", flush=True)

    sealed_nats: dict[str, list[torch.Tensor]] = {
        k: [] for k in (
            "base",
            "dt_real", "dt_dm", "dt_wr",
            "rst_real", "rst_dm", "rst_wr",
            "dt_const",
        )
    }
    train_logs: dict[str, dict] = {}
    gates_by_seed: dict[str, dict] = {}
    ckpts_by_seed: dict[str, dict] = {}
    shift_by_seed: dict[str, dict] = {}

    for sd in seeds:
        ts = time.time()
        def _mk(reset_v: bool) -> lt.LatentDecisionTransformer:
            torch.manual_seed(sd + 200)
            m = lt.LatentDecisionTransformer(
                r_layers, d_reader, d_donor, K, W_eff_23, b_eff_23,
                d_lat=args.d_lat, n_heads=4, n_enc=2, n_dec=2, d_ff=2 * args.d_lat,
                d_recv_proj=args.d_recv_proj, conf_dim=3, dropout=args.dropout,
                null_bias_init=2.2, reset_vertical=reset_v,
            )
            m.set_x_rms(x_fit_rms)
            return m.to(dev)

        tr_dt = _mk(False)
        tr_rst = _mk(True)
        tr_const = _mk(False)

        trs = {"latent_dt_4L": tr_dt, "latent_dt_4L_reset": tr_rst, "latent_dt_4L_const": tr_const}
        tlog = lt.train_translators_ce(
            stack_n, trs,
            fit_rows, fit_pos, fit_tgts, fit_win_doms,
            val_rows, val_pos, val_tgts, dom_val,
            r_layers,
            {"latent_dt_4L": H_fit_n, "latent_dt_4L_reset": H_fit_n, "latent_dt_4L_const": H_fit_cn},
            {"latent_dt_4L": C_fit_n, "latent_dt_4L_reset": C_fit_n, "latent_dt_4L_const": C_fit_c},
            {"latent_dt_4L": H_val_n, "latent_dt_4L_reset": H_val_n, "latent_dt_4L_const": H_val_cn},
            {"latent_dt_4L": C_val_n, "latent_dt_4L_reset": C_val_n, "latent_dt_4L_const": C_val_c},
            {"latent_dt_4L": args.p_wrong, "latent_dt_4L_reset": args.p_wrong, "latent_dt_4L_const": 0.0},
            pad,
            H_fit_raw={"latent_dt_4L": H_fit_r, "latent_dt_4L_reset": H_fit_r, "latent_dt_4L_const": H_fit_cr},
            H_val_raw={"latent_dt_4L": H_val_r, "latent_dt_4L_reset": H_val_r, "latent_dt_4L_const": H_val_cr},
            steps=args.steps, batch_windows=bw, lr=args.lr, weight_decay=args.weight_decay,
            val_every=args.val_every, seed=sd, use_checkpoint=True,
        )
        train_logs[str(sd)] = tlog

        eval_mods = {
            "dt_real": tr_dt, "dt_dm": tr_dt, "dt_wr": tr_dt,
            "rst_real": tr_rst, "rst_dm": tr_rst, "rst_wr": tr_rst,
            "dt_const": tr_const,
        }
        eval_H = {
            "dt_real": H_seal_n, "dt_dm": H_seal_dmn, "dt_wr": H_seal_wrn,
            "rst_real": H_seal_n, "rst_dm": H_seal_dmn, "rst_wr": H_seal_wrn,
            "dt_const": H_seal_cn,
        }
        eval_Hr = {
            "dt_real": H_seal_r, "dt_dm": H_seal_dmr, "dt_wr": H_seal_wrr,
            "rst_real": H_seal_r, "rst_dm": H_seal_dmr, "rst_wr": H_seal_wrr,
            "dt_const": H_seal_cr,
        }
        eval_C = {
            "dt_real": C_seal_n, "dt_dm": C_seal_dm, "dt_wr": C_seal_wr,
            "rst_real": C_seal_n, "rst_dm": C_seal_dm, "rst_wr": C_seal_wr,
            "dt_const": C_seal_c,
        }
        ev_s = lt.eval_translators(
            stack_n, eval_mods, seal_rows, seal_pos, seal_tgts, r_layers,
            eval_H, eval_C, pad, donor_raw_tensors=eval_Hr, batch_windows=bw, cond_batch=4,
        )
        for k in sealed_nats:
            sealed_nats[k].append(ev_s["nats"][k])
        gates_by_seed[str(sd)] = {"mean_gate": ev_s["mean_gate"], "gates": ev_s["gates"]}
        ckpts_by_seed[str(sd)] = {
            k: {pn: pv.detach().cpu().clone() for pn, pv in trs[k].state_dict().items() if not pn.startswith(("W_", "b_"))}
            for k in trs
        }

        # Exact 3-space Partner Shift + adopt_on_partner_wrong for latent_dt_4L and latent_dt_4L_reset
        accs_sd = {
            "latent_dt_4L": shift.ShiftAccumulator(spell_n, spell_q, kb_seal, top_i_d, top_p_d, p_byte_d, table_s),
            "latent_dt_4L_reset": shift.ShiftAccumulator(spell_n, spell_q, kb_seal, top_i_d, top_p_d, p_byte_d, table_s),
        }
        min_l = r_layers[0]
        off = 0
        with torch.no_grad():
            for i0 in range(0, len(seal_rows), bw):
                sr = seal_rows[i0 : i0 + bw]
                sp = seal_pos[i0 : i0 + bw]
                xc, past, base_fin, wi, pi = midprobe._clean_pass_with_past(stack_n, sr, sp, [min_l], min_l + 1, pad)
                bh = xc[min_l]
                M = bh.shape[0]
                sl_b = slice(off, off + M)
                off += M
                lb = stack_n.head(base_fin).float()
                for aname, mod in [("latent_dt_4L", tr_dt), ("latent_dt_4L_reset", tr_rst)]:
                    h_cm, _ = lt.propagate_translators_batch(
                        stack_n, [mod, mod, mod], bh, past, wi, pi,
                        [H_seal_n[sl_b].to(dev), H_seal_dmn[sl_b].to(dev), H_seal_wrn[sl_b].to(dev)],
                        [C_seal_n[sl_b].to(dev), C_seal_dm[sl_b].to(dev), C_seal_wr[sl_b].to(dev)],
                        r_layers,
                        h_donors_raw=[H_seal_r[sl_b].to(dev), H_seal_dmr[sl_b].to(dev), H_seal_wrr[sl_b].to(dev)],
                        return_gates=False, use_checkpoint=False,
                    )
                    accs_sd[aname].update(lb, stack_n.head(h_cm[0]).float(), stack_n.head(h_cm[1]).float(), stack_n.head(h_cm[2]).float())
                    del h_cm
                del lb, xc, past, base_fin

        sd_shift = {"pooled_5dom": {}, "per_domain": {d: {} for d in md.DOMAINS_5}}
        for aname in ("latent_dt_4L", "latent_dt_4L_reset"):
            sm, _ = accs_sd[aname].finalize(seal_srcs, seal_cl, targets=seal_tgts_flat)
            sd_shift["pooled_5dom"][aname] = sm
            for d in md.DOMAINS_5:
                ix = [i for i, x in enumerate(dom_seal) if x == d]
                sd_shift["per_domain"][d][aname] = _slice_acc_finalize(accs_sd[aname], ix, seal_srcs, seal_cl, seal_tgts_flat)
        shift_by_seed[str(sd)] = sd_shift

        b_base = float(ev_s["nats"]["base"].mean().item() / LN2)
        pw_dt = sd_shift["pooled_5dom"]["latent_dt_4L"]["continuation_compat"]["adopt_on_partner_wrong_diff_vs_mean"]
        print(
            f"[latent_dt seed {sd} | {time.time() - ts:.1f}s] sealed_v2 base={b_base:.4f} | "
            f"dt_4L={float(ev_s['nats']['dt_real'].mean()/LN2)-b_base:+.4f}(dm={float(ev_s['nats']['dt_dm'].mean()/LN2)-b_base:+.4f},wr={float(ev_s['nats']['dt_wr'].mean()/LN2)-b_base:+.4f}) | "
            f"rst={float(ev_s['nats']['rst_real'].mean()/LN2)-b_base:+.4f}(wr={float(ev_s['nats']['rst_wr'].mean()/LN2)-b_base:+.4f}) | "
            f"const={float(ev_s['nats']['dt_const'].mean()/LN2)-b_base:+.4f} | "
            f"DEF={sd_shift['pooled_5dom']['latent_dt_4L']['verdict']['DEFINITIVE_PARTNER_SHIFT']} pw={pw_dt['diff']*100:+.2f}%",
            flush=True,
        )

    nats_t = {k: torch.stack(v, dim=0) for k, v in sealed_nats.items()}
    torch.save(nats_t, out_dir / "latent_dt_sealed_nats.pt")
    torch.save({
        "reader": "n", "donor": "q",
        "reader_layers": r_layers, "donor_layers": d_layers,
        "d_reader": d_reader, "d_donor": d_donor, "n_slots": K,
        "d_lat": args.d_lat, "d_recv_proj": args.d_recv_proj, "conf_dim": 3,
        "h_mu": h_mu, "h_rms": h_rms, "conf_mu": conf_mu, "conf_sd": conf_sd,
        "H_const_n1": H_const_n1, "H_const_r1": H_const_r1, "C_const_1": C_const_1,
        "ckpts_by_seed": ckpts_by_seed,
        "train_args": vars(args),
    }, out_dir / "latent_dt_all_seeds_ckpt.pt")

    contrasts = {
        "dt_real_vs_base": _bootstrap_domain_breakdown(nats_t["dt_real"], nats_t["base"], seal_srcs, dom_seal),
        "dt_real_vs_dm": _bootstrap_domain_breakdown(nats_t["dt_real"], nats_t["dt_dm"], seal_srcs, dom_seal),
        "dt_real_vs_wr": _bootstrap_domain_breakdown(nats_t["dt_real"], nats_t["dt_wr"], seal_srcs, dom_seal),
        "dt_wr_vs_base": _bootstrap_domain_breakdown(nats_t["dt_wr"], nats_t["base"], seal_srcs, dom_seal),
        "rst_real_vs_base": _bootstrap_domain_breakdown(nats_t["rst_real"], nats_t["base"], seal_srcs, dom_seal),
        "rst_wr_vs_base": _bootstrap_domain_breakdown(nats_t["rst_wr"], nats_t["base"], seal_srcs, dom_seal),
        "dt_const_vs_base": _bootstrap_domain_breakdown(nats_t["dt_const"], nats_t["base"], seal_srcs, dom_seal),
        "dt_real_vs_const": _bootstrap_domain_breakdown(nats_t["dt_real"], nats_t["dt_const"], seal_srcs, dom_seal),
        "dt_real_vs_rst_real": _bootstrap_domain_breakdown(nats_t["dt_real"], nats_t["rst_real"], seal_srcs, dom_seal),
        "dt_wr_vs_rst_wr": _bootstrap_domain_breakdown(nats_t["dt_wr"], nats_t["rst_wr"], seal_srcs, dom_seal),
    }
    if vgru_sealed_nats is not None and vgru_sealed_nats.shape == nats_t["dt_real"].shape:
        contrasts["dt_real_vs_vgru_ridge"] = _bootstrap_domain_breakdown(nats_t["dt_real"], vgru_sealed_nats, seal_srcs, dom_seal)
        contrasts["rst_real_vs_vgru_ridge"] = _bootstrap_domain_breakdown(nats_t["rst_real"], vgru_sealed_nats, seal_srcs, dom_seal)

    shift_summary = {}
    for aname in ("latent_dt_4L", "latent_dt_4L_reset"):
        n_def = sum(1 for sd in seeds if shift_by_seed[str(sd)]["pooled_5dom"][aname]["verdict"]["DEFINITIVE_PARTNER_SHIFT"])
        bn = [shift_by_seed[str(sd)]["pooled_5dom"][aname]["byte_space"]["net_attraction_vs_mean"]["diff"] for sd in seeds]
        pw = [shift_by_seed[str(sd)]["pooled_5dom"][aname]["continuation_compat"]["adopt_on_partner_wrong_diff_vs_mean"]["diff"] for sd in seeds]
        pw_ok = sum(1 for sd in seeds if shift_by_seed[str(sd)]["pooled_5dom"][aname]["continuation_compat"]["adopt_on_partner_wrong_diff_vs_mean"]["lo"] > 0)
        dom_def = {d: sum(1 for sd in seeds if shift_by_seed[str(sd)]["per_domain"][d][aname]["verdict"]["DEFINITIVE_PARTNER_SHIFT"]) for d in md.DOMAINS_5}
        shift_summary[aname] = {
            "pooled_def_pass": f"{n_def}/{len(seeds)}",
            "pooled_byte_net_m_mean": round(sum(bn) / len(seeds), 5),
            "pooled_pw_adopt_diff_mean": round(sum(pw) / len(seeds), 5),
            "pooled_pw_adopt_ci_pass": f"{pw_ok}/{len(seeds)}",
            "per_domain_def_pass": dom_def,
        }

    summary = {
        "reader": "n", "donor": "q",
        "reader_layers": r_layers, "donor_layers": d_layers,
        "trainable_params": n_trainable, "seeds": seeds,
        "train_args": vars(args),
        "sealed_bpt_mean": {k: round(float(v.mean().item() / LN2), 5) for k, v in nats_t.items()},
        "contrasts_bpt": contrasts,
        "shift_multi_seed_summary": shift_summary,
        "shift_by_seed": shift_by_seed,
        "gates_by_seed": gates_by_seed,
        "train_logs": train_logs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "latent_dt_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))

    print("\n=== 30B 4-LAYER VERTICALLY-CAUSAL LATENT DECISION TRANSFORMER SUMMARY (ALL 23 MoE layers, sealed_v2, 3 seeds) ===", flush=True)
    for k, v in summary["sealed_bpt_mean"].items():
        print(f"  {k:16s}: {v:.5f} b/t", flush=True)
    print("\n--- Pooled 3-seed paired bootstrap contrasts (b/t) ---", flush=True)
    for cname, cdict in contrasts.items():
        p = cdict["pooled"]
        print(f"  {cname:26s}: {p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]", flush=True)
    print("\n--- Multi-seed 3-space Partner Shift & adopt_on_partner_wrong ---", flush=True)
    for aname, sm in shift_summary.items():
        print(f"  {aname:20s}: DEF={sm['pooled_def_pass']} | byte_net_m={sm['pooled_byte_net_m_mean']:+.4f} | pw_adopt={sm['pooled_pw_adopt_diff_mean']*100:+.2f}% (CI>0: {sm['pooled_pw_adopt_ci_pass']}) | dom_DEF={sm['per_domain_def_pass']}", flush=True)
    print(f"Saved {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
