"""Experiment 3 (Post-Gauntlet Hardening):
Second Completely Independent Heterogeneous Cross-Lab MoE Pair Replication:
  - Model A: `Qwen/Qwen1.5-MoE-A2.7B` (Alibaba; 24 MoE layers × 60 routed experts top-4 + gated
             shared expert EXPLICITLY SUBTRACTED for Rule 8; d=2048; 151,936 Qwen2 BPE vocab)
  - Model B: `allenai/OLMoE-1B-7B-0924` (AllenAI; 16 MoE layers × 64 routed experts top-8, no
             shared expert; d=2048; 50,304 OLMo GPT-NeoX vocab)

Both loaded natively in bf16 ONE AT A TIME strictly on x4 GPU 0 (`CUDA_VISIBLE_DEVICES=0`):
  - **PART 3A — Bidirectional 5-Domain Natural-Text Routed-MoE Mixing (`Q1.5 -> OLMoE` & `OLMoE -> Q1.5`):**
    - Source-disjoint, 200-char shingle-deduplicated 5-domain `fit / val / sealed` (500 sealed docs,
      3,000 Rule-7 prefix-honest tokens across `en, code, maths, de, zh`).
    - 3-seed `XXS` (`LatentDecisionTransformer`, `geom_only=True`) + 3-seed `GeomScalarGate` (~130 params).
    - `Real vs Solo`, `Real vs DomainMean`, paired `(target, donor)` cluster `Real vs WrongDonor` & safety.
    - **Spec Test B Divergence-Transport** on Partner-WRONG disagreement positions in BOTH directions!
  - **PART 3B — True Expert-Resident Split Composition (`Qwen1.5 L23 2/60 routed experts -> OLMoE L13..15`):**
    - Private codenames live EXCLUSIVELY inside 2 routed experts `e ∈ (0,1)` of `Qwen1.5-MoE` `L23`
      (ZERO dense adapters, fixed scalar router bias for ~50% weight share, gated `shared_expert` frozen).
    - Evaluates `FullRoutedMoE` (`ResWP4` val-tuned λ, `ResProcrustes`, 3s `LatentTF`, 3s `MatchedMLP`) +
      surgical `Knockout_Target2` (must collapse to chance!) vs `Knockout_Top2Other` (stays intact!) +
      `Other58Only`, `SharedExpertOnly`, `AttnOnly`, `Pre_L23_MoE`, and `WrongDonor`!

Usage (STRICTLY on x4 GPU 0 ONLY):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_second_pair.py --out-dir results/second_pair_olmoe_qwen15
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import expert_resident_30b as er, latent_translator as lt, midprobe, multidomain as md, probe, split_compose_30b as sc30
from blammoe.pilot.data import pad_id, reader_ends
from blammoe.toy.compose import fit_val_temperature
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_expert_resident_30b import LAMBDA_GRID, _predict_neural, _train_neural_translator
from scripts.pilot_sealed_v3_confirm import _compute_test_b_divergence_transport, _eval_translators_with_full_logits, _paired_ci_summary
from scripts.pilot_split30b_rule8_decomp import _bridge_cluster_bootstrap
from scripts.pilot_split_compose_30b import _linear_probe_b12

LN2 = math.log(2.0)
QWEN15_ID = "Qwen/Qwen1.5-MoE-A2.7B"
OLMOE_ID = "allenai/OLMoE-1B-7B-0924"
TRAIN_JSONL = Path("/media/boz/Data/blammoe/pilot_data/train/train.jsonl")

Q15_DONOR_LAYERS = [3, 7, 11, 15, 19, 23]
OLM_DONOR_LAYERS = [2, 5, 8, 11, 13, 15]
OLM_READER_LAYERS = list(range(1, 16))        # 15 MoE layers
Q15_READER_LAYERS = list(range(1, 24, 2))     # 12 odd MoE layers
TARGET_EXPERTS = (0, 1)


def _sample_rule7_positions(tok_r, tok_d, txt: str, k: int, gen: torch.Generator, skip_chars: int = 128) -> tuple[list[int], list[list[int]]]:
    """Sample `k` strictly Rule-7 prefix-honest receiver positions `(t, p_ch)` where `p_ch` is the
    exact whole-UTF8-char boundary consumed by receiver token `t` (`reader_ends`), and donor
    receives ONLY `txt[:p_ch]` via `probe.prefix_ids(tok_d, txt, p_ch)` (zero future bytes!)."""
    enc = tok_r(txt, return_offsets_mapping=True, add_special_tokens=True)
    ids = [int(x) for x in enc["input_ids"]]
    ends = reader_ends([tuple(o) for o in enc["offset_mapping"]])
    cands = [t for t in range(1, len(ids) - 1) if ends[t] >= skip_chars and ends[t] < len(txt)]
    if len(cands) < k:
        return ids, []
    perm = torch.randperm(len(cands), generator=gen).tolist()
    kept = []
    for idx in perm:
        t = cands[idx]
        p = int(ends[t])
        try:
            if probe.prefix_ids(tok_d, txt, p):
                kept.append([t, p])
                if len(kept) >= k:
                    break
        except ValueError:
            continue
    kept.sort(key=lambda pair: pair[0])
    return ids, kept


def _build_second_pair_plan(tok_q, tok_o, out_dir: Path, *, seed: int = 20261208) -> dict[str, Any]:
    """Build strictly source-disjoint & 200-char shingle-deduplicated 5-domain `fit/val/sealed`
    for `Qwen1.5-MoE ↔ OLMoE` (120/30/100 docs per domain = 600/150/500 docs total)."""
    plan_p = out_dir / "second_pair_plan.json"
    if plan_p.exists():
        pl = json.loads(plan_p.read_text())
        print(f"[pair2] Loaded cached plan: fit={len(pl['splits']['fit'])}, val={len(pl['splits']['val'])}, sealed={len(pl['splits']['sealed'])}", flush=True)
        return pl

    by_dom: dict[str, dict[str, dict]] = {d: {} for d in md.DOMAINS_5}
    with TRAIN_JSONL.open() as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            d = r.get("domain")
            if d in by_dom and r["source"] not in by_dom[d]:
                by_dom[d][r["source"]] = r

    gen = torch.Generator().manual_seed(seed)
    splits: dict[str, list[dict]] = {"fit": [], "val": [], "sealed": []}
    seen_shingles: set[bytes] = set()
    targets_per_dom = [("sealed", 100), ("val", 30), ("fit", 120)]

    for d in md.DOMAINS_5:
        srcs = sorted(by_dom[d].keys())
        perm = torch.randperm(len(srcs), generator=gen).tolist()
        ptr = 0
        for sp_name, want_n in targets_per_dom:
            got = 0
            while ptr < len(perm) and got < want_n:
                src = srcs[perm[ptr]]; ptr += 1
                rec = by_dom[d][src]
                txt = rec["text"]
                if len(txt) < 350:
                    continue
                sh = md._text_shingles(txt, span=200)
                if sh & seen_shingles:
                    continue
                o_ids, kept_o = _sample_rule7_positions(tok_o, tok_q, txt, 6, gen)
                if len(o_ids) < 32 or len(kept_o) < 6:
                    continue
                q_ids, kept_q = _sample_rule7_positions(tok_q, tok_o, txt, 6, gen)
                if len(q_ids) < 32 or len(kept_q) < 6:
                    continue
                seen_shingles.update(sh)
                splits[sp_name].append({
                    "domain": d, "source": src, "text": txt,
                    "o_ids": o_ids, "q_ids": q_ids,
                    "samples_o": kept_o, "samples_q": kept_q,
                })
                got += 1
            assert got == want_n, f"Domain {d} split {sp_name} only got {got}/{want_n}"
        print(f"[pair2] Plan built for domain {d}: fit=120, val=30, sealed=100", flush=True)

    # Cross-domain wrong-donor doc shifts for sealed (100 docs/dom -> shift by 100 = next domain!)
    n_s = len(splits["sealed"])
    wrong_doc_idx = [(i + 100) % n_s for i in range(n_s)]
    for i, j in enumerate(wrong_doc_idx):
        assert splits["sealed"][i]["source"] != splits["sealed"][j]["source"]
        assert splits["sealed"][i]["domain"] != splits["sealed"][j]["domain"]

    plan = {"seed": seed, "wrong_doc_idx": wrong_doc_idx, "splits": splits}
    plan_p.write_text(json.dumps(plan))
    return plan


def _load_bf16_stack(model_id: str, dev: torch.device) -> tuple[Any, HFStack]:
    lm = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    return lm, HFStack(lm)


def _eval_direction_natural(
    direction: str,
    stack_r: HFStack,
    tok_r,
    tok_d,
    pad_r: int,
    reader_layers: list[int],
    donor_layers: list[int],
    plan: dict[str, Any],
    donor_feats: dict[str, dict[str, torch.Tensor]],  # fit/val/sealed -> {H_raw, C_raw, d_top1_sealed}
    dev: torch.device,
    *,
    steps: int = 450,
    seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Fit balanced WP4 ridges on `fit/val`, train 3-seed `XXS` (`geom_only=True`) + 3-seed
    `GeomScalarGate`, and evaluate ONCE on sealed 5-domain test + Spec Test B!"""
    r_id_key = "o_ids" if direction == "q15_to_olm" else "q_ids"
    samp_key = "samples_o" if direction == "q15_to_olm" else "samples_q"

    def _extract_split(sp: str):
        ws = plan["splits"][sp]
        rows = [w[r_id_key] for w in ws]
        pos = [[s[0] for s in w[samp_key]] for w in ws]
        tgts = [[w[r_id_key][s[0] + 1] for s in w[samp_key]] for w in ws]
        wdoms = [w["domain"] for w in ws]
        tdoms = [w["domain"] for w in ws for _ in w[samp_key]]
        tsrcs = [w["source"] for w in ws for _ in w[samp_key]]
        return rows, pos, tgts, wdoms, tdoms, tsrcs

    fit_rows, fit_pos, fit_tgts, fit_wdoms, fit_tdoms, _ = _extract_split("fit")
    val_rows, val_pos, val_tgts, val_wdoms, val_tdoms, _ = _extract_split("val")
    seal_rows, seal_pos, seal_tgts, _, seal_tdoms, seal_tsrcs = _extract_split("sealed")

    # Collect receiver hidden states on fit & val for balanced WP4 ridge fitting + x_rms
    print(f"[pair2/{direction}] Collecting receiver clean hidden states on fit/val for WP4 ridge...", flush=True)
    y_fit_l: dict[int, list[torch.Tensor]] = {l: [] for l in reader_layers}
    y_val_l: dict[int, list[torch.Tensor]] = {l: [] for l in reader_layers}
    with torch.no_grad():
        for sp_rows, sp_pos, acc in [(fit_rows, fit_pos, y_fit_l), (val_rows, val_pos, y_val_l)]:
            for i0 in range(0, len(sp_rows), 16):
                xc, _, _, _, _ = midprobe._clean_pass_with_past(
                    stack_r, sp_rows[i0 : i0 + 16], sp_pos[i0 : i0 + 16], reader_layers, stack_r.n_blocks, pad_r
                )
                for l in reader_layers:
                    acc[l].append(xc[l].cpu())
    y_fit = {l: torch.cat(v, 0) for l, v in y_fit_l.items()}
    y_val = {l: torch.cat(v, 0) for l, v in y_val_l.items()}

    H_fit_raw = donor_feats["fit"]["H_raw"]
    H_val_raw = donor_feats["val"]["H_raw"]
    H_seal_raw = donor_feats["sealed"]["H_raw"]
    C_fit_raw = donor_feats["fit"]["C_raw"]
    C_val_raw = donor_feats["val"]["C_raw"]
    C_seal_raw = donor_feats["sealed"]["C_raw"]

    # Fit-only standardization & domain means
    h_mu = H_fit_raw.float().mean(0, keepdim=True)
    h_rms = H_fit_raw.float().sub(h_mu).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
    c_mu = C_fit_raw.float().mean(0, keepdim=True)
    c_sd = C_fit_raw.float().std(0, keepdim=True, unbiased=False).clamp_min(1e-5)

    H_fit_n = ((H_fit_raw.float() - h_mu) / h_rms).to(torch.bfloat16)
    H_val_n = ((H_val_raw.float() - h_mu) / h_rms).to(torch.bfloat16)
    H_seal_n = ((H_seal_raw.float() - h_mu) / h_rms).to(torch.bfloat16)
    C_fit_n = (C_fit_raw.float() - c_mu) / c_sd
    C_val_n = (C_val_raw.float() - c_mu) / c_sd
    C_seal_n = (C_seal_raw.float() - c_mu) / c_sd

    dm_h_by_d = {d: H_fit_raw[[i for i, x in enumerate(fit_tdoms) if x == d]].float().mean(0, keepdim=True) for d in md.DOMAINS_5}
    dm_c_by_d = {d: C_fit_n[[i for i, x in enumerate(fit_tdoms) if x == d]].float().mean(0, keepdim=True) for d in md.DOMAINS_5}
    H_seal_dm_raw = torch.cat([dm_h_by_d[d] for d in seal_tdoms], dim=0).to(torch.bfloat16)
    H_seal_dm_n = ((H_seal_dm_raw.float() - h_mu) / h_rms).to(torch.bfloat16)
    C_seal_dm_n = torch.cat([dm_c_by_d[d] for d in seal_tdoms], dim=0)

    # Fit domain-balanced WP4 ridges per donor slot -> all receiver layers!
    K = len(donor_layers)
    W_eff_l: dict[int, list[torch.Tensor]] = {l: [] for l in reader_layers}
    b_eff_l: dict[int, list[torch.Tensor]] = {l: [] for l in reader_layers}
    y_fit_dev = {l: y_fit[l].to(dev) for l in reader_layers}
    y_val_dev = {l: y_val[l].to(dev) for l in reader_layers}
    ridge_r2_best = []
    for k_idx in range(K):
        rk, diag_k = md.fit_mid_ridge_balanced(
            H_fit_raw[:, k_idx, :].to(dev), y_fit_dev, fit_tdoms,
            H_val_raw[:, k_idx, :].to(dev), y_val_dev, val_tdoms,
        )
        for l in reader_layers:
            W_eff_l[l].append(rk[l][0].cpu())
            b_eff_l[l].append(rk[l][1].cpu())
        ridge_r2_best.append(round(float(diag_k[reader_layers[len(reader_layers)//2]]["macro_val_r2"]), 4))
    del y_fit_dev, y_val_dev
    W_eff = {l: torch.stack(W_eff_l[l], dim=0) for l in reader_layers}
    b_eff = {l: torch.stack(b_eff_l[l], dim=0) for l in reader_layers}
    print(f"[pair2/{direction}] Balanced WP4 ridge mid-layer val R^2 across {K} slots: {ridge_r2_best}", flush=True)

    # Train 3-seed XXS (`geom_only=True`) + 3-seed GeomScalarGate simultaneously!
    d_donor = int(H_fit_raw.shape[-1])
    trs: dict[str, nn.Module] = {}
    for sd in seeds:
        torch.manual_seed(sd + 300)
        xxs = lt.LatentDecisionTransformer(
            reader_layers, stack_r.d_model, d_donor, K, W_eff, b_eff,
            d_lat=32, n_heads=2, n_enc=1, n_dec=1, d_ff=64, d_recv_proj=0,
            conf_dim=3, dropout=0.10, null_bias_init=3.5, geom_only=True,
        )
        xxs.set_x_rms(y_fit)
        trs[f"XXS_s{sd}"] = xxs.to(dev)

        torch.manual_seed(sd + 600)
        gs = lt.GeomScalarGate(reader_layers, stack_r.d_model, d_donor, K, W_eff, b_eff, conf_dim=3, null_bias_init=3.5)
        gs.set_x_rms(y_fit)
        trs[f"GeomScalar_s{sd}"] = gs.to(dev)

    xxs_params = sum(p.numel() for p in trs["XXS_s0"].parameters())
    gs_params = sum(p.numel() for p in trs["GeomScalar_s0"].parameters())
    print(f"[pair2/{direction}] Training 3s XXS ({xxs_params:,}p) + 3s GeomScalar ({gs_params:,}p) for {steps} steps...", flush=True)

    H_fit_m = {k: (H_fit_n if k.startswith("XXS") else H_fit_raw) for k in trs}
    H_val_m = {k: (H_val_n if k.startswith("XXS") else H_val_raw) for k in trs}
    H_fit_raw_m = {k: H_fit_raw for k in trs}
    H_val_raw_m = {k: H_val_raw for k in trs}
    C_fit_m = {k: C_fit_n for k in trs}
    C_val_m = {k: C_val_n for k in trs}
    pw_m = {k: 0.15 for k in trs}

    lt.train_translators_ce(
        stack_r, trs, fit_rows, fit_pos, fit_tgts, fit_wdoms,
        val_rows, val_pos, val_tgts, val_tdoms, reader_layers,
        H_fit_m, C_fit_m, H_val_m, C_val_m, pw_m, pad_r,
        H_fit_raw=H_fit_raw_m, H_val_raw=H_val_raw_m,
        steps=steps, batch_windows=12, lr=1e-3, weight_decay=0.10, val_every=75, seed=42, use_checkpoint=True,
    )

    # Cross-domain paired wrong-donor permutation on sealed
    w_idx = plan["wrong_doc_idx"]
    wr_perm = torch.tensor([w_idx[i] * 6 + j for i in range(len(w_idx)) for j in range(6)], dtype=torch.long)
    wr_srcs = [f"{plan['splits']['sealed'][i]['source']}|{plan['splits']['sealed'][w_idx[i]]['source']}" for i in range(len(w_idx)) for _ in range(6)]

    # Evaluate ONCE on sealed 5-domain test!
    eval_tr, eval_hd, eval_hdr, eval_cf = {}, {}, {}, {}
    for arm in ("XXS", "GeomScalar"):
        for sd in seeds:
            m = trs[f"{arm}_s{sd}"].eval()
            for cond, h_in, hr_in, c_in in [
                ("real", H_seal_n if arm == "XXS" else H_seal_raw, H_seal_raw, C_seal_n),
                ("dm", H_seal_dm_n if arm == "XXS" else H_seal_dm_raw, H_seal_dm_raw, C_seal_dm_n),
                ("wr", (H_seal_n if arm == "XXS" else H_seal_raw)[wr_perm], H_seal_raw[wr_perm], C_seal_n[wr_perm]),
            ]:
                k = f"{arm}_s{sd}_{cond}"
                eval_tr[k] = m; eval_hd[k] = h_in; eval_hdr[k] = hr_in; eval_cf[k] = c_in

    keep_lg = {"XXS_s0_real", "XXS_s0_dm", "XXS_s0_wr", "GeomScalar_s0_real", "GeomScalar_s0_dm", "GeomScalar_s0_wr"}
    ev = _eval_translators_with_full_logits(
        stack_r, eval_tr, seal_rows, seal_pos, seal_tgts, reader_layers, eval_hd, eval_cf, pad_r,
        donor_raw_tensors=eval_hdr, batch_windows=12, cond_batch=6, keep_logits_for=keep_lg,
    )
    base = ev["nats"]["base"]
    base3 = base.unsqueeze(0).expand(len(seeds), -1)

    contrasts: dict[str, Any] = {}
    for arm in ("XXS", "GeomScalar"):
        r3 = torch.stack([ev["nats"][f"{arm}_s{sd}_real"] for sd in seeds], 0)
        d3 = torch.stack([ev["nats"][f"{arm}_s{sd}_dm"] for sd in seeds], 0)
        w3 = torch.stack([ev["nats"][f"{arm}_s{sd}_wr"] for sd in seeds], 0)
        contrasts[f"{arm}_real_vs_solo"] = _paired_ci_summary(r3, base3, seal_tsrcs, seal_tdoms)
        contrasts[f"{arm}_real_vs_dm"] = _paired_ci_summary(r3, d3, seal_tsrcs, seal_tdoms)
        contrasts[f"{arm}_real_vs_wr_paired_cluster"] = _paired_ci_summary(r3, w3, wr_srcs, seal_tdoms)
        contrasts[f"{arm}_wr_vs_solo_paired_cluster"] = _paired_ci_summary(w3, base3, wr_srcs, seal_tdoms)
    contrasts["XXS_minus_GeomScalar"] = _paired_ci_summary(
        torch.stack([ev["nats"][f"XXS_s{sd}_real"] for sd in seeds], 0),
        torch.stack([ev["nats"][f"GeomScalar_s{sd}_real"] for sd in seeds], 0),
        seal_tsrcs, seal_tdoms,
    )

    # Spec Test B Divergence-Transport on Partner-WRONG disagreement tokens!
    d_top1_in_r: list[int | None] = []
    for tid in donor_feats["sealed"]["d_top1"].tolist():
        piece = tok_d.decode([tid], skip_special_tokens=False)
        enc = tok_r.encode(piece, add_special_tokens=False)
        d_top1_in_r.append(int(enc[0]) if len(enc) == 1 and tok_r.decode(enc, skip_special_tokens=False) == piece else None)
    tgts_flat = torch.tensor([t for ts in seal_tgts for t in ts], dtype=torch.long)
    lg_map = {
        "XXS_real": ev["logits_fp16"]["XXS_s0_real"].float(),
        "XXS_dm": ev["logits_fp16"]["XXS_s0_dm"].float(),
        "XXS_wr": ev["logits_fp16"]["XXS_s0_wr"].float(),
        "GeomScalar_real": ev["logits_fp16"]["GeomScalar_s0_real"].float(),
        "GeomScalar_dm": ev["logits_fp16"]["GeomScalar_s0_dm"].float(),
        "GeomScalar_wr": ev["logits_fp16"]["GeomScalar_s0_wr"].float(),
    }
    test_b = _compute_test_b_divergence_transport(
        ev["logits_fp16"]["base"].float(), lg_map, tgts_flat, d_top1_in_r, seal_tsrcs, seal_tdoms
    )
    print(f"[pair2/{direction}] Sealed base={float(base.mean()/LN2):.4f} b/t | XXS={contrasts['XXS_real_vs_solo']['pooled']['diff']:+.5f} [{contrasts['XXS_real_vs_solo']['pooled']['lo']:+.5f}, {contrasts['XXS_real_vs_solo']['pooled']['hi']:+.5f}] | GeomScalar={contrasts['GeomScalar_real_vs_solo']['pooled']['diff']:+.5f}", flush=True)
    return {
        "base_bpt": round(float(base.mean().item() / LN2), 5),
        "params": {"XXS": xxs_params, "GeomScalar": gs_params},
        "ridge_mid_r2": ridge_r2_best,
        "mean_gates": {k: ev["mean_gate"][k] for k in ("XXS_s0_real", "XXS_s0_wr", "GeomScalar_s0_real", "GeomScalar_s0_wr")},
        "contrasts_bpt": contrasts,
        "spec_test_b": test_b,
    }


def _collect_donor_bundle(stack_d: HFStack, tok_d, pad_d: int, donor_layers: list[int], plan: dict[str, Any], samp_key: str, dev: torch.device) -> dict[str, dict[str, torch.Tensor]]:
    out: dict[str, dict[str, torch.Tensor]] = {}
    for sp in ("fit", "val", "sealed"):
        pref_rows = [probe.prefix_ids(tok_d, w["text"], s[1]) for w in plan["splits"][sp] for s in w[samp_key]]
        col = midprobe.collect_donor_multi(stack_d, pref_rows, donor_layers, pad=pad_d, batch=16)
        H_raw = _stack_family_raw(col, donor_layers, "moe_cum")
        C_raw = md.compute_donor_confidence(stack_d, col["resid_norm"])
        item = {"H_raw": H_raw, "C_raw": C_raw}
        if sp == "sealed":
            top1 = []
            with torch.no_grad():
                rn = col["resid_norm"]
                for i0 in range(0, len(rn), 256):
                    top1.append(stack_d.head_from_normed(rn[i0 : i0 + 256].to(dev)).float().argmax(-1).cpu())
            item["d_top1"] = torch.cat(top1, 0)
        out[sp] = item
    return out


def _run_part3b_expert_resident_q15_to_olm(
    stack_q15: HFStack | None,
    stack_olm: HFStack | None,
    tok_q,
    tok_o,
    pad_q: int,
    pad_o: int,
    out_dir: Path,
    dev: torch.device,
    *,
    stage: str,
    seeds: Sequence[int] = (0, 1, 2),
) -> dict[str, Any]:
    """Part 3B: True Expert-Resident Split Composition on `Qwen1.5-MoE L23 (2/60 routed experts) -> OLMoE L13..15`!
    Includes `SharedExpertOnly` control proving Qwen1.5's gated shared expert carries 0% transfer (Rule 8!)."""
    world = sc30.NaturalSplitWorld30B.build(seed=777, ent_per_b=4)
    recs = {
        "train": world.comp_records(world.e_train, use_g_b=True),
        "val": world.comp_records(world.e_val, use_g_b=True),
        "unseen_b": world.comp_records(world.e_test_unseen_b, use_g_b=True),
    }
    cache_p = out_dir / "part3b_q15_donor_er.pt"

    if stage == "donor":
        assert stack_q15 is not None
        if cache_p.exists():
            return torch.load(cache_p, map_location="cpu", weights_only=False)
        prompts_ent = [world.comp_prefix(e) for e in range(world.n_ent)]
        c_tids, a_tids = [], []
        for e in range(world.n_ent):
            col, ani = world.bridge_words(int(world.f_a[e]))
            ct = tok_q.encode(" " + col, add_special_tokens=False)
            at = tok_q.encode(" " + ani, add_special_tokens=False)
            assert len(ct) == 1 and len(at) == 1
            c_tids.append(ct[0]); a_tids.append(at[0])
        ids_all, val_all, lp_all = sc30.encode_prompts_padded(prompts_ent, tok_q, pad_q, dev)
        c_all = torch.tensor(c_tids, dtype=torch.long, device=dev)
        a_all = torch.tensor(a_tids, dtype=torch.long, device=dev)
        N = len(prompts_ent)
        last_l = stack_q15.n_blocks - 1  # L23
        pre_layers = (15, 17, 19, 21)

        pre_moe_l = {l: [] for l in pre_layers}
        attn_l = {l: [] for l in (*pre_layers, last_l)}
        h_after_l, h_in_l, shared_l = [], [], []
        with torch.no_grad():
            for i0 in range(0, N, 128):
                i1 = min(N, i0 + 128)
                ids_b, val_b, lp_b = ids_all[i0:i1], val_all[i0:i1], lp_all[i0:i1]
                bi = torch.arange(i1 - i0, device=dev)
                cap_m, cap_a = {}, {}
                hks = []
                for l in pre_layers:
                    def _mk_m(li):
                        def _hk(m, inp, out):
                            sh = m.shared_out(inp[0][bi, lp_b])
                            r_out = out[bi, lp_b] - (sh if sh is not None else 0)
                            cap_m[li] = r_out.detach().float()
                        return _hk
                    hks.append(stack_q15.moe[l].register_forward_hook(_mk_m(l)))
                for l in (*pre_layers, last_l):
                    def _mk_a(li):
                        def _hk(_m, _inp, out):
                            t = out[0] if isinstance(out, tuple) else out
                            cap_a[li] = t[bi, lp_b].detach().float()
                        return _hk
                    hks.append(stack_q15.base.layers[l].self_attn.register_forward_hook(_mk_a(l)))
                try:
                    h, ctx = stack_q15.start(ids_b, val_b)
                    for li in range(last_l):
                        h = stack_q15.block(li, h, ctx)
                    lay = stack_q15.base.layers[last_l]
                    res = h
                    ao, _ = lay.self_attn(lay.input_layernorm(h), attention_mask=ctx["mask"], position_ids=ctx["pos"], position_embeddings=ctx["pe"])
                    h_after = res + ao
                    h_in = lay.post_attention_layernorm(h_after)
                    h_after_l.append(h_after[bi, lp_b].detach())
                    h_in_l.append(h_in[bi, lp_b].detach())
                    sh23 = stack_q15.moe[last_l].shared_out(h_in[bi, lp_b])
                    shared_l.append(sh23.detach().float())
                    for l in pre_layers:
                        pre_moe_l[l].append(cap_m[l])
                    for l in (*pre_layers, last_l):
                        attn_l[l].append(cap_a[l])
                finally:
                    for hk in hks:
                        hk.remove()

        h_after_23 = torch.cat(h_after_l, 0)
        h_in_23 = torch.cat(h_in_l, 0)
        shared_23 = torch.cat(shared_l, 0)  # Frozen gated shared expert at L23!
        pre_moe_4 = torch.stack([torch.cat(pre_moe_l[l], 0) for l in pre_layers], dim=1)
        attn_5 = torch.stack([torch.cat(attn_l[l], 0) for l in (*pre_layers, last_l)], dim=1)

        moe23 = stack_q15.moe[last_l]
        # Note: Qwen1.5-MoE has top_k=4! So we inject into 2 target experts (0, 1) out of 60 (~50% of top-4 weight, leaving 2 native experts active!)
        tgt_e = (0, 1)
        exp_mod = er.ExpertResidentL47(stack_q15.d_model, target_experts=tgt_e, rank=192, dropout=0.05).to(dev)
        bias_val = exp_mod.calibrate_target_bias(moe23, h_in_23, target_weight_share=0.50)
        base_slots, weights, idx = exp_mod.precompute_frozen_slots(moe23, h_in_23)
        counts = torch.bincount(idx.reshape(-1), minlength=moe23.num_experts).cpu()
        for e in tgt_e:
            counts[e] = -1
        top2_other = tuple(int(x) for x in torch.topk(counts, 2).indices.tolist())

        def _eval_top2(moe_routed_out: torch.Tensor, subset: torch.Tensor) -> float:
            h_fin = h_after_23[subset] + shared_23[subset].to(h_after_23.dtype) + moe_routed_out[subset].to(h_after_23.dtype)
            lg = stack_q15.head(h_fin).float()
            top2 = lg.topk(2, dim=-1).indices
            has_c = (top2 == c_all[subset].unsqueeze(1)).any(dim=-1)
            has_a = (top2 == a_all[subset].unsqueeze(1)).any(dim=-1)
            return float((has_c & has_a).float().mean())

        opt = torch.optim.AdamW(exp_mod.parameters(), lr=2.5e-3, weight_decay=0.01)
        gen = torch.Generator(device=dev).manual_seed(777 + 19)
        all_idx = torch.arange(N, device=dev)
        for step in range(1, 701):
            ix = torch.randint(0, N, (96,), generator=gen, device=dev)
            prog = (step - 1) / 700.0
            for pg in opt.param_groups:
                pg["lr"] = 2.5e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            exp_mod.train()
            opt.zero_grad(set_to_none=True)
            out_m = exp_mod.forward_fast_from_cached_base(h_in_23[ix] + torch.randn_like(h_in_23[ix]) * 0.10, base_slots[ix], weights[ix], idx[ix], use_delta=True)
            h_fin = h_after_23[ix] + shared_23[ix].to(h_after_23.dtype) + out_m["full"].to(h_after_23.dtype)
            lg = stack_q15.head(h_fin).float()
            loss = 0.5 * F.cross_entropy(lg, c_all[ix]) + 0.5 * F.cross_entropy(lg, a_all[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(exp_mod.parameters(), 1.0)
            opt.step()
            if step % 150 == 0 or step == 700:
                exp_mod.eval()
                with torch.no_grad():
                    oa = exp_mod.forward_fast_from_cached_base(h_in_23, base_slots, weights, idx, use_delta=True)
                    hj = _eval_top2(oa["full"], all_idx)
                print(f"  [pair2/3B Q1.5 L23 ExpertResident 2/60] step {step:3d}/700 | loss={float(loss.detach()):.3f} | all576_top2={hj:.3f}", flush=True)
                if hj >= 0.995 and float(loss.detach()) < 0.72:
                    break

        exp_mod.eval()
        with torch.no_grad():
            o_on = exp_mod.forward_fast_from_cached_base(h_in_23, base_slots, weights, idx, knockout_experts=tgt_e, use_delta=True)
            o_ko = exp_mod.forward_fast_from_cached_base(h_in_23, base_slots, weights, idx, knockout_experts=top2_other, use_delta=True)
            o_off = exp_mod.forward_fast_from_cached_base(h_in_23, base_slots, weights, idx, use_delta=False)
            bt = torch.tensor(world.e_test_unseen_b, dtype=torch.long, device=dev)
            diag_a = {
                "target_experts": list(tgt_e), "control_top2_other": list(top2_other),
                "bias": round(bias_val, 4), "target_weight_share": round(float(o_on["target_weight_share"].item()), 4),
                "all576_top2_full": round(_eval_top2(o_on["full"], all_idx), 5),
                "btest_top2_full": round(_eval_top2(o_on["full"], bt), 5),
                "btest_top2_ko_target": round(_eval_top2(o_on["knockout"], bt), 5),
                "btest_top2_ko_other": round(_eval_top2(o_ko["knockout"], bt), 5),
                "max_abs_other58_invariance": float((o_on["other_only"] - o_off["other_only"]).abs().max().item()),
            }
            ent_f = {
                "full_5L": torch.cat([pre_moe_4, o_on["full"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
                "target_5L": torch.cat([pre_moe_4, o_on["target_only"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
                "other58_5L": torch.cat([pre_moe_4, o_on["other_only"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
                "ko_target_5L": torch.cat([pre_moe_4, o_on["knockout"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
                "ko_other_5L": torch.cat([pre_moe_4, o_ko["knockout"].unsqueeze(1)], dim=1).cpu().to(torch.bfloat16),
                "shared_L23_1L": shared_23.unsqueeze(1).cpu().to(torch.bfloat16),
                "attn_5L": attn_5.cpu().to(torch.bfloat16),
                "pre_l23_4L": pre_moe_4.cpu().to(torch.bfloat16),
                "full_L23_1L": o_on["full"].unsqueeze(1).cpu().to(torch.bfloat16),
                "target_L23_1L": o_on["target_only"].unsqueeze(1).cpu().to(torch.bfloat16),
                "other58_L23_1L": o_on["other_only"].unsqueeze(1).cpu().to(torch.bfloat16),
                "ko_target_L23_1L": o_on["knockout"].unsqueeze(1).cpu().to(torch.bfloat16),
                "ko_other_L23_1L": o_ko["knockout"].unsqueeze(1).cpu().to(torch.bfloat16),
            }
            splits = {sp: {k: v[torch.tensor([r["e"] for r in rlist])] for k, v in ent_f.items()} for sp, rlist in recs.items()}
        payload = {"diag_a": diag_a, "splits": splits}
        torch.save(payload, cache_p)
        print(f"[pair2/3B] Saved Q1.5 L23 Expert-Resident donor: {diag_a}", flush=True)
        return payload

    # Receiver stage on OLMoE (hub = L12 = 75% depth, upper MoE = L13..15)
    # Uses strictly model-internal additive interaction dropout (`h_add = mu + h_c + h_a + h_op`,
    # computed solely from OLMoE's own natural prompts; ZERO codenames!) so OLMoE upper layers
    # read compositional (color, animal, op) from h_hub rather than cheating on pairwise h_int(c, a).
    assert stack_olm is not None
    dc = torch.load(cache_p, map_location="cpu", weights_only=False)
    sp_er = dc["splits"]
    hub_l = 12
    upper_l = [13, 14, 15]
    # OLMoE answer tokens (single-token check for world.ans_strs!)
    ans_ids_o = [tok_o.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_t_o = torch.tensor(ans_ids_o, dtype=torch.long, device=dev)

    # Train OLMoE Receiver B upper LoRA strictly on natural direct_op prompts (ZERO codenames!)
    torch.manual_seed(777 + 202)
    lora_b = sc30.MoELoRAAdapter(upper_l, stack_olm.d_model, rank=192, dropout=0.05).to(dev)
    nat_p = [world.direct_op_prompt(b, op, use_g_b=True)[0] for b in range(world.n_bridge) for op in range(world.n_op)]
    nat_y = torch.tensor([world.direct_op_prompt(b, op, use_g_b=True)[1] for b in range(world.n_bridge) for op in range(world.n_op)], dtype=torch.long, device=dev)
    nat_rows = [tok_o.encode(p, add_special_tokens=False) for p in nat_p]
    nat_pos = [[len(r) - 1] for r in nat_rows]

    with torch.no_grad():
        xc_nat, past_nat, _, wi_nat, pi_nat = midprobe._clean_pass_with_past(stack_olm, nat_rows, nat_pos, [hub_l], hub_l + 1, pad_o)
        h_hub_nat = xc_nat[hub_l].detach()
        H4 = h_hub_nat.float().view(12, 12, 4, -1)
        mu_n = H4.mean((0, 1, 2), keepdim=True)
        h_hub_add = (
            mu_n + (H4.mean((1, 2), keepdim=True) - mu_n)
            + (H4.mean((0, 2), keepdim=True) - mu_n)
            + (H4.mean((0, 1), keepdim=True) - mu_n)
        ).reshape_as(h_hub_nat).to(h_hub_nat.dtype)
    h_noise_std = 0.12 * float((h_hub_nat.float() - h_hub_nat.float().mean(0, keepdim=True)).pow(2).mean().sqrt().item())

    opt_b = torch.optim.AdamW(lora_b.parameters(), lr=3e-3, weight_decay=0.01)
    gen_b = torch.Generator(device=dev).manual_seed(777 + 99)
    N_nat = len(nat_p)
    with lora_b.attach(stack_olm):
        for step in range(1, 701):
            ix = torch.randint(0, N_nat, (96,), generator=gen_b, device=dev)
            prog = (step - 1) / 700.0
            for pg in opt_b.param_groups:
                pg["lr"] = 3e-3 * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            lora_b.train()
            opt_b.zero_grad(set_to_none=True)
            use_add = (torch.rand(len(ix), 1, generator=gen_b, device=dev) < 0.65)
            h_src = torch.where(use_add, h_hub_add[ix], h_hub_nat[ix])
            h_in = h_src + torch.randn_like(h_src) * h_noise_std
            h_cur = h_in.unsqueeze(0)
            wi_sub = torch.arange(len(ix), device=dev)
            pi_zero = torch.zeros_like(pi_nat[ix])
            for li in range(hub_l + 1, stack_olm.n_blocks):
                pli = {k: v[ix] for k, v in past_nat[li].items()} if li in past_nat else None
                h_cur = midprobe._step_block_1tok(stack_olm, li, h_cur, pli, wi_sub, pi_zero)
            lg = stack_olm.head(h_cur[0]).float()[:, ans_t_o]
            loss = F.cross_entropy(lg, nat_y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_b.parameters(), 1.0)
            opt_b.step()
            if step % 200 == 0 or step == 700:
                print(f"  [pair2/3B OLMoE Recv B] step {step:3d}/700 | loss={float(loss.detach()):.4f} | noise_std={h_noise_std:.5f}", flush=True)
    lora_b.eval()
    for p in lora_b.parameters():
        p.requires_grad_(False)

    # Check Receiver B direct recall + precompute rcache
    with torch.no_grad(), lora_b.attach(stack_olm):
        h_cur = h_hub_nat.unsqueeze(0)
        pi_nat_zero = torch.zeros_like(pi_nat)
        for li in range(hub_l + 1, stack_olm.n_blocks):
            h_cur = midprobe._step_block_1tok(stack_olm, li, h_cur, past_nat.get(li), wi_nat, pi_nat_zero)
        direct_acc = float((stack_olm.head(h_cur[0]).float()[:, ans_t_o].argmax(-1) == nat_y).float().mean())

        rcache, Y_map = {}, {}
        for sp in ("train", "val", "unseen_b"):
            rows_s = [tok_o.encode(r["prompt"], add_special_tokens=False) for r in recs[sp]]
            pos_s = [[len(r) - 1] for r in rows_s]
            h_l, pi_l, pc = [], [], {}
            for i0 in range(0, len(rows_s), 128):
                xc, past_c, _, _, pi_c = midprobe._clean_pass_with_past(stack_olm, rows_s[i0 : i0 + 128], pos_s[i0 : i0 + 128], [hub_l], hub_l + 1, pad_o)
                h_l.append(xc[hub_l].detach()); pi_l.append(pi_c.detach().cpu())
                for li, pd in past_c.items():
                    pc.setdefault(li, {})
                    for k, v in pd.items():
                        pc[li].setdefault(k, []).append(v.detach().cpu())
            def _cat_past_list(vs: list[torch.Tensor]) -> torch.Tensor:
                if vs[0].ndim == 4:
                    mt = max(t.shape[2] for t in vs)
                    vs = [F.pad(t, (0, 0, 0, mt - t.shape[2])) if t.shape[2] < mt else t for t in vs]
                return torch.cat(vs, 0)
            rcache[sp] = {"h_hub": torch.cat(h_l, 0), "pi": torch.cat(pi_l, 0), "past": {li: {k: _cat_past_list(vs) for k, vs in pd.items()} for li, pd in pc.items()}, "y": torch.tensor([r["y"] for r in recs[sp]], device=dev)}
            Y_map[sp] = h_hub_nat.float()[[r["b"] * world.n_op + r["op"] for r in recs[sp]]].cpu()

    print(f"[pair2/3B] OLMoE Receiver B direct_op acc={direct_acc:.4f}", flush=True)
    unseen_b = [r["b"] for r in recs["unseen_b"]]
    n_un = len(recs["unseen_b"])
    wr_perm = torch.roll(torch.arange(n_un), shifts=n_un // 2)

    @torch.no_grad()
    def _score_olm(h_va: torch.Tensor, h_un: torch.Tensor) -> dict[str, Any]:
        def _lg(sp_name, hin):
            outs = []
            for i0 in range(0, len(hin), 128):
                ix = torch.arange(i0, min(len(hin), i0 + 128))
                spast = {li: {k: v[ix].to(dev) for k, v in pd.items()} for li, pd in rcache[sp_name]["past"].items()}
                hc = hin[i0 : i0 + 128].to(device=dev, dtype=torch.bfloat16).unsqueeze(0)
                wi = torch.arange(len(ix), device=dev)
                pi = torch.zeros_like(rcache[sp_name]["pi"][ix].to(dev))
                for li in range(hub_l + 1, stack_olm.n_blocks):
                    hc = midprobe._step_block_1tok(stack_olm, li, hc, spast.get(li), wi, pi)
                outs.append(stack_olm.head(hc[0]).float()[:, ans_t_o])
            return torch.cat(outs, 0)
        lg_v = _lg("val", h_va)
        temp = fit_val_temperature(lg_v.cpu(), rcache["val"]["y"].cpu())
        lg_u = _lg("unseen_b", h_un)
        y_u = rcache["unseen_b"]["y"]
        corr = (lg_u.argmax(-1) == y_u).float()
        ce_q = F.cross_entropy(lg_u / temp, y_u, reduction="none") / LN2
        ci = _bridge_cluster_bootstrap(corr, ce_q, unseen_b)
        return {"unseen_acc": round(float(corr.mean()), 5), "unseen_acc_ci95": ci["acc_ci95"], "unseen_ce_cal": round(float(ce_q.mean()), 5), "val_temp": round(float(temp), 4)}

    res_3b: dict[str, Any] = {"donor_diag": dc["diag_a"], "receiver_direct_acc": round(direct_acc, 5), "linear_arms": {}, "knockout_eval": {}, "neural_arms": {}}
    hs_tr, hs_va, hs_un = rcache["train"]["h_hub"], rcache["val"]["h_hub"], rcache["unseen_b"]["h_hub"]
    with torch.no_grad(), lora_b.attach(stack_olm):
        # Exact residual WP4 over scale-matched receiver op-projector (`fit_auto_op_projector`)!
        hs_tr_c = hs_tr.float() - hs_tr.float().mean(0, keepdim=True)
        lam_rx = max(1e-2, 0.5 * float(hs_tr_c.pow(2).sum().item() / hs_tr.shape[-1]))
        rx_mu, y_mu, W_rx = sc30.fit_auto_op_projector(hs_tr.to(dev), Y_map["train"].float().to(dev), lam=lam_rx, rank=3)
        prx_tr = (y_mu + (hs_tr.float().to(dev) - rx_mu) @ W_rx).cpu()
        prx_va = (y_mu + (hs_va.float().to(dev) - rx_mu) @ W_rx).cpu()
        prx_un = (y_mu + (hs_un.float().to(dev) - rx_mu) @ W_rx).cpu()
        Y_res_tr = Y_map["train"].float() - prx_tr
        Y_res_va = Y_map["val"].float() - prx_va
        y_var = float(Y_res_va.var().clamp_min(1e-6))

        for ch in ("full_L23_1L", "target_L23_1L", "other58_L23_1L", "full_5L", "shared_L23_1L", "attn_5L", "pre_l23_4L"):
            X_tr_raw, X_va_raw, X_un_raw = sp_er["train"][ch].float(), sp_er["val"][ch].float(), sp_er["unseen_b"][ch].float()
            mu_f = X_tr_raw.mean(0, keepdim=True)
            rms_f = X_tr_raw.sub(mu_f).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
            X_tr, X_va, X_un = (X_tr_raw - mu_f) / rms_f, (X_va_raw - mu_f) / rms_f, (X_un_raw - mu_f) / rms_f
            best_rec, best_w = None, None
            for lam in LAMBDA_GRID:
                W, xm, ym, _ = er.fit_ridge_closed_form(X_tr, Y_res_tr, lam=lam)
                pva_res = er.apply_linear_map(X_va, W, xm, ym)
                vmse = float(F.mse_loss(pva_res, Y_res_va).item()) / y_var
                if best_rec is None or vmse < best_rec[0]:
                    best_rec = (vmse, lam); best_w = (W, xm, ym)
            W, xm, ym = best_w
            p_va = prx_va + er.apply_linear_map(X_va, W, xm, ym)
            p_un = prx_un + er.apply_linear_map(X_un, W, xm, ym)
            sc = _score_olm(p_va, p_un)
            res_3b["linear_arms"][ch] = {"lam": best_rec[1], **sc}
            print(f"  [pair2/3B ResWP4] {ch:14s} | λ*={best_rec[1]:g} -> acc={sc['unseen_acc']:.4f} {sc['unseen_acc_ci95']} cal_CE={sc['unseen_ce_cal']:.4f}", flush=True)
            if ch in ("full_L23_1L", "full_5L"):
                sfx = "L23_1L" if ch == "full_L23_1L" else "5L"
                for kt, kX in [
                    ("Knockout_Target2", sp_er["unseen_b"][f"ko_target_{sfx}"].float()),
                    ("Knockout_Top2Other", sp_er["unseen_b"][f"ko_other_{sfx}"].float()),
                    ("WrongDonor", X_un_raw[wr_perm]),
                ]:
                    p_ko = prx_un + er.apply_linear_map((kX - mu_f) / rms_f, W, xm, ym)
                    s_ko = _score_olm(p_va, p_ko)
                    res_3b["knockout_eval"][f"ResWP4_{ch}__{kt}"] = s_ko
                    print(f"    -> [CAUSAL] ResWP4 {ch} under {kt:18s}: acc={s_ko['unseen_acc']:.4f} {s_ko['unseen_acc_ci95']}", flush=True)

        # Residual Procrustes (pure rotation + 1 scalar) on full_L23_1L!
        Wp, xmp, ymp, sp_s = er.fit_procrustes_scaled(sp_er["train"]["full_L23_1L"].float(), Y_res_tr)
        sc_p = _score_olm(
            prx_va + er.apply_linear_map(sp_er["val"]["full_L23_1L"].float(), Wp, xmp, ymp),
            prx_un + er.apply_linear_map(sp_er["unseen_b"]["full_L23_1L"].float(), Wp, xmp, ymp),
        )
        res_3b["linear_arms"]["Procrustes_Residual_full_L23_1L"] = {"scale": round(sp_s, 5), **sc_p}
        print(f"  [pair2/3B ResProcrustes L23] s={sp_s:.4f} -> acc={sc_p['unseen_acc']:.4f} {sc_p['unseen_acc_ci95']} cal_CE={sc_p['unseen_ce_cal']:.4f}", flush=True)

    # 3-seed LatentTF_L + MatchedMLP on `full_5L` + surgical knockouts!
    X_tr5, X_va5, X_un5 = sp_er["train"]["full_5L"].float(), sp_er["val"]["full_5L"].float(), sp_er["unseen_b"]["full_5L"].float()
    for kind in ("latent_tf_l", "matched_mlp"):
        ps = []
        for sd in seeds:
            mod, info = _train_neural_translator(kind, X_tr5, X_va5, hs_tr, hs_va, Y_map["train"], Y_map["val"], seed=sd + 50, steps=1000, dev=dev)
            with torch.no_grad(), lora_b.attach(stack_olm):
                pva = _predict_neural(mod, X_va5, hs_va, dev)
                s_f = _score_olm(pva, _predict_neural(mod, X_un5, hs_un, dev))
                s_kt = _score_olm(pva, _predict_neural(mod, sp_er["unseen_b"]["ko_target_5L"].float(), hs_un, dev))
                s_ko = _score_olm(pva, _predict_neural(mod, sp_er["unseen_b"]["ko_other_5L"].float(), hs_un, dev))
                s_wr = _score_olm(pva, _predict_neural(mod, X_un5[wr_perm], hs_un, dev))
            ps.append({"seed": sd, **info, "full": s_f, "ko_target": s_kt, "ko_other": s_ko, "wrong_donor": s_wr})
            print(f"  [pair2/3B {kind:11s} s={sd}] full={s_f['unseen_acc']:.4f} | ko_target={s_kt['unseen_acc']:.4f} | ko_other={s_ko['unseen_acc']:.4f} | wr={s_wr['unseen_acc']:.4f}", flush=True)
        res_3b["neural_arms"][kind] = {
            "full_acc_mean": round(sum(r["full"]["unseen_acc"] for r in ps) / len(ps), 5),
            "ko_target_acc_mean": round(sum(r["ko_target"]["unseen_acc"] for r in ps) / len(ps), 5),
            "ko_other_acc_mean": round(sum(r["ko_other"]["unseen_acc"] for r in ps) / len(ps), 5),
            "wrong_donor_acc_mean": round(sum(r["wrong_donor"]["unseen_acc"] for r in ps) / len(ps), 5),
            "per_seed": ps,
        }
    return res_3b


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-Gauntlet Exp 3: Second Independent Cross-Lab MoE Pair (Qwen1.5-MoE-A2.7B <-> OLMoE-1B-7B)")
    ap.add_argument("--out-dir", default="results/second_pair_olmoe_qwen15")
    ap.add_argument("--steps", type=int, default=250)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[pair2] Device={dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'})", flush=True)

    tok_q = AutoTokenizer.from_pretrained(QWEN15_ID, local_files_only=True)
    tok_o = AutoTokenizer.from_pretrained(OLMOE_ID, local_files_only=True)
    pad_q, pad_o = pad_id(tok_q), pad_id(tok_o)
    plan = _build_second_pair_plan(tok_q, tok_o, out_dir)

    # PHASE 1: Load Qwen1.5-MoE-A2.7B ONCE -> collect Q1.5 donor features (for Q1.5->OLMoE) + Part 3B Expert-Resident Donor!
    q15_cache_p = out_dir / "q15_donor_feats.pt"
    if not q15_cache_p.exists() or not (out_dir / "part3b_q15_donor_er.pt").exists():
        print(f"\n[pair2/1] Loading {QWEN15_ID} (bf16) on {dev}...", flush=True)
        lm_q, stack_q = _load_bf16_stack(QWEN15_ID, dev)
        if not q15_cache_p.exists():
            q15_feats = _collect_donor_bundle(stack_q, tok_q, pad_q, Q15_DONOR_LAYERS, plan, "samples_o", dev)
            torch.save(q15_feats, q15_cache_p)
        _run_part3b_expert_resident_q15_to_olm(stack_q, None, tok_q, tok_o, pad_q, pad_o, out_dir, dev, stage="donor")
        del lm_q, stack_q
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    q15_feats = torch.load(q15_cache_p, map_location="cpu", weights_only=False)

    # PHASE 2: Load OLMoE-1B-7B ONCE ->
    #   (i) collect OLMoE donor features (for OLMoE->Q1.5)
    #   (ii) train & eval Q1.5 -> OLMoE (Part 3A)
    #   (iii) eval Part 3B Expert-Resident Split Composition + Knockouts + SharedExpertOnly!
    olm_cache_p = out_dir / "olm_donor_feats.pt"
    p3a_qo_p = out_dir / "part3a_q15_to_olm.json"
    p3b_p = out_dir / "part3b_er.json"
    if not olm_cache_p.exists() or not p3a_qo_p.exists() or not p3b_p.exists():
        print(f"\n[pair2/2] Loading {OLMOE_ID} (bf16) on {dev}...", flush=True)
        lm_o, stack_o = _load_bf16_stack(OLMOE_ID, dev)
        if olm_cache_p.exists():
            olm_feats = torch.load(olm_cache_p, map_location="cpu", weights_only=False)
        else:
            olm_feats = _collect_donor_bundle(stack_o, tok_o, pad_o, OLM_DONOR_LAYERS, plan, "samples_q", dev)
            torch.save(olm_feats, olm_cache_p)

        if p3a_qo_p.exists():
            res_q15_to_olm = json.loads(p3a_qo_p.read_text())
        else:
            res_q15_to_olm = _eval_direction_natural(
                "q15_to_olm", stack_o, tok_o, tok_q, pad_o, OLM_READER_LAYERS, Q15_DONOR_LAYERS, plan, q15_feats, dev, steps=args.steps
            )
            p3a_qo_p.write_text(json.dumps(res_q15_to_olm, indent=2))
        if p3b_p.exists():
            res_3b = json.loads(p3b_p.read_text())
        else:
            res_3b = _run_part3b_expert_resident_q15_to_olm(None, stack_o, tok_q, tok_o, pad_q, pad_o, out_dir, dev, stage="receiver")
            p3b_p.write_text(json.dumps(res_3b, indent=2))
        del lm_o, stack_o
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    else:
        olm_feats = torch.load(olm_cache_p, map_location="cpu", weights_only=False)
        res_q15_to_olm = json.loads(p3a_qo_p.read_text())
        res_3b = json.loads(p3b_p.read_text())

    # PHASE 3: Load Qwen1.5-MoE-A2.7B ONCE -> train & eval reverse OLMoE -> Q1.5 (Part 3A)!
    p3a_oq_p = out_dir / "part3a_olm_to_q15.json"
    if p3a_oq_p.exists():
        res_olm_to_q15 = json.loads(p3a_oq_p.read_text())
    else:
        print(f"\n[pair2/3] Loading {QWEN15_ID} (bf16) on {dev} for reverse OLMoE -> Q1.5...", flush=True)
        lm_q, stack_q = _load_bf16_stack(QWEN15_ID, dev)
        res_olm_to_q15 = _eval_direction_natural(
            "olm_to_q15", stack_q, tok_q, tok_o, pad_q, Q15_READER_LAYERS, OLM_DONOR_LAYERS, plan, olm_feats, dev, steps=args.steps
        )
        p3a_oq_p.write_text(json.dumps(res_olm_to_q15, indent=2))
        del lm_q, stack_q
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "models": {"qwen15": QWEN15_ID, "olmoe": OLMOE_ID},
        "part_3a_natural_text": {"Q15_to_OLMoE": res_q15_to_olm, "OLMoE_to_Q15": res_olm_to_q15},
        "part_3b_expert_resident_split_compose": res_3b,
    }
    out_p = out_dir / "second_pair_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[pair2] Done in {summary['elapsed_s']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
