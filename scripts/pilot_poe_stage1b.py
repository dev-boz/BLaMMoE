"""Stage 1b — Capacity-Matched `sealed_v2` Byte-PoE Synergy Benchmark + Beam-Error Bound (Leap A).

Implements Round-3 audited Leap A Stage 1b (Claude §2 + Codex #2):
1. Uses the canonical shared `sealed_v2` split (`multidomain_v2_nq`: fit=21,000, val=4,500,
   sealed_v2=4,500 across `en, code, maths, de, zh`), restricting strictly to exact character-
   aligned positions (`known_bytes == b""`, ~95-98% of positions) so BOTH Nemotron's and Qwen's
   256-way next-byte log-distributions are **100% mathematically exact** (zero beam truncation!).
2. Caches exact 256-way byte log-probs on `fit / val / sealed_v2` for:
   - `Q_solo` (single-norm `resid_norm @ lm_head.T` via `ByteBucketProjector`)
   - `N_solo` + `h_N_final` (`[N, 2688]`)
   - For ALL 3 seeds `0, 1, 2` of the chosen v2 router (`vgru_vertical` or `vgru_reset`):
     `N_fused`, **`N_mean`** (fit-only `dommean` donor), and **`N_wrong`** (cross-domain wrong donor).
3. Trains ALL output-ensemble baselines strictly on `fit`, early-stopped on domain-macro `val`,
   and frozen before touching `sealed_v2`:
   - `SoloPoE_fixed` (0.5/0.5), `SoloPoE_linmix` (0.5/0.5), `SoloPoE_scalar` (fit/val scalar α,β,w)
   - **`SoloPoE_gate` (`G(N_solo, Q_solo)`)**: ~8k-param per-position `(α_t, β_t, w_lin_t)` gate
   - **`LateFusion_matched` (Claude's decisive control!)**: exact same 9 Qwen `moe_cum` states
     projected via the same WP4 ridge + `h_N_final` + 10-dim gate features -> 256-way byte delta
   - Symmetrically refitted **`G(N_fused, Q_solo)`**, **`G(N_mean, Q_solo)`**, **`G(N_wrong, Q_solo)`**
     for every seed `s in {0, 1, 2}`!
4. Pre-registered primary contrasts on `sealed_v2` (3-seed + document paired bootstrap CIs):
   - `G(N_fused, Q_solo) − G(N_solo, Q_solo)` (beats capacity-matched dynamic Solo-PoE?)
   - `G(N_fused, Q_solo) − G(N_mean, Q_solo)` (beats constant-donor PoE?)
   - `G(N_fused, Q_solo) − G(N_wrong, Q_solo)` (beats wrong-donor PoE?)
   - `G(N_fused, Q_solo) − LateFusion_matched` (beats matched-input late output fusion?)
5. Optional `--beam-check`: bounds multi-byte `ByteModelCursor` beam-pruning error (`max_beams=4,
   thresh=9.0` vs `max_beams=16, thresh=None`) on 10 `sealed_v2` docs (closing Round-3 Catch #10).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_poe_stage1b.py configs/pilot_qn.yaml --variant vgru_vertical --beam-check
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
    live_gen,
    midprobe,
    midrouter,
    multidomain as md,
    poe_synergy as ps,
    probe,
    twoway_poe as tp,
    vocab_bridge as vb,
)
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_midprobe import _auto_bw, _window_inputs
from scripts.pilot_probe import hf_id_of
from scripts.pilot_probe_bridge import known_bytes

LN2 = math.log(2.0)


def _load_v2_routers(ckpt: dict, variant: str, seeds: list[int], dev: torch.device) -> tuple[dict[int, torch.nn.Module], str, int]:
    raw_specs = [v if len(v) == 5 else (*v, "indep") for v in ckpt["variant_specs"]]
    vmap = {v[0]: v for v in raw_specs}
    _, fam, eg_dim, _, arch = vmap[variant]
    r_layers = list(ckpt["reader_layers"])
    d_layers = list(ckpt["donor_layers"])
    ta = ckpt["train_args"]
    out = {}
    for sd in seeds:
        if arch in ("vgru_vertical", "vgru_reset"):
            rtr = lc.VerticalGRURouter(
                r_layers, ckpt["d_model"], n_slots=len(d_layers),
                geom_only=False, d_proj=ta["d_proj"], dropout=ta["dropout"],
                null_bias_init=ta["null_bias_init"], extra_gate_dim=eg_dim,
                d_ctrl=ta.get("d_ctrl", 24), d_layer_emb=ta.get("d_layer_emb", 16),
                reset_state=(arch == "vgru_reset"),
            )
        else:
            rtr = midrouter.MultiLayerMidRouter(
                r_layers, ckpt["d_model"], n_slots=len(d_layers),
                geom_only=False, d_proj=ta["d_proj"], dropout=ta["dropout"],
                null_bias_init=ta["null_bias_init"], extra_gate_dim=eg_dim,
            )
        rtr.load_state_dict(ckpt["routers_by_seed"][str(sd)][variant])
        out[sd] = rtr.to(dev).eval()
    return out, fam, eg_dim


@torch.no_grad()
def _collect_byte_cache(
    cfg: PilotConfig,
    out_dir: Path,
    variant: str,
    seeds: list[int],
    dev: torch.device,
) -> dict:
    """Collect exact 256-way next-byte log-probs on fit/val/sealed_v2 for Q_solo, N_solo (+ h_N_final),
    and 3-seed N_fused / N_mean / N_wrong. Cached to disk so Stage 1b & Stage 2 share it cleanly!"""
    cache_p = out_dir / f"poe_byte_cache_{variant}.pt"
    if cache_p.exists():
        print(f"[stage1b] Loading cached exact byte log-probs from {cache_p}", flush=True)
        return torch.load(cache_p, map_location="cpu", weights_only=False)

    t0 = time.time()
    ckpt = torch.load(out_dir / "multidomain_all_seeds_ckpt.pt", map_location="cpu", weights_only=False)
    reader, donor = ckpt["reader"], ckpt["donor"]
    r_layers, d_layers = list(ckpt["reader_layers"]), list(ckpt["donor_layers"])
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
    all_wins = fit_wins + val_wins + seal_wins
    dom_all = [r["domain"] for r in all_wins for _ in r["samples"]]
    dom_fit = dom_all[fit_sl]
    dom_val = dom_all[val_sl]

    # Exact tokenizers & ByteBucketProjectors
    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[donor]))
    n_head_r = json.loads((Path(cfg.models[reader]) / "config.json").read_text())["vocab_size"]
    d_dense = torch.load(Path(cfg.models[donor]) / "dense.pt", map_location="cpu", weights_only=True)
    d_head_w = d_dense["lm_head.weight"]
    spell_r = vb.vocab_bytes(tok_r, n_head_r)
    spell_d = vb.vocab_bytes(tok_d, d_head_w.shape[0])
    eos_r = {int(tok_r.eos_token_id)} if tok_r.eos_token_id is not None else set()
    eos_d = {int(tok_d.eos_token_id)} if tok_d.eos_token_id is not None else set()
    bproj_r = ps.ByteBucketProjector(spell_r, eos_ids=eos_r)
    bproj_d = ps.ByteBucketProjector(spell_d, eos_ids=eos_d)

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    with train_jl.open() as f:
        texts_tr = [json.loads(ln)["text"] for ln in f]
    vr = load_views(views_path(train_jl, reader))
    vd = load_views(views_path(train_jl, donor))
    kb_all = known_bytes(all_wins, texts_tr, vr, vd, spell_r, spell_d)["fresh"]
    aligned = torch.tensor([len(k) == 0 for k in kb_all], dtype=torch.bool)
    all_rows, all_pos, all_tgts = _window_inputs(all_wins, vr)
    tgts_flat = [t for ts in all_tgts for t in ts]
    b_tgt = torch.tensor([spell_r[t][0] if spell_r[t] else 0 for t in tgts_flat], dtype=torch.long)
    has_tgt_b = torch.tensor([bool(spell_r[t]) for t in tgts_flat], dtype=torch.bool)
    valid_pos = aligned & has_tgt_b
    print(f"[stage1b] Exact-aligned byte positions: {int(valid_pos.sum())}/{len(valid_pos)} ({float(valid_pos.float().mean()):.1%})", flush=True)

    # 1) Exact Q_solo 256-way byte log-probs from single-norm resid_norm + dense.pt lm_head!
    print("[stage1b] Computing exact Q_solo 256-way byte log-probs (single-norm)...", flush=True)
    resid_norm_all = MD["all"]["resid_norm"]
    w_d = d_head_w.float().to(dev)
    q_logp_chunks = []
    for s in range(0, len(resid_norm_all), 256):
        logits_d = F.linear(resid_norm_all[s:s + 256].float().to(dev), w_d)
        q_logp_chunks.append(bproj_d.logits_to_byte_logprobs(logits_d).to(torch.float16).cpu())
    log_p_q_all = torch.cat(q_logp_chunks, dim=0)  # [N_all, 256] fp16
    del d_dense, d_head_w, w_d, q_logp_chunks, resid_norm_all

    # 2) Balanced 5-domain WP4 ridges + fit-only domain means + cross-domain wrong pairs per split!
    routers, fam, eg_dim = _load_v2_routers(ckpt, variant, seeds, dev)
    H_all = _stack_family_raw(MD["all"], d_layers, fam)
    ridge_cache = out_dir / f"ridges_{fam}.pt"
    if ridge_cache.exists():
        rc = torch.load(ridge_cache, map_location="cpu", weights_only=False)
        W_eff = {l: t.to(dev) for l, t in rc["W_eff"].items()}
        b_eff = {l: t.to(dev) for l, t in rc["b_eff"].items()}
    else:
        y_fit = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}
        y_val = {l: MR["all"]["layers"][l]["x"][val_sl] for l in r_layers}
        Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
        for ki in range(H_all.shape[1]):
            aff_l, _ = md.fit_mid_ridge_balanced(
                H_all[fit_sl, ki].to(dev, torch.float32), y_fit, dom_fit,
                H_all[val_sl, ki].to(dev, torch.float32), y_val, dom_val,
            )
            for l in r_layers:
                Wb[l].append(aff_l[l][0].to(torch.bfloat16))
                bb[l].append(aff_l[l][1].to(torch.bfloat16))
        W_eff = {l: torch.stack(Wb[l], dim=0).to(dev) for l in r_layers}
        b_eff = {l: torch.stack(bb[l], dim=0).to(dev) for l in r_layers}
        H_mean_global = H_all[fit_sl].float().mean(0, keepdim=True).to(torch.bfloat16)
        torch.save({
            "W_eff": {l: t.cpu() for l, t in W_eff.items()},
            "b_eff": {l: t.cpu() for l, t in b_eff.items()},
            "H_mean": H_mean_global.cpu(),
        }, ridge_cache)
        del y_fit, y_val

    # Fit-only per-domain mean H (causal!) and strictly disjoint wrong-donor map per split
    dom_mu_h = {
        d: H_all[fit_sl][[i for i, x in enumerate(dom_fit) if x == d]].float().mean(0, keepdim=True).to(torch.bfloat16)
        for d in md.DOMAINS_5
    }
    H_dommean_all = torch.cat([dom_mu_h[d] for d in dom_all], dim=0).contiguous()

    # Build within-split cross-source wrong-donor map (no leakage across fit/val/sealed!)
    wr_parts, cl_seal = [], []
    off = 0
    for sp_name, wins_sp in (("fit", fit_wins), ("val", val_wins), ("sealed_test", seal_wins)):
        wl = [r["window"] for r in wins_sp for _ in r["samples"]]
        wr, cl = probe.pair_partner(wl, {r["window"]: r["source"] for r in wins_sp}, seed=7)
        wr_parts.append(torch.tensor([off + j for j in wr], dtype=torch.long))
        if sp_name == "sealed_test":
            cl_seal = cl
        off += len(wl)
    wr_idx_all = torch.cat(wr_parts, dim=0)

    # Pre-project final-layer Qwen MoE predictions for Claude's LateFusionByteHead control
    last_l = r_layers[-1]
    W_last = W_eff[last_l].float()
    b_last = b_eff[last_l].float()
    q_preds_final_chunks = []
    for s in range(0, len(H_all), 512):
        hb = H_all[s:s + 512].to(dev, torch.float32)
        q_preds_final_chunks.append((torch.einsum("mkd,kdo->mko", hb, W_last) + b_last[None]).to(torch.bfloat16).cpu())
    q_preds_final = torch.cat(q_preds_final_chunks, dim=0)  # [N_all, K, D_n] bf16
    del q_preds_final_chunks

    conf_mu, conf_sd = ckpt["conf_mu"], ckpt["conf_sd"]
    conf_all = (MD["all"]["conf"].float() - conf_mu) / conf_sd
    conf_dom_means = {
        d: conf_all[fit_sl][[i for i, x in enumerate(dom_fit) if x == d]].mean(dim=0, keepdim=True)
        for d in md.DOMAINS_5
    }
    conf_dm_all = torch.cat([conf_dom_means[d] for d in dom_all], dim=0)

    p_ok = midrouter.SlotProjector(H_all.contiguous(), W_eff, b_eff, extra_gate=conf_all if eg_dim > 0 else None)
    p_dm = midrouter.SlotProjector(H_dommean_all, W_eff, b_eff, extra_gate=conf_dm_all if eg_dim > 0 else None)
    p_wr = midrouter.SlotProjector(H_all.contiguous(), W_eff, b_eff, index_map=wr_idx_all, extra_gate=conf_all if eg_dim > 0 else None)
    del MR, MD
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 3) Stream all 30,000 positions through frozen Nemotron ONCE (collecting N_solo, h_N_final, and 3-seed ok/mean/wrong!)
    print(f"[stage1b] Loading reader ({reader}) to stream 30,000 pos x {len(seeds)} seeds ({variant})...", flush=True)
    stack = HFStack(load_quantized(cfg.models[reader], dev))
    pad_r = pad_id(tok_r)
    min_l = r_layers[0]
    nonempty = [(r, ps_w, ts) for r, ps_w, ts in zip(all_rows, all_pos, all_tgts, strict=True) if ps_w]
    bw = _auto_bw(all_wins, max_samples=100)

    log_p_n_solo_list, h_n_final_list = [], []
    log_p_nf = {sd: [] for sd in seeds}
    log_p_nm = {sd: [] for sd in seeds}
    log_p_nw = {sd: [] for sd in seeds}

    offset = 0
    for bi, s in enumerate(range(0, len(nonempty), bw)):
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
        h_n_final_list.append(hb[0].to(torch.bfloat16).cpu())
        log_p_n_solo_list.append(bproj_r.logits_to_byte_logprobs(stack.head(hb[0])).to(torch.float16).cpu())
        del hb

        pk_ok = p_ok.for_batch(r_layers, sl_b, dev, base_h.dtype)
        pk_dm = p_dm.for_batch(r_layers, sl_b, dev, base_h.dtype)
        pk_wr = p_wr.for_batch(r_layers, sl_b, dev, base_h.dtype)
        eb = [p_ok.for_batch_extra(sl_b, dev), p_dm.for_batch_extra(sl_b, dev), p_wr.for_batch_extra(sl_b, dev)] if eg_dim > 0 else None

        for sd in seeds:
            rtr = routers[sd]
            h_cm, _ = midrouter._propagate_routers_batch(
                stack, [rtr, rtr, rtr], base_h, past, win_idx, pos_idx,
                [pk_ok, pk_dm, pk_wr], r_layers, return_weights=False, extra_batch=eb,
            )
            log_p_nf[sd].append(bproj_r.logits_to_byte_logprobs(stack.head(h_cm[0])).to(torch.float16).cpu())
            log_p_nm[sd].append(bproj_r.logits_to_byte_logprobs(stack.head(h_cm[1])).to(torch.float16).cpu())
            log_p_nw[sd].append(bproj_r.logits_to_byte_logprobs(stack.head(h_cm[2])).to(torch.float16).cpu())
            del h_cm
        del pk_ok, pk_dm, pk_wr, eb, past, x_clean, base_h
        offset += M
        if (bi + 1) % 50 == 0 or s + bw >= len(nonempty):
            print(f"  [stage1b stream] {offset}/{len(tgts_flat)} pos ({time.time() - t0:.1f}s)", flush=True)

    del stack
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    payload = {
        "variant": variant, "seeds": seeds, "split_lens": sl,
        "valid_pos": valid_pos, "b_tgt": b_tgt, "dom_all": dom_all,
        "seal_srcs": [r["source"] for r in seal_wins for _ in r["samples"]],
        "seal_cl": cl_seal,
        "log_p_q": log_p_q_all,
        "log_p_n_solo": torch.cat(log_p_n_solo_list, dim=0),
        "h_n_final": torch.cat(h_n_final_list, dim=0),
        "q_preds_final": q_preds_final,
        "log_p_n_fused": {sd: torch.cat(log_p_nf[sd], dim=0) for sd in seeds},
        "log_p_n_mean": {sd: torch.cat(log_p_nm[sd], dim=0) for sd in seeds},
        "log_p_n_wrong": {sd: torch.cat(log_p_nw[sd], dim=0) for sd in seeds},
    }
    torch.save(payload, cache_p)
    print(f"[stage1b] Saved exact byte cache -> {cache_p} in {time.time() - t0:.1f}s", flush=True)
    return payload


@torch.no_grad()
def _run_beam_error_check(cfg: PilotConfig, out_dir: Path, variant: str, dev: torch.device, n_docs: int = 10) -> dict:
    """Measure exact beam truncation error of ByteModelCursor (max_beams=4, thresh=9.0 vs
    max_beams=16, thresh=None) on 10 sealed_v2 documents (2 per domain; closes Round-3 Catch #10)."""
    print(f"\n[beam_check] Comparing max_beams=4 (thresh=9.0) vs max_beams=16 (unpruned) on {n_docs} sealed_v2 docs...", flush=True)
    plan = json.loads((out_dir / "plan.json").read_text())
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    with train_jl.open() as f:
        texts_tr = [json.loads(ln)["text"] for ln in f]
    # Pick 2 sealed_v2 docs per domain
    chosen = []
    for d in md.DOMAINS_5:
        wins_d = [r for r in plan["splits"]["sealed_test"] if r["domain"] == d][: max(1, n_docs // 5)]
        chosen.extend(wins_d)

    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_n)
    vidx_n = tp.VocabByteIndex(spell_n, eos_ids={int(tok_n.eos_token_id)})
    n_stack = HFStack(load_quantized(cfg.models["n"], dev))

    diffs = []
    b4_list, b16_list = [], []
    for r in chosen:
        txt = texts_tr[r["window"]]
        pt = txt[:240]
        tgt_b = txt[240:].encode("utf-8")[:36]
        if len(tgt_b) < 12:
            continue
        ids0 = tok_n.encode(pt, add_special_tokens=False)
        cache: dict[tuple[int, ...], torch.Tensor] = {}
        def step_n(ids: list[int]) -> torch.Tensor:
            k = tuple(ids)
            p = cache.get(k)
            if p is None:
                logits, _ = live_gen.receiver_step_logits(n_stack, ids)
                p = F.softmax(logits.double(), dim=-1).cpu()
                cache[k] = p
            return p

        def _score(max_beams: int, thresh: float | None) -> float:
            cur = tp.ByteModelCursor(vidx_n, step_n, ids0, max_beams=max_beams, rel_beam_log_thresh=thresh)
            pend = b""
            bits = 0.0
            for b in tgt_b:
                vm = tp.valid_next_utf8_mask(pend)
                p = cur.next_byte_probs() * vm.double()
                p = p / p.sum().clamp_min(1e-30)
                bits += -math.log(max(float(p[b]), 1e-30)) / LN2
                pend = tp.update_pending_utf8(pend, b)
                cur.advance(b)
            return bits / len(tgt_b)

        b4 = _score(4, 9.0)
        b16 = _score(16, None)
        b4_list.append(b4); b16_list.append(b16); diffs.append(b4 - b16)
    del n_stack
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    abs_diffs = [abs(x) for x in diffs]
    res = {
        "n_docs": len(diffs),
        "mean_bpb_beams4": round(sum(b4_list) / max(1, len(b4_list)), 5),
        "mean_bpb_beams16": round(sum(b16_list) / max(1, len(b16_list)), 5),
        "mean_signed_diff_b4_minus_b16": round(sum(diffs) / max(1, len(diffs)), 6),
        "mean_abs_diff": round(sum(abs_diffs) / max(1, len(abs_diffs)), 6),
        "max_abs_diff": round(max(abs_diffs) if abs_diffs else 0.0, 6),
    }
    print(f"[beam_check] b4={res['mean_bpb_beams4']:.5f} vs b16={res['mean_bpb_beams16']:.5f} | "
          f"signed={res['mean_signed_diff_b4_minus_b16']:+.6f} | max_abs={res['max_abs_diff']:.6f}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 1b Capacity-Matched sealed_v2 Byte-PoE Synergy Benchmark.")
    ap.add_argument("config")
    ap.add_argument("--variant", default="vgru_vertical")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--head-steps", type=int, default=400)
    ap.add_argument("--beam-check", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / "multidomain_v2_nq"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    C = _collect_byte_cache(cfg, out_dir, args.variant, seeds, dev)
    sl = C["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    fit_sl = slice(0, n_fit)
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)

    # Filter strictly to exact character-aligned byte positions (zero approximation!)
    vm_fit = C["valid_pos"][fit_sl]
    vm_val = C["valid_pos"][val_sl]
    vm_seal = C["valid_pos"][seal_sl]
    idx_fit = torch.nonzero(vm_fit, as_tuple=False).squeeze(-1)
    idx_val = torch.nonzero(vm_val, as_tuple=False).squeeze(-1)
    idx_seal = torch.nonzero(vm_seal, as_tuple=False).squeeze(-1)

    def _sp(t: torch.Tensor, sp: str) -> torch.Tensor:
        if sp == "fit":
            return t[fit_sl][idx_fit]
        if sp == "val":
            return t[val_sl][idx_val]
        return t[seal_sl][idx_seal]

    dom_fit = [C["dom_all"][fit_sl][i] for i in idx_fit.tolist()]
    dom_val = [C["dom_all"][val_sl][i] for i in idx_val.tolist()]
    dom_seal = [C["dom_all"][seal_sl][i] for i in idx_seal.tolist()]
    seal_srcs = [C["seal_srcs"][i] for i in idx_seal.tolist()]
    seal_cl = [C["seal_cl"][i] for i in idx_seal.tolist()]

    y_fit, y_val, y_seal = _sp(C["b_tgt"], "fit"), _sp(C["b_tgt"], "val"), _sp(C["b_tgt"], "seal")
    lq_fit, lq_val, lq_seal = _sp(C["log_p_q"], "fit"), _sp(C["log_p_q"], "val"), _sp(C["log_p_q"], "seal")
    ln_s_fit, ln_s_val, ln_s_seal = _sp(C["log_p_n_solo"], "fit"), _sp(C["log_p_n_solo"], "val"), _sp(C["log_p_n_solo"], "seal")
    hn_fit, hn_val, hn_seal = _sp(C["h_n_final"], "fit"), _sp(C["h_n_final"], "val"), _sp(C["h_n_final"], "seal")
    qp_fit, qp_val, qp_seal = _sp(C["q_preds_final"], "fit"), _sp(C["q_preds_final"], "val"), _sp(C["q_preds_final"], "seal")

    def _fit_and_score_gate(ln_f, ln_v, ln_s, *, scalar_only: bool = False, seed: int = 0) -> tuple[torch.Tensor, dict, ps.BytePoEGateHead, torch.Tensor, torch.Tensor]:
        ff_raw = ps.pair_byte_features(ln_f, lq_fit)
        fv_raw = ps.pair_byte_features(ln_v, lq_val)
        fs_raw = ps.pair_byte_features(ln_s, lq_seal)
        mu, sd, [ff, fv, fs] = md.standardize_extra(ff_raw, fv_raw, fs_raw)
        head = ps.BytePoEGateHead(in_dim=10, hidden=64, dropout=0.15, scalar_only=scalar_only)
        data = {"fit": (ln_f, lq_fit, ff), "val": (ln_v, lq_val, fv), "seal": (ln_s, lq_seal, fs)}
        def _fwd(sp, idx, d):
            a, b, c = data[sp]
            return head(a[idx].to(d), b[idx].to(d), c[idx].to(d))
        st = ps.train_byte_head(head, _fwd, y_fit, y_val, dom_fit, dom_val, steps=args.head_steps, seed=seed, device=dev)
        with torch.no_grad():
            head.eval()
            logp_s = head(ln_s.to(dev), lq_seal.to(dev), fs.to(dev)).cpu()
            nats_s = F.nll_loss(logp_s, y_seal, reduction="none")
        return nats_s, st, head, mu, sd

    print(f"\n[stage1b] Training capacity-matched output-ensemble gates on fit={len(y_fit)}, val={len(y_val)} -> scoring sealed_v2={len(y_seal)}...", flush=True)
    # Fixed baselines on sealed_v2
    nats_n_solo = F.nll_loss(F.log_softmax(ln_s_seal.float(), dim=-1), y_seal, reduction="none")
    nats_q_solo = F.nll_loss(F.log_softmax(lq_seal.float(), dim=-1), y_seal, reduction="none")
    nats_solo_poe50 = F.nll_loss(F.log_softmax(0.5 * ln_s_seal.float() + 0.5 * lq_seal.float(), dim=-1), y_seal, reduction="none")
    p_slin = 0.5 * F.softmax(ln_s_seal.float(), dim=-1) + 0.5 * F.softmax(lq_seal.float(), dim=-1)
    nats_solo_lin50 = F.nll_loss(torch.log(p_slin.clamp_min(1e-30)), y_seal, reduction="none")

    # Fit scalar-calibrated SoloPoE, dynamic per-position SoloPoE_gate, and Claude's LateFusion_matched (3 seeds!)
    nats_solo_scalar_s, nats_solo_gate_s, nats_late_s = [], [], []
    saved_solo_gates = {}
    for sd in seeds:
        ns_sc, st_sc, _, _, _ = _fit_and_score_gate(ln_s_fit, ln_s_val, ln_s_seal, scalar_only=True, seed=sd)
        ns_gt, st_gt, h_gt, mu_g, sd_g = _fit_and_score_gate(ln_s_fit, ln_s_val, ln_s_seal, scalar_only=False, seed=sd)
        nats_solo_scalar_s.append(ns_sc)
        nats_solo_gate_s.append(ns_gt)
        saved_solo_gates[str(sd)] = {
            "state": {k: v.detach().cpu() for k, v in h_gt.state_dict().items()},
            "feat_mu": mu_g.cpu(), "feat_sd": sd_g.cpu(), "val": st_gt,
        }

        # Claude's LateFusionByteHead (exact same 9 Qwen moe_cum ridge preds + h_N_final + 10-dim gate feats!)
        ff_raw = ps.pair_byte_features(ln_s_fit, lq_fit)
        fv_raw = ps.pair_byte_features(ln_s_val, lq_val)
        fs_raw = ps.pair_byte_features(ln_s_seal, lq_seal)
        _, _, [ff, fv, fs] = md.standardize_extra(ff_raw, fv_raw, fs_raw)
        lf = ps.LateFusionByteHead(hn_fit.shape[-1], qp_fit.shape[1], feat_dim=10, d_bottleneck=64, dropout=0.2)
        lf.gate_head.load_state_dict(h_gt.state_dict())  # warm-start from SoloPoE_gate!
        lf_data = {
            "fit": (ln_s_fit, lq_fit, ff, hn_fit, qp_fit),
            "val": (ln_s_val, lq_val, fv, hn_val, qp_val),
            "seal": (ln_s_seal, lq_seal, fs, hn_seal, qp_seal),
        }
        def _fwd_lf(sp, idx, d):
            a, b, c, h, q = lf_data[sp]
            return lf(a[idx].to(d), b[idx].to(d), c[idx].to(d), h[idx].to(d), q[idx].to(d))
        st_lf = ps.train_byte_head(lf, _fwd_lf, y_fit, y_val, dom_fit, dom_val, steps=args.head_steps, lr=1.5e-3, seed=sd, device=dev)
        with torch.no_grad():
            lf.eval()
            logp_lf = lf(ln_s_seal.to(dev), lq_seal.to(dev), fs.to(dev), hn_seal.to(dev), qp_seal.to(dev)).cpu()
            nats_late_s.append(F.nll_loss(logp_lf, y_seal, reduction="none"))
        print(f"  [seed {sd}] SoloScalar val={st_sc['best_val_bpb']:.4f} | SoloGate val={st_gt['best_val_bpb']:.4f} | LateFusion val={st_lf['best_val_bpb']:.4f}", flush=True)

    # Save frozen SoloPoE_gate checkpoints for Stage 2 PoE-Complementarity training!
    torch.save({"seeds": seeds, "gates_by_seed": saved_solo_gates}, out_dir / f"solo_poe_gate_{args.variant}.pt")

    # Symmetrically fit & score G(N_fused, Q_solo), G(N_mean, Q_solo), G(N_wrong, Q_solo) + fixed 50/50 PoE per seed!
    nats_nf_solo_s, nats_nf_poe50_s, nats_nf_gate_s = [], [], []
    nats_nm_poe50_s, nats_nm_gate_s = [], []
    nats_nw_poe50_s, nats_nw_gate_s = [], []
    for sd in seeds:
        lnf_f, lnf_v, lnf_s = _sp(C["log_p_n_fused"][sd], "fit"), _sp(C["log_p_n_fused"][sd], "val"), _sp(C["log_p_n_fused"][sd], "seal")
        lnm_f, lnm_v, lnm_s = _sp(C["log_p_n_mean"][sd], "fit"), _sp(C["log_p_n_mean"][sd], "val"), _sp(C["log_p_n_mean"][sd], "seal")
        lnw_f, lnw_v, lnw_s = _sp(C["log_p_n_wrong"][sd], "fit"), _sp(C["log_p_n_wrong"][sd], "val"), _sp(C["log_p_n_wrong"][sd], "seal")

        nats_nf_solo_s.append(F.nll_loss(F.log_softmax(lnf_s.float(), dim=-1), y_seal, reduction="none"))
        nats_nf_poe50_s.append(F.nll_loss(F.log_softmax(0.5 * lnf_s.float() + 0.5 * lq_seal.float(), dim=-1), y_seal, reduction="none"))
        nats_nm_poe50_s.append(F.nll_loss(F.log_softmax(0.5 * lnm_s.float() + 0.5 * lq_seal.float(), dim=-1), y_seal, reduction="none"))
        nats_nw_poe50_s.append(F.nll_loss(F.log_softmax(0.5 * lnw_s.float() + 0.5 * lq_seal.float(), dim=-1), y_seal, reduction="none"))

        g_nf, st_nf, _, _, _ = _fit_and_score_gate(lnf_f, lnf_v, lnf_s, seed=sd)
        g_nm, st_nm, _, _, _ = _fit_and_score_gate(lnm_f, lnm_v, lnm_s, seed=sd)
        g_nw, st_nw, _, _, _ = _fit_and_score_gate(lnw_f, lnw_v, lnw_s, seed=sd)
        nats_nf_gate_s.append(g_nf)
        nats_nm_gate_s.append(g_nm)
        nats_nw_gate_s.append(g_nw)
        print(f"  [seed {sd} fused] G(N_fused,Q) val={st_nf['best_val_bpb']:.4f} | G(N_mean,Q) val={st_nm['best_val_bpb']:.4f} | G(N_wrong,Q) val={st_nw['best_val_bpb']:.4f}", flush=True)

    # Stack [S, N_seal] and compute exact 3-seed+doc paired bootstrap CIs on sealed_v2!
    S = len(seeds)
    arms = {
        "n_solo": torch.stack([nats_n_solo] * S),
        "q_solo": torch.stack([nats_q_solo] * S),
        "n_fused": torch.stack(nats_nf_solo_s),
        "solo_poe50": torch.stack([nats_solo_poe50] * S),
        "solo_lin50": torch.stack([nats_solo_lin50] * S),
        "solo_scalar": torch.stack(nats_solo_scalar_s),
        "solo_gate": torch.stack(nats_solo_gate_s),
        "late_fusion_matched": torch.stack(nats_late_s),
        "fused_poe50": torch.stack(nats_nf_poe50_s),
        "mean_poe50": torch.stack(nats_nm_poe50_s),
        "wrong_poe50": torch.stack(nats_nw_poe50_s),
        "fused_gate": torch.stack(nats_nf_gate_s),
        "mean_gate": torch.stack(nats_nm_gate_s),
        "wrong_gate": torch.stack(nats_nw_gate_s),
    }

    contrasts_spec = [
        ("n_fused_minus_n_solo", "n_fused", "n_solo", seal_srcs),
        ("solo_gate_minus_solo_poe50", "solo_gate", "solo_poe50", seal_srcs),
        ("late_fusion_minus_solo_gate", "late_fusion_matched", "solo_gate", seal_srcs),
        ("fused_poe50_minus_solo_poe50", "fused_poe50", "solo_poe50", seal_srcs),
        ("fused_poe50_minus_mean_poe50", "fused_poe50", "mean_poe50", seal_srcs),
        ("fused_poe50_minus_wrong_poe50", "fused_poe50", "wrong_poe50", seal_cl),
        ("PRIMARY_fused_gate_minus_solo_gate", "fused_gate", "solo_gate", seal_srcs),
        ("PRIMARY_fused_gate_minus_mean_gate", "fused_gate", "mean_gate", seal_srcs),
        ("PRIMARY_fused_gate_minus_wrong_gate", "fused_gate", "wrong_gate", seal_cl),
        ("PRIMARY_fused_gate_minus_late_fusion", "fused_gate", "late_fusion_matched", seal_srcs),
    ]

    summary = {
        "variant": args.variant, "seeds": seeds,
        "n_aligned_fit": len(y_fit), "n_aligned_val": len(y_val), "n_aligned_sealed": len(y_seal),
        "sealed_bpb": {k: round(float((v / LN2).mean()), 5) for k, v in arms.items()},
        "pooled_contrasts": {}, "per_domain_contrasts": {},
    }
    print(f"\n==================== STAGE 1b SEALED_V2 SUMMARY ({args.variant}, n={len(y_seal)} exact aligned bytes, 3 seeds) ====================", flush=True)
    for k, v in summary["sealed_bpb"].items():
        print(f"  {k:22s}: {v:.5f} bits/byte", flush=True)
    print("\n--- PAIRED 3-SEED+DOC CONTRASTS ON SEALED_V2 (bits/byte) ---", flush=True)
    for cname, a, b, grps in contrasts_spec:
        ci = probe.seed_doc_bootstrap(arms[a], arms[b], grps)
        summary["pooled_contrasts"][cname] = ci
        ps_s = [round(x, 5) for x in ci["per_seed"]]
        print(f"  {cname:38s}: {ci['diff']:+.5f} [{ci['lo']:+.5f},{ci['hi']:+.5f}] seeds={ps_s}", flush=True)

    for d in md.DOMAINS_5:
        idx_d = [i for i, x in enumerate(dom_seal) if x == d]
        srcs_d = [seal_srcs[i] for i in idx_d]
        cl_d = [seal_cl[i] for i in idx_d]
        d_out = {
            "n": len(idx_d),
            "bpb": {k: round(float((v[:, idx_d] / LN2).mean()), 5) for k, v in arms.items()},
            "contrasts": {},
        }
        for cname, a, b, grps in contrasts_spec:
            g_d = cl_d if grps is seal_cl else srcs_d
            d_out["contrasts"][cname] = probe.seed_doc_bootstrap(arms[a][:, idx_d], arms[b][:, idx_d], g_d)
        summary["per_domain_contrasts"][d] = d_out

    if args.beam_check:
        summary["beam_error_check"] = _run_beam_error_check(cfg, out_dir, args.variant, dev, n_docs=10)

    out_p = out_dir / f"poe_stage1b_{args.variant}.json"
    out_p.write_text(json.dumps(summary, indent=2))
    torch.save({
        "variant": args.variant, "seeds": seeds,
        "dom_seal": dom_seal, "seal_srcs": seal_srcs, "seal_cl": seal_cl,
        "arms": {k: v.cpu() for k, v in arms.items()},
    }, out_dir / f"poe_stage1b_nats_{args.variant}.pt")
    print(f"\nSTAGE 1b COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
