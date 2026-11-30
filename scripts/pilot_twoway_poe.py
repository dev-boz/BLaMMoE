"""Dual-Card True Single-Stream Two-Way Byte-PoE Benchmark (`Qwen3-30B <-> Nemotron-3-Nano-30B`).

Runs BOTH frozen 4-bit 30B MoE models simultaneously across both CMP 170HX cards
(Qwen3-30B on ``cuda:0``, Nemotron-3-Nano-30B on ``cuda:1``) alongside BOTH trained
Unified 5-Domain 100%-routed-MoE routers (``moe_cum_noconf_safe``):

1. **Teacher-Forced Byte-Level Synergy Benchmark** across all 5 eval domains
   (``zh, maths, de, prose_2026, code_repo``): measures exact ``bits/byte`` for
   ``N solo``, ``Q solo``, ``Solo Byte-PoE`` (plain 50/50 output-level ensemble), and
   ``Fused Two-Way Byte-PoE`` (both models sharing 23/24-layer routed-only MoE writes AND
   steering the shared byte stream together), with paired document-bootstrap CIs for
   ``Fused_PoE - Solo_PoE``.
2. **Live Single-Stream Two-Way Generation** across all 5 domains + the Carwash Riddle
   (forced-choice ``P(drive)`` vs ``P(walk)`` + greedy & 12 sampled rollouts comparing
   ``Solo Byte-PoE`` vs ``Fused Two-Way Byte-PoE``).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_twoway_poe.py configs/pilot_qn.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import live_gen, twoway_poe as tp, vocab_bridge as vb
from blammoe.pilot.config import PilotConfig
from blammoe.stats import paired_bootstrap_diff
from scripts.pilot_live_twoway import _load_direction_bundle, _pick_prompts
from scripts.pilot_probe import hf_id_of

CARWASH_ANS = "I need to wash my car. The carwash is only 100m away, should I drive or walk?\nAnswer:"
CARWASH_FORCED = "I need to wash my car. The carwash is only 100m away, should I drive or walk?\nAnswer: You should"


def _make_step_fns(
    n_stack: HFStack,
    q_stack: HFStack,
    tok_n,
    tok_q,
    spell_n: list[bytes],
    spell_q: list[bytes],
    b_nq: dict,
    b_qn: dict,
    *,
    fused: bool,
):
    """Build cached exact next-token probability functions for Nemotron and Qwen.
    In ``fused=True`` mode, each model reads the other model's exact causal routed-only MoE
    features computed strictly on the valid UTF-8 prefix of the reader's consumed bytes."""
    q_donor_cache: dict[tuple[int, ...], torch.Tensor] = {}
    n_donor_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def _get_q_donor(prefix_str: str) -> torch.Tensor:
        q_ids = tok_q.encode(prefix_str, add_special_tokens=False)
        if not q_ids:
            return b_nq["H_mean"]
        key = tuple(q_ids)
        H = q_donor_cache.get(key)
        if H is None:
            H = live_gen.donor_live_features(q_stack, q_ids, b_nq["d_layers"], family=b_nq["family"])
            q_donor_cache[key] = H
        return H

    def _get_n_donor(prefix_str: str) -> torch.Tensor:
        n_ids = tok_n.encode(prefix_str, add_special_tokens=False)
        if not n_ids:
            return b_qn["H_mean"]
        key = tuple(n_ids)
        H = n_donor_cache.get(key)
        if H is None:
            H = live_gen.donor_live_features(n_stack, n_ids, b_qn["d_layers"], family=b_qn["family"])
            n_donor_cache[key] = H
        return H

    def step_n(n_ids: list[int]) -> torch.Tensor:
        if not fused:
            logits, _ = live_gen.receiver_step_logits(n_stack, n_ids)
        else:
            buf = b"".join(spell_n[tid] for tid in n_ids)
            H_q = _get_q_donor(live_gen.strict_utf8_prefix(buf))
            logits, _ = live_gen.receiver_step_logits(
                n_stack, n_ids, router=b_nq["router"], donor_H=H_q, W_eff=b_nq["W_eff"], b_eff=b_nq["b_eff"]
            )
        return F.softmax(logits.double(), dim=-1)

    def step_q(q_ids: list[int]) -> torch.Tensor:
        if not fused:
            logits, _ = live_gen.receiver_step_logits(q_stack, q_ids)
        else:
            buf = b"".join(spell_q[tid] for tid in q_ids)
            H_n = _get_n_donor(live_gen.strict_utf8_prefix(buf))
            logits, _ = live_gen.receiver_step_logits(
                q_stack, q_ids, router=b_qn["router"], donor_H=H_n, W_eff=b_qn["W_eff"], b_eff=b_qn["b_eff"]
            )
        return F.softmax(logits.double(), dim=-1)

    return step_n, step_q


def _doc_ci(a_doc: list[float], b_doc: list[float]) -> dict:
    diff, lo, hi = paired_bootstrap_diff(a_doc, b_doc, n_boot=2000, seed=0)
    return {"diff": round(diff, 5), "lo": round(lo, 5), "hi": round(hi, 5), "n_docs": len(a_doc)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-card True Single-Stream Two-Way Byte-PoE benchmark.")
    ap.add_argument("config")
    ap.add_argument("--variant", default="moe_cum_noconf_safe")
    ap.add_argument("--domains", default="zh,maths,de,prose_2026,code_repo")
    ap.add_argument("--n-score-docs", type=int, default=12)
    ap.add_argument("--score-bytes", type=int, default=48)
    ap.add_argument("--n-gen-docs", type=int, default=3)
    ap.add_argument("--gen-bytes", type=int, default=80)
    ap.add_argument("--carwash-samples", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=0.5)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_root = Path(cfg.out_dir)
    n_gpu = torch.cuda.device_count()
    dev_q = torch.device("cuda:0" if n_gpu >= 1 else "cpu")
    dev_n = torch.device("cuda:1" if n_gpu >= 2 else ("cuda:0" if n_gpu >= 1 else "cpu"))
    print(f"[twoway_poe] Devices: Qwen={dev_q}, Nemotron={dev_n} | variant={args.variant} | alpha={args.alpha}", flush=True)

    b_nq = _load_direction_bundle(out_root / "multidomain_nq", args.variant, dev_n)
    b_qn = _load_direction_bundle(out_root / "multidomain_qn", args.variant, dev_q)

    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    n_head_q = json.loads((Path(cfg.models["q"]) / "config.json").read_text())["vocab_size"]
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_q = vb.vocab_bytes(tok_q, n_head_q)
    spell_n = vb.vocab_bytes(tok_n, n_head_n)
    eos_q = {int(tok_q.eos_token_id)} if tok_q.eos_token_id is not None else set()
    eos_n = {int(tok_n.eos_token_id)} if tok_n.eos_token_id is not None else set()

    print("[twoway_poe] Building exact VocabByteIndex tables...", flush=True)
    t_idx = time.time()
    vidx_q = tp.VocabByteIndex(spell_q, eos_ids=eos_q)
    vidx_n = tp.VocabByteIndex(spell_n, eos_ids=eos_n)
    print(f"  Built byte indices in {time.time() - t_idx:.1f}s (Q={len(vidx_q.prefix_next)} prefixes, N={len(vidx_n.prefix_next)} prefixes)", flush=True)

    print(f"[twoway_poe] Loading Qwen3-30B on {dev_q} and Nemotron-3-Nano-30B on {dev_n}...", flush=True)
    q_stack = HFStack(load_quantized(cfg.models["q"], dev_q))
    n_stack = HFStack(load_quantized(cfg.models["n"], dev_n))
    for gi in range(n_gpu):
        print(f"  cuda:{gi} allocated: {torch.cuda.memory_allocated(gi) / 1e9:.2f} GB", flush=True)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    eval_dir = Path(cfg.eval_dir)
    report: dict = {"variant": args.variant, "alpha": args.alpha, "teacher_forced": {}, "live_gen": {}, "carwash": {}}

    # 1) Exact Teacher-Forced Byte-Level Synergy Benchmark across all 5 domains
    all_n_solo, all_q_solo, all_solo_poe, all_fused_poe = [], [], [], []
    all_n_fused, all_q_fused = [], []
    for dom in domains:
        prompts = _pick_prompts(eval_dir, dom, args.n_score_docs, prefix_chars=240)
        d_ns, d_qs, d_sp, d_nf, d_qf, d_fp = [], [], [], [], [], []
        for pr in prompts:
            pt = pr["prompt"]
            tgt_bytes = pr["truth_tail"].encode("utf-8")[: args.score_bytes]
            if len(tgt_bytes) < 12:
                continue
            n_ids0 = tok_n.encode(pt, add_special_tokens=False)
            q_ids0 = tok_q.encode(pt, add_special_tokens=False)
            sn_s, sq_s = _make_step_fns(n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn, fused=False)
            sc_solo = tp.score_twoway_poe_bpb(
                tp.ByteModelCursor(vidx_n, sn_s, n_ids0),
                tp.ByteModelCursor(vidx_q, sq_s, q_ids0),
                tgt_bytes, alpha=args.alpha,
            )
            sn_f, sq_f = _make_step_fns(n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn, fused=True)
            sc_fused = tp.score_twoway_poe_bpb(
                tp.ByteModelCursor(vidx_n, sn_f, n_ids0),
                tp.ByteModelCursor(vidx_q, sq_f, q_ids0),
                tgt_bytes, alpha=args.alpha,
            )
            d_ns.append(sc_solo["bpb_a"])
            d_qs.append(sc_solo["bpb_b"])
            d_sp.append(sc_solo["bpb_poe"])
            d_nf.append(sc_fused["bpb_a"])
            d_qf.append(sc_fused["bpb_b"])
            d_fp.append(sc_fused["bpb_poe"])

        all_n_solo.extend(d_ns); all_q_solo.extend(d_qs); all_solo_poe.extend(d_sp)
        all_n_fused.extend(d_nf); all_q_fused.extend(d_qf); all_fused_poe.extend(d_fp)
        dom_res = {
            "n_docs": len(d_ns),
            "bpb_n_solo": round(sum(d_ns) / len(d_ns), 4),
            "bpb_q_solo": round(sum(d_qs) / len(d_qs), 4),
            "bpb_n_fused": round(sum(d_nf) / len(d_nf), 4),
            "bpb_q_fused": round(sum(d_qf) / len(d_qf), 4),
            "bpb_solo_poe": round(sum(d_sp) / len(d_sp), 4),
            "bpb_fused_poe": round(sum(d_fp) / len(d_fp), 4),
            "n_fused_minus_solo": _doc_ci(d_nf, d_ns),
            "q_fused_minus_solo": _doc_ci(d_qf, d_qs),
            "solo_poe_minus_best_solo": _doc_ci(d_sp, [min(a, b) for a, b in zip(d_ns, d_qs)]),
            "fused_poe_minus_solo_poe": _doc_ci(d_fp, d_sp),
        }
        report["teacher_forced"][dom] = dom_res
        fp_sp = dom_res["fused_poe_minus_solo_poe"]
        print(f"[TF {dom:10s}] N={dom_res['bpb_n_solo']:.4f}->{dom_res['bpb_n_fused']:.4f} | "
              f"Q={dom_res['bpb_q_solo']:.4f}->{dom_res['bpb_q_fused']:.4f} | "
              f"SoloPoE={dom_res['bpb_solo_poe']:.4f} | FusedPoE={dom_res['bpb_fused_poe']:.4f} | "
              f"Fused-SoloPoE={fp_sp['diff']:+.4f} [{fp_sp['lo']:+.4f},{fp_sp['hi']:+.4f}]", flush=True)

    pooled = {
        "n_docs": len(all_n_solo),
        "bpb_n_solo": round(sum(all_n_solo) / len(all_n_solo), 4),
        "bpb_q_solo": round(sum(all_q_solo) / len(all_q_solo), 4),
        "bpb_n_fused": round(sum(all_n_fused) / len(all_n_fused), 4),
        "bpb_q_fused": round(sum(all_q_fused) / len(all_q_fused), 4),
        "bpb_solo_poe": round(sum(all_solo_poe) / len(all_solo_poe), 4),
        "bpb_fused_poe": round(sum(all_fused_poe) / len(all_fused_poe), 4),
        "n_fused_minus_solo": _doc_ci(all_n_fused, all_n_solo),
        "q_fused_minus_solo": _doc_ci(all_q_fused, all_q_solo),
        "fused_poe_minus_solo_poe": _doc_ci(all_fused_poe, all_solo_poe),
    }
    report["teacher_forced"]["_pooled_5dom"] = pooled
    fp_p = pooled["fused_poe_minus_solo_poe"]
    print(f"\n[TF POOLED 5-DOM n={pooled['n_docs']}] N={pooled['bpb_n_solo']:.4f}->{pooled['bpb_n_fused']:.4f} | "
          f"Q={pooled['bpb_q_solo']:.4f}->{pooled['bpb_q_fused']:.4f} | "
          f"SoloPoE={pooled['bpb_solo_poe']:.4f} | FusedPoE={pooled['bpb_fused_poe']:.4f} | "
          f"Fused-SoloPoE={fp_p['diff']:+.4f} [{fp_p['lo']:+.4f},{fp_p['hi']:+.4f}]", flush=True)

    # 2) Free-Running Single-Stream Two-Way Live Generation across all 5 domains
    print("\n=== LIVE SINGLE-STREAM TWO-WAY GENERATION (SoloPoE vs FusedPoE) ===", flush=True)
    for dom in domains:
        prompts = _pick_prompts(eval_dir, dom, args.n_gen_docs, prefix_chars=240)
        dom_exs = []
        for pr in prompts:
            pt = pr["prompt"]
            n_ids0 = tok_n.encode(pt, add_special_tokens=False)
            q_ids0 = tok_q.encode(pt, add_special_tokens=False)
            sn_s, sq_s = _make_step_fns(n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn, fused=False)
            g_sp = tp.generate_twoway_poe(
                tp.ByteModelCursor(vidx_n, sn_s, n_ids0), tp.ByteModelCursor(vidx_q, sq_s, q_ids0),
                max_new_bytes=args.gen_bytes, alpha=args.alpha, temp=0.0,
            )
            sn_f, sq_f = _make_step_fns(n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn, fused=True)
            g_fp = tp.generate_twoway_poe(
                tp.ByteModelCursor(vidx_n, sn_f, n_ids0), tp.ByteModelCursor(vidx_q, sq_f, q_ids0),
                max_new_bytes=args.gen_bytes, alpha=args.alpha, temp=0.0,
            )
            dom_exs.append({
                "source": pr["source"], "prompt_tail": pt[-70:],
                "solo_poe": g_sp["text"], "fused_poe": g_fp["text"],
                "diverged": g_sp["text"] != g_fp["text"],
                "edit": round(live_gen.normalized_edit_distance(g_sp["text"], g_fp["text"]), 4),
            })
            print(f"  [{dom}] div={g_sp['text'] != g_fp['text']} | SoloPoE={g_sp['text'][:75]!r} | FusedPoE={g_fp['text'][:75]!r}", flush=True)
        report["live_gen"][dom] = dom_exs

    # 3) Fun Human-Readable Carwash Riddle under Solo Byte-PoE vs Fused Two-Way Byte-PoE!
    print("\n=== CARWASH RIDDLE: Solo Byte-PoE vs Fused Two-Way Byte-PoE ===", flush=True)
    for arm_label, is_fused in (("solo_poe", False), ("fused_poe", True)):
        # Exact forced-choice byte-level P(" drive") vs P(" walk")
        sn, sq = _make_step_fns(n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn, fused=is_fused)
        n_fc = tok_n.encode(CARWASH_FORCED, add_special_tokens=False)
        q_fc = tok_q.encode(CARWASH_FORCED, add_special_tokens=False)
        sc_dr = tp.score_twoway_poe_bpb(
            tp.ByteModelCursor(vidx_n, sn, n_fc), tp.ByteModelCursor(vidx_q, sq, q_fc), b" drive", alpha=args.alpha
        )
        sc_wk = tp.score_twoway_poe_bpb(
            tp.ByteModelCursor(vidx_n, sn, n_fc), tp.ByteModelCursor(vidx_q, sq, q_fc), b" walk", alpha=args.alpha
        )
        p_dr = 2.0 ** (-sc_dr["bpb_poe"] * len(b" drive"))
        p_wk = 2.0 ** (-sc_wk["bpb_poe"] * len(b" walk"))
        drive_share = p_dr / max(1e-30, p_dr + p_wk)
        print(f"  [{arm_label:9s}] 'You should ___': P(' drive')={p_dr:.4f} vs P(' walk')={p_wk:.4f} (drive_share={drive_share*100:.1f}%)", flush=True)

        n_a = tok_n.encode(CARWASH_ANS, add_special_tokens=False)
        q_a = tok_q.encode(CARWASH_ANS, add_special_tokens=False)
        outs = []
        g0 = tp.generate_twoway_poe(
            tp.ByteModelCursor(vidx_n, sn, n_a), tp.ByteModelCursor(vidx_q, sq, q_a),
            max_new_bytes=140, alpha=args.alpha, temp=0.0,
        )
        outs.append({"seed": "greedy", "text": g0["text"].strip()})
        print(f"    [greedy] {g0['text'].strip()}", flush=True)
        for sd in range(args.carwash_samples):
            gs = tp.generate_twoway_poe(
                tp.ByteModelCursor(vidx_n, sn, n_a), tp.ByteModelCursor(vidx_q, sq, q_a),
                max_new_bytes=140, alpha=args.alpha, temp=0.7, top_p=0.9, seed=100 + sd,
            )
            outs.append({"seed": sd, "text": gs["text"].strip()})
            print(f"    [s{sd:02d}]   {gs['text'].strip()}", flush=True)
        report["carwash"][arm_label] = {
            "p_drive": round(p_dr, 5), "p_walk": round(p_wk, 5),
            "drive_share": round(drive_share, 4), "generations": outs,
        }

    out_p = out_root / f"twoway_poe_{args.variant}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nTWOWAY POE COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
