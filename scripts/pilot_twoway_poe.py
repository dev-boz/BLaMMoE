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


def _make_pair_step_fns(
    n_stack: HFStack,
    q_stack: HFStack,
    tok_n,
    tok_q,
    spell_n: list[bytes],
    spell_q: list[bytes],
    b_nq: dict,
    b_qn: dict,
):
    """Build shared-cache exact next-token probability functions ``(sn_s, sq_s, sn_f, sq_f)``.

    Each clean forward pass on ``n_ids`` or ``q_ids`` returns BOTH solo next-token probabilities
    AND routed-only MoE donor features ``H`` in ONE pass, cutting redundant 30B forwards in half."""
    q_clean_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
    n_clean_cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] = {}
    n_fused_cache: dict[tuple[int, ...], torch.Tensor] = {}
    q_fused_cache: dict[tuple[int, ...], torch.Tensor] = {}

    def _get_q_clean(q_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        key = tuple(q_ids)
        val = q_clean_cache.get(key)
        if val is None:
            H, logits = live_gen.donor_live_features(
                q_stack, q_ids, b_nq["d_layers"], family=b_nq["family"], return_logits=True
            )
            val = (H, F.softmax(logits.double(), dim=-1).cpu())
            q_clean_cache[key] = val
        return val

    def _get_n_clean(n_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
        key = tuple(n_ids)
        val = n_clean_cache.get(key)
        if val is None:
            H, logits = live_gen.donor_live_features(
                n_stack, n_ids, b_qn["d_layers"], family=b_qn["family"], return_logits=True
            )
            val = (H, F.softmax(logits.double(), dim=-1).cpu())
            n_clean_cache[key] = val
        return val

    def _get_q_donor(prefix_str: str) -> torch.Tensor:
        q_ids = tok_q.encode(prefix_str, add_special_tokens=False)
        return b_nq["H_mean"] if not q_ids else _get_q_clean(q_ids)[0]

    def _get_n_donor(prefix_str: str) -> torch.Tensor:
        n_ids = tok_n.encode(prefix_str, add_special_tokens=False)
        return b_qn["H_mean"] if not n_ids else _get_n_clean(n_ids)[0]

    def sn_s(n_ids: list[int]) -> torch.Tensor:
        return _get_n_clean(n_ids)[1]

    def sq_s(q_ids: list[int]) -> torch.Tensor:
        return _get_q_clean(q_ids)[1]

    def sn_f(n_ids: list[int]) -> torch.Tensor:
        key = tuple(n_ids)
        p = n_fused_cache.get(key)
        if p is None:
            buf = b"".join(spell_n[tid] for tid in n_ids)
            H_q = _get_q_donor(live_gen.strict_utf8_prefix(buf))
            logits, _ = live_gen.receiver_step_logits(
                n_stack, n_ids, router=b_nq["router"], donor_H=H_q, W_eff=b_nq["W_eff"], b_eff=b_nq["b_eff"]
            )
            p = F.softmax(logits.double(), dim=-1).cpu()
            n_fused_cache[key] = p
        return p

    def sq_f(q_ids: list[int]) -> torch.Tensor:
        key = tuple(q_ids)
        p = q_fused_cache.get(key)
        if p is None:
            buf = b"".join(spell_q[tid] for tid in q_ids)
            H_n = _get_n_donor(live_gen.strict_utf8_prefix(buf))
            logits, _ = live_gen.receiver_step_logits(
                q_stack, q_ids, router=b_qn["router"], donor_H=H_n, W_eff=b_qn["W_eff"], b_eff=b_qn["b_eff"]
            )
            p = F.softmax(logits.double(), dim=-1).cpu()
            q_fused_cache[key] = p
        return p

    return sn_s, sq_s, sn_f, sq_f


def _doc_ci(a_doc: list[float], b_doc: list[float]) -> dict:
    r = paired_bootstrap_diff([[x, 1.0] for x in a_doc], [[y, 1.0] for y in b_doc], n_boot=2000, seed=0)
    return {"diff": round(r["diff"], 5), "lo": round(r["lo"], 5), "hi": round(r["hi"], 5), "n_docs": r["n_docs"]}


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
    # Simultaneously measures Solo/Fused PoE, Linear Mix, Half-Fused attribution, LOO-calibrated alpha, and solo-wrong bytes!
    alphas = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
    arm_keys = ("n_solo", "q_solo", "n_fused", "q_fused", "solo_poe", "fused_poe",
                "solo_linmix", "fused_linmix", "poe_nf_qs", "poe_ns_qf")
    all_docs: dict[str, list[float]] = {k: [] for k in arm_keys}
    all_sp_cal, all_fp_cal = [], []
    all_sp_wr, all_fp_wr = [], []

    def _loo_calibrated(by_alpha_docs: list[dict[float, float]]) -> list[float]:
        """Leave-one-document-out calibrated PoE alpha per domain (fair out-of-sample calibration!)."""
        n = len(by_alpha_docs)
        if n <= 1:
            return [d[0.5] for d in by_alpha_docs]
        out = []
        for i in range(n):
            best_a = min(alphas, key=lambda a: sum(by_alpha_docs[j][a] for j in range(n) if j != i))
            out.append(by_alpha_docs[i][best_a])
        return out

    for dom in domains:
        t_dom = time.time()
        prompts = _pick_prompts(eval_dir, dom, args.n_score_docs, prefix_chars=240)
        d_acc: dict[str, list[float]] = {k: [] for k in arm_keys}
        d_sa_docs, d_fa_docs = [], []
        d_sp_wr, d_fp_wr = [], []
        for pi, pr in enumerate(prompts):
            pt = pr["prompt"]
            tgt_bytes = pr["truth_tail"].encode("utf-8")[: args.score_bytes]
            if len(tgt_bytes) < 12:
                continue
            n_ids0 = tok_n.encode(pt, add_special_tokens=False)
            q_ids0 = tok_q.encode(pt, add_special_tokens=False)
            sn_s, sq_s, sn_f, sq_f = _make_pair_step_fns(
                n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn
            )
            ckw = dict(max_beams=4, rel_beam_log_thresh=9.0)
            sc = tp.score_twoway_poe_all_arms(
                tp.ByteModelCursor(vidx_n, sn_s, n_ids0, **ckw),
                tp.ByteModelCursor(vidx_q, sq_s, q_ids0, **ckw),
                tp.ByteModelCursor(vidx_n, sn_f, n_ids0, **ckw),
                tp.ByteModelCursor(vidx_q, sq_f, q_ids0, **ckw),
                tgt_bytes, alphas=alphas,
            )
            for k in arm_keys:
                d_acc[k].append(sc["bpb"][k])
            d_sa_docs.append(sc["solo_poe_by_alpha"])
            d_fa_docs.append(sc["fused_poe_by_alpha"])
            if sc["bpb_on_solo_poe_wrong"]["n_wrong"] > 0:
                d_sp_wr.append(sc["bpb_on_solo_poe_wrong"]["solo_poe"])
                d_fp_wr.append(sc["bpb_on_solo_poe_wrong"]["fused_poe"])
            if (pi + 1) % 4 == 0 or (pi + 1) == len(prompts):
                print(f"  [TF {dom:10s}] {pi+1}/{len(prompts)} docs ({time.time() - t_dom:.1f}s)", flush=True)

        d_sp_cal = _loo_calibrated(d_sa_docs)
        d_fp_cal = _loo_calibrated(d_fa_docs)
        for k in arm_keys:
            all_docs[k].extend(d_acc[k])
        all_sp_cal.extend(d_sp_cal); all_fp_cal.extend(d_fp_cal)
        all_sp_wr.extend(d_sp_wr); all_fp_wr.extend(d_fp_wr)
        nd = len(d_acc["n_solo"])
        dom_res = {
            "n_docs": nd,
            "bpb": {k: round(sum(d_acc[k]) / nd, 4) for k in arm_keys} | {
                "solo_poe_cal": round(sum(d_sp_cal) / nd, 4),
                "fused_poe_cal": round(sum(d_fp_cal) / nd, 4),
            },
            "n_fused_minus_solo": _doc_ci(d_acc["n_fused"], d_acc["n_solo"]),
            "q_fused_minus_solo": _doc_ci(d_acc["q_fused"], d_acc["q_solo"]),
            "fused_poe_minus_solo_poe": _doc_ci(d_acc["fused_poe"], d_acc["solo_poe"]),
            "fused_cal_minus_solo_cal": _doc_ci(d_fp_cal, d_sp_cal),
            "fused_lin_minus_solo_lin": _doc_ci(d_acc["fused_linmix"], d_acc["solo_linmix"]),
            "poe_nf_qs_minus_solo_poe": _doc_ci(d_acc["poe_nf_qs"], d_acc["solo_poe"]),
            "poe_ns_qf_minus_solo_poe": _doc_ci(d_acc["poe_ns_qf"], d_acc["solo_poe"]),
            "fused_minus_solo_on_poe_wrong": _doc_ci(d_fp_wr, d_sp_wr) if d_sp_wr else None,
        }
        report["teacher_forced"][dom] = dom_res
        fp_sp = dom_res["fused_poe_minus_solo_poe"]
        fc_sc = dom_res["fused_cal_minus_solo_cal"]
        b = dom_res["bpb"]
        print(f"[TF {dom:10s}] N={b['n_solo']:.4f}->{b['n_fused']:.4f} | Q={b['q_solo']:.4f}->{b['q_fused']:.4f} | "
              f"SoloPoE={b['solo_poe']:.4f} FusedPoE={b['fused_poe']:.4f} ({fp_sp['diff']:+.4f} [{fp_sp['lo']:+.4f},{fp_sp['hi']:+.4f}]) | "
              f"Cal={fc_sc['diff']:+.4f} | Lin={dom_res['fused_lin_minus_solo_lin']['diff']:+.4f}", flush=True)
        (out_root / f"twoway_poe_{args.variant}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    nd_all = len(all_docs["n_solo"])
    pooled = {
        "n_docs": nd_all,
        "bpb": {k: round(sum(all_docs[k]) / nd_all, 4) for k in arm_keys} | {
            "solo_poe_cal": round(sum(all_sp_cal) / nd_all, 4),
            "fused_poe_cal": round(sum(all_fp_cal) / nd_all, 4),
        },
        "n_fused_minus_solo": _doc_ci(all_docs["n_fused"], all_docs["n_solo"]),
        "q_fused_minus_solo": _doc_ci(all_docs["q_fused"], all_docs["q_solo"]),
        "fused_poe_minus_solo_poe": _doc_ci(all_docs["fused_poe"], all_docs["solo_poe"]),
        "fused_cal_minus_solo_cal": _doc_ci(all_fp_cal, all_sp_cal),
        "fused_lin_minus_solo_lin": _doc_ci(all_docs["fused_linmix"], all_docs["solo_linmix"]),
        "poe_nf_qs_minus_solo_poe": _doc_ci(all_docs["poe_nf_qs"], all_docs["solo_poe"]),
        "poe_ns_qf_minus_solo_poe": _doc_ci(all_docs["poe_ns_qf"], all_docs["solo_poe"]),
        "fused_minus_solo_on_poe_wrong": _doc_ci(all_fp_wr, all_sp_wr) if all_sp_wr else None,
    }
    report["teacher_forced"]["_pooled_5dom"] = pooled
    fp_p = pooled["fused_poe_minus_solo_poe"]
    fc_p = pooled["fused_cal_minus_solo_cal"]
    bp = pooled["bpb"]
    print(f"\n[TF POOLED 5-DOM n={nd_all}] N={bp['n_solo']:.4f}->{bp['n_fused']:.4f} | Q={bp['q_solo']:.4f}->{bp['q_fused']:.4f} | "
          f"SoloPoE={bp['solo_poe']:.4f} FusedPoE={bp['fused_poe']:.4f} ({fp_p['diff']:+.4f} [{fp_p['lo']:+.4f},{fp_p['hi']:+.4f}]) | "
          f"Cal={fc_p['diff']:+.4f} [{fc_p['lo']:+.4f},{fc_p['hi']:+.4f}] | Lin={pooled['fused_lin_minus_solo_lin']['diff']:+.4f}", flush=True)

    # 2) Free-Running Single-Stream Two-Way Live Generation across all 5 domains
    print("\n=== LIVE SINGLE-STREAM TWO-WAY GENERATION (SoloPoE vs FusedPoE) ===", flush=True)
    ckw = dict(max_beams=4, rel_beam_log_thresh=9.0)
    for dom in domains:
        prompts = _pick_prompts(eval_dir, dom, args.n_gen_docs, prefix_chars=240)
        dom_exs = []
        for pr in prompts:
            pt = pr["prompt"]
            n_ids0 = tok_n.encode(pt, add_special_tokens=False)
            q_ids0 = tok_q.encode(pt, add_special_tokens=False)
            sn_s, sq_s, sn_f, sq_f = _make_pair_step_fns(
                n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn
            )
            g_sp = tp.generate_twoway_poe(
                tp.ByteModelCursor(vidx_n, sn_s, n_ids0, **ckw), tp.ByteModelCursor(vidx_q, sq_s, q_ids0, **ckw),
                max_new_bytes=args.gen_bytes, alpha=args.alpha, temp=0.0,
            )
            g_fp = tp.generate_twoway_poe(
                tp.ByteModelCursor(vidx_n, sn_f, n_ids0, **ckw), tp.ByteModelCursor(vidx_q, sq_f, q_ids0, **ckw),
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
    sn_s_cw, sq_s_cw, sn_f_cw, sq_f_cw = _make_pair_step_fns(
        n_stack, q_stack, tok_n, tok_q, spell_n, spell_q, b_nq, b_qn
    )
    for arm_label, sn, sq in (("solo_poe", sn_s_cw, sq_s_cw), ("fused_poe", sn_f_cw, sq_f_cw)):
        # Exact forced-choice byte-level P(" drive") vs P(" walk")
        n_fc = tok_n.encode(CARWASH_FORCED, add_special_tokens=False)
        q_fc = tok_q.encode(CARWASH_FORCED, add_special_tokens=False)
        sc_dr = tp.score_twoway_poe_bpb(
            tp.ByteModelCursor(vidx_n, sn, n_fc, **ckw), tp.ByteModelCursor(vidx_q, sq, q_fc, **ckw), b" drive", alpha=args.alpha
        )
        sc_wk = tp.score_twoway_poe_bpb(
            tp.ByteModelCursor(vidx_n, sn, n_fc, **ckw), tp.ByteModelCursor(vidx_q, sq, q_fc, **ckw), b" walk", alpha=args.alpha
        )
        p_dr = 2.0 ** (-sc_dr["bpb_poe"] * len(b" drive"))
        p_wk = 2.0 ** (-sc_wk["bpb_poe"] * len(b" walk"))
        drive_share = p_dr / max(1e-30, p_dr + p_wk)
        print(f"  [{arm_label:9s}] 'You should ___': P(' drive')={p_dr:.4f} vs P(' walk')={p_wk:.4f} (drive_share={drive_share*100:.1f}%)", flush=True)

        n_a = tok_n.encode(CARWASH_ANS, add_special_tokens=False)
        q_a = tok_q.encode(CARWASH_ANS, add_special_tokens=False)
        outs = []
        g0 = tp.generate_twoway_poe(
            tp.ByteModelCursor(vidx_n, sn, n_a, **ckw), tp.ByteModelCursor(vidx_q, sq, q_a, **ckw),
            max_new_bytes=120, alpha=args.alpha, temp=0.0,
        )
        outs.append({"seed": "greedy", "text": g0["text"].strip()})
        print(f"    [greedy] {g0['text'].strip()}", flush=True)
        for sd in range(args.carwash_samples):
            gs = tp.generate_twoway_poe(
                tp.ByteModelCursor(vidx_n, sn, n_a, **ckw), tp.ByteModelCursor(vidx_q, sq, q_a, **ckw),
                max_new_bytes=120, alpha=args.alpha, temp=0.7, top_p=0.9, seed=100 + sd,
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
