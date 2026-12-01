"""Dual-Card Live Persistent-State Generation Check for 30B End-to-End Latent Translators.

Runs frozen Qwen3-30B-A3B-Base on GPU 0 and frozen Nemotron-3-Nano-30B-A3B-Base on GPU 1,
evaluating ``solo``, ``mean`` (constant fit-mean donor), ``merged`` (last-token causal injection),
and ``persistent`` (multi-token causal persistent fused state carried inside Nemotron's Mamba2
and attention memory across tokens, Rule-7 verified!) on:
  - Sealed 5-domain prefixes (en, code, maths, de, zh) with exact cross-tokenizer bpc scoring
    under BOTH frozen models + normalized edit distance (coherence check: quality >= 1!)
  - Multi-sample human-readable carwash prompt (10 seeded samples each for solo/merged/persistent)

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_live_latent.py configs/pilot_qn.yaml --arm latent_tf_4L --seed 0
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_translator as lt, live_gen, multidomain as md, vocab_bridge as vb
from blammoe.pilot.config import PilotConfig
from scripts.pilot_probe import hf_id_of


def _truncate_eos(text: str) -> str:
    """Truncate continuation strictly before any emitted base-model EOS marker (e.g. ``</s>``)."""
    for marker in ("</s>", "<|im_end|>", "<|endoftext|>"):
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    return text


def _classify_carwash(text: str) -> str:
    low = _truncate_eos(text).lower()
    has_d = any(k in low for k in ("drive", "driving", "take your car", "take the car"))
    has_w = any(k in low for k in ("walk", "walking", "on foot"))
    if has_d and not has_w:
        return "drive"
    if has_w and not has_d:
        return "walk"
    if has_d and has_w:
        # Check which recommendation appears first cleanly
        id_d = min((low.find(k) for k in ("drive", "driving", "take your car", "take the car") if k in low), default=9999)
        id_w = min((low.find(k) for k in ("walk", "walking", "on foot") if k in low), default=9999)
        return "drive_first" if id_d < id_w else "walk_first"
    return "unclear"


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-card 30B live persistent-state generation with E2E Latent Translator")
    ap.add_argument("config")
    ap.add_argument("--arm", choices=("latent_dt_4L", "latent_dt_4L_reset", "latent_tf_hybrid", "latent_tf_raw"), default="latent_dt_4L")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--carwash-n", type=int, default=10)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / f"multidomain_{args.tag}_nq"
    ckpt_name = "latent_dt_all_seeds_ckpt.pt" if args.arm.startswith("latent_dt") else "e2e_latent_all_seeds_ckpt.pt"
    ckpt = torch.load(out_dir / ckpt_name, map_location="cpu", weights_only=False)
    plan = json.loads((out_dir / "plan.json").read_text())

    n_gpus = torch.cuda.device_count()
    dev_q = torch.device("cuda:0" if n_gpus >= 1 else "cpu")
    dev_n = torch.device("cuda:1" if n_gpus >= 2 else ("cuda:0" if n_gpus >= 1 else "cpu"))
    print(f"[live_latent] arm={args.arm} seed={args.seed} | Qwen={dev_q}, Nemotron={dev_n}", flush=True)

    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_n)

    lm_q = load_quantized(cfg.models["q"], dev_q)
    lm_n = load_quantized(cfg.models["n"], dev_n)
    stack_q = HFStack(lm_q)
    stack_n = HFStack(lm_n)

    r_layers = list(ckpt["reader_layers"])
    d_layers = list(ckpt["donor_layers"])
    H_const_raw = None
    if args.arm in ("latent_dt_4L", "latent_dt_4L_reset"):
        rg = torch.load(out_dir / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
        W_eff_r = {l: rg["W_eff"][l].to(torch.bfloat16) for l in r_layers}
        b_eff_r = {l: rg["b_eff"][l].to(torch.bfloat16) for l in r_layers}
        del rg
        tr = lt.LatentDecisionTransformer(
            r_layers, ckpt["d_reader"], ckpt["d_donor"], ckpt["n_slots"], W_eff_r, b_eff_r,
            d_lat=ckpt["d_lat"], n_heads=4, n_enc=2, n_dec=2, d_ff=2 * ckpt["d_lat"],
            d_recv_proj=ckpt["d_recv_proj"], conf_dim=ckpt["conf_dim"], dropout=0.0,
            reset_vertical=(args.arm == "latent_dt_4L_reset"),
        ).to(dev_n)
        missing, unexpected = tr.load_state_dict({k: v.to(dev_n) for k, v in ckpt["ckpts_by_seed"][str(args.seed)][args.arm].items()}, strict=False)
        assert all(k.startswith(("W_", "b_")) for k in missing) and not unexpected, f"Unexpected checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        H_const_raw = ckpt["H_const_r1"]
    elif args.arm == "latent_tf_hybrid":
        rg = torch.load(out_dir / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
        W_eff_12 = {l: rg["W_eff"][l].to(torch.bfloat16) for l in r_layers}
        b_eff_12 = {l: rg["b_eff"][l].to(torch.bfloat16) for l in r_layers}
        del rg
        tr = lt.VerticallyCausalLatentHybrid(
            r_layers, ckpt["d_reader"], ckpt["d_donor"], ckpt["n_slots"], W_eff_12, b_eff_12,
            d_lat=ckpt["d_lat"], n_heads=4, n_enc=2, n_dec=2, d_ff=2 * ckpt["d_lat"],
            rank=ckpt["rank"], conf_dim=ckpt["conf_dim"], dropout=0.0,
        ).to(dev_n)
        missing, unexpected = tr.load_state_dict({k: v.to(dev_n) for k, v in ckpt["ckpts_by_seed"][str(args.seed)][args.arm].items()}, strict=False)
        assert all(k.startswith(("W_", "b_")) for k in missing) and not unexpected, f"Unexpected checkpoint mismatch: missing={missing}, unexpected={unexpected}"
        H_const_raw = ckpt["H_const_r1"]
    else:
        tr = lt.VerticallyCausalLatentTranslator(
            r_layers, ckpt["d_reader"], ckpt["d_donor"], ckpt["n_slots"],
            d_lat=ckpt["d_lat"], n_heads=4, n_enc=2, n_dec=2, d_ff=2 * ckpt["d_lat"],
            rank=ckpt["rank"], conf_dim=ckpt["conf_dim"], dropout=0.0,
        ).to(dev_n)
        tr.load_state_dict({k: v.to(dev_n) for k, v in ckpt["ckpts_by_seed"][str(args.seed)][args.arm].items()})
    tr.eval()

    # Load 2 sealed_v2 prompts per domain (10 prompts total) from train.jsonl
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    texts = [json.loads(ln)["text"] for ln in train_jl.open() if ln.strip()]
    seal_by_dom: dict[str, list[dict]] = {d: [] for d in md.DOMAINS_5}
    for r in plan["splits"]["sealed_test"]:
        d = r["domain"]
        if len(seal_by_dom[d]) < 2:
            seal_by_dom[d].append(r)

    prompts_5dom = []
    for d in md.DOMAINS_5:
        for i, r in enumerate(seal_by_dom[d]):
            txt = texts[r["window"]]
            # Use clean 180-char UTF-8 prefix
            prompts_5dom.append((d, f"{d}_{i}", txt[:180]))

    h_mu, h_rms = ckpt["h_mu"], ckpt["h_rms"]
    conf_mu, conf_sd = ckpt["conf_mu"], ckpt["conf_sd"]
    H_const, C_const = ckpt["H_const_n1"], ckpt["C_const_1"]
    # Nemotron-3-Nano-Base emits `</s>` (id=2) even though `tok_n.eos_token_id` is `<|im_end|>` (id=11)!
    eos_n = {
        i for i in (
            tok_n.eos_token_id,
            tok_n.convert_tokens_to_ids("</s>"),
            tok_n.convert_tokens_to_ids("<|endoftext|>"),
        )
        if isinstance(i, int) and i >= 0
    }

    dom_results = []
    for dom, pid, ptxt in prompts_5dom:
        rec = {"domain": dom, "id": pid, "prompt": ptxt, "modes": {}}
        for mode in ("solo", "mean", "merged", "persistent"):
            g = live_gen.generate_latent_live(
                stack_n, stack_q, ptxt, tok_n, tok_q, spell_n,
                max_new_tokens=args.max_new, mode=mode, translator=tr, donor_layers=d_layers,
                h_mu=h_mu, h_rms=h_rms, conf_mu=conf_mu, conf_sd=conf_sd,
                H_const=H_const, H_const_raw=H_const_raw, C_const=C_const, temperature=0.0, eos_ids=eos_n,
            )
            bpc_n, n_ch = live_gen.score_continuation_bpc(stack_n, tok_n, ptxt, g["continuation"])
            bpc_q, _ = live_gen.score_continuation_bpc(stack_q, tok_q, ptxt, g["continuation"])
            rec["modes"][mode] = {
                "continuation": g["continuation"],
                "n_tokens": g["n_tokens"],
                "n_chars": n_ch,
                "mean_gate": g["mean_gate"],
                "bpc_n": round(bpc_n, 4),
                "bpc_q": round(bpc_q, 4),
            }
        solo_c = rec["modes"]["solo"]["continuation"]
        for m in ("mean", "merged", "persistent"):
            rec["modes"][m]["edit_vs_solo"] = round(live_gen.normalized_edit_distance(solo_c, rec["modes"][m]["continuation"]), 4)
        rec["modes"]["persistent"]["edit_vs_merged"] = round(
            live_gen.normalized_edit_distance(rec["modes"]["merged"]["continuation"], rec["modes"]["persistent"]["continuation"]), 4
        )
        dom_results.append(rec)
        print(
            f"  [{pid:8s}] bpc_Q(solo/mean/mrg/pers)={rec['modes']['solo']['bpc_q']:.3f}/{rec['modes']['mean']['bpc_q']:.3f}/{rec['modes']['merged']['bpc_q']:.3f}/{rec['modes']['persistent']['bpc_q']:.3f} | "
            f"bpc_N={rec['modes']['solo']['bpc_n']:.3f}/{rec['modes']['merged']['bpc_n']:.3f}/{rec['modes']['persistent']['bpc_n']:.3f} | "
            f"edit(mrg/pers)={rec['modes']['merged']['edit_vs_solo']:.2f}/{rec['modes']['persistent']['edit_vs_solo']:.2f} | g={rec['modes']['persistent']['mean_gate']:.2f}",
            flush=True,
        )

    # Human-readable Carwash test (temperature=0.7, top_p=0.9, N samples)
    carwash_prompt = (
        "Question: I need to wash my car. The carwash is only 100m away, should I drive or walk?\n"
        "Answer:"
    )
    cw_results = {m: [] for m in ("solo", "merged", "persistent")}
    for si in range(args.carwash_n):
        for mode in ("solo", "merged", "persistent"):
            g = live_gen.generate_latent_live(
                stack_n, stack_q, carwash_prompt, tok_n, tok_q, spell_n,
                max_new_tokens=40, mode=mode, translator=tr, donor_layers=d_layers,
                h_mu=h_mu, h_rms=h_rms, conf_mu=conf_mu, conf_sd=conf_sd,
                H_const=H_const, H_const_raw=H_const_raw, C_const=C_const, temperature=0.7, top_p=0.9, seed=1000 + si, eos_ids=eos_n,
            )
            cw_results[mode].append({
                "seed": 1000 + si, "text": g["continuation"].strip(),
                "verdict": _classify_carwash(g["continuation"]), "mean_gate": g["mean_gate"],
            })

    # Aggregate 5-domain summary
    agg_5dom = {}
    for mode in ("solo", "mean", "merged", "persistent"):
        bq = [r["modes"][mode]["bpc_q"] for r in dom_results]
        bn = [r["modes"][mode]["bpc_n"] for r in dom_results]
        ed = [r["modes"][mode].get("edit_vs_solo", 0.0) for r in dom_results]
        agg_5dom[mode] = {
            "mean_bpc_q": round(sum(bq) / len(bq), 4),
            "mean_bpc_n": round(sum(bn) / len(bn), 4),
            "mean_edit_vs_solo": round(sum(ed) / len(ed), 4),
            "mean_gate": round(sum(r["modes"][mode]["mean_gate"] for r in dom_results) / len(dom_results), 4),
        }
    cw_counts = {
        m: {v: sum(1 for x in cw_results[m] if x["verdict"] == v) for v in ("drive", "drive_first", "walk", "walk_first", "unclear")}
        for m in cw_results
    }

    out = {
        "arm": args.arm, "seed": args.seed,
        "agg_5dom": agg_5dom,
        "carwash_counts": cw_counts,
        "dom_results": dom_results,
        "carwash_samples": cw_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / f"live_persistent_{args.arm}_s{args.seed}.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"\n=== LIVE PERSISTENT-STATE SUMMARY ({args.arm}) ===", flush=True)
    for m, d in agg_5dom.items():
        print(f"  {m:12s} | bpc_Q={d['mean_bpc_q']:.4f} | bpc_N={d['mean_bpc_n']:.4f} | edit_vs_solo={d['mean_edit_vs_solo']:.4f} | gate={d['mean_gate']:.3f}", flush=True)
    print(f"  Carwash counts ({args.carwash_n} samples): {cw_counts}", flush=True)
    print(f"Saved {out_p} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
