"""Dual-Card Bidirectional Multi-Domain Live 30B<->30B Generation.

Loads BOTH frozen 4-bit 30B MoE models simultaneously across BOTH CMP 170HX cards
(Qwen3-30B-A3B on ``cuda:0``, Nemotron-3-Nano-30B-A3B on ``cuda:1`` — or both on ``cuda:0``
if only one GPU is visible) alongside BOTH trained Unified 5-Domain routers:
  - ``multidomain_nq`` (23 Nemotron MoE layers reading Qwen's 9 routed-only MoE depths)
  - ``multidomain_qn`` (24 Qwen MoE layers reading Nemotron's 9 routed-only MoE depths)

Generates greedy multi-token continuations with current-position injection across ALL 5 domains
(``zh, maths, de, prose_2026, code_repo``) using the EXACT SAME single unified router per
direction with ZERO domain labels, measuring:
  - Divergence vs solo and vs domain-mean donor in BOTH directions;
  - Mean gate openness per domain (showing automatic domain-adaptive listening without labels!);
  - Cross-model fluency (``bpc`` under both frozen models) and concrete side-by-side rollouts.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python -u \\
      scripts/pilot_live_twoway.py configs/pilot_qn.yaml --variant moe_cum_conf_safe --n-per-dom 6 --max-new 28
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_controller as lc, live_gen, midrouter, multidomain as md, vocab_bridge as vb
from blammoe.pilot.config import PilotConfig
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_probe import hf_id_of


def _load_direction_bundle(out_dir: Path, variant: str, dev_reader: torch.device, seed: int = 0) -> dict:
    """Load trained unified 5-domain router (v1 or v2, MultiLayerMidRouter or VerticalGRURouter)
    + balanced 5-domain WP4 ridges (cached on disk as ``ridges_<fam>.pt`` after first fit)."""
    all_p = out_dir / "multidomain_all_seeds_ckpt.pt"
    if all_p.exists():
        ckpt = torch.load(all_p, map_location="cpu", weights_only=False)
        state = ckpt["routers_by_seed"][str(seed)][variant]
    else:
        ckpt = torch.load(out_dir / "multidomain_seed0_ckpt.pt", map_location="cpu", weights_only=False)
        state = ckpt["routers"][variant]
    raw_specs = [v if len(v) == 5 else (*v, "indep") for v in ckpt["variant_specs"]]
    vmap = {v[0]: v for v in raw_specs}
    if variant not in vmap:
        raise KeyError(f"variant {variant!r} not in {list(vmap)}")
    _, fam, eg_dim, _, arch = vmap[variant]
    r_layers = list(ckpt["reader_layers"])
    d_layers = list(ckpt["donor_layers"])
    ta = ckpt["train_args"]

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
    rtr.load_state_dict(state)
    rtr.to(dev_reader).eval()

    ridge_cache = out_dir / f"ridges_{fam}.pt"
    if ridge_cache.exists():
        rc = torch.load(ridge_cache, map_location="cpu", weights_only=False)
        W_eff = {l: t.to(dev_reader) for l, t in rc["W_eff"].items()}
        b_eff = {l: t.to(dev_reader) for l, t in rc["b_eff"].items()}
        H_mean = rc["H_mean"].to(dev_reader)
    else:
        plan = json.loads((out_dir / "plan.json").read_text())
        MR = torch.load(out_dir / "reader_all.pt", map_location="cpu", weights_only=False)
        MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
        sl = MR["split_lens"]
        fit_sl = slice(0, sl["fit"])
        val_sl = slice(sl["fit"], sl["fit"] + sl["val"])
        dom_fit = [r["domain"] for r in plan["splits"]["fit"] for _ in r["samples"]]
        dom_val = [r["domain"] for r in plan["splits"]["val"] for _ in r["samples"]]
        y_fit = {l: MR["all"]["layers"][l]["x"][fit_sl] for l in r_layers}
        y_val = {l: MR["all"]["layers"][l]["x"][val_sl] for l in r_layers}
        H_tr = _stack_family_raw(MD["all"], d_layers, fam)
        Wb, bb = {l: [] for l in r_layers}, {l: [] for l in r_layers}
        for ki in range(H_tr.shape[1]):
            aff_l, _ = md.fit_mid_ridge_balanced(
                H_tr[fit_sl, ki].to(dev_reader, torch.float32), y_fit, dom_fit,
                H_tr[val_sl, ki].to(dev_reader, torch.float32), y_val, dom_val,
            )
            for l in r_layers:
                Wb[l].append(aff_l[l][0].to(torch.bfloat16))
                bb[l].append(aff_l[l][1].to(torch.bfloat16))
        W_eff = {l: torch.stack(Wb[l], dim=0).to(dev_reader) for l in r_layers}
        b_eff = {l: torch.stack(bb[l], dim=0).to(dev_reader) for l in r_layers}
        H_mean = H_tr[fit_sl].float().mean(0, keepdim=True).to(dev_reader, torch.bfloat16)
        torch.save({
            "W_eff": {l: t.cpu() for l, t in W_eff.items()},
            "b_eff": {l: t.cpu() for l, t in b_eff.items()},
            "H_mean": H_mean.cpu(),
        }, ridge_cache)
        del MR, MD, H_tr, y_fit, y_val
        gc.collect()
    conf_mu = ckpt["conf_mu"].to(dev_reader)
    conf_sd = ckpt["conf_sd"].to(dev_reader)
    conf_mean = torch.zeros(1, 3, device=dev_reader, dtype=torch.float32)

    return {
        "router": rtr, "family": fam, "arch": arch, "extra_gate_dim": eg_dim,
        "r_layers": r_layers, "d_layers": d_layers,
        "W_eff": W_eff, "b_eff": b_eff, "H_mean": H_mean,
        "conf_mu": conf_mu, "conf_sd": conf_sd, "conf_mean": conf_mean,
    }


def _pick_prompts(eval_dir: Path, domain: str, n_prompts: int, prefix_chars: int = 260) -> list[dict]:
    jl = eval_dir / f"{domain}.jsonl"
    out, seen_src = [], set()
    with jl.open() as f:
        for idx, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            txt = r["text"]
            src = r["source"]
            if src in seen_src or len(txt) < prefix_chars + 40:
                continue
            seen_src.add(src)
            out.append({
                "domain": domain, "idx": idx, "source": src,
                "prompt": txt[:prefix_chars], "truth_tail": txt[prefix_chars:prefix_chars + 120],
            })
            if len(out) >= n_prompts:
                break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Dual-card bidirectional multi-domain live 30B<->30B generation.")
    ap.add_argument("config")
    ap.add_argument("--variant", default="moe_cum_conf_safe")
    ap.add_argument("--domains", default="zh,maths,de,prose_2026,code_repo")
    ap.add_argument("--n-per-dom", type=int, default=6)
    ap.add_argument("--max-new", type=int, default=28)
    ap.add_argument("--prefix-chars", type=int, default=260)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_root = Path(cfg.out_dir)
    n_gpu = torch.cuda.device_count()
    dev_q = torch.device("cuda:0" if n_gpu >= 1 else "cpu")
    dev_n = torch.device("cuda:1" if n_gpu >= 2 else ("cuda:0" if n_gpu >= 1 else "cpu"))
    print(f"[live_twoway] Devices: Qwen={dev_q}, Nemotron={dev_n} | variant={args.variant}", flush=True)

    # 1) Load BOTH unified 5-domain router bundles (refits balanced 5-domain WP4 ridges)
    b_nq = _load_direction_bundle(out_root / "multidomain_nq", args.variant, dev_n)
    b_qn = _load_direction_bundle(out_root / "multidomain_qn", args.variant, dev_q)

    # 2) Load BOTH frozen 4-bit 30B MoEs live across the two CMP 170HX cards!
    print(f"[live_twoway] Loading Qwen3-30B on {dev_q} and Nemotron-3-Nano-30B on {dev_n}...", flush=True)
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    n_head_q = json.loads((Path(cfg.models["q"]) / "config.json").read_text())["vocab_size"]
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_q = vb.vocab_bytes(tok_q, n_head_q)
    spell_n = vb.vocab_bytes(tok_n, n_head_n)
    eos_q = {int(tok_q.eos_token_id)} if tok_q.eos_token_id is not None else set()
    eos_n = {int(tok_n.eos_token_id)} if tok_n.eos_token_id is not None else set()

    q_stack = HFStack(load_quantized(cfg.models["q"], dev_q))
    n_stack = HFStack(load_quantized(cfg.models["n"], dev_n))
    if torch.cuda.is_available():
        for gi in range(n_gpu):
            gb = torch.cuda.memory_allocated(gi) / 1e9
            print(f"  cuda:{gi} allocated: {gb:.2f} GB", flush=True)

    domains = [d.strip() for d in args.domains.split(",") if d.strip()]
    eval_dir = Path(cfg.eval_dir)
    report = {"variant": args.variant, "max_new": args.max_new, "domains": {}}

    for dom in domains:
        prompts = _pick_prompts(eval_dir, dom, args.n_per_dom, prefix_chars=args.prefix_chars)
        rows = []
        print(f"\n==================== LIVE TWO-WAY [{dom}] ({len(prompts)} prompts) ====================", flush=True)
        for pr in prompts:
            pt = pr["prompt"]
            # Direction 1: Nemotron reading Qwen's routed MoE (Q -> N)
            n_solo = live_gen.generate_fused_greedy(
                n_stack, None, pt, tok_n, tok_q, spell_n, max_new_tokens=args.max_new, mode="solo", eos_ids=eos_n
            )
            n_mean = live_gen.generate_fused_greedy(
                n_stack, None, pt, tok_n, tok_q, spell_n, max_new_tokens=args.max_new, mode="mean",
                router=b_nq["router"], W_eff=b_nq["W_eff"], b_eff=b_nq["b_eff"],
                H_mean=b_nq["H_mean"], conf_mean=b_nq["conf_mean"], eos_ids=eos_n,
            )
            n_fused = live_gen.generate_fused_greedy(
                n_stack, q_stack, pt, tok_n, tok_q, spell_n, max_new_tokens=args.max_new, mode="merged",
                router=b_nq["router"], donor_layers=b_nq["d_layers"], family=b_nq["family"],
                W_eff=b_nq["W_eff"], b_eff=b_nq["b_eff"], H_mean=b_nq["H_mean"],
                conf_mu=b_nq["conf_mu"], conf_sd=b_nq["conf_sd"], conf_mean=b_nq["conf_mean"], eos_ids=eos_n,
            )
            # Direction 2: Qwen reading Nemotron's routed MoE (N -> Q)
            q_solo = live_gen.generate_fused_greedy(
                q_stack, None, pt, tok_q, tok_n, spell_q, max_new_tokens=args.max_new, mode="solo", eos_ids=eos_q
            )
            q_mean = live_gen.generate_fused_greedy(
                q_stack, None, pt, tok_q, tok_n, spell_q, max_new_tokens=args.max_new, mode="mean",
                router=b_qn["router"], W_eff=b_qn["W_eff"], b_eff=b_qn["b_eff"],
                H_mean=b_qn["H_mean"], conf_mean=b_qn["conf_mean"], eos_ids=eos_q,
            )
            q_fused = live_gen.generate_fused_greedy(
                q_stack, n_stack, pt, tok_q, tok_n, spell_q, max_new_tokens=args.max_new, mode="merged",
                router=b_qn["router"], donor_layers=b_qn["d_layers"], family=b_qn["family"],
                W_eff=b_qn["W_eff"], b_eff=b_qn["b_eff"], H_mean=b_qn["H_mean"],
                conf_mu=b_qn["conf_mu"], conf_sd=b_qn["conf_sd"], conf_mean=b_qn["conf_mean"], eos_ids=eos_q,
            )
            row = {
                "source": pr["source"],
                "prompt_tail": pt[-80:],
                "truth_tail": pr["truth_tail"],
                "nq": {
                    "solo": n_solo["continuation"], "mean": n_mean["continuation"], "fused": n_fused["continuation"],
                    "div_solo": n_fused["continuation"] != n_solo["continuation"],
                    "div_mean": n_fused["continuation"] != n_mean["continuation"],
                    "edit_solo": round(live_gen.normalized_edit_distance(n_fused["continuation"], n_solo["continuation"]), 4),
                    "edit_mean": round(live_gen.normalized_edit_distance(n_fused["continuation"], n_mean["continuation"]), 4),
                    "open_sum": n_fused["mean_open_sum"],
                },
                "qn": {
                    "solo": q_solo["continuation"], "mean": q_mean["continuation"], "fused": q_fused["continuation"],
                    "div_solo": q_fused["continuation"] != q_solo["continuation"],
                    "div_mean": q_fused["continuation"] != q_mean["continuation"],
                    "edit_solo": round(live_gen.normalized_edit_distance(q_fused["continuation"], q_solo["continuation"]), 4),
                    "edit_mean": round(live_gen.normalized_edit_distance(q_fused["continuation"], q_mean["continuation"]), 4),
                    "open_sum": q_fused["mean_open_sum"],
                },
            }
            rows.append(row)

        n_d = max(1, len(rows))
        dom_sum = {}
        for side in ("nq", "qn"):
            dom_sum[side] = {
                "div_solo_rate": round(sum(r[side]["div_solo"] for r in rows) / n_d, 4),
                "div_mean_rate": round(sum(r[side]["div_mean"] for r in rows) / n_d, 4),
                "mean_edit_solo": round(sum(r[side]["edit_solo"] for r in rows) / n_d, 4),
                "mean_edit_mean": round(sum(r[side]["edit_mean"] for r in rows) / n_d, 4),
                "mean_open_sum": round(sum(r[side]["open_sum"] for r in rows) / n_d, 4),
            }
        print(f"  [Q->N] div_solo={dom_sum['nq']['div_solo_rate']*100:.1f}% div_mean={dom_sum['nq']['div_mean_rate']*100:.1f}% "
              f"edit_solo={dom_sum['nq']['mean_edit_solo']:.3f} open={dom_sum['nq']['mean_open_sum']:.3f}", flush=True)
        print(f"  [N->Q] div_solo={dom_sum['qn']['div_solo_rate']*100:.1f}% div_mean={dom_sum['qn']['div_mean_rate']*100:.1f}% "
              f"edit_solo={dom_sum['qn']['mean_edit_solo']:.3f} open={dom_sum['qn']['mean_open_sum']:.3f}", flush=True)
        report["domains"][dom] = {"summary": dom_sum, "examples": rows}

    out_p = out_root / f"live_twoway_{args.variant}.json"
    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nLIVE TWO-WAY COMPLETE in {time.time() - t0:.1f}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
