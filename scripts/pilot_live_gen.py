"""Live multi-token autoregressive generation with BOTH 30B MoEs running together on GPU 0.

Loads frozen 4-bit Nemotron-3-Nano-30B (~20.5 GB) AND frozen 4-bit Qwen3-30B-A3B (~20.6 GB)
together alongside the trained All-23-MoE-Layer ``moe_cum_all23_safe`` router (100% pure
routed-only MoE outputs across all 23 Nemotron MoE layers L1..L51; total ~44 GB / 65 GB VRAM).

Generates free-running multi-token continuations across untouched ``virgin_test`` prompts under:
  1. ``solo_nemotron``:      Frozen 30B Nemotron alone
  2. ``merged_moe_all23``:   Frozen 30B Nemotron + live causal Qwen routed-only MoE at all 23 layers
  3. ``mean_donor_control``: Exact same 23-layer router fed constant ``H_mean`` (rules out domain bias)
  4. ``solo_qwen``:          Frozen 30B Qwen alone (partner reference)

Quantifies definitive multi-token output shift:
- Sequence divergence rate & first-divergence token index;
- Normalized character edit distances (vs solo, vs mean, vs solo_qwen);
- Exact Qwen-30B ``bits/char`` of generated continuations (proving merged rollouts move
  specifically toward Qwen's distribution vs both ``solo_nemotron`` and ``mean_donor_control``);
- Side-by-side printable real continuations saved to ``all_layers/live_gen.json``.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_live_gen.py configs/pilot_qn.yaml probe_nq_zh2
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
from blammoe.pilot import live_gen, midprobe, midrouter, probe
from blammoe.pilot import vocab_bridge as vb
from blammoe.pilot.config import PilotConfig
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_midprobe import _split_train_sources
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits

LN2 = math.log(2.0)


def _paired_ci(xs: list[float], ys: list[float], groups: list[str]) -> dict:
    # Filter NaN pairs cleanly
    keep = [i for i, (a, b) in enumerate(zip(xs, ys)) if math.isfinite(a) and math.isfinite(b)]
    xt = torch.tensor([xs[i] * LN2 for i in keep], dtype=torch.float64)[None]
    yt = torch.tensor([ys[i] * LN2 for i in keep], dtype=torch.float64)[None]
    gr = [groups[i] for i in keep]
    return probe.seed_doc_bootstrap(xt, yt, gr)


def main() -> int:
    ap = argparse.ArgumentParser(description="Live multi-token autoregressive generation with both 30B MoEs.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--variant", default="moe_cum_all23_safe")
    ap.add_argument("--n-prompts", type=int, default=32)
    ap.add_argument("--prompt-chars", type=int, default=140)
    ap.add_argument("--max-new-tokens", type=int, default=28)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    all_dir = out / "all_layers"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)

    ckpt = torch.load(all_dir / "all_layers_ckpt.pt", map_location="cpu", weights_only=False)
    r_layers = ckpt["reader_layers"]
    d_layers = ckpt["donor_layers"]
    targs = ckpt["train_args"]
    spec_match = [v for v in ckpt["variant_specs"] if v[0] == args.variant]
    if not spec_match:
        raise ValueError(f"variant {args.variant!r} not in ckpt: {[v[0] for v in ckpt['variant_specs']]}")
    vn, family, act_layers, _ = spec_match[0]

    # 1) Refit WP4 ridge maps ONLY for the selected family BEFORE loading both 30B models
    tr_wins = _rows(P, "train")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i = ssp["fit"], ssp["val"]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]

    print(f"[live_gen] Fitting WP4 ridge maps for {vn} (family={family}, {len(act_layers)} layers x {len(d_layers)} slots)...",
          flush=True)
    MR = torch.load(all_dir / "reader_all23.pt", map_location="cpu", weights_only=False)
    MD = torch.load(all_dir / "donor_all9.pt", map_location="cpu", weights_only=False)
    y_fit = {l: MR["train"]["layers"][l]["x"][fit_i] for l in act_layers}
    y_val = {l: MR["train"]["layers"][l]["x"][val_i] for l in act_layers}
    H_tr = _stack_family_raw(MD["train"], d_layers, family)
    K = H_tr.shape[1]
    W_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in act_layers}
    b_by_l: dict[int, list[torch.Tensor]] = {l: [] for l in act_layers}
    for ki in range(K):
        hf = H_tr[fit_i, ki].to(device=dev, dtype=torch.float32)
        hv = H_tr[val_i, ki].to(device=dev, dtype=torch.float32)
        aff_l, _ = midprobe.fit_mid_ridge_multi(
            hf, y_fit, hv, y_val, lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0)
        )
        for l in act_layers:
            Wl, bl = aff_l[l]
            W_by_l[l].append(Wl.to(torch.bfloat16))
            b_by_l[l].append(bl.to(torch.bfloat16))
        del hf, hv
    W_eff = {l: torch.stack(W_by_l[l], dim=0).to(dev) for l in act_layers}
    b_eff = {l: torch.stack(b_by_l[l], dim=0).to(dev) for l in act_layers}
    H_mean = H_tr[fit_i].float().mean(dim=0, keepdim=True).to(device=dev, dtype=torch.bfloat16)
    d_model = MR["d"]
    del MR, MD, H_tr, y_fit, y_val
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Reconstruct trained 23-layer router
    rtr = midrouter.MultiLayerMidRouter(
        act_layers, d_model, n_slots=K, geom_only=False,
        d_proj=targs["d_proj"], dropout=targs["dropout"], null_bias_init=targs["null_bias_init"],
    )
    rtr.load_state_dict(ckpt["routers"][vn])
    rtr.to(dev).eval()

    # 2) Select N distinct untouched virgin_test Chinese prompts with ground-truth continuations
    sp = splits(cfg, spec)
    _, _, tr_texts, _ = sp["train"]
    prompts = []
    seen_src = set()
    for r in vir_wins:
        src = r["source"]
        if src in seen_src:
            continue
        txt = tr_texts[r["window"]].strip()
        if len(txt) < args.prompt_chars + 80:
            continue
        seen_src.add(src)
        prompts.append({
            "source": src,
            "window": r["window"],
            "prompt": txt[:args.prompt_chars],
            "ground_truth": txt[args.prompt_chars:args.prompt_chars + 90],
        })
        if len(prompts) >= args.n_prompts:
            break
    print(f"[live_gen] Selected {len(prompts)} distinct untouched virgin_test prompts ({args.prompt_chars} chars each)",
          flush=True)

    # 3) Load BOTH frozen 4-bit 30B MoE models live together on GPU 0!
    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    n_head_r = json.loads((Path(cfg.models[spec.reader]) / "config.json").read_text())["vocab_size"]
    n_head_d = json.loads((Path(cfg.models[spec.donor]) / "config.json").read_text())["vocab_size"]
    spell_r = vb.vocab_bytes(tok_r, n_head_r)
    spell_d = vb.vocab_bytes(tok_d, n_head_d)
    eos_r = {int(tok_r.eos_token_id)} if tok_r.eos_token_id is not None else set()
    eos_d = {int(tok_d.eos_token_id)} if tok_d.eos_token_id is not None else set()

    print("[live_gen] Loading BOTH 30B MoE models live together on GPU 0 (4-bit experts)...", flush=True)
    r_stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    d_stack = HFStack(load_quantized(cfg.models[spec.donor], dev))
    if dev.type == "cuda":
        print(f"  Both 30B MoEs + 23-layer W_eff loaded! VRAM allocated: {torch.cuda.memory_allocated(dev) / 1e9:.2f} GB",
              flush=True)

    # 4) Run live greedy multi-token generation under all 4 arms + cross-model BPC scoring
    records = []
    t_gen = time.time()
    for i, item in enumerate(prompts):
        p_txt = item["prompt"]
        out_solo = live_gen.generate_fused_greedy(
            r_stack, None, p_txt, tok_r, tok_d, spell_r,
            max_new_tokens=args.max_new_tokens, mode="solo", eos_ids=eos_r,
        )
        out_mean = live_gen.generate_fused_greedy(
            r_stack, None, p_txt, tok_r, tok_d, spell_r,
            max_new_tokens=args.max_new_tokens, mode="mean",
            router=rtr, W_eff=W_eff, b_eff=b_eff, H_mean=H_mean, eos_ids=eos_r,
        )
        out_merg = live_gen.generate_fused_greedy(
            r_stack, d_stack, p_txt, tok_r, tok_d, spell_r,
            max_new_tokens=args.max_new_tokens, mode="merged",
            router=rtr, donor_layers=d_layers, family=family,
            W_eff=W_eff, b_eff=b_eff, H_mean=H_mean, eos_ids=eos_r,
        )
        out_qwen = live_gen.generate_fused_greedy(
            d_stack, None, p_txt, tok_d, tok_d, spell_d,
            max_new_tokens=args.max_new_tokens, mode="solo", eos_ids=eos_d,
        )

        # First token divergence index vs solo & vs mean
        def _first_diff(a: list[int], b: list[int]) -> int | None:
            for j in range(min(len(a), len(b))):
                if a[j] != b[j]:
                    return j
            return None if len(a) == len(b) else min(len(a), len(b))

        fd_solo = _first_diff(out_merg["gen_ids"], out_solo["gen_ids"])
        fd_mean = _first_diff(out_merg["gen_ids"], out_mean["gen_ids"])
        c_solo, c_mean, c_merg, c_qwen = (
            out_solo["continuation"], out_mean["continuation"], out_merg["continuation"], out_qwen["continuation"]
        )

        # Score EVERY continuation under frozen Qwen-30B AND frozen Nemotron-30B (exact bits/char!)
        q_bpc_solo, _ = live_gen.score_continuation_bpc(d_stack, tok_d, p_txt, c_solo)
        q_bpc_mean, _ = live_gen.score_continuation_bpc(d_stack, tok_d, p_txt, c_mean)
        q_bpc_merg, _ = live_gen.score_continuation_bpc(d_stack, tok_d, p_txt, c_merg)
        n_bpc_solo, _ = live_gen.score_continuation_bpc(r_stack, tok_r, p_txt, c_solo)
        n_bpc_mean, _ = live_gen.score_continuation_bpc(r_stack, tok_r, p_txt, c_mean)
        n_bpc_merg, _ = live_gen.score_continuation_bpc(r_stack, tok_r, p_txt, c_merg)

        rec = {
            "source": item["source"],
            "prompt": p_txt,
            "ground_truth": item["ground_truth"],
            "solo_nemotron": c_solo,
            "mean_donor": c_mean,
            "merged_moe_all23": c_merg,
            "solo_qwen": c_qwen,
            "diverged_vs_solo": c_merg != c_solo,
            "diverged_vs_mean": c_merg != c_mean,
            "first_diff_tok_vs_solo": fd_solo,
            "first_diff_tok_vs_mean": fd_mean,
            "edit_dist_merg_vs_solo": round(live_gen.normalized_edit_distance(c_merg, c_solo), 4),
            "edit_dist_merg_vs_mean": round(live_gen.normalized_edit_distance(c_merg, c_mean), 4),
            "edit_dist_mean_vs_solo": round(live_gen.normalized_edit_distance(c_mean, c_solo), 4),
            "edit_dist_merg_vs_qwen": round(live_gen.normalized_edit_distance(c_merg, c_qwen), 4),
            "edit_dist_solo_vs_qwen": round(live_gen.normalized_edit_distance(c_solo, c_qwen), 4),
            "qwen_bpc_solo": round(q_bpc_solo, 4),
            "qwen_bpc_mean": round(q_bpc_mean, 4),
            "qwen_bpc_merged": round(q_bpc_merg, 4),
            "nem_bpc_solo": round(n_bpc_solo, 4),
            "nem_bpc_mean": round(n_bpc_mean, 4),
            "nem_bpc_merged": round(n_bpc_merg, 4),
            "merged_open_sum": out_merg["mean_open_sum"],
            "donor_calls": out_merg["donor_calls"],
        }
        records.append(rec)
        print(f"  [{i + 1:2d}/{len(prompts)}] {item['source']:16s} | diff_solo={str(rec['diverged_vs_solo']):5s} (tok={fd_solo}) "
              f"edit={rec['edit_dist_merg_vs_solo']:.2f} | Qwen_bpc: solo={q_bpc_solo:.3f} mean={q_bpc_mean:.3f} merg={q_bpc_merg:.3f} "
              f"(d_solo={q_bpc_merg - q_bpc_solo:+.3f}, d_mean={q_bpc_merg - q_bpc_mean:+.3f}) | q_calls={out_merg['donor_calls']}/{out_merg['n_tokens']}",
              flush=True)

    # 5) Aggregate paired statistics across distinct unseen documents
    srcs = [r["source"] for r in records]
    summary = {
        "variant": vn,
        "family": family,
        "n_prompts": len(records),
        "max_new_tokens": args.max_new_tokens,
        "elapsed_sec": round(time.time() - t_gen, 1),
        "divergence_rate_vs_solo": round(sum(r["diverged_vs_solo"] for r in records) / len(records), 4),
        "divergence_rate_vs_mean": round(sum(r["diverged_vs_mean"] for r in records) / len(records), 4),
        "mean_first_diff_tok_vs_solo": round(
            sum(r["first_diff_tok_vs_solo"] for r in records if r["first_diff_tok_vs_solo"] is not None)
            / max(1, sum(r["first_diff_tok_vs_solo"] is not None for r in records)), 2
        ),
        "mean_edit_merg_vs_solo": round(sum(r["edit_dist_merg_vs_solo"] for r in records) / len(records), 4),
        "mean_edit_merg_vs_mean": round(sum(r["edit_dist_merg_vs_mean"] for r in records) / len(records), 4),
        "mean_edit_mean_vs_solo": round(sum(r["edit_dist_mean_vs_solo"] for r in records) / len(records), 4),
        "qwen_bpc_solo_mean": round(sum(r["qwen_bpc_solo"] for r in records) / len(records), 4),
        "qwen_bpc_mean_mean": round(sum(r["qwen_bpc_mean"] for r in records) / len(records), 4),
        "qwen_bpc_merged_mean": round(sum(r["qwen_bpc_merged"] for r in records) / len(records), 4),
        "qwen_bpc_merged_minus_solo": _paired_ci([r["qwen_bpc_merged"] for r in records], [r["qwen_bpc_solo"] for r in records], srcs),
        "qwen_bpc_merged_minus_mean": _paired_ci([r["qwen_bpc_merged"] for r in records], [r["qwen_bpc_mean"] for r in records], srcs),
        "nem_bpc_merged_minus_solo": _paired_ci([r["nem_bpc_merged"] for r in records], [r["nem_bpc_solo"] for r in records], srcs),
        "edit_to_qwen_merged_minus_solo": _paired_ci(
            [r["edit_dist_merg_vs_qwen"] for r in records], [r["edit_dist_solo_vs_qwen"] for r in records], srcs
        ),
    }

    print("\n=== LIVE MULTI-TOKEN FUSED GENERATION SUMMARY ===", flush=True)
    print(f"  Diverged vs solo: {summary['divergence_rate_vs_solo']*100:.1f}% ({sum(r['diverged_vs_solo'] for r in records)}/{len(records)}), "
          f"mean first diff tok={summary['mean_first_diff_tok_vs_solo']}, mean edit={summary['mean_edit_merg_vs_solo']:.3f}", flush=True)
    print(f"  Diverged vs mean: {summary['divergence_rate_vs_mean']*100:.1f}% ({sum(r['diverged_vs_mean'] for r in records)}/{len(records)}), "
          f"mean edit={summary['mean_edit_merg_vs_mean']:.3f}", flush=True)
    qms = summary["qwen_bpc_merged_minus_solo"]
    qmm = summary["qwen_bpc_merged_minus_mean"]
    print(f"  Qwen bpc of generated text: solo={summary['qwen_bpc_solo_mean']:.4f}, mean={summary['qwen_bpc_mean_mean']:.4f}, "
          f"merged={summary['qwen_bpc_merged_mean']:.4f}", flush=True)
    print(f"    Qwen bpc (merged - solo): {qms['diff']:+.4f} [{qms['lo']:+.4f}, {qms['hi']:+.4f}]", flush=True)
    print(f"    Qwen bpc (merged - mean): {qmm['diff']:+.4f} [{qmm['lo']:+.4f}, {qmm['hi']:+.4f}]", flush=True)

    out_path = all_dir / f"live_gen_{vn}.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, indent=2, ensure_ascii=False))
    print(f"\nLIVE-GEN COMPLETE in {time.time() - t0:.1f}s -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
