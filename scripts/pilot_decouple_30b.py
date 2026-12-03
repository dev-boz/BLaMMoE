"""Attack 2 (Stage 2): 6-Layer Cascaded Virtual-Stream Cross-Model Expert Decoupling on 30B MoEs.

Extracts ONLY Qwen3-30B's 6 consecutive peak-band frozen 4-bit routed MoE blocks
(`Q36, Q37, Q38, Q39, Q40, Q41` — ~2.1 GB VRAM, ZERO 48-layer Qwen backbone at train or eval!)
and bolts them across Nemotron-3-Nano-30B (`N29, N31, N34, N36, N38, N40`) via a nonlinear
WP4-warm-started `CascadedDecoupledChain30B` with a persistent virtual Qwen residual stream `z`.

Tests rigorously on 5-domain `sealed_v2` (`en, code, maths, de, zh`; 4,500 tokens across 750
untouched documents) against ALL 4 airtight controls:
  - `Base_Nemotron_Solo`
  - `Chain6_Qwen_Live`
  - `Chain6_Qwen_Permuted` (128-expert derangement on the exact trained `Chain6_Qwen_Live`!)
  - `Chain6_Random_MoE` (identical 6x128 4-bit grouped MoE with random weights of matched std!)
  - `Chain6_Bypass_Matched` (identical trainable params with zero foreign experts!)

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_decouple_30b.py configs/pilot_qn.yaml --steps 450 --rank 32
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
from blammoe.pilot import decouple_30b as d30, midprobe, multidomain as md, probe, xcall
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import _window_inputs
from scripts.pilot_probe import hf_id_of
from scripts.pilot_xcall import _run_donor_moe_batched, _topk_overlap


@torch.no_grad()
def _capture_qwen_pre_moe_subset(
    stack_q: HFStack,
    tok_q,
    pad_q: int,
    wins: list[dict],
    train_texts: list[str],
    sample_indices: list[int],
    d_layers: list[int],
    dev: torch.device,
    *,
    batch_size: int = 48,
) -> dict[int, dict[str, torch.Tensor]]:
    """Capture exact causal Qwen3-30B `pre_moe_in`, `moe_sum`, and `idx` at `d_layers` on
    a stratified subset of exact byte-aligned prefixes `text[:p]` for WP4 warm-starting."""
    # Flatten (win_idx, sample_char_p)
    flat_prefs: list[list[int]] = []
    idx_set = set(sample_indices)
    cur = 0
    for w in wins:
        txt = train_texts[w["window"]]
        for s in w["samples"]:
            if cur in idx_set:
                p = int(s[1])
                flat_prefs.append(probe.prefix_ids(tok_q, txt, p))
            cur += 1
    assert len(flat_prefs) == len(sample_indices)

    max_dl = max(d_layers)
    d_set = set(d_layers)
    caps: dict[int, dict[str, list[torch.Tensor]]] = {
        dl: {"pre_moe_in": [], "moe_sum": [], "idx": []} for dl in d_layers
    }

    for i0 in range(0, len(flat_prefs), batch_size):
        sub = flat_prefs[i0 : i0 + batch_size]
        B = len(sub)
        T = max(len(r) for r in sub)
        ids = torch.full((B, T), pad_q, dtype=torch.long, device=dev)
        valid = torch.zeros((B, T), dtype=torch.bool, device=dev)
        last_pos = torch.empty(B, dtype=torch.long, device=dev)
        for j, r in enumerate(sub):
            ids[j, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
            valid[j, : len(r)] = True
            last_pos[j] = len(r) - 1
        b_idx = torch.arange(B, device=dev)

        h, ctx = stack_q.start(ids, valid)
        for li in range(max_dl + 1):
            layer = stack_q.base.layers[li]
            hn1 = layer.input_layernorm(h)
            attn_out = layer.self_attn(
                hidden_states=hn1, attention_mask=ctx["mask"], position_ids=ctx["pos"],
                past_key_values=None, use_cache=False, position_embeddings=ctx["pe"],
            )[0]
            h = h + attn_out
            hn2 = layer.post_attention_layernorm(h)
            moe = stack_q.moe[li]
            moe.token_valid = ctx.get("valid")
            moe.record = li in d_set
            try:
                moe_out = moe(hn2)
            finally:
                moe.token_valid = None
                moe.record = False
            h = h + moe_out
            if li in d_set:
                caps[li]["pre_moe_in"].append(hn2[b_idx, last_pos].float().cpu())
                caps[li]["moe_sum"].append(moe_out[b_idx, last_pos].float().cpu())
                caps[li]["idx"].append(moe.last_idx[b_idx, last_pos].to(torch.int16).cpu())

    return {dl: {k: torch.cat(vs, dim=0) for k, vs in d.items()} for dl, d in caps.items()}


def _stratified_indices(doms: list[str], per_dom: int, seed: int = 0) -> list[int]:
    gen = torch.Generator().manual_seed(seed)
    out = []
    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(doms) if x == d]
        perm = torch.randperm(len(ix), generator=gen).tolist()
        out.extend(ix[j] for j in perm[: min(per_dom, len(ix))])
    out.sort()
    return out


def _eval_chain_nats(
    stack_r: HFStack,
    chain: d30.CascadedDecoupledChain30B | None,
    rows: list[list[int]],
    pos: list[list[int]],
    tgts: list[list[int]],
    pad_r: int,
    first_l: int,
    dev: torch.device,
    *,
    batch_windows: int = 16,
    expert_perms: dict[int, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[int, float]]:
    """Evaluate exact per-sample NLL (nats) on `rows/pos/tgts`."""
    if chain is not None:
        chain.eval()
    nats_all = []
    gate_sums: dict[int, float] = {rl: 0.0 for rl in (chain.r_layers if chain is not None else [])}
    n_batches = 0
    with torch.no_grad():
        for i0 in range(0, len(rows), batch_windows):
            sl = slice(i0, i0 + batch_windows)
            xc, past, bf, wi, pi = midprobe._clean_pass_with_past(
                stack_r, rows[sl], pos[sl], [first_l], first_l + 1, pad_r
            )
            t_flat = torch.tensor([t for ts in tgts[sl] for t in ts], dtype=torch.long, device=dev)
            if chain is None:
                logits = stack_r.head(bf).float()
            else:
                hf, gs = chain.propagate(stack_r, xc[first_l], past, wi, pi, expert_perms=expert_perms, use_checkpoint=False)
                logits = stack_r.head(hf).float()
                for rl, gv in gs.items():
                    gate_sums[rl] += gv
                n_batches += 1
            nats_all.append(F.cross_entropy(logits, t_flat, reduction="none").cpu())
    mean_g = {rl: round(v / max(1, n_batches), 4) for rl, v in gate_sums.items()}
    return torch.cat(nats_all, dim=0), mean_g


def main() -> int:
    ap = argparse.ArgumentParser(description="Attack 2 Stage 2: 6-Layer Cascaded Qwen3-30B Expert Decoupling")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/decouple_30b")
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--batch-windows", type=int, default=8)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--val-every", type=int, default=90)
    ap.add_argument("--warm-per-dom", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md_dir = Path(cfg.out_dir) / "multidomain_v2_nq"

    pairs = d30.DEFAULT_PAIRS_6
    r_layers = [rl for rl, _ in pairs]
    d_layers = [dl for _, dl in pairs]
    first_l = r_layers[0]

    plan = json.loads((md_dir / "plan.json").read_text())
    fit_wins = plan["splits"]["fit"]
    val_wins = plan["splits"]["val"]
    seal_wins = plan["splits"]["sealed_test"]
    dom_fit = [r["domain"] for r in fit_wins for _ in r["samples"]]
    dom_val = [r["domain"] for r in val_wins for _ in r["samples"]]
    dom_seal = [r["domain"] for r in seal_wins for _ in r["samples"]]
    seal_srcs = [r["source"] for r in seal_wins for _ in r["samples"]]

    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    train_texts = [json.loads(line)["text"] for line in train_jl.open()]
    vr = load_views(views_path(train_jl, "n"))
    fit_rows, fit_pos, fit_tgts = _window_inputs(fit_wins, vr)
    val_rows, val_pos, val_tgts = _window_inputs(val_wins, vr)
    seal_rows, seal_pos, seal_tgts = _window_inputs(seal_wins, vr)

    # Load cached Nemotron fit/val states at r_layers for WP4 warm-start!
    MR = torch.load(md_dir / "reader_all.pt", map_location="cpu", weights_only=False)
    n_fit = MR["split_lens"]["fit"]
    n_val = MR["split_lens"]["val"]
    fit_ix = _stratified_indices(dom_fit, args.warm_per_dom, seed=11)
    val_ix = _stratified_indices(dom_val, 200, seed=12)
    x_fit_sub = {rl: MR["all"]["layers"][rl]["x"][:n_fit][fit_ix].float() for rl in r_layers}
    x_val_sub = {rl: MR["all"]["layers"][rl]["x"][n_fit : n_fit + n_val][val_ix].float() for rl in r_layers}
    d_reader = int(MR["d"])
    del MR
    gc.collect()

    # =========================================================================
    # PHASE 1: Extract ONLY Qwen's 6 4-bit MoE blocks (`Q36..41`) + WP4 targets, then DELETE Qwen!
    # =========================================================================
    print(f"[decouple30b] Loading Qwen3-30B ONLY to extract 6 frozen 4-bit MoE blocks {d_layers} & WP4 targets...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev)
    stack_q = HFStack(lm_q)
    d_donor = stack_q.d_model
    n_experts = stack_q.n_experts

    q_fit_cap = _capture_qwen_pre_moe_subset(stack_q, tok_q, pad_q, fit_wins, train_texts, fit_ix, d_layers, dev)
    q_val_cap = _capture_qwen_pre_moe_subset(stack_q, tok_q, pad_q, val_wins, train_texts, val_ix, d_layers, dev)

    q_moes_real: dict[int, RecordingMoE] = {}
    q_moes_rand: dict[int, RecordingMoE] = {}
    for j, dl in enumerate(d_layers):
        blk = stack_q.moe[dl]
        for p in blk.parameters():
            p.requires_grad_(False)
        blk.to(dev).eval()
        for kp, p4 in list(blk.packed.items()):
            blk.packed[kp] = Packed4(p4.codes.to(dev), p4.scale.to(dev), p4.minv.to(dev), p4.shape, p4.group)
        q_moes_real[dl] = blk
        q_moes_rand[dl] = d30.make_random_qwen_moe_4bit(blk, seed=900 + j)

    del stack_q, lm_q
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        print(
            f"[decouple30b] Qwen 48L backbone DELETED! Remaining VRAM (6 real + 6 rand 4-bit MoEs) = "
            f"{torch.cuda.memory_allocated(dev)/1e9:.2f} GB",
            flush=True,
        )

    # =========================================================================
    # PHASE 2: Closed-Form WP4 Warm-Starts & Step-0 Alignment / Routing Overlap Diagnostics
    # =========================================================================
    step0_diag = {}
    warm_real, warm_rand, warm_byp = {}, {}, {}
    lams = (500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0)
    for rl, dl in pairs:
        xf, xv = x_fit_sub[rl], x_val_sub[rl]
        uf, uv = q_fit_cap[dl]["pre_moe_in"], q_val_cap[dl]["pre_moe_in"]
        y_true_v = q_val_cap[dl]["moe_sum"]
        idx_true_v = q_val_cap[dl]["idx"]

        mod_in, st_in = midprobe.fit_mid_ridge(xf.to(dev), uf.to(dev), xv.to(dev), uv.to(dev), lambdas=lams)
        W_in0, b_in0 = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mod_in.items()})
        uh_f = xf @ W_in0 + b_in0
        uh_v = xv @ W_in0 + b_in0

        # Real Qwen 4-bit experts
        yr_f, _ = _run_donor_moe_batched(q_moes_real[dl], uh_f, dev)
        yr_v, idx_v = _run_donor_moe_batched(q_moes_real[dl], uh_v, dev)
        ov_v = _topk_overlap(idx_v, idx_true_v)
        top1_v = float((idx_v[:, 0] == idx_true_v[:, 0]).float().mean())
        ycos_v = float(F.cosine_similarity(yr_v, y_true_v, dim=-1).mean())
        mo_r, sto_r = midprobe.fit_mid_ridge(yr_f.to(dev), xf.to(dev), yr_v.to(dev), xv.to(dev), lambdas=lams)
        W_or, b_or = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mo_r.items()})
        warm_real[rl] = (W_in0, b_in0, W_or, b_or, xf)

        # Random 4-bit experts (own optimal W_out0!)
        ynd_f, _ = _run_donor_moe_batched(q_moes_rand[dl], uh_f, dev)
        ynd_v, _ = _run_donor_moe_batched(q_moes_rand[dl], uh_v, dev)
        mo_nd, _ = midprobe.fit_mid_ridge(ynd_f.to(dev), xf.to(dev), ynd_v.to(dev), xv.to(dev), lambdas=lams)
        W_ond, b_ond = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mo_nd.items()})
        warm_rand[rl] = (W_in0, b_in0, W_ond, b_ond, xf)

        # Bypass SiLU (own optimal W_out0!)
        mo_bp, _ = midprobe.fit_mid_ridge(F.silu(uh_f).to(dev), xf.to(dev), F.silu(uh_v).to(dev), xv.to(dev), lambdas=lams)
        W_obp, b_obp = midprobe.fold_mid_ridge({k: v.cpu() for k, v in mo_bp.items()})
        warm_byp[rl] = (W_in0, b_in0, W_obp, b_obp, xf)

        step0_diag[f"N{rl}_to_Q{dl}"] = {
            "u_val_r2": round(st_in["val_r2"], 4),
            "u_val_cos": round(st_in["val_cos"], 4),
            "top8_routing_overlap": round(ov_v, 4),
            "top1_exact_match": round(top1_v, 4),
            "y_cos_vs_true_qwen": round(ycos_v, 4),
            "out_r2_real": round(sto_r["val_r2"], 4),
        }
        print(
            f"  [N{rl}->Q{dl}] u R2={st_in['val_r2']:.3f} cos={st_in['val_cos']:.3f} | "
            f"Qwen top-8 overlap={ov_v*100:.1f}% (top1={top1_v*100:.1f}%) | y_cos={ycos_v:.3f}",
            flush=True,
        )

    del q_fit_cap, q_val_cap, x_fit_sub, x_val_sub
    gc.collect()

    # =========================================================================
    # PHASE 3: Load ONLY frozen Nemotron-30B + Train All 3 Chains End-to-End!
    # =========================================================================
    print(f"\n[decouple30b] Loading frozen Nemotron-3-Nano-30B on {dev} (ZERO Qwen backbone!)...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)
    if dev.type == "cuda":
        print(f"  Nemotron + 6 real + 6 rand Qwen MoEs VRAM = {torch.cuda.memory_allocated(dev)/1e9:.2f} GB", flush=True)

    torch.manual_seed(args.seed)
    models = {
        "Chain6_Qwen_Live": d30.CascadedDecoupledChain30B(pairs, d_reader, d_donor, q_moes_real, mode="real", rank=args.rank).to(dev),
        "Chain6_Random_MoE": d30.CascadedDecoupledChain30B(pairs, d_reader, d_donor, q_moes_rand, mode="real", rank=args.rank).to(dev),
        "Chain6_Bypass_Matched": d30.CascadedDecoupledChain30B(pairs, d_reader, d_donor, None, mode="bypass", rank=args.rank).to(dev),
    }
    for name, wdict in (("Chain6_Qwen_Live", warm_real), ("Chain6_Random_MoE", warm_rand), ("Chain6_Bypass_Matched", warm_byp)):
        for rl, (wi, bi, wo, bo, xf) in wdict.items():
            models[name].stages[str(rl)].set_warmstart(wi, bi, wo, bo, xf)

    p_counts = {k: sum(p.numel() for p in m.parameters() if p.requires_grad) for k, m in models.items()}
    assert len(set(p_counts.values())) == 1, f"Param parity failed: {p_counts}"
    print(f"[decouple30b] Exact trainable param parity verified: {p_counts}", flush=True)

    opts = {k: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.05) for k, m in models.items()}
    best_val = {k: 1e9 for k in models}
    best_sd = {k: {pk: pv.detach().cpu().clone() for pk, pv in m.state_dict().items()} for k, m in models.items()}

    # Balanced domain window indices for fit + small stratified val tracker (150 windows)
    win_by_dom = {d: [i for i, w in enumerate(fit_wins) if w["domain"] == d] for d in md.DOMAINS_5}
    val_sub_idx = []
    for d in md.DOMAINS_5:
        val_sub_idx.extend([i for i, w in enumerate(val_wins) if w["domain"] == d][:30])
    va_rows_s = [val_rows[i] for i in val_sub_idx]
    va_pos_s = [val_pos[i] for i in val_sub_idx]
    va_tgts_s = [val_tgts[i] for i in val_sub_idx]

    base_va_nats, _ = _eval_chain_nats(stack_n, None, va_rows_s, va_pos_s, va_tgts_s, pad_n, first_l, dev)
    base_va_mean = float(base_va_nats.mean())
    print(f"[decouple30b] Val-subset base Nemotron NLL = {base_va_mean:.5f} nats", flush=True)

    gen = torch.Generator().manual_seed(args.seed + 77)
    for step in range(1, args.steps + 1):
        # Sample domain-balanced batch of windows (exact same batch for ALL 3 arms!)
        b_idx = []
        for j in range(args.batch_windows):
            d = md.DOMAINS_5[(step * args.batch_windows + j) % len(md.DOMAINS_5)]
            pool = win_by_dom[d]
            b_idx.append(pool[int(torch.randint(0, len(pool), (1,), generator=gen))])
        b_rows = [fit_rows[i] for i in b_idx]
        b_pos = [fit_pos[i] for i in b_idx]
        b_tgts = [fit_tgts[i] for i in b_idx]
        t_flat = torch.tensor([t for ts in b_tgts for t in ts], dtype=torch.long, device=dev)

        with torch.no_grad():
            xc, past, _, wi, pi = midprobe._clean_pass_with_past(stack_n, b_rows, b_pos, [first_l], first_l + 1, pad_n)
            x0 = xc[first_l].detach()

        prog = (step - 1) / max(1, args.steps)
        lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for k, m in models.items():
            for pg in opts[k].param_groups:
                pg["lr"] = lr_cur
            m.train()
            opts[k].zero_grad(set_to_none=True)
            hf, _ = m.propagate(stack_n, x0, past, wi, pi, use_checkpoint=True)
            loss = F.cross_entropy(stack_n.head(hf).float(), t_flat)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opts[k].step()

        if step % args.val_every == 0 or step == args.steps:
            parts = []
            for k, m in models.items():
                vn, _ = _eval_chain_nats(stack_n, m, va_rows_s, va_pos_s, va_tgts_s, pad_n, first_l, dev)
                vm = float(vn.mean())
                if vm < best_val[k]:
                    best_val[k] = vm
                    best_sd[k] = {pk: pv.detach().cpu().clone() for pk, pv in m.state_dict().items()}
                parts.append(f"{k}={vm - base_va_mean:+.5f}")
            print(f"  step {step:3d}/{args.steps} ({time.time()-t0:.0f}s) | val Δnats: " + " | ".join(parts), flush=True)

    # Restore best checkpoints and evaluate ALL 5 arms on untouched `sealed_v2`!
    for k, m in models.items():
        m.load_state_dict({pk: pv.to(dev) for pk, pv in best_sd[k].items()})
        m.eval()

    perms = {rl: xcall.make_derangement(n_experts, seed=500 + j) for j, rl in enumerate(r_layers)}
    print("\n[decouple30b] === EVALUATING ON UNTOUCHED 5-DOMAIN `sealed_v2` (4,500 tokens, 750 docs) ===", flush=True)
    nats_seal = {}
    gates_seal = {}
    nats_seal["Base_Nemotron_Solo"], _ = _eval_chain_nats(stack_n, None, seal_rows, seal_pos, seal_tgts, pad_n, first_l, dev)
    for k in ("Chain6_Qwen_Live", "Chain6_Random_MoE", "Chain6_Bypass_Matched"):
        nats_seal[k], gates_seal[k] = _eval_chain_nats(stack_n, models[k], seal_rows, seal_pos, seal_tgts, pad_n, first_l, dev)
    nats_seal["Chain6_Qwen_Permuted"], gates_seal["Chain6_Qwen_Permuted"] = _eval_chain_nats(
        stack_n, models["Chain6_Qwen_Live"], seal_rows, seal_pos, seal_tgts, pad_n, first_l, dev, expert_perms=perms
    )

    def _dom_boot(a: torch.Tensor, b: torch.Tensor) -> dict:
        out = {"pooled": probe.seed_doc_bootstrap(a.unsqueeze(0), b.unsqueeze(0), seal_srcs)}
        for d in md.DOMAINS_5:
            ix = [i for i, x in enumerate(dom_seal) if x == d]
            out[d] = probe.seed_doc_bootstrap(a[ix].unsqueeze(0), b[ix].unsqueeze(0), [seal_srcs[i] for i in ix])
        return out

    contrasts = {
        "Live_vs_Solo": _dom_boot(nats_seal["Chain6_Qwen_Live"], nats_seal["Base_Nemotron_Solo"]),
        "Live_vs_Permuted": _dom_boot(nats_seal["Chain6_Qwen_Live"], nats_seal["Chain6_Qwen_Permuted"]),
        "Live_vs_RandomMoE": _dom_boot(nats_seal["Chain6_Qwen_Live"], nats_seal["Chain6_Random_MoE"]),
        "Live_vs_Bypass": _dom_boot(nats_seal["Chain6_Qwen_Live"], nats_seal["Chain6_Bypass_Matched"]),
        "RandomMoE_vs_Solo": _dom_boot(nats_seal["Chain6_Random_MoE"], nats_seal["Base_Nemotron_Solo"]),
        "Bypass_vs_Solo": _dom_boot(nats_seal["Chain6_Bypass_Matched"], nats_seal["Base_Nemotron_Solo"]),
        "Permuted_vs_Solo": _dom_boot(nats_seal["Chain6_Qwen_Permuted"], nats_seal["Base_Nemotron_Solo"]),
    }

    for ck, cd in contrasts.items():
        p = cd["pooled"]
        sig = "*" if p["hi"] < 0 else (" (worse*)" if p["lo"] > 0 else "")
        zh_d = cd["zh"]["diff"]
        ma_d = cd["maths"]["diff"]
        print(
            f"  {ck:20s} | pooled={p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]{sig} | "
            f"zh={zh_d:+.5f} maths={ma_d:+.5f} code={cd['code']['diff']:+.5f} de={cd['de']['diff']:+.5f} en={cd['en']['diff']:+.5f}",
            flush=True,
        )

    summary = {
        "args": vars(args),
        "pairs": pairs,
        "trainable_params": p_counts,
        "elapsed_s": round(time.time() - t0, 1),
        "step0_diag": step0_diag,
        "mean_nats_sealed": {k: round(float(v.mean()), 5) for k, v in nats_seal.items()},
        "gates_sealed": gates_seal,
        "contrasts": contrasts,
    }
    out_p = out_dir / "decouple_30b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    torch.save({"nats_sealed": nats_seal, "best_sd": best_sd}, out_dir / "decouple_30b_ckpt.pt")
    print(f"\n[decouple30b] Saved {out_p} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
