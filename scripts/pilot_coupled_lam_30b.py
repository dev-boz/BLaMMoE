"""Attack 1 (Stage 2): True Simultaneous Closed-Loop `Q ⇄ LaM ⇄ N` Co-Evolution on 30B Natural Text.

Trains ONE shared 2-layer Latent Attention Model (`CoupledStageLaM30B`) mediating frozen
`Qwen3-30B-A3B` (GPU 0) and frozen `Nemotron-3-Nano-30B-A3B` (GPU 1) simultaneously across
3 synchronized depth stages (`Q17 ⇄ N20`, `Q35 ⇄ N36`, `Q41 ⇄ N43`) at exact byte-aligned
causal prefixes `text[:p]` (`multidomain_v2_nq/plan.json`, 5 domains: `en, code, maths, de, zh`).

Jointly optimizes `L_N + L_Q` with full cross-GPU backpropagation through BOTH frozen 30B models
(so Nemotron's loss gradients flow backwards through Qwen `L18..41` into Stage 0 `N -> Q`, and
Qwen's loss gradients flow backwards through Nemotron `L21..43` into Stage 0 `Q -> N`!).

Directly compares on untouched 5-domain `sealed_v2` (750 untouched docs, 4,500 Nemotron tokens +
exact-boundary Qwen tokens) with document-clustered 95% bootstrap CIs:
  - `Solo_N` & `Solo_Q`
  - `Coupled_3Stage_SharedLaM` (TRUE simultaneous closed-loop `Q ⇄ LaM ⇄ N` co-evolution!)
  - `Uncoupled_3Stage_SharedLaM` (EXACT same architecture, ridges, and optimizer, reading clean solo bands!)
  - `Coupled_WrongPartner` (wrong-document partner injection through trained `Coupled_3Stage_SharedLaM`!)

Saves a live-chat-ready checkpoint (`coupled_lam_30b_ckpt.pt`) for `--direction coupled`!

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_coupled_lam_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 1 --steps 360
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import coupled_lam_30b as cl, midprobe, multidomain as md, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_probe import hf_id_of


def _build_aligned_window_records(wins: list[dict], vr_n: list, train_texts: list[str], tok_q) -> list[dict]:
    """For each window in `plan['splits'][sp]`, pre-compute exact Nemotron tokens/pos/tgts AND
    exact byte-aligned Qwen causal prefixes `txt[:p]` + exact-boundary Qwen next-token targets
    (`-100` where Qwen merges across byte offset `p` -> strictly prefix-honest!)."""
    out = []
    for w in wins:
        txt = train_texts[w["window"]]
        n_ids = list(vr_n[w["window"]].ids)
        q_full = tok_q.encode(txt, add_special_tokens=False)
        n_pos, n_tgts, q_prefs, q_tgts = [], [], [], []
        for s in w["samples"]:
            t_n, p = int(s[0]), int(s[1])
            n_pos.append(t_n)
            n_tgts.append(int(n_ids[t_n + 1]))
            qp = probe.prefix_ids(tok_q, txt, p)
            q_prefs.append(qp)
            if len(q_full) > len(qp) and q_full[: len(qp)] == qp:
                q_tgts.append(int(q_full[len(qp)]))
            else:
                q_tgts.append(-100)
        out.append({
            "window": w["window"],
            "domain": w["domain"],
            "source": w["source"],
            "n_ids": n_ids,
            "n_pos": n_pos,
            "n_tgts": n_tgts,
            "q_prefs": q_prefs,
            "q_tgts": q_tgts,
        })
    return out


@torch.no_grad()
def _clean_stage_pass_both(
    stack_q: HFStack,
    stack_n: HFStack,
    batch_recs: list[dict],
    pad_q: int,
    pad_n: int,
    stages: tuple[tuple[int, int], ...],
) -> dict:
    """Single clean `no_grad` pass on BOTH 30B models capturing:
      - Stage-0 entry states (`x_q0`, `x_n0`) and detached pasts (`past_q`, `past_n`) from stage 0+1 onwards;
      - Clean solo routed-only MoE band sums (`solo_bands_q[s]`, `solo_bands_n[s]`) for every stage `s`;
      - Clean solo target states (`x_q_all[s]`, `x_n_all[s]`) at every stage `s` (for WP4 fitting);
      - Clean solo final hidden states (`solo_hf_q`, `solo_hf_n`) for solo baselines."""
    q_layers = [ql for ql, _ in stages]
    n_layers = [nl for _, nl in stages]
    q0, n0 = q_layers[0], n_layers[0]

    # Nemotron clean pass (window-level batching)
    n_rows = [r["n_ids"] for r in batch_recs]
    n_pos = [r["n_pos"] for r in batch_recs]
    xc_n, past_n, bf_n, wi_n, pi_n = midprobe._clean_pass_with_past(
        stack_n, n_rows, n_pos, n_layers, n0 + 1, pad_n
    )
    # Capture Nemotron solo routed-only MoE bands by stepping clean L0..n_last at sampled positions?
    # Better: capture exact band sums cleanly during a lightweight full-prefix pass or from x_n0!
    # Wait: for Stage 0 (L0..n0), we need routed-only MoE sum over L0..n0! Let's capture ALL 3 bands
    # cleanly in one dedicated helper without duplicating work!
    solo_bands_n = _capture_solo_routed_bands(stack_n, n_rows, n_pos, n_layers, pad_n)

    # Qwen clean pass (exact prefix per sample -> pos = last token of each prefix!)
    q_rows = [qp for r in batch_recs for qp in r["q_prefs"]]
    q_pos = [[len(qp) - 1] for qp in q_rows]
    xc_q, past_q, bf_q, wi_q, pi_q = midprobe._clean_pass_with_past(
        stack_q, q_rows, q_pos, q_layers, q0 + 1, pad_q
    )
    solo_bands_q = _capture_solo_routed_bands(stack_q, q_rows, q_pos, q_layers, pad_q)

    return {
        "x_q0": xc_q[q0],
        "x_n0": xc_n[n0],
        "x_q_by_s": [xc_q[ql] for ql in q_layers],
        "x_n_by_s": [xc_n[nl] for nl in n_layers],
        "past_q": past_q, "wi_q": wi_q, "pi_q": pi_q,
        "past_n": past_n, "wi_n": wi_n, "pi_n": pi_n,
        "solo_bands_q": solo_bands_q,
        "solo_bands_n": solo_bands_n,
        "solo_hf_q": bf_q,
        "solo_hf_n": bf_n,
        "n_tgts": torch.tensor([t for r in batch_recs for t in r["n_tgts"]], dtype=torch.long, device=bf_n.device),
        "q_tgts": torch.tensor([t for r in batch_recs for t in r["q_tgts"]], dtype=torch.long, device=bf_q.device),
    }


@torch.no_grad()
def _capture_solo_routed_bands(
    stack: HFStack,
    rows: list[list[int]],
    pos: list[list[int]],
    stage_layers: list[int],
    pad: int,
) -> list[torch.Tensor]:
    """Capture exact clean solo routed-only MoE band sums ``[band_0, band_1, ..., band_{S-1}]``
    at sampled positions ``(win_idx, pos_idx)``, strictly excluding Nemotron's shared expert (Rule 8)."""
    dev = next(stack.lm.parameters()).device
    T = max(len(r) for r in rows)
    x_ids = torch.full((len(rows), T), pad, dtype=torch.long, device=dev)
    valid = torch.zeros((len(rows), T), dtype=torch.bool, device=dev)
    for i, r in enumerate(rows):
        x_ids[i, : len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
        valid[i, : len(r)] = True
    wi = torch.tensor([i for i, ps in enumerate(pos) for _ in ps], dtype=torch.long, device=dev)
    pi = torch.tensor([t for ps in pos for t in ps], dtype=torch.long, device=dev)

    h, ctx = stack.start(x_ids, valid)
    max_l = max(stage_layers)
    stage_set = set(stage_layers)
    bands: list[torch.Tensor] = []
    acc = torch.zeros((len(wi), stack.d_model), dtype=torch.float32, device=dev)

    for li in range(max_l + 1):
        layer = stack.base.layers[li]
        if stack.kind == "qwen3_moe":
            hn1 = layer.input_layernorm(h)
            attn_out = layer.self_attn(
                hidden_states=hn1, attention_mask=ctx["mask"], position_ids=ctx["pos"],
                past_key_values=None, use_cache=False, position_embeddings=ctx["pe"],
            )[0]
            h = h + attn_out
            hn2 = layer.post_attention_layernorm(h)
            moe = stack.moe[li]
            moe.token_valid = ctx.get("valid")
            try:
                moe_out = moe(hn2)
            finally:
                moe.token_valid = None
            h = h + moe_out
            acc = acc + moe_out[wi, pi].float()
        elif layer.block_type == "moe":
            hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
            moe = stack.moe[li]
            moe.token_valid = ctx.get("valid")
            try:
                moe_out = moe(hn)
            finally:
                moe.token_valid = None
            ro = moe_out[wi, pi].float()
            if moe.shared is not None:
                ro = ro - moe.shared(hn[wi, pi]).float()
            h = h + moe_out
            acc = acc + ro
        else:
            h = stack.block(li, h, ctx)

        if li in stage_set:
            bands.append(acc.clone())
            acc.zero_()
    return bands


def _fit_stage_ridges(
    stack_q: HFStack,
    stack_n: HFStack,
    fit_recs: list[dict],
    val_recs: list[dict],
    pad_q: int,
    pad_n: int,
    stages: tuple[tuple[int, int], ...],
    dev_lam: torch.device,
    *,
    fit_wins_per_dom: int = 80,
    val_wins_per_dom: int = 25,
    batch_windows: int = 8,
) -> tuple[list[dict], dict]:
    """Fit domain-balanced closed-form WP4 ridge warm-starts for EVERY stage and BOTH directions
    (`Q -> N` and `N -> Q`) strictly on `fit` (selecting lambda on `val`)."""
    def _pick(recs, per_d):
        out = []
        for d in md.DOMAINS_5:
            out.extend([r for r in recs if r["domain"] == d][:per_d])
        return out

    f_sub = _pick(fit_recs, fit_wins_per_dom)
    v_sub = _pick(val_recs, val_wins_per_dom)
    S = len(stages)

    def _collect(recs):
        hq = [[] for _ in range(S)]
        hn = [[] for _ in range(S)]
        xq = [[] for _ in range(S)]
        xn = [[] for _ in range(S)]
        for i0 in range(0, len(recs), batch_windows):
            pack = _clean_stage_pass_both(stack_q, stack_n, recs[i0 : i0 + batch_windows], pad_q, pad_n, stages)
            for s in range(S):
                hq[s].append(pack["solo_bands_q"][s].float().cpu())
                hn[s].append(pack["solo_bands_n"][s].float().cpu())
                xq[s].append(pack["x_q_by_s"][s].float().cpu())
                xn[s].append(pack["x_n_by_s"][s].float().cpu())
        return (
            [torch.cat(v, 0) for v in hq],
            [torch.cat(v, 0) for v in hn],
            [torch.cat(v, 0) for v in xq],
            [torch.cat(v, 0) for v in xn],
        )

    hq_f, hn_f, xq_f, xn_f = _collect(f_sub)
    hq_v, hn_v, xq_v, xn_v = _collect(v_sub)

    lams = (500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0)
    packs, diag = [], {}
    for s, (ql, nl) in enumerate(stages):
        m_qn, st_qn = midprobe.fit_mid_ridge(
            hq_f[s].to(dev_lam), xn_f[s].to(dev_lam), hq_v[s].to(dev_lam), xn_v[s].to(dev_lam), lambdas=lams
        )
        W_qn, b_qn = midprobe.fold_mid_ridge({k: v.cpu() for k, v in m_qn.items()})

        m_nq, st_nq = midprobe.fit_mid_ridge(
            hn_f[s].to(dev_lam), xq_f[s].to(dev_lam), hn_v[s].to(dev_lam), xq_v[s].to(dev_lam), lambdas=lams
        )
        W_nq, b_nq = midprobe.fold_mid_ridge({k: v.cpu() for k, v in m_nq.items()})

        q_rms = float(xq_f[s].norm(dim=-1).mean().clamp_min(1e-6))
        n_rms = float(xn_f[s].norm(dim=-1).mean().clamp_min(1e-6))
        packs.append({"W_qn": W_qn, "b_qn": b_qn, "W_nq": W_nq, "b_nq": b_nq, "q_rms": q_rms, "n_rms": n_rms})
        diag[f"stage{s}_Q{ql}_N{nl}"] = {
            "qn_val_r2": round(st_qn["val_r2"], 4), "qn_val_cos": round(st_qn["val_cos"], 4),
            "nq_val_r2": round(st_nq["val_r2"], 4), "nq_val_cos": round(st_nq["val_cos"], 4),
        }
        print(
            f"  [WP4 stage {s} Q{ql}⇄N{nl}] Q->N val R2={st_qn['val_r2']:.3f} cos={st_qn['val_cos']:.3f} | "
            f"N->Q val R2={st_nq['val_r2']:.3f} cos={st_nq['val_cos']:.3f}",
            flush=True,
        )
    return packs, diag


@torch.no_grad()
def _eval_both_models(
    stack_q: HFStack,
    stack_n: HFStack,
    lam: cl.CoupledStageLaM30B | None,
    recs: list[dict],
    pad_q: int,
    pad_n: int,
    stages: tuple[tuple[int, int], ...],
    *,
    coupled: bool = True,
    wrong_partner: bool = False,
    batch_windows: int = 8,
) -> dict:
    """Evaluate exact per-sample NLL (nats) on BOTH Nemotron (`nats_n`) AND exact-boundary Qwen (`nats_q`)."""
    if lam is not None:
        lam.eval()
    nats_n_l, nats_q_l, q_valid_l = [], [], []
    g_qn_acc = [0.0] * len(stages)
    g_nq_acc = [0.0] * len(stages)
    n_batches = 0

    for i0 in range(0, len(recs), batch_windows):
        sub = recs[i0 : i0 + batch_windows]
        pack = _clean_stage_pass_both(stack_q, stack_n, sub, pad_q, pad_n, stages)
        if lam is None:
            hf_q, hf_n = pack["solo_hf_q"], pack["solo_hf_n"]
        else:
            M = pack["x_n0"].shape[0]
            perm = torch.roll(torch.arange(M), shifts=max(1, M // 2)) if wrong_partner else None
            hf_q, hf_n, gs = lam.forward_coupled(
                stack_q, stack_n,
                pack["x_q0"], pack["solo_bands_q"][0], pack["past_q"], pack["wi_q"], pack["pi_q"],
                pack["x_n0"], pack["solo_bands_n"][0], pack["past_n"], pack["wi_n"], pack["pi_n"],
                coupled=coupled, solo_bands_q=pack["solo_bands_q"], solo_bands_n=pack["solo_bands_n"],
                perm=perm, use_checkpoint=False,
            )
            for s, gd in enumerate(gs):
                g_qn_acc[s] += gd["g_qn"]
                g_nq_acc[s] += gd["g_nq"]
            n_batches += 1

        lg_n = stack_n.head(hf_n).float()
        lg_q = stack_q.head(hf_q).float()
        nn_b = F.cross_entropy(lg_n, pack["n_tgts"], reduction="none").cpu()
        nq_b = F.cross_entropy(lg_q, pack["q_tgts"], ignore_index=-100, reduction="none").cpu()
        qv_b = (pack["q_tgts"].cpu() != -100)
        nats_n_l.append(nn_b)
        nats_q_l.append(nq_b)
        q_valid_l.append(qv_b)

    return {
        "nats_n": torch.cat(nats_n_l, 0),
        "nats_q": torch.cat(nats_q_l, 0),
        "q_valid": torch.cat(q_valid_l, 0),
        "gates_qn": [round(v / max(1, n_batches), 4) for v in g_qn_acc],
        "gates_nq": [round(v / max(1, n_batches), 4) for v in g_nq_acc],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Attack 1 Stage 2: Simultaneous Coupled Q ⇄ LaM ⇄ N on 30B Text")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/coupled_lam_30b")
    ap.add_argument("--gpu-q", type=int, default=0)
    ap.add_argument("--gpu-n", type=int, default=1)
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--batch-windows", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--val-every", type=int, default=90)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--d-proj", type=int, default=0, help="0 = pure geom_only (recommended, zero 21k-token overfitting)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_q = torch.device(f"cuda:{args.gpu_q}" if torch.cuda.is_available() else "cpu")
    dev_n = torch.device(f"cuda:{args.gpu_n}" if torch.cuda.is_available() else "cpu")
    stages = cl.STAGES_3

    md_dir = Path(cfg.out_dir) / "multidomain_v2_nq"
    plan = json.loads((md_dir / "plan.json").read_text())
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    train_texts = [json.loads(line)["text"] for line in train_jl.open()]
    vr_n = load_views(views_path(train_jl, "n"))

    fit_recs = _build_aligned_window_records(plan["splits"]["fit"], vr_n, train_texts, tok_q)
    val_recs = _build_aligned_window_records(plan["splits"]["val"], vr_n, train_texts, tok_q)
    seal_recs = _build_aligned_window_records(plan["splits"]["sealed_test"], vr_n, train_texts, tok_q)

    print(
        f"[coupled30b] Loading BOTH 30B models simultaneously (Qwen3 -> {dev_q}, Nemotron -> {dev_n})...",
        flush=True,
    )
    lm_q = load_quantized(cfg.models["q"], dev_q)
    stack_q = HFStack(lm_q)
    lm_n = load_quantized(cfg.models["n"], dev_n)
    stack_n = HFStack(lm_n)

    print("[coupled30b] Fitting 3-stage bidirectional WP4 warm-start ridges strictly on fit/val...", flush=True)
    ridge_packs, wp4_diag = _fit_stage_ridges(stack_q, stack_n, fit_recs, val_recs, pad_q, pad_n, stages, dev_n)

    torch.manual_seed(args.seed)
    lam_coupled = cl.CoupledStageLaM30B(stack_q.d_model, stack_n.d_model, stages, d_lat=64, n_heads=4, d_proj=args.d_proj).to(dev_n)
    lam_uncoupled = cl.CoupledStageLaM30B(stack_q.d_model, stack_n.d_model, stages, d_lat=64, n_heads=4, d_proj=args.d_proj).to(dev_n)
    for s, rp in enumerate(ridge_packs):
        for m in (lam_coupled, lam_uncoupled):
            m.set_stage_ridges(s, rp["W_qn"], rp["b_qn"], rp["W_nq"], rp["b_nq"], rp["q_rms"], rp["n_rms"])
    # Identical initial weights!
    lam_uncoupled.load_state_dict(lam_coupled.state_dict())
    n_params = sum(p.numel() for p in lam_coupled.parameters() if p.requires_grad)
    print(f"[coupled30b] Shared CoupledStageLaM30B trainable params = {n_params:,} (identical for coupled & uncoupled)", flush=True)

    # Validation tracker subset (100 domain-balanced windows = 600 positions)
    val_sub = []
    for d in md.DOMAINS_5:
        val_sub.extend([r for r in val_recs if r["domain"] == d][:20])
    solo_va = _eval_both_models(stack_q, stack_n, None, val_sub, pad_q, pad_n, stages)
    base_va_n = float(solo_va["nats_n"].mean())
    base_va_q = float(solo_va["nats_q"][solo_va["q_valid"]].mean())
    print(f"[coupled30b] Val-subset solo: N={base_va_n:.5f} nats | Q={base_va_q:.5f} nats (q_valid={int(solo_va['q_valid'].sum())}/{len(solo_va['q_valid'])})", flush=True)

    models = {"coupled": (lam_coupled, True), "uncoupled": (lam_uncoupled, False)}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.05) for k, (m, _) in models.items()}
    best_val = {k: 1e9 for k in models}
    best_sd = {k: {pk: pv.detach().cpu().clone() for pk, pv in m.state_dict().items()} for k, (m, _) in models.items()}

    win_by_dom = {d: [i for i, r in enumerate(fit_recs) if r["domain"] == d] for d in md.DOMAINS_5}
    gen = torch.Generator().manual_seed(args.seed + 2026)

    for step in range(1, args.steps + 1):
        b_recs = []
        for j in range(args.batch_windows):
            d = md.DOMAINS_5[(step * args.batch_windows + j) % len(md.DOMAINS_5)]
            pool = win_by_dom[d]
            b_recs.append(fit_recs[pool[int(torch.randint(0, len(pool), (1,), generator=gen))]])
        pack = _clean_stage_pass_both(stack_q, stack_n, b_recs, pad_q, pad_n, stages)
        M = pack["x_n0"].shape[0]
        use_wr = float(torch.rand(1, generator=gen)) < args.p_wrong
        perm = torch.roll(torch.arange(M), shifts=max(1, M // 2)) if use_wr else None

        prog = (step - 1) / max(1, args.steps)
        lr_cur = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        for k, (m, is_c) in models.items():
            for pg in opts[k].param_groups:
                pg["lr"] = lr_cur
            m.train()
            opts[k].zero_grad(set_to_none=True)
            hf_q, hf_n, _ = m.forward_coupled(
                stack_q, stack_n,
                pack["x_q0"], pack["solo_bands_q"][0], pack["past_q"], pack["wi_q"], pack["pi_q"],
                pack["x_n0"], pack["solo_bands_n"][0], pack["past_n"], pack["wi_n"], pack["pi_n"],
                coupled=is_c, solo_bands_q=pack["solo_bands_q"], solo_bands_n=pack["solo_bands_n"],
                perm=perm, use_checkpoint=True,
            )
            loss_n = F.cross_entropy(stack_n.head(hf_n).float(), pack["n_tgts"])
            if (pack["q_tgts"] != -100).any():
                loss_q = F.cross_entropy(stack_q.head(hf_q).float(), pack["q_tgts"], ignore_index=-100)
                loss = loss_n + loss_q.to(dev_n)
            else:
                loss = loss_n
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opts[k].step()

        if step % args.val_every == 0 or step == args.steps:
            parts = []
            for k, (m, is_c) in models.items():
                ev = _eval_both_models(stack_q, stack_n, m, val_sub, pad_q, pad_n, stages, coupled=is_c)
                vn = float(ev["nats_n"].mean())
                vq = float(ev["nats_q"][ev["q_valid"]].mean())
                tot = vn + vq
                if tot < best_val[k]:
                    best_val[k] = tot
                    best_sd[k] = {pk: pv.detach().cpu().clone() for pk, pv in m.state_dict().items()}
                parts.append(f"{k}: dN={vn-base_va_n:+.5f} dQ={vq-base_va_q:+.5f}")
            print(f"  step {step:3d}/{args.steps} ({time.time()-t0:.0f}s) | " + " | ".join(parts), flush=True)

    # Restore best checkpoints & evaluate on FULL untouched 5-domain `sealed_v2`!
    for k, (m, _) in models.items():
        m.load_state_dict({pk: pv.to(dev_n) for pk, pv in best_sd[k].items()})
        m.eval()

    print("\n[coupled30b] === EVALUATING ON FULL UNTOUCHED 5-DOMAIN `sealed_v2` (750 docs, 4,500 tokens) ===", flush=True)
    evals = {
        "Solo": _eval_both_models(stack_q, stack_n, None, seal_recs, pad_q, pad_n, stages),
        "Coupled_3Stage_SharedLaM": _eval_both_models(stack_q, stack_n, lam_coupled, seal_recs, pad_q, pad_n, stages, coupled=True),
        "Uncoupled_3Stage_SharedLaM": _eval_both_models(stack_q, stack_n, lam_uncoupled, seal_recs, pad_q, pad_n, stages, coupled=False),
        "Coupled_WrongPartner": _eval_both_models(stack_q, stack_n, lam_coupled, seal_recs, pad_q, pad_n, stages, coupled=True, wrong_partner=True),
    }

    seal_srcs = [r["source"] for r in seal_recs for _ in r["n_pos"]]
    seal_doms = [r["domain"] for r in seal_recs for _ in r["n_pos"]]
    qv_mask = evals["Solo"]["q_valid"]
    q_srcs = [s for s, v in zip(seal_srcs, qv_mask.tolist()) if v]
    q_doms = [d for d, v in zip(seal_doms, qv_mask.tolist()) if v]

    def _boot_side(a: torch.Tensor, b: torch.Tensor, srcs: list[str], doms: list[str]) -> dict:
        out = {"pooled": probe.seed_doc_bootstrap(a.unsqueeze(0), b.unsqueeze(0), srcs)}
        for d in md.DOMAINS_5:
            ix = [i for i, x in enumerate(doms) if x == d]
            out[d] = probe.seed_doc_bootstrap(a[ix].unsqueeze(0), b[ix].unsqueeze(0), [srcs[i] for i in ix])
        return out

    contrasts = {
        "N_Coupled_vs_Solo": _boot_side(evals["Coupled_3Stage_SharedLaM"]["nats_n"], evals["Solo"]["nats_n"], seal_srcs, seal_doms),
        "N_Uncoupled_vs_Solo": _boot_side(evals["Uncoupled_3Stage_SharedLaM"]["nats_n"], evals["Solo"]["nats_n"], seal_srcs, seal_doms),
        "N_Coupled_vs_Uncoupled": _boot_side(evals["Coupled_3Stage_SharedLaM"]["nats_n"], evals["Uncoupled_3Stage_SharedLaM"]["nats_n"], seal_srcs, seal_doms),
        "N_Coupled_vs_WrongPartner": _boot_side(evals["Coupled_3Stage_SharedLaM"]["nats_n"], evals["Coupled_WrongPartner"]["nats_n"], seal_srcs, seal_doms),
        "Q_Coupled_vs_Solo": _boot_side(evals["Coupled_3Stage_SharedLaM"]["nats_q"][qv_mask], evals["Solo"]["nats_q"][qv_mask], q_srcs, q_doms),
        "Q_Uncoupled_vs_Solo": _boot_side(evals["Uncoupled_3Stage_SharedLaM"]["nats_q"][qv_mask], evals["Solo"]["nats_q"][qv_mask], q_srcs, q_doms),
        "Q_Coupled_vs_Uncoupled": _boot_side(evals["Coupled_3Stage_SharedLaM"]["nats_q"][qv_mask], evals["Uncoupled_3Stage_SharedLaM"]["nats_q"][qv_mask], q_srcs, q_doms),
        "Q_Coupled_vs_WrongPartner": _boot_side(evals["Coupled_3Stage_SharedLaM"]["nats_q"][qv_mask], evals["Coupled_WrongPartner"]["nats_q"][qv_mask], q_srcs, q_doms),
    }

    for ck, cd in contrasts.items():
        p = cd["pooled"]
        sig = "*" if p["hi"] < 0 else (" (worse*)" if p["lo"] > 0 else "")
        print(
            f"  {ck:28s} | pooled={p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]{sig} | "
            f"zh={cd['zh']['diff']:+.5f} maths={cd['maths']['diff']:+.5f} code={cd['code']['diff']:+.5f} de={cd['de']['diff']:+.5f} en={cd['en']['diff']:+.5f}",
            flush=True,
        )

    summary = {
        "args": vars(args),
        "stages": stages,
        "trainable_params": n_params,
        "elapsed_s": round(time.time() - t0, 1),
        "wp4_diag": wp4_diag,
        "gates_sealed": {k: {"qn": v["gates_qn"], "nq": v["gates_nq"]} for k, v in evals.items() if k != "Solo"},
        "mean_nats_sealed": {
            k: {
                "N": round(float(v["nats_n"].mean()), 5),
                "Q_valid": round(float(v["nats_q"][qv_mask].mean()), 5),
            }
            for k, v in evals.items()
        },
        "contrasts": contrasts,
    }
    out_p = out_dir / "coupled_lam_30b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    torch.save({
        "stages": stages,
        "d_q": stack_q.d_model,
        "d_n": stack_n.d_model,
        "d_lat": 64,
        "n_heads": 4,
        "d_proj": args.d_proj,
        "coupled_sd": best_sd["coupled"],
        "uncoupled_sd": best_sd["uncoupled"],
        "evals_nats": {k: {"nats_n": v["nats_n"], "nats_q": v["nats_q"], "q_valid": v["q_valid"]} for k, v in evals.items()},
    }, out_dir / "coupled_lam_30b_ckpt.pt")
    print(f"\n[coupled30b] Saved {out_p} & coupled_lam_30b_ckpt.pt in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
