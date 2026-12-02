"""Multi-Token Persistent-State Training & Drift Evaluation for 30B `LatentDecisionTransformer` (Q -> N).

Closes the single-position-training vs multi-token-persistent-generation OOD gap flagged in Round-5/6
audits (CLAUDE.md Rules 7 & 8):
  - Uses the exact float64-audited Rule-7 `closed_ends` alignment (`blammoe/pilot/data.py`) to map
    every consecutive Nemotron token `t` in a `L_span`-token span (`t_0 .. t_0 + L_span - 1`) to the
    latest causally closed Qwen3 token `q_idx(t)` (`qv.closed[q] <= reader_ends(nv.offsets)[t]`).
  - Phase 1 extracts Qwen3's routed-only `moe_cum` features + causal confidence once per window and
    caches them (`multitoken_persist_q_cache.pt`).
  - Phase 2 injects `LatentDecisionTransformer` (`XXS`, 28.8k `geom_only=True`) PERSISTENTLY at ALL
    `L_span` consecutive positions simultaneously inside frozen Nemotron-3-Nano-30B (backpropagating
    through Nemotron's Mamba2 SSM scans, full-attention KV caches, and 23 MoE blocks via gradient
    checkpointing) with cross-domain wrong-donor exposure (`p_wrong=0.20`).
  - Evaluates on 150 held-out `sealed_v2` 24-token persistent spans (`3,600` consecutive tokens,
    source-cluster bootstrap 95% CIs, per-offset curve `t=0..23`):
      * `Solo_Base`: frozen Nemotron alone
      * `SinglePos_XXS` / `SinglePos_L_geom`: existing single-position-trained checkpoints evaluated
        persistently across all 24 consecutive tokens (measures OOD drift vs offset `t`!)
      * `Persist_XXS_FT`: `XXS` fine-tuned persistently across 24 consecutive tokens
      * `Persist_XXS_Scratch`: `XXS` trained from scratch persistently across 24 consecutive tokens
      * `Persist_Const`: capacity-matched constant-donor persistent control

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_multitoken_persist.py configs/pilot_qn.yaml --seeds 0,1,2 --steps 350
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_translator as lt, multidomain as md, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id, reader_ends
from scripts.pilot_latent_dt_scale import TIER_SPECS
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)


def build_rule7_span_records(
    wins: Sequence[dict],
    vr: Sequence,
    vd: Sequence,
    *,
    span_len: int = 24,
    skip_chars: int = 64,
    max_per_dom: int = 50,
    max_seq_len: int = 180,
) -> list[dict]:
    """Select balanced per-domain windows with a consecutive `span_len`-token Nemotron span after
    `skip_chars` and compute the exact Rule-7 causally closed donor token index `q_idx[t]` for every
    token in the span (`qv.closed[q] <= reader_ends(nv.offsets)[t]`, or -1 if none closed yet)."""
    by_dom: dict[str, list[dict]] = {d: [] for d in md.DOMAINS_5}
    for r in wins:
        dom = r["domain"]
        if dom not in by_dom or len(by_dom[dom]) >= max_per_dom:
            continue
        wi = int(r["window"])
        nv, qv = vr[wi], vd[wi]
        n_ends = reader_ends(nv.offsets)
        # Find first token position t0 where n_ends[t0] >= skip_chars and at least 1 closed Q token exists
        t0 = None
        for t in range(1, len(nv.ids) - span_len - 1):
            if n_ends[t] >= skip_chars:
                t0 = t
                break
        if t0 is None:
            continue
        t_end = t0 + span_len  # input positions t0..t_end-1 predict targets t0+1..t_end
        if t_end + 1 > max_seq_len:
            continue
        q_closed = qv.closed
        q_idx: list[int] = []
        q_ptr = -1
        for t in range(t0, t_end):
            ne = n_ends[t]
            while q_ptr + 1 < len(q_closed) and q_closed[q_ptr + 1] <= ne:
                q_ptr += 1
            if q_ptr >= 0 and q_closed[q_ptr] > ne:
                raise AssertionError(f"Rule-7 violation: q_closed[{q_ptr}]={q_closed[q_ptr]} > reader_end={ne}")
            q_idx.append(q_ptr)
        max_q = max(q_idx)
        if max_q < 2:
            continue
        by_dom[dom].append({
            "window": wi,
            "domain": dom,
            "source": r["source"],
            "n_ids": list(nv.ids[: t_end]),            # inputs 0..t_end-1 (len = t_end)
            "n_tgts": list(nv.ids[t0 + 1 : t_end + 1]),  # targets for positions t0..t_end-1 (len = span_len)
            "t0": t0,
            "span_len": span_len,
            "q_ids": list(qv.ids[: max_q + 1]),
            "q_idx": q_idx,                            # len = span_len, values in [-1, max_q]
        })
    # Interleave across domains for balanced ordering
    out: list[dict] = []
    max_n = max(len(v) for v in by_dom.values())
    for i in range(max_n):
        for dom in md.DOMAINS_5:
            if i < len(by_dom[dom]):
                out.append(by_dom[dom][i])
    return out


@torch.no_grad()
def extract_qwen_span_features(
    stack_q: HFStack,
    recs: Sequence[dict],
    d_layers: Sequence[int],
    pad_q: int,
    *,
    batch_size: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run frozen Qwen3 once per window and gather routed-only `moe_cum` `[N, L, K, D_d]`,
    causal `conf` `[N, L, 3]`, and boolean `valid_q` `[N, L]` (True where q_idx >= 0)."""
    dev = next(stack_q.lm.parameters()).device
    d_layers = list(d_layers)
    layer_set = set(d_layers)
    N = len(recs)
    L = recs[0]["span_len"]
    K = len(d_layers)
    Dd = stack_q.d_model

    H_out = torch.zeros(N, L, K, Dd, dtype=torch.bfloat16)
    C_out = torch.zeros(N, L, 3, dtype=torch.float32)
    V_out = torch.zeros(N, L, dtype=torch.bool)

    last_moe: dict[int, torch.Tensor] = {}
    hooks = []
    for li, moe in stack_q.moe.items():
        def _mk(layer_i, moe_mod):
            def _hk(_m, inp, out):
                routed = out
                if moe_mod.shared is not None:
                    routed = routed - moe_mod.shared(inp[0])
                last_moe[layer_i] = routed.detach()
            return _hk
        hooks.append(moe.register_forward_hook(_mk(li, moe)))

    try:
        for i0 in range(0, N, batch_size):
            batch = recs[i0 : i0 + batch_size]
            B = len(batch)
            T = max(len(r["q_ids"]) for r in batch)
            x = torch.full((B, T), pad_q, dtype=torch.long, device=dev)
            valid = torch.zeros((B, T), dtype=torch.bool, device=dev)
            for bi, r in enumerate(batch):
                tl = len(r["q_ids"])
                x[bi, :tl] = torch.tensor(r["q_ids"], dtype=torch.long, device=dev)
                valid[bi, :tl] = True
            h, ctx = stack_q.start(x, valid)
            cum = torch.zeros((B, T, Dd), dtype=torch.float32, device=dev)
            cap: dict[int, torch.Tensor] = {}
            for li in range(stack_q.n_blocks):
                h = stack_q.block(li, h, ctx)
                if li in last_moe:
                    cum = cum + last_moe.pop(li).float()
                if li in layer_set:
                    cap[li] = cum.to(torch.bfloat16)
            # Gather at q_idx per record
            for bi, r in enumerate(batch):
                qi = r["q_idx"]
                for s_i, qp in enumerate(qi):
                    if qp >= 0:
                        V_out[i0 + bi, s_i] = True
                        for ki, dl in enumerate(d_layers):
                            H_out[i0 + bi, s_i, ki] = cap[dl][bi, qp].cpu()
                # Causal confidence ONLY at unique valid q positions
                uniq_q = sorted({qp for qp in qi if qp >= 0})
                if uniq_q:
                    qt = torch.tensor(uniq_q, dtype=torch.long, device=dev)
                    logits = stack_q.head(h[bi, qt]).float()
                    log_p = F.log_softmax(logits, dim=-1)
                    p = log_p.exp()
                    ent = -(p * log_p).sum(dim=-1) / LN2
                    top2 = torch.topk(p, k=2, dim=-1).values
                    conf_u = torch.stack([ent, top2[:, 0], top2[:, 0] - top2[:, 1]], dim=-1).cpu()
                    qmap = {qp: conf_u[j] for j, qp in enumerate(uniq_q)}
                    for s_i, qp in enumerate(qi):
                        if qp >= 0:
                            C_out[i0 + bi, s_i] = qmap[qp]
            del x, valid, h, ctx, cum, cap
    finally:
        for hk in hooks:
            hk.remove()
    return H_out, C_out, V_out


def forward_persistent_span(
    stack_n: HFStack,
    tr: lt.LatentDecisionTransformer | None,
    recs: Sequence[dict],
    H_n: torch.Tensor | None,   # [B, L, K, D_d] on dev
    H_r: torch.Tensor | None,   # [B, L, K, D_d] on dev
    C_n: torch.Tensor | None,   # [B, L, 3] on dev
    pad_n: int,
    *,
    use_checkpoint: bool = True,
) -> tuple[torch.Tensor, float]:
    """Run frozen Nemotron on `recs` injecting `tr` PERSISTENTLY at ALL `L` consecutive span
    positions simultaneously so Mamba2 SSM states and full-attention KV caches propagate every
    earlier injection into every later token in the span. Returns `(logits [B*L, V], mean_gate)`."""
    dev = next(stack_n.lm.parameters()).device
    B = len(recs)
    L = recs[0]["span_len"]
    T = max(len(r["n_ids"]) for r in recs)
    x = torch.full((B, T), pad_n, dtype=torch.long, device=dev)
    valid = torch.zeros((B, T), dtype=torch.bool, device=dev)
    span_b_l, span_p_l = [], []
    for bi, r in enumerate(recs):
        tl = len(r["n_ids"])
        x[bi, :tl] = torch.tensor(r["n_ids"], dtype=torch.long, device=dev)
        valid[bi, :tl] = True
        t0 = r["t0"]
        for s_i in range(L):
            span_b_l.append(bi)
            span_p_l.append(t0 + s_i)
    span_b = torch.tensor(span_b_l, dtype=torch.long, device=dev)
    span_p = torch.tensor(span_p_l, dtype=torch.long, device=dev)

    min_l = tr.layers[0] if tr is not None else stack_n.n_blocks
    with torch.no_grad():
        h, ctx = stack_n.start(x, valid)
        for li in range(min(min_l, stack_n.n_blocks)):
            h = stack_n.block(li, h, ctx)

    if tr is None:
        with torch.no_grad():
            for li in range(min_l, stack_n.n_blocks):
                h = stack_n.block(li, h, ctx)
            logits = stack_n.head(h[span_b, span_p]).float()
        return logits, 0.0

    # Flatten [B, L, ...] -> [B*L, ...]
    state = tr.begin_pass(
        H_n.reshape(B * L, H_n.shape[2], H_n.shape[3]),
        None if C_n is None else C_n.reshape(B * L, C_n.shape[2]),
        h_donor_raw=None if H_r is None else H_r.reshape(B * L, H_r.shape[2], H_r.shape[3]),
    )
    h = h.detach()
    if torch.is_grad_enabled():
        h.requires_grad_(True)
    gate_sum, gate_n = 0.0, 0

    for li in range(min_l, stack_n.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return stack_n.block(_li, h_in, ctx)
            h = checkpoint(_blk, h, use_reentrant=False)
        else:
            h = stack_n.block(li, h, ctx)
        if tr.is_layer_active(li):
            h_sel = h[span_b, span_p]
            h_new, g = tr.step_layer(li, h_sel, state)
            gate_sum += float(g.detach().mean().item())
            gate_n += 1
            upd = torch.zeros_like(h)
            upd[span_b, span_p] = h_new.to(h.dtype) - h_sel
            h = h + upd

    logits = stack_n.head(h[span_b, span_p]).float()
    return logits, gate_sum / max(1, gate_n)


@torch.no_grad()
def eval_persistent_spans(
    stack_n: HFStack,
    tr: lt.LatentDecisionTransformer | None,
    recs: Sequence[dict],
    H_n: torch.Tensor | None,
    H_r: torch.Tensor | None,
    C_n: torch.Tensor | None,
    pad_n: int,
    *,
    batch_size: int = 6,
) -> tuple[torch.Tensor, float]:
    """Evaluate exact per-token NLL `[N, L]` (nats) under multi-token persistent injection."""
    dev = next(stack_n.lm.parameters()).device
    N = len(recs)
    L = recs[0]["span_len"]
    nats = torch.zeros(N, L, dtype=torch.float32)
    g_sum, n_b = 0.0, 0
    for i0 in range(0, N, batch_size):
        sub = recs[i0 : i0 + batch_size]
        B = len(sub)
        sl = slice(i0, i0 + B)
        logits, mg = forward_persistent_span(
            stack_n, tr, sub,
            None if H_n is None else H_n[sl].to(dev),
            None if H_r is None else H_r[sl].to(dev),
            None if C_n is None else C_n[sl].to(dev),
            pad_n, use_checkpoint=False,
        )
        tgts = torch.tensor([t for r in sub for t in r["n_tgts"]], dtype=torch.long, device=dev)
        loss_vec = F.cross_entropy(logits, tgts, reduction="none").reshape(B, L).cpu()
        nats[sl] = loss_vec
        g_sum += mg * B
        n_b += B
    return nats, g_sum / max(1, n_b)


def main() -> int:
    ap = argparse.ArgumentParser(description="Multi-Token Persistent-State Training for 30B LatentDecisionTransformer")
    ap.add_argument("config")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=350)
    ap.add_argument("--val-every", type=int, default=70)
    ap.add_argument("--batch-windows", type=int, default=4)
    ap.add_argument("--span-len", type=int, default=24)
    ap.add_argument("--fit-per-dom", type=int, default=50)
    ap.add_argument("--val-per-dom", type=int, default=15)
    ap.add_argument("--seal-per-dom", type=int, default=30)
    ap.add_argument("--lr-ft", type=float, default=3e-4)
    ap.add_argument("--lr-scratch", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--p-wrong", type=float, default=0.20)
    ap.add_argument("--tag", default="v2")
    args = ap.parse_args()

    t0 = time.time()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / f"multidomain_{args.tag}_nq"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plan = json.loads((out_dir / "plan.json").read_text())
    base_ckpt = torch.load(out_dir / "latent_dt_all_seeds_ckpt.pt", map_location="cpu", weights_only=False)
    geom_ckpt = torch.load(out_dir / "latent_dt_scale_geom3s_ckpt.pt", map_location="cpu", weights_only=False)
    r_layers = list(base_ckpt["reader_layers"])
    d_layers = list(base_ckpt["donor_layers"])
    d_reader, d_donor, K = int(base_ckpt["d_reader"]), int(base_ckpt["d_donor"]), int(base_ckpt["n_slots"])
    h_mu, h_rms = base_ckpt["h_mu"], base_ckpt["h_rms"]
    conf_mu, conf_sd = base_ckpt["conf_mu"], base_ckpt["conf_sd"]
    H_const_n1, H_const_r1, C_const_1 = base_ckpt["H_const_n1"], base_ckpt["H_const_r1"], base_ckpt["C_const_1"]

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, "n"))
    vd = load_views(views_path(train_jl, "q"))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    pad_n, pad_q = pad_id(tok_n), pad_id(tok_q)

    recs = {
        "fit": build_rule7_span_records(plan["splits"]["fit"], vr, vd, span_len=args.span_len, max_per_dom=args.fit_per_dom),
        "val": build_rule7_span_records(plan["splits"]["val"], vr, vd, span_len=args.span_len, max_per_dom=args.val_per_dom),
        "seal": build_rule7_span_records(plan["splits"]["sealed_test"], vr, vd, span_len=args.span_len, max_per_dom=args.seal_per_dom),
    }
    del vr, vd
    print(f"[persist] Spans (L={args.span_len}): fit={len(recs['fit'])} ({len(recs['fit'])*args.span_len} tok), "
          f"val={len(recs['val'])} ({len(recs['val'])*args.span_len} tok), "
          f"seal={len(recs['seal'])} ({len(recs['seal'])*args.span_len} tok)", flush=True)

    # Phase 1: Extract or load Rule-7 Qwen3 donor features for every span position
    cache_p = out_dir / f"multitoken_persist_q_cache_L{args.span_len}.pt"
    if cache_p.exists():
        qc = torch.load(cache_p, map_location="cpu", weights_only=False)
        print(f"[persist] Loaded cached Qwen3 span features from {cache_p}", flush=True)
    else:
        print(f"[persist] Loading frozen Qwen3-30B on {dev} for Rule-7 span extraction...", flush=True)
        lm_q = load_quantized(cfg.models["q"], dev).eval()
        stack_q = HFStack(lm_q)
        qc = {}
        for sp in ("fit", "val", "seal"):
            ts = time.time()
            Hr, Cr, Vr = extract_qwen_span_features(stack_q, recs[sp], d_layers, pad_q, batch_size=8)
            qc[sp] = {"H_raw": Hr, "C_raw": Cr, "valid": Vr}
            print(f"  extracted {sp}: shape={tuple(Hr.shape)} valid_frac={Vr.float().mean():.4f} ({time.time()-ts:.1f}s)", flush=True)
        torch.save(qc, cache_p)
        del lm_q, stack_q
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Standardize using exact fit-split stats from base_ckpt; fill invalid prefix positions with const donor
    H_n, H_r, C_n = {}, {}, {}
    H_cn, H_cr, C_c = {}, {}, {}
    for sp in ("fit", "val", "seal"):
        hr = qc[sp]["H_raw"]
        cr = qc[sp]["C_raw"]
        vv = qc[sp]["valid"]
        hn = ((hr.float() - h_mu[:, None]) / h_rms[:, None]).to(torch.bfloat16)
        cn = ((cr - conf_mu[:, None]) / conf_sd[:, None]).to(torch.float32)
        N_sp, L_sp = hr.shape[0], hr.shape[1]
        hcn = H_const_n1.unsqueeze(1).expand(N_sp, L_sp, -1, -1).contiguous()
        hcr = H_const_r1.unsqueeze(1).expand(N_sp, L_sp, -1, -1).contiguous()
        cc = C_const_1.unsqueeze(1).expand(N_sp, L_sp, -1).contiguous()
        if not vv.all():
            m = ~vv
            hn[m] = hcn[m]
            hr = hr.clone()
            hr[m] = hcr[m]
            cn[m] = cc[m]
        H_n[sp], H_r[sp], C_n[sp] = hn, hr, cn
        H_cn[sp], H_cr[sp], C_c[sp] = hcn, hcr, cc
    del qc

    # Build sealed wrong-donor (cross-source disjoint-pair partner via probe.pair_partner) and fit-only domain means
    dom_fit_idx = {d: [i for i, r in enumerate(recs["fit"]) if r["domain"] == d] for d in md.DOMAINS_5}
    dom_hn_mu = {d: H_n["fit"][ix].float().mean(dim=(0, 1), keepdim=True).to(torch.bfloat16) for d, ix in dom_fit_idx.items()}
    dom_hr_mu = {d: H_r["fit"][ix].float().mean(dim=(0, 1), keepdim=True).to(torch.bfloat16) for d, ix in dom_fit_idx.items()}
    dom_c_mu = {d: C_n["fit"][ix].mean(dim=(0, 1), keepdim=True) for d, ix in dom_fit_idx.items()}
    H_seal_dmn = torch.cat([dom_hn_mu[r["domain"]].expand(1, args.span_len, -1, -1) for r in recs["seal"]], dim=0)
    H_seal_dmr = torch.cat([dom_hr_mu[r["domain"]].expand(1, args.span_len, -1, -1) for r in recs["seal"]], dim=0)
    C_seal_dm = torch.cat([dom_c_mu[r["domain"]].expand(1, args.span_len, -1) for r in recs["seal"]], dim=0)

    seal_w = [r["window"] for r in recs["seal"]]
    seal_src_map = {r["window"]: r["source"] for r in recs["seal"]}
    seal_wr_idx, seal_wr_cluster = probe.pair_partner(seal_w, seal_src_map, seed=17)
    seal_wt = torch.tensor(seal_wr_idx, dtype=torch.long)
    H_seal_wrn = H_n["seal"][seal_wt].contiguous()
    H_seal_wrr = H_r["seal"][seal_wt].contiguous()
    C_seal_wr = C_n["seal"][seal_wt].contiguous()

    # Load frozen Nemotron-3-Nano-30B + WP4 moe_cum ridges
    print(f"[persist] Loading frozen Nemotron-30B + ridges on {dev}...", flush=True)
    rg = torch.load(out_dir / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
    W_eff = {l: rg["W_eff"][l].to(torch.bfloat16) for l in r_layers}
    b_eff = {l: rg["b_eff"][l].to(torch.bfloat16) for l in r_layers}
    del rg
    lm_n = load_quantized(cfg.models["n"], dev).eval()
    stack_n = HFStack(lm_n)

    base_nats, _ = eval_persistent_spans(stack_n, None, recs["seal"], None, None, None, pad_n)
    val_base_nats, _ = eval_persistent_spans(stack_n, None, recs["val"], None, None, None, pad_n)
    base_bpt = float(base_nats.mean() / LN2)
    val_base_bpt = float(val_base_nats.mean() / LN2)
    print(f"[persist] Solo base persistent span CE: val={val_base_bpt:.4f} | seal={base_bpt:.4f} b/t", flush=True)

    def _make_tr(tier: str, sd: int, init_sd: dict | None = None) -> lt.LatentDecisionTransformer:
        sp = TIER_SPECS[tier]
        torch.manual_seed(sd + 500)
        m = lt.LatentDecisionTransformer(
            r_layers, d_reader, d_donor, K, W_eff, b_eff,
            d_lat=sp["d_lat"], n_heads=sp["n_heads"], n_enc=sp["n_enc"], n_dec=sp["n_dec"],
            d_ff=sp["d_ff"], d_recv_proj=sp["d_recv_proj"], conf_dim=3,
            dropout=0.15, null_bias_init=2.2, reset_vertical=sp["reset_vertical"], geom_only=sp["geom_only"],
        )
        if init_sd is not None:
            missing, unexpected = m.load_state_dict(init_sd, strict=False)
            assert not unexpected and all(k.startswith(("W_", "b_")) for k in missing)
        else:
            # Copy xrms buffers from geom_ckpt seed 0 XXS so scale is identical
            xrms_sd = {k: v for k, v in geom_ckpt["ckpts_by_seed"]["0"]["XXS"].items() if k.startswith("xrms_")}
            m.load_state_dict(xrms_sd, strict=False)
        return m.to(dev)

    # Precompute cross-domain wrong-donor window pool for fit
    other_dom_fit = {
        d: [i for i, r in enumerate(recs["fit"]) if r["domain"] != d] for d in md.DOMAINS_5
    }

    arms_eval = [
        "SinglePos_XXS_real", "SinglePos_XXS_dm", "SinglePos_XXS_wr",
        "SinglePos_L_geom_real", "SinglePos_L_geom_wr",
        "Persist_XXS_FT_real", "Persist_XXS_FT_dm", "Persist_XXS_FT_wr",
        "Persist_XXS_Scratch_real", "Persist_XXS_Scratch_dm", "Persist_XXS_Scratch_wr",
        "Persist_Const",
    ]
    seal_nats: dict[str, list[torch.Tensor]] = {"base": []} | {a: [] for a in arms_eval}
    gates_by_seed: dict[str, dict] = {}
    ckpts_by_seed: dict[str, dict] = {}
    train_logs: dict[str, dict] = {}

    def _train_arm(
        name: str,
        tr: lt.LatentDecisionTransformer,
        *,
        is_const: bool,
        lr: float,
        sd: int,
    ) -> dict:
        opt = torch.optim.AdamW([p for p in tr.parameters() if p.requires_grad], lr=lr, weight_decay=args.weight_decay)
        gen = torch.Generator().manual_seed(sd + 7777)
        gen_wr = torch.Generator().manual_seed(sd + 8888)
        best_val = 1e9
        best_step = 0
        best_state = {k: v.detach().cpu().clone() for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
        hist = []

        def _val(step_n: int):
            nonlocal best_val, best_step, best_state
            tr.eval()
            vn, vg = eval_persistent_spans(
                stack_n, tr, recs["val"],
                H_cn["val"] if is_const else H_n["val"],
                H_cr["val"] if is_const else H_r["val"],
                C_c["val"] if is_const else C_n["val"],
                pad_n,
            )
            vb = float(vn.mean() / LN2)
            hist.append({"step": step_n, "val_bpt": round(vb, 5), "diff": round(vb - val_base_bpt, 5), "gate": round(vg, 4)})
            if vb < best_val:
                best_val = vb
                best_step = step_n
                best_state = {k: v.detach().cpu().clone() for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
            print(f"    [{name} s{sd}] step {step_n:3d}/{args.steps} | val_diff={vb - val_base_bpt:+.5f} (g={vg:.3f})", flush=True)

        _val(0)
        for step in range(1, args.steps + 1):
            tr.train()
            pick = []
            for wi in range(args.batch_windows):
                d = md.DOMAINS_5[(step * args.batch_windows + wi) % len(md.DOMAINS_5)]
                pool = dom_fit_idx[d]
                pick.append(pool[int(torch.randint(0, len(pool), (1,), generator=gen).item())])
            sub = [recs["fit"][i] for i in pick]
            idx_t = torch.tensor(pick, dtype=torch.long)
            if not is_const and args.p_wrong > 0:
                u = torch.rand(len(pick), generator=gen_wr)
                for bi in range(len(pick)):
                    if float(u[bi]) < args.p_wrong:
                        op = other_dom_fit[recs["fit"][pick[bi]]["domain"]]
                        idx_t[bi] = op[int(torch.randint(0, len(op), (1,), generator=gen_wr).item())]
            hb = (H_cn["fit"] if is_const else H_n["fit"])[idx_t].to(dev)
            hrb = (H_cr["fit"] if is_const else H_r["fit"])[idx_t].to(dev)
            cb = (C_c["fit"] if is_const else C_n["fit"])[idx_t].to(dev)
            tgts = torch.tensor([t for r in sub for t in r["n_tgts"]], dtype=torch.long, device=dev)

            opt.zero_grad(set_to_none=True)
            logits, _ = forward_persistent_span(stack_n, tr, sub, hb, hrb, cb, pad_n, use_checkpoint=True)
            loss = F.cross_entropy(logits, tgts)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0)
            opt.step()
            del logits, loss, hb, hrb, cb, tgts
            if step % args.val_every == 0 or step == args.steps:
                _val(step)

        tr.load_state_dict(best_state, strict=False)
        tr.eval()
        return {"best_step": best_step, "best_val_diff": round(best_val - val_base_bpt, 5), "hist": hist, "state": best_state}

    for sd in seeds:
        ts = time.time()
        print(f"\n[persist] === SEED {sd} ===", flush=True)
        tr_sp_xxs = _make_tr("XXS", sd, init_sd=geom_ckpt["ckpts_by_seed"][str(sd)]["XXS"]).eval()
        tr_sp_lg = _make_tr("L_geom", sd, init_sd=geom_ckpt["ckpts_by_seed"][str(sd)]["L_geom"]).eval()
        tr_ft = _make_tr("XXS", sd, init_sd=geom_ckpt["ckpts_by_seed"][str(sd)]["XXS"])
        tr_sc = _make_tr("XXS", sd, init_sd=None)
        tr_cn = _make_tr("XXS", sd, init_sd=None)

        log_ft = _train_arm("Persist_XXS_FT", tr_ft, is_const=False, lr=args.lr_ft, sd=sd)
        log_sc = _train_arm("Persist_XXS_Scratch", tr_sc, is_const=False, lr=args.lr_scratch, sd=sd)
        log_cn = _train_arm("Persist_Const", tr_cn, is_const=True, lr=args.lr_scratch, sd=sd)
        train_logs[str(sd)] = {
            "Persist_XXS_FT": {k: v for k, v in log_ft.items() if k != "state"},
            "Persist_XXS_Scratch": {k: v for k, v in log_sc.items() if k != "state"},
            "Persist_Const": {k: v for k, v in log_cn.items() if k != "state"},
        }
        ckpts_by_seed[str(sd)] = {
            "Persist_XXS_FT": log_ft["state"],
            "Persist_XXS_Scratch": log_sc["state"],
            "Persist_Const": log_cn["state"],
        }

        eval_plan = [
            ("SinglePos_XXS_real", tr_sp_xxs, H_n["seal"], H_r["seal"], C_n["seal"]),
            ("SinglePos_XXS_dm", tr_sp_xxs, H_seal_dmn, H_seal_dmr, C_seal_dm),
            ("SinglePos_XXS_wr", tr_sp_xxs, H_seal_wrn, H_seal_wrr, C_seal_wr),
            ("SinglePos_L_geom_real", tr_sp_lg, H_n["seal"], H_r["seal"], C_n["seal"]),
            ("SinglePos_L_geom_wr", tr_sp_lg, H_seal_wrn, H_seal_wrr, C_seal_wr),
            ("Persist_XXS_FT_real", tr_ft, H_n["seal"], H_r["seal"], C_n["seal"]),
            ("Persist_XXS_FT_dm", tr_ft, H_seal_dmn, H_seal_dmr, C_seal_dm),
            ("Persist_XXS_FT_wr", tr_ft, H_seal_wrn, H_seal_wrr, C_seal_wr),
            ("Persist_XXS_Scratch_real", tr_sc, H_n["seal"], H_r["seal"], C_n["seal"]),
            ("Persist_XXS_Scratch_dm", tr_sc, H_seal_dmn, H_seal_dmr, C_seal_dm),
            ("Persist_XXS_Scratch_wr", tr_sc, H_seal_wrn, H_seal_wrr, C_seal_wr),
            ("Persist_Const", tr_cn, H_cn["seal"], H_cr["seal"], C_c["seal"]),
        ]
        seal_nats["base"].append(base_nats)
        g_sd = {}
        for aname, mod, hn, hr, cn in eval_plan:
            nt_a, mg = eval_persistent_spans(stack_n, mod, recs["seal"], hn, hr, cn, pad_n)
            seal_nats[aname].append(nt_a)
            g_sd[aname] = round(mg, 4)
        gates_by_seed[str(sd)] = g_sd
        print(f"[persist seed {sd} | {time.time()-ts:.1f}s] sealed persistent span (L={args.span_len}, base={base_bpt:.4f}):", flush=True)
        for aname in ("SinglePos_XXS_real", "SinglePos_L_geom_real", "Persist_XXS_FT_real", "Persist_XXS_Scratch_real", "Persist_Const"):
            db = float(seal_nats[aname][-1].mean() / LN2) - base_bpt
            wr_k = aname.replace("_real", "_wr")
            dw = (float(seal_nats[wr_k][-1].mean() / LN2) - base_bpt) if wr_k in seal_nats and wr_k != aname else float("nan")
            print(f"  {aname:26s}: real-base={db:+.5f} | wr-base={dw:+.5f} | g={g_sd[aname]:.3f}", flush=True)
        del tr_sp_xxs, tr_sp_lg, tr_ft, tr_sc, tr_cn
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate 3-seed source-cluster bootstrap CIs (flatten [S, N, L] -> [S, N*L] with repeated clusters!)
    # Wrong-donor contrasts depend on BOTH receiver source and partner source, so use paired clusters.
    seal_srcs_flat = [r["source"] for r in recs["seal"] for _ in range(args.span_len)]
    seal_wr_cluster_flat = [c for c in seal_wr_cluster for _ in range(args.span_len)]
    nats_t = {k: torch.stack(v, dim=0) for k, v in seal_nats.items()}  # [S, N, L]
    nats_flat = {k: v.reshape(v.shape[0], -1) for k, v in nats_t.items()}

    def _ci(a: str, b: str) -> dict:
        clusters = seal_wr_cluster_flat if ("_wr" in a or "_wr" in b) else seal_srcs_flat
        return probe.seed_doc_bootstrap(nats_flat[a], nats_flat[b], clusters)

    contrasts = {
        "SinglePos_XXS_vs_base": _ci("SinglePos_XXS_real", "base"),
        "SinglePos_XXS_wr_vs_base": _ci("SinglePos_XXS_wr", "base"),
        "SinglePos_L_geom_vs_base": _ci("SinglePos_L_geom_real", "base"),
        "SinglePos_L_geom_wr_vs_base": _ci("SinglePos_L_geom_wr", "base"),
        "Persist_XXS_FT_vs_base": _ci("Persist_XXS_FT_real", "base"),
        "Persist_XXS_FT_vs_dm": _ci("Persist_XXS_FT_real", "Persist_XXS_FT_dm"),
        "Persist_XXS_FT_vs_wr": _ci("Persist_XXS_FT_real", "Persist_XXS_FT_wr"),
        "Persist_XXS_FT_wr_vs_base": _ci("Persist_XXS_FT_wr", "base"),
        "Persist_XXS_FT_vs_Const": _ci("Persist_XXS_FT_real", "Persist_Const"),
        "Persist_XXS_FT_vs_SinglePos_XXS": _ci("Persist_XXS_FT_real", "SinglePos_XXS_real"),
        "Persist_XXS_Scratch_vs_base": _ci("Persist_XXS_Scratch_real", "base"),
        "Persist_XXS_Scratch_vs_Const": _ci("Persist_XXS_Scratch_real", "Persist_Const"),
        "Persist_XXS_Scratch_wr_vs_base": _ci("Persist_XXS_Scratch_wr", "base"),
        "Persist_Const_vs_base": _ci("Persist_Const", "base"),
    }

    # Per-offset persistent drift curve (diff vs base at token offset 0..L-1)
    by_offset = {}
    for k in (
        "SinglePos_XXS_real", "SinglePos_XXS_wr", "SinglePos_L_geom_real",
        "Persist_XXS_FT_real", "Persist_XXS_FT_wr",
        "Persist_XXS_Scratch_real", "Persist_XXS_Scratch_wr", "Persist_Const",
    ):
        diff_pos = ((nats_t[k] - nats_t["base"]).mean(dim=(0, 1)) / LN2).tolist()
        by_offset[k] = [round(x, 5) for x in diff_pos]

    # Per-domain 3-seed breakdown (mean diff vs base in b/t across each domain's sealed spans)
    by_domain = {}
    for dom in md.DOMAINS_5:
        d_idx = [i for i, r in enumerate(recs["seal"]) if r["domain"] == dom]
        if not d_idx:
            continue
        d_srcs = [recs["seal"][i]["source"] for i in d_idx for _ in range(args.span_len)]
        by_domain[dom] = {}
        for k in ("SinglePos_XXS_real", "SinglePos_L_geom_real", "Persist_XXS_FT_real", "Persist_XXS_Scratch_real", "Persist_Const"):
            a_d = nats_t[k][:, d_idx, :].reshape(nats_t[k].shape[0], -1)
            b_d = nats_t["base"][:, d_idx, :].reshape(nats_t["base"].shape[0], -1)
            by_domain[dom][k] = probe.seed_doc_bootstrap(a_d, b_d, d_srcs)

    torch.save(nats_t, out_dir / "multitoken_persist_nats.pt")
    torch.save({
        "family": "moe_cum", "reader": "n", "donor": "q",
        "reader_layers": r_layers, "donor_layers": d_layers,
        "ckpts_by_seed": ckpts_by_seed, "train_args": vars(args),
    }, out_dir / "multitoken_persist_ckpt.pt")

    summary = {
        "seeds": seeds, "span_len": args.span_len, "n_fit": len(recs["fit"]), "n_val": len(recs["val"]), "n_seal": len(recs["seal"]),
        "base_bpt_seal": round(base_bpt, 5), "base_bpt_val": round(val_base_bpt, 5),
        "contrasts_bpt": contrasts, "by_offset_bpt_diff": by_offset, "by_domain_bpt_diff": by_domain,
        "gates_by_seed": gates_by_seed, "train_logs": train_logs,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "multitoken_persist_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== MULTI-TOKEN PERSISTENT SUMMARY (3-seed sealed_v2, L={args.span_len}) ===", flush=True)
    for k, v in contrasts.items():
        print(f"  {k:34s}: {v['diff']:+.5f} [{v['lo']:+.5f}, {v['hi']:+.5f}]", flush=True)
    print(f"Saved {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
