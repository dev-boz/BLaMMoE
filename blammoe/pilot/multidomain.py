"""Unified 5-Domain Bidirectional MoE Sharing utilities (Claude §2.2 + Codex §2 blueprint).

Provides:
- ``fit_mid_ridge_balanced``: domain-balanced weighted eigendecomposition WP4 ridge across all
  reader layers simultaneously, selecting ``lambda`` by domain-macro-averaged validation R² and
  reporting per-domain validation R² (so no high-variance domain dominates minority domains).
- ``compute_donor_confidence``: causal 3-dim partner certainty features
  ``[entropy_bits, max_prob, top1_top2_margin]`` computed strictly from the donor's causal
  ``resid_norm`` at ``text[:p]`` via the donor's own frozen LM head (zero extra backbone passes).
- ``standardize_extra``: fit-only standardization of gate auxiliary features.
- ``build_multidomain_plan``: balanced 5-domain (``en, code, maths, de, zh``) source-disjoint
  ``fit / val / sealed_test`` sampling prioritizing untouched sources for ``sealed_test``.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F

from blammoe.pilot import probe
from blammoe.pilot.data import load_views

DOMAINS_5 = ("en", "code", "maths", "de", "zh")
EVAL_FILE_FOR_DOMAIN = {
    "en": "prose_2026",
    "code": "code_repo",
    "maths": "maths",
    "de": "de",
    "zh": "zh",
}
LN2 = math.log(2.0)


@torch.no_grad()
def compute_donor_confidence(
    stack, resid_norm: torch.Tensor, *, chunk: int = 256
) -> torch.Tensor:
    """Compute causal 3-dim partner certainty cues ``[N, 3]`` float32 on CPU from donor
    post-norm final residuals ``resid_norm [N, D]``:
    ``[entropy_bits, max_prob, top1_minus_top2_prob]``.

    Strictly causal: uses only the donor's own state at ``text[:p]`` and frozen LM head."""
    dev = next(stack.lm.parameters()).device
    N = resid_norm.shape[0]
    out = torch.empty((N, 3), dtype=torch.float32)
    for s in range(0, N, chunk):
        h = resid_norm[s:s + chunk].to(device=dev)
        logits = stack.head(h).float()
        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()
        ent_bits = -(p * log_p).sum(dim=-1) / LN2
        top2 = torch.topk(p, k=min(2, p.shape[-1]), dim=-1).values
        max_p = top2[:, 0]
        margin = (top2[:, 0] - top2[:, 1]) if top2.shape[-1] >= 2 else top2[:, 0]
        out[s:s + chunk, 0] = ent_bits.cpu()
        out[s:s + chunk, 1] = max_p.cpu()
        out[s:s + chunk, 2] = margin.cpu()
    return out


def standardize_extra(
    fit_feats: torch.Tensor, *others: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
    """Standardize auxiliary gate features using ONLY ``fit_feats`` mean/std."""
    ff = fit_feats.float()
    mu = ff.mean(dim=0, keepdim=True)
    sd = ff.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-5)
    normed = [(ff - mu) / sd] + [(o.float() - mu) / sd for o in others]
    return mu.squeeze(0), sd.squeeze(0), normed


@torch.no_grad()
def fit_mid_ridge_balanced(
    X_fit: torch.Tensor,
    y_fit_by_l: dict[int, torch.Tensor],
    dom_fit: Sequence[str],
    X_val: torch.Tensor,
    y_val_by_l: dict[int, torch.Tensor],
    dom_val: Sequence[str],
    *,
    lambdas: Sequence[float] = (500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, dict]]:
    """Domain-balanced weighted closed-form WP4 ridge across ALL reader layers simultaneously.

    Every domain in ``dom_fit`` receives equal total weight ``1 / |D|`` in both centering and
    the Gram matrix ``X_c^T W X_c`` (scaled by ``N_fit`` so ``lambda`` magnitudes match unweighted
    ``fit_mid_ridge_multi`` when domain counts are equal). Regularization ``lambda`` is selected
    independently per reader layer by **domain-macro-averaged validation R²** across ``dom_val``."""
    dev = X_fit.device
    Xf = X_fit.float()
    Xv = X_val.float()
    N = Xf.shape[0]
    fit_doms = sorted(set(dom_fit))
    val_doms = sorted(set(dom_val))

    # Per-sample balanced weights summing to N (equal total weight N/|D| per domain)
    counts = {d: sum(1 for x in dom_fit if x == d) for d in fit_doms}
    w = torch.tensor(
        [N / (len(fit_doms) * counts[d]) for d in dom_fit], dtype=torch.float32, device=dev
    )
    w_norm = w / w.sum()
    sw = torch.sqrt(w).unsqueeze(-1)  # [N, 1]

    x_mu = (w_norm.unsqueeze(-1) * Xf).sum(dim=0, keepdim=True)
    Xc = Xf - x_mu
    Xw = Xc * sw
    G = Xw.T @ Xw
    evals, Q = torch.linalg.eigh(G)
    evals = evals.clamp_min(0.0)
    QtXwT = Q.T @ Xw.T  # [D_in, N]
    Xvc = Xv - x_mu

    # Precompute validation index masks per domain
    val_idx_by_dom = {
        d: torch.tensor([i for i, dv in enumerate(dom_val) if dv == d], dtype=torch.long, device=dev)
        for d in val_doms
    }

    aff_by_l: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    stats_by_l: dict[int, dict] = {}
    for l, Yf_raw in y_fit_by_l.items():
        Yf = Yf_raw.to(device=dev, dtype=torch.float32)
        Yv = y_val_by_l[l].to(device=dev, dtype=torch.float32)
        y_mu = (w_norm.unsqueeze(-1) * Yf).sum(dim=0, keepdim=True)
        Yc = Yf - y_mu
        B = QtXwT @ (Yc * sw)  # [D_in, D_out]

        # Precompute per-domain validation TSS (centered within each domain)
        tss_d = {}
        for d, idx_d in val_idx_by_dom.items():
            yd = Yv[idx_d]
            tss_d[d] = float(((yd - yd.mean(dim=0, keepdim=True)) ** 2).sum().clamp_min(1e-12))

        best = None
        for lam in lambdas:
            inv = 1.0 / (evals + float(lam))
            W = Q @ (inv.unsqueeze(-1) * B)
            pred_v = Xvc @ W + y_mu
            per_dom_r2 = {}
            for d, idx_d in val_idx_by_dom.items():
                mse_sum = float(((Yv[idx_d] - pred_v[idx_d]) ** 2).sum())
                per_dom_r2[d] = 1.0 - mse_sum / tss_d[d]
            macro_r2 = sum(per_dom_r2.values()) / max(1, len(per_dom_r2))
            if best is None or macro_r2 > best[0]:
                best = (macro_r2, float(lam), W, per_dom_r2)

        macro_r2, best_lam, W_best, per_dom_r2 = best
        b_best = (y_mu - x_mu @ W_best).squeeze(0)
        aff_by_l[l] = (W_best.cpu(), b_best.cpu())
        stats_by_l[l] = {
            "macro_val_r2": round(macro_r2, 4),
            "best_lambda": best_lam,
            "per_domain_val_r2": {d: round(v, 4) for d, v in per_dom_r2.items()},
        }
    return aff_by_l, stats_by_l


def build_multidomain_plan(
    train_jsonl: Path,
    reader_views_pt: Path,
    donor_views_pt: Path,
    reader: str,
    donor: str,
    tok_donor,
    *,
    domains: Sequence[str] = DOMAINS_5,
    n_fit_per_dom: int = 700,
    n_val_per_dom: int = 150,
    n_sealed_per_dom: int = 150,
    k_per_win: int = 6,
    skip_chars: int = 64,
    seed: int = 2026,
    avoid_sealed_sources: set[str] | None = None,
) -> dict:
    """Build a balanced 5-domain source-disjoint ``fit / val / sealed_test`` sampling plan.

    Sources in ``avoid_sealed_sources`` (e.g. sources previously evaluated in single-domain
    exploratory probes) are excluded from ``sealed_test`` whenever enough untouched sources exist,
    ensuring ``sealed_test`` contains genuinely unseen sources."""
    avoid = avoid_sealed_sources or set()
    vr = load_views(reader_views_pt)
    vd = load_views(donor_views_pt)

    by_dom: dict[str, list[tuple[int, dict]]] = {d: [] for d in domains}
    with train_jsonl.open() as f:
        for wi, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            d = r.get("domain")
            if d in by_dom:
                by_dom[d].append((wi, r))

    gen = torch.Generator().manual_seed(seed)
    splits_out: dict[str, list[dict]] = {"fit": [], "val": [], "sealed_test": []}
    counts_out: dict[str, dict[str, dict[str, int]]] = {}

    for d in domains:
        rows_d = by_dom[d]
        # Group by source (usually 1 window/source, keep deterministic order)
        src_map: dict[str, list[tuple[int, dict]]] = {}
        for wi, r in rows_d:
            src_map.setdefault(r["source"], []).append((wi, r))
        all_srcs = sorted(src_map.keys())
        fresh_srcs = [s for s in all_srcs if s not in avoid]
        used_srcs = [s for s in all_srcs if s in avoid]

        # Deterministically permute fresh and previously-seen pools separately
        def _shuf(lst: list[str]) -> list[str]:
            if not lst:
                return []
            p = torch.randperm(len(lst), generator=gen).tolist()
            return [lst[i] for i in p]

        fresh_s = _shuf(fresh_srcs)
        used_s = _shuf(used_srcs)
        # Prioritize untouched fresh sources for sealed_test!
        pool = fresh_s + used_s
        need_tot = n_fit_per_dom + n_val_per_dom + n_sealed_per_dom
        if len(pool) < need_tot:
            raise ValueError(f"Domain {d!r} has only {len(pool)} sources, need {need_tot}")

        sealed_srcs = pool[:n_sealed_per_dom]
        rem = _shuf(pool[n_sealed_per_dom:])
        val_srcs = rem[:n_val_per_dom]
        fit_srcs = rem[n_val_per_dom:n_val_per_dom + n_fit_per_dom]

        # Strict source-disjointness assertion
        s_fit, s_val, s_seal = set(fit_srcs), set(val_srcs), set(sealed_srcs)
        assert not (s_fit & s_val) and not (s_fit & s_seal) and not (s_val & s_seal)

        n_untouched_sealed = sum(1 for s in sealed_srcs if s not in avoid)
        counts_out[d] = {"untouched_in_sealed": n_untouched_sealed}

        for sp_name, src_list in (("fit", fit_srcs), ("val", val_srcs), ("sealed_test", sealed_srcs)):
            n_win_ok, n_pos_ok = 0, 0
            for src in src_list:
                wi, rec = src_map[src][0]
                samps = probe.sample_positions(vr[wi], vd[wi], skip_chars, k_per_win, gen)
                if not samps:
                    continue
                txt = rec["text"]
                kept = []
                for s in samps:
                    try:
                        probe.prefix_ids(tok_donor, txt, s.p)
                        kept.append([int(s.t), int(s.p), int(s.stale), int(s.age)])
                    except ValueError:
                        continue
                if not kept:
                    continue
                splits_out[sp_name].append({
                    "window": wi,
                    "domain": d,
                    "source": src,
                    "samples": kept,
                })
                n_win_ok += 1
                n_pos_ok += len(kept)
            counts_out[d][sp_name] = {"windows": n_win_ok, "positions": n_pos_ok}

    return {
        "reader": reader,
        "donor": donor,
        "domains": list(domains),
        "seed": seed,
        "k_per_win": k_per_win,
        "skip_chars": skip_chars,
        "counts": counts_out,
        "splits": splits_out,
    }
