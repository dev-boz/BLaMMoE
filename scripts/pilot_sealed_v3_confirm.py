"""Experiment 2 (Post-Gauntlet Hardening):
  1. Mints brand-new, strictly untouched `sealed_v3` (750 fresh docs = 150 × 5 domains, ~4,500 N
     and ~4,200 exact byte-aligned Q tokens) with ZERO source overlap AND ZERO 200-char shingle
     overlap against ALL 11,388 sources ever touched by any prior `plan.json` (`v1`, `v2`, probes).
  2. Trains two decisive controls strictly on `v2` `fit`/`val` (ZERO `sealed_v3` exposure!):
     - `GeomScalarGate` (~241 trainable params across 23 layers, 3 seeds — closes Opus M3!)
     - `SelfDonor_N_to_N` (`GeomScalarGate` reading Nemotron's own routed `moe_cum`, 3 seeds)
     - Plus reverse `GeomScalarGate_QN` (~251 params, 3 seeds) on `N → Q`!
  3. Evaluates the pre-registered shortlist **EXACTLY ONCE** on untouched `sealed_v3` (strictly
     single-GPU on x4 GPU 0, one 30B model loaded at a time!):
     - `Q → N`: `XXS` (28.8k, 3s), `L_geom` (1.20M, 3s), `vgru_vertical` (37k, 3s),
       `GeomScalarGate` (241p, 3s), `SelfDonor_N_to_N` (3s) — real, domain-mean, and
       **paired `(target_source, donor_source)` cluster-bootstrapped WrongDonor**!
     - `N → Q`: `M_geom` (1s), `XXS` (1s), `L_geom` (1s), `GeomScalarGate_QN` (251p, 3s) +
       `AlwaysOn_Bi` (`L_geom` + `M_geom`) joint!
  4. **Spec Test B — Bidirectional Divergence-Transport / Partner-Shift on `sealed_v3`:**
     - Directly tests the owner's core thesis (*"proving frozen cross-lab MoEs truly mix — even
       when the partner is WRONG, not just lower perplexity"*): on high-disagreement positions
       where partner's solo top-1 token `y_partner` maps cleanly to a single token in receiver's
       vocab AND `y_partner != y_receiver_solo` AND `y_partner != y_true` (**partner-WRONG!**),
       measures `Δ log2 P_receiver(y_partner)` and top-1 partner-wrong adoption under `Real` vs
       `DomainMean` vs `WrongDonor` with doc-cluster 95% CIs!

Usage (STRICTLY on x4 GPU 0 ONLY):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_sealed_v3_confirm.py configs/pilot_qn.yaml --out-dir results/sealed_v3_confirm
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.chat.engine import load_bridge_side
from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_translator as lt, midprobe, midrouter, multidomain as md, probe
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import load_views, pad_id, reader_ends
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)
NQ_DIR = Path("/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_nq")
QN_DIR = Path("/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_qn")
Q_DONOR_LAYERS = [1, 7, 11, 17, 23, 29, 35, 41, 47]
N_DONOR_LAYERS = [1, 6, 13, 20, 27, 34, 40, 45, 51]
N_READER_LAYERS = [1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51]
Q_READER_LAYERS = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47]


def _mint_sealed_v3_plan(cfg: PilotConfig, tok_q, tok_n, out_dir: Path, *, seed: int = 20261207) -> dict[str, Any]:
    """Mint 150 virgin docs × 5 domains = 750 docs strictly disjoint in BOTH source ID AND 200-char
    shingles from ALL prior `plan.json` files (`v1`, `v2`, and all exploratory probes)."""
    plan_p = out_dir / "sealed_v3_plan.json"
    if plan_p.exists():
        pl = json.loads(plan_p.read_text())
        print(f"[sealed_v3] Loaded existing sealed_v3 plan: {len(pl['windows'])} docs", flush=True)
        return pl

    # 1. Collect EVERY touched source ID across all prior plans
    touched_srcs: set[str] = set()
    for p in Path("/media/boz/Data/blammoe/results/pilot_qn").rglob("plan.json"):
        pl = json.loads(p.read_text())
        for wins in pl.get("splits", {}).values():
            for w in wins:
                touched_srcs.add(str(w.get("source", "")))

    # 2. Load train.jsonl and collect all 200-char shingles of touched docs
    train_jsonl = Path(cfg.train_dir) / "train.jsonl"
    vn = load_views(Path(cfg.train_dir) / "train.n.pt")
    vq = load_views(Path(cfg.train_dir) / "train.q.pt")

    touched_shingles: set[bytes] = set()
    fresh_by_dom: dict[str, list[tuple[int, dict]]] = {d: [] for d in md.DOMAINS_5}
    with train_jsonl.open() as f:
        for wi, ln in enumerate(f):
            if not ln.strip():
                continue
            r = json.loads(ln)
            d = r.get("domain")
            src = str(r.get("source", ""))
            if src in touched_srcs:
                touched_shingles.update(md._text_shingles(r["text"], span=200))
            elif d in fresh_by_dom:
                fresh_by_dom[d].append((wi, r))

    gen = torch.Generator().manual_seed(seed)
    windows: list[dict[str, Any]] = []
    counts: dict[str, Any] = {}
    chosen_shingles: set[bytes] = set()
    chosen_srcs: set[str] = set()

    for d in md.DOMAINS_5:
        # Group by source ID (1 window per source)
        by_src: dict[str, tuple[int, dict]] = {}
        for wi, r in fresh_by_dom[d]:
            src = str(r["source"])
            if src not in by_src:
                by_src[src] = (wi, r)
        srcs = sorted(by_src.keys())
        perm = torch.randperm(len(srcs), generator=gen).tolist()
        picked_n, n_pos_n, n_pos_q = 0, 0, 0
        for pi_idx in perm:
            if picked_n >= 150:
                break
            src = srcs[pi_idx]
            if src in chosen_srcs or src in touched_srcs:
                continue
            wi, rec = by_src[src]
            txt = rec["text"]
            sh = md._text_shingles(txt, span=200)
            if sh & touched_shingles or sh & chosen_shingles:
                continue
            # Sample 6 strict Rule-7 positions on Nemotron (with valid Qwen prefix_ids!)
            samps_n = probe.sample_positions(vn[wi], vq[wi], 128, 6, gen)
            if len(samps_n) < 6:
                continue
            kept_n = []
            for s in samps_n:
                try:
                    q_pref = probe.prefix_ids(tok_q, txt, s.p)
                    if not q_pref:
                        continue
                    kept_n.append([int(s.t), int(s.p)])
                except ValueError:
                    continue
            if len(kept_n) < 6:
                continue
            # Also find exact byte-aligned Qwen positions at the SAME character boundary `p` (for N->Q & AlwaysOn_Bi & Test B!)
            vq_w = vq[wi]
            q_ends = reader_ends(vq_w.offsets)
            q_end_to_t = {int(e): i for i, e in enumerate(q_ends) if i + 1 < len(vq_w.ids)}
            kept_q_aligned = []
            for t_n, p_ch in kept_n:
                t_q = q_end_to_t.get(p_ch)
                if t_q is not None and t_q >= 1:
                    try:
                        n_pref = probe.prefix_ids(tok_n, txt, p_ch)
                        if n_pref:
                            kept_q_aligned.append([int(t_q), int(p_ch), int(t_n)])
                    except ValueError:
                        continue
            chosen_srcs.add(src)
            chosen_shingles.update(sh)
            windows.append({
                "window": wi,
                "domain": d,
                "source": src,
                "text": txt,
                "n_ids": [int(x) for x in vn[wi].ids],
                "q_ids": [int(x) for x in vq[wi].ids],
                "samples_n": kept_n,                # [[t_n, p_ch], ...] (6 per doc)
                "samples_q_aligned": kept_q_aligned, # [[t_q, p_ch, t_n], ...] (exact byte-matched!)
            })
            picked_n += 1
            n_pos_n += len(kept_n)
            n_pos_q += len(kept_q_aligned)
        assert picked_n == 150, f"Domain {d} only found {picked_n}/150 virgin docs!"
        counts[d] = {"docs": picked_n, "n_pos": n_pos_n, "q_aligned_pos": n_pos_q}

    assert not (chosen_srcs & touched_srcs), "Source overlap detected!"
    assert not (chosen_shingles & touched_shingles), "Shingle overlap detected!"

    # Build deterministic cross-domain wrong-donor permutation (derangement by half shift across domain-interleaved order)
    # Interleave domains so half-shift pairs different domains & different sources!
    n_docs = len(windows)
    # Assign each doc a cross-domain donor doc index (shift by 150 = next domain!)
    wrong_doc_idx = [(i + 150) % n_docs for i in range(n_docs)]
    for i, j in enumerate(wrong_doc_idx):
        assert windows[i]["source"] != windows[j]["source"]
        assert windows[i]["domain"] != windows[j]["domain"]

    plan = {
        "name": "sealed_v3",
        "seed": seed,
        "n_touched_excluded": len(touched_srcs),
        "zero_source_overlap": True,
        "zero_200char_shingle_overlap": True,
        "counts": counts,
        "wrong_doc_idx": wrong_doc_idx,
        "windows": windows,
    }
    plan_p.write_text(json.dumps(plan))
    print(f"[sealed_v3] Minted BRAND-NEW sealed_v3: {counts} (excluded {len(touched_srcs)} prior sources, 0 shingle overlaps!)", flush=True)
    return plan


def _paired_ci_summary(
    a_list: torch.Tensor,  # [S, N] nats (or bits if is_nats=False)
    b_list: torch.Tensor,  # [S, N]
    groups: Sequence[str],
    doms: Sequence[str],
    *,
    is_nats: bool = True,
) -> dict[str, Any]:
    """Paired seed+doc bootstrap CI in bits/token (`probe.seed_doc_bootstrap` divides nats by ln(2) internally!)."""
    scale = 1.0 if is_nats else LN2
    a = a_list.float() * scale
    b = b_list.float() * scale
    out = {"pooled": probe.seed_doc_bootstrap(a, b, groups, n_boot=2000)}
    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(doms) if x == d]
        if ix:
            out[d] = probe.seed_doc_bootstrap(a[:, ix], b[:, ix], [groups[i] for i in ix], n_boot=2000)
    return out


def _compute_test_b_divergence_transport(
    base_logits_r: torch.Tensor,          # [N, V_r] float32 (CPU)
    cond_logits_r: dict[str, torch.Tensor],  # {cond: [N, V_r]} float32 (CPU)
    targets_r: torch.Tensor,              # [N] long
    partner_top1_in_r: list[int | None],  # [N] partner's solo top-1 mapped to receiver vocab ID (None if multi-tok)
    groups: Sequence[str],
    doms: Sequence[str],
) -> dict[str, Any]:
    """Spec Test B: Divergence-Transport / Partner-Shift on high-disagreement & PARTNER-WRONG tokens.

    For positions where partner's exact solo top-1 token maps cleanly to a single token `y_p` in
    receiver's vocabulary AND `y_p != argmax(base_logits_r)`:
      - `all_disagree`: all such disagreement positions
      - `partner_wrong_disagree`: strictly where `y_p != y_true` (partner is WRONG!)
    Computes `Δ log2 P_r(y_p)` (`cond − base`, plus `real − dm` and `real − wr`) and top-1
    adoption rate `P(argmax(cond) == y_p)` with doc-cluster 95% CIs!"""
    base_top1 = base_logits_r.argmax(dim=-1)
    base_lp = F.log_softmax(base_logits_r, dim=-1)  # nats (`seed_doc_bootstrap` divides by ln(2) -> Δ log2 P!)

    idx_dis, yp_dis = [], []
    idx_pw, yp_pw = [], []
    n_mapped = 0
    for i, yp in enumerate(partner_top1_in_r):
        if yp is None:
            continue
        n_mapped += 1
        if yp != int(base_top1[i]):
            idx_dis.append(i); yp_dis.append(yp)
            if yp != int(targets_r[i]):
                idx_pw.append(i); yp_pw.append(yp)

    res: dict[str, Any] = {
        "n_total": len(partner_top1_in_r),
        "n_mapped_single_tok": n_mapped,
        "n_disagree": len(idx_dis),
        "n_partner_wrong_disagree": len(idx_pw),
    }

    for subset_name, ixs, yps in [("all_disagree", idx_dis, yp_dis), ("partner_wrong_disagree", idx_pw, yp_pw)]:
        if not ixs:
            res[subset_name] = {}
            continue
        ix_t = torch.tensor(ixs, dtype=torch.long)
        yp_t = torch.tensor(yps, dtype=torch.long)
        sub_g = [groups[i] for i in ixs]
        base_yp_lp = base_lp[ix_t, yp_t]  # [M]

        lp_by_c: dict[str, torch.Tensor] = {}
        adopt_by_c: dict[str, float] = {}
        sub_out: dict[str, Any] = {}
        for cname, lg in cond_logits_r.items():
            c_lp = F.log_softmax(lg[ix_t], dim=-1)  # nats (`seed_doc_bootstrap` converts -> Δ log2 P!)
            c_yp_lp = c_lp[torch.arange(len(ixs)), yp_t]
            lp_by_c[cname] = c_yp_lp
            adopt = float((lg[ix_t].argmax(dim=-1) == yp_t).float().mean().item())
            adopt_by_c[cname] = round(adopt, 5)
            # Δ log2 P(y_partner) vs solo base (> 0 means mixing pulled receiver TOWARD partner!)
            ci_vs_base = probe.seed_doc_bootstrap(c_yp_lp.unsqueeze(0), base_yp_lp.unsqueeze(0), sub_g, n_boot=2000)
            sub_out[cname] = {
                "delta_log2p_vs_solo": ci_vs_base,
                "top1_adopt_rate": adopt_by_c[cname],
            }
        # Paired Real vs DM and Real vs WR if present
        for pref in ("XXS", "L_geom", "GeomScalar", "vgru_vertical", "M_geom", "GeomScalar_QN"):
            rk, dk, wk = f"{pref}_real", f"{pref}_dm", f"{pref}_wr"
            if rk in lp_by_c and dk in lp_by_c:
                sub_out[f"{pref}_real_minus_dm_log2p"] = probe.seed_doc_bootstrap(
                    lp_by_c[rk].unsqueeze(0), lp_by_c[dk].unsqueeze(0), sub_g, n_boot=2000
                )
            if rk in lp_by_c and wk in lp_by_c:
                sub_out[f"{pref}_real_minus_wr_log2p"] = probe.seed_doc_bootstrap(
                    lp_by_c[rk].unsqueeze(0), lp_by_c[wk].unsqueeze(0), sub_g, n_boot=2000
                )
        res[subset_name] = sub_out
    return res


@torch.no_grad()
def _eval_translators_with_full_logits(
    stack: HFStack,
    translators: dict[str, nn.Module],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    tgts: Sequence[Sequence[int]],
    layers: Sequence[int],
    donor_tensors: dict[str, torch.Tensor],
    conf_tensors: dict[str, torch.Tensor | None],
    pad: int,
    *,
    donor_raw_tensors: dict[str, torch.Tensor | None] | None = None,
    batch_windows: int = 12,
    cond_batch: int = 3,
    keep_logits_for: set[str] | None = None,
) -> dict[str, Any]:
    """Like `lt.eval_translators`, additionally returning full `[N, V]` float16 logits (CPU) for
    the requested conditions in `keep_logits_for` (for exact Spec Test B `Δ log2 P(y_partner)`)."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = list(translators.keys())
    keep = keep_logits_for or set()
    for tr in translators.values():
        tr.eval()

    nats_out: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in cond_names}
    logits_out: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in cond_names if k in keep}
    gates_sum: dict[str, dict[int, float]] = {k: {l: 0.0 for l in layers} for k in cond_names}
    n_tok_total = 0
    off = 0

    for i0 in range(0, len(rows), batch_windows):
        sub_rows = rows[i0 : i0 + batch_windows]
        sub_pos = pos[i0 : i0 + batch_windows]
        sub_tgts = tgts[i0 : i0 + batch_windows]
        targets = torch.tensor([t for ts in sub_tgts for t in ts], dtype=torch.long, device=dev)
        x_clean, past, base_final, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, sub_rows, sub_pos, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        M = len(targets)
        sl = slice(off, off + M)
        off += M
        n_tok_total += M

        base_lg = stack.head(base_final).float()
        nats_out["base"].append(F.cross_entropy(base_lg, targets, reduction="none").cpu())
        logits_out["base"].append(base_lg.to(torch.float16).cpu())
        del base_lg, base_final

        for c0 in range(0, len(cond_names), cond_batch):
            sub_k = cond_names[c0 : c0 + cond_batch]
            sub_tr = [translators[k] for k in sub_k]
            sub_hd = [donor_tensors[k][sl].to(dev, non_blocking=True) for k in sub_k]
            sub_hdr = (
                [None if donor_raw_tensors.get(k) is None else donor_raw_tensors[k][sl].to(dev, non_blocking=True) for k in sub_k]
                if donor_raw_tensors is not None else None
            )
            sub_cf = [None if conf_tensors.get(k) is None else conf_tensors[k][sl].to(dev, non_blocking=True) for k in sub_k]
            h_fin, g_acc = lt.propagate_translators_batch(
                stack, sub_tr, base_h, past, win_idx, pos_idx, sub_hd, sub_cf, layers,
                h_donors_raw=sub_hdr, return_gates=True, use_checkpoint=False,
            )
            for ci, k in enumerate(sub_k):
                lg_k = stack.head(h_fin[ci]).float()
                nats_out[k].append(F.cross_entropy(lg_k, targets, reduction="none").cpu())
                if k in keep:
                    logits_out[k].append(lg_k.to(torch.float16).cpu())
                for l in layers:
                    gates_sum[k][l] += float(g_acc[l][ci].sum().item())

    return {
        "nats": {k: torch.cat(v, dim=0) for k, v in nats_out.items()},
        "logits_fp16": {k: torch.cat(v, dim=0) for k, v in logits_out.items()},
        "mean_gate": {k: round(sum(gates_sum[k].values()) / max(1, n_tok_total * len(layers)), 4) for k in cond_names},
    }


def _train_geom_scalar_3s(
    stack_r: HFStack,
    v2_dir: Path,
    reader_layers: list[int],
    donor_layers: list[int],
    W_eff: dict[int, torch.Tensor],
    b_eff: dict[int, torch.Tensor],
    H_fit_raw: torch.Tensor,
    C_fit: torch.Tensor,
    H_val_raw: torch.Tensor,
    C_val: torch.Tensor,
    pad_r: int,
    *,
    seeds: Sequence[int] = (0, 1, 2),
    steps: int = 200,
    dev: torch.device,
    cache_path: Path | None = None,
) -> list[lt.GeomScalarGate]:
    """Train 3 seeds of `GeomScalarGate` (~241–251 params) strictly on `v2` `fit`/`val`
    (ZERO `sealed_v3` exposure!), using the exact same balanced 5-domain CE + 15% wrong-donor loop."""
    plan_v2 = json.loads((v2_dir / "plan.json").read_text())
    cfg_v2 = PilotConfig.from_yaml("configs/pilot_qn.yaml")
    r_key = plan_v2["reader"]
    vr = load_views(Path(cfg_v2.train_dir) / f"train.{r_key}.pt")

    def _rows_pos_tgts(wins):
        rows, pos, tgts, doms = [], [], [], []
        for w in wins:
            ids = [int(x) for x in vr[w["window"]].ids]
            rows.append(ids)
            pos.append([int(s[0]) for s in w["samples"]])
            tgts.append([ids[int(s[0]) + 1] for s in w["samples"]])
            doms.append(w["domain"])
        return rows, pos, tgts, doms

    fit_rows, fit_pos, fit_tgts, fit_wdoms = _rows_pos_tgts(plan_v2["splits"]["fit"])
    val_rows, val_pos, val_tgts, val_wdoms = _rows_pos_tgts(plan_v2["splits"]["val"])
    val_doms_tok = [d for d, ps in zip(val_wdoms, val_pos) for _ in ps]

    # Compute fit receiver x_rms cleanly from cached reader_all.pt
    ra = torch.load(v2_dir / "reader_all.pt", map_location="cpu", weights_only=False, mmap=True)
    n_fit = sum(len(p) for p in fit_pos)
    x_fit_by_l = {l: ra["all"]["layers"][l]["x"][:n_fit].clone() for l in reader_layers}
    del ra

    d_donor = int(H_fit_raw.shape[-1])
    trs = {}
    for sd in seeds:
        torch.manual_seed(sd + 900)
        m = lt.GeomScalarGate(
            reader_layers, stack_r.d_model, d_donor, len(donor_layers), W_eff, b_eff,
            conf_dim=int(C_fit.shape[-1]), null_bias_init=3.5,
        )
        m.set_x_rms(x_fit_by_l)
        trs[f"s{sd}"] = m.to(dev)
    if cache_path is not None and cache_path.exists():
        sds = torch.load(cache_path, map_location="cpu", weights_only=False)
        for sd in seeds:
            trs[f"s{sd}"].load_state_dict({k: v.to(dev) for k, v in sds[f"s{sd}"].items()}, strict=False)
        print(f"  [cache] Loaded cached GeomScalarGate from {cache_path}", flush=True)
        return [trs[f"s{sd}"].eval() for sd in seeds]

    H_fit_map = {k: H_fit_raw for k in trs}
    H_val_map = {k: H_val_raw for k in trs}
    C_fit_map = {k: C_fit for k in trs}
    C_val_map = {k: C_val for k in trs}
    pw_map = {k: 0.15 for k in trs}

    lt.train_translators_ce(
        stack_r, trs, fit_rows, fit_pos, fit_tgts, fit_wdoms,
        val_rows, val_pos, val_tgts, val_doms_tok, reader_layers,
        H_fit_map, C_fit_map, H_val_map, C_val_map, pw_map, pad_r,
        H_fit_raw=H_fit_map, H_val_raw=H_val_map,
        steps=steps, batch_windows=8, lr=8e-3, weight_decay=0.05, val_every=50, seed=77, use_checkpoint=True,
    )
    if cache_path is not None:
        torch.save({k: {pn: pv.cpu() for pn, pv in m.state_dict().items() if not pn.startswith(("W_", "b_"))} for k, m in trs.items()}, cache_path)
    return [trs[f"s{sd}"].eval() for sd in seeds]


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-Gauntlet Exp 2: Fresh Untouched sealed_v3 Confirmation + GeomScalarGate + Test B")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/sealed_v3_confirm")
    ap.add_argument("--geom-steps", type=int, default=200)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[sealed_v3] Device={dev} ({torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'})", flush=True)

    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)

    # 1. Mint brand-new virgin sealed_v3 plan (0% source overlap, 0% 200-char shingle overlap!)
    plan = _mint_sealed_v3_plan(cfg, tok_q, tok_n, out_dir)
    wins = plan["windows"]
    wrong_doc_idx = plan["wrong_doc_idx"]

    # Build flat lists for N-side (4,500 tokens) and exact byte-aligned Q-side (~4,200 tokens)
    n_rows = [w["n_ids"] for w in wins]
    n_pos = [[s[0] for s in w["samples_n"]] for w in wins]
    n_tgts = [[w["n_ids"][s[0] + 1] for s in w["samples_n"]] for w in wins]
    n_srcs = [w["source"] for w in wins for _ in w["samples_n"]]
    n_doms = [w["domain"] for w in wins for _ in w["samples_n"]]
    # Paired (target_source, donor_source) cluster IDs for conservative WrongDonor CIs!
    n_wr_srcs = [f"{wins[i]['source']}|{wins[wrong_doc_idx[i]]['source']}" for i in range(len(wins)) for _ in wins[i]["samples_n"]]
    # Per-token wrong-donor permutation matching doc-level cross-domain shift (6 tokens per doc!)
    n_wr_perm = torch.tensor([wrong_doc_idx[i] * 6 + j for i in range(len(wins)) for j in range(6)], dtype=torch.long)

    # Exact prefix_ids for Qwen donor at every Nemotron sealed_v3 position (Rule 7!)
    q_pref_rows = [probe.prefix_ids(tok_q, w["text"], s[1]) for w in wins for s in w["samples_n"]]

    # Exact byte-aligned Q-side positions (for N->Q & AlwaysOn_Bi & Reverse Test B)
    q_win_indices = [i for i, w in enumerate(wins) if w["samples_q_aligned"]]
    q_rows = [wins[i]["q_ids"] for i in q_win_indices]
    q_pos = [[s[0] for s in wins[i]["samples_q_aligned"]] for i in q_win_indices]
    q_tgts = [[wins[i]["q_ids"][s[0] + 1] for s in wins[i]["samples_q_aligned"]] for i in q_win_indices]
    q_srcs = [wins[i]["source"] for i in q_win_indices for _ in wins[i]["samples_q_aligned"]]
    q_doms = [wins[i]["domain"] for i in q_win_indices for _ in wins[i]["samples_q_aligned"]]
    # Map each aligned Q token back to its exact matching N flat token index (for AlwaysOn_Bi joint!)
    n_flat_of_q_aligned = [
        i * 6 + [s0[0] for s0 in wins[i]["samples_n"]].index(s[2])
        for i in q_win_indices for s in wins[i]["samples_q_aligned"]
    ]
    n_pref_rows_for_q = [probe.prefix_ids(tok_n, wins[i]["text"], s[1]) for i in q_win_indices for s in wins[i]["samples_q_aligned"]]
    # Wrong-donor cross-domain permutation for Q-aligned tokens (shift by M//2 across domain-sorted list!)
    M_q = len(q_srcs)
    q_wr_perm = torch.roll(torch.arange(M_q), shifts=M_q // 2)
    q_wr_srcs = [f"{q_srcs[i]}|{q_srcs[int(q_wr_perm[i])]}" for i in range(M_q)]

    # =========================================================================
    # STEP 2A: Load Qwen3-30B ONCE on GPU 0 -> Collect Q donor features + Q solo top-1 on sealed_v3!
    # =========================================================================
    q_cache_p = out_dir / "sealed_v3_q_donor_cache.pt"
    if q_cache_p.exists():
        qc = torch.load(q_cache_p, map_location="cpu", weights_only=False)
        print(f"[sealed_v3/A] Loaded cached Qwen3 donor features: H={tuple(qc['H_q_raw'].shape)}", flush=True)
    else:
        print(f"\n[sealed_v3/A] Loading frozen Qwen3-30B-A3B-Base on {dev}...", flush=True)
        lm_q = load_quantized(cfg.models["q"], dev)
        stack_q = HFStack(lm_q)
        col_q = midprobe.collect_donor_multi(stack_q, q_pref_rows, Q_DONOR_LAYERS, pad=pad_q, batch=16)
        H_q_raw = _stack_family_raw(col_q, Q_DONOR_LAYERS, "moe_cum")  # [4500, 9, 2048] bf16
        C_q_raw = md.compute_donor_confidence(stack_q, col_q["resid_norm"])  # [4500, 3]
        # Also compute Qwen3's exact solo top-1 token ID at every one of the 4,500 Nemotron positions (for Test B!)
        q_top1 = []
        with torch.no_grad():
            rn = col_q["resid_norm"]
            head_fn = stack_q.head_from_normed if hasattr(stack_q, "head_from_normed") else stack_q.head
            for i0 in range(0, len(rn), 256):
                lg = head_fn(rn[i0 : i0 + 256].to(dev)).float()
                q_top1.append(lg.argmax(dim=-1).cpu())
        q_top1_t = torch.cat(q_top1, dim=0)
        qc = {"H_q_raw": H_q_raw, "C_q_raw": C_q_raw, "q_solo_top1": q_top1_t}
        torch.save(qc, q_cache_p)
        del lm_q, stack_q, col_q
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Map Qwen3's solo top-1 predicted token string -> exact single token ID in Nemotron's vocab (for Test B!)
    q_top1_in_n: list[int | None] = []
    for tid in qc["q_solo_top1"].tolist():
        piece = tok_q.decode([tid], skip_special_tokens=False)
        n_enc = tok_n.encode(piece, add_special_tokens=False)
        q_top1_in_n.append(int(n_enc[0]) if len(n_enc) == 1 and tok_n.decode(n_enc, skip_special_tokens=False) == piece else None)

    # =========================================================================
    # STEP 2B: Load Nemotron-30B ONCE on GPU 0 ->
    #   (i) Collect N donor features on sealed_v3 (for N->Q + SelfDonor N->N)
    #   (ii) Train 3-seed GeomScalarGate (241p) + 3-seed SelfDonor_N_to_N strictly on v2 fit/val
    #   (iii) Evaluate ALL Q->N pre-registered arms + Spec Test B ONCE on sealed_v3!
    # =========================================================================
    print(f"\n[sealed_v3/B] Loading frozen Nemotron-3-Nano-30B-A3B-Base on {dev}...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)

    # (i) Collect N donor features for N->Q (at aligned Q prefixes) AND for SelfDonor (at N's own sealed_v3 prefixes!)
    n_cache_p = out_dir / "sealed_v3_n_donor_cache.pt"
    if n_cache_p.exists():
        nc = torch.load(n_cache_p, map_location="cpu", weights_only=False)
        print(f"[sealed_v3/B] Loaded cached Nemotron donor features: H_for_q={tuple(nc['H_n_for_q'].shape)}", flush=True)
    else:
        col_n_q = midprobe.collect_donor_multi(stack_n, n_pref_rows_for_q, N_DONOR_LAYERS, pad=pad_n, batch=16)
        H_n_for_q = _stack_family_raw(col_n_q, N_DONOR_LAYERS, "moe_cum")
        C_n_for_q = md.compute_donor_confidence(stack_n, col_n_q["resid_norm"])
        n_top1_q = []
        with torch.no_grad():
            rn = col_n_q["resid_norm"]
            head_fn = stack_n.head_from_normed if hasattr(stack_n, "head_from_normed") else stack_n.head
            for i0 in range(0, len(rn), 256):
                n_top1_q.append(head_fn(rn[i0 : i0 + 256].to(dev)).float().argmax(dim=-1).cpu())
        n_top1_q_t = torch.cat(n_top1_q, dim=0)
        # Also collect Nemotron's OWN prefix routed moe_cum for Self-Donor N->N on sealed_v3!
        n_self_prefs = [w["n_ids"][: s[0] + 1] for w in wins for s in w["samples_n"]]
        col_n_self = midprobe.collect_donor_multi(stack_n, n_self_prefs, N_DONOR_LAYERS, pad=pad_n, batch=16)
        H_n_self = _stack_family_raw(col_n_self, N_DONOR_LAYERS, "moe_cum")
        C_n_self = md.compute_donor_confidence(stack_n, col_n_self["resid_norm"])
        nc = {
            "H_n_for_q": H_n_for_q, "C_n_for_q": C_n_for_q, "n_solo_top1_at_q": n_top1_q_t,
            "H_n_self": H_n_self, "C_n_self": C_n_self,
        }
        torch.save(nc, n_cache_p)
        del col_n_q, col_n_self

    # (ii) Load v2 Q->N fit/val donor stats & train 3-seed GeomScalarGate (241p) + 3-seed SelfDonor_N_to_N!
    plan_v2_nq = json.loads((NQ_DIR / "plan.json").read_text())
    n_fit_v2 = sum(len(w["samples"]) for w in plan_v2_nq["splits"]["fit"])
    n_val_v2 = sum(len(w["samples"]) for w in plan_v2_nq["splits"]["val"])
    da_v2 = torch.load(NQ_DIR / "donor_all.pt", map_location="cpu", weights_only=False, mmap=True)
    da_all = da_v2["all"]
    H_v2_all = _stack_family_raw(da_all, Q_DONOR_LAYERS, "moe_cum")
    C_v2_all = da_all.get("conf")
    if C_v2_all is None:
        b_tmp = load_bridge_side("nq", NQ_DIR, "XXS", "0", device="cpu")
        C_v2_all = torch.zeros(H_v2_all.shape[0], 3)
        conf_mu_nq, conf_sd_nq = b_tmp.stats.conf_mu, b_tmp.stats.conf_sd
    else:
        conf_mu_nq = C_v2_all[:n_fit_v2].float().mean(0, keepdim=True)
        conf_sd_nq = C_v2_all[:n_fit_v2].float().std(0, keepdim=True, unbiased=False).clamp_min(1e-5)
    H_v2_fit = H_v2_all[:n_fit_v2].clone()
    H_v2_val = H_v2_all[n_fit_v2 : n_fit_v2 + n_val_v2].clone()
    C_v2_fit = (C_v2_all[:n_fit_v2].float() - conf_mu_nq) / conf_sd_nq
    C_v2_val = (C_v2_all[n_fit_v2 : n_fit_v2 + n_val_v2].float() - conf_mu_nq) / conf_sd_nq
    fit_tok_doms_v2 = [w["domain"] for w in plan_v2_nq["splits"]["fit"] for _ in w["samples"]]
    dm_q_by_dom = {}
    dm_c_by_dom = {}
    for d in md.DOMAINS_5:
        ix = [i for i, x in enumerate(fit_tok_doms_v2) if x == d]
        dm_q_by_dom[d] = H_v2_fit[ix].float().mean(0, keepdim=True)
        dm_c_by_dom[d] = C_v2_fit[ix].float().mean(0, keepdim=True)
    del da_v2, da_all, H_v2_all, C_v2_all

    rg_nq = torch.load(NQ_DIR / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
    W_nq, b_nq = rg_nq["W_eff"], rg_nq["b_eff"]

    print(f"[sealed_v3/B] Training 3-seed GeomScalarGate (241 params) on v2 fit/val (ZERO sealed_v3!)...", flush=True)
    gs_nq_models = _train_geom_scalar_3s(
        stack_n, NQ_DIR, N_READER_LAYERS, Q_DONOR_LAYERS, W_nq, b_nq,
        H_v2_fit, C_v2_fit, H_v2_val, C_v2_val, pad_n, steps=args.geom_steps, dev=dev,
        cache_path=out_dir / "geom_scalar_nq_3s_ckpt.pt",
    )
    print(f"[sealed_v3/B] Trained GeomScalarGate ({sum(p.numel() for p in gs_nq_models[0].parameters())} params)", flush=True)

    # Also build Self-Donor N->N control strictly on v2 fit/val (200 balanced docs/dom = 1000 fit + 150 val docs!)
    print(f"[sealed_v3/B] Collecting Self-Donor N->N routed moe_cum on balanced v2 fit/val subset...", flush=True)
    vn_v2 = load_views(Path(cfg.train_dir) / "train.n.pt")
    ra_nq = torch.load(NQ_DIR / "reader_all.pt", map_location="cpu", weights_only=False, mmap=True)
    # Pick first 200 fit windows per domain (1,000 docs = 6,000 tokens) and first 50 val windows per domain (250 docs = 1,500 tokens)
    def _pick_balanced_subset(wins_list, offset_base, per_dom):
        by_d = {d: 0 for d in md.DOMAINS_5}
        w_sub, tok_idxs, full_rows, w_of_s, prefs, t_doms = [], [], [], [], [], []
        tok_cur = offset_base
        for w in wins_list:
            n_s = len(w["samples"])
            d = w["domain"]
            if by_d[d] < per_dom:
                by_d[d] += 1
                wi_local = len(full_rows)
                ids_w = [int(x) for x in vn_v2[w["window"]].ids]
                full_rows.append(ids_w)
                w_sub.append(w)
                for j, s in enumerate(w["samples"]):
                    w_of_s.append(wi_local)
                    prefs.append(ids_w[: int(s[0]) + 1])
                    tok_idxs.append(tok_cur + j)
                    t_doms.append(d)
            tok_cur += n_s
        return w_sub, torch.tensor(tok_idxs, dtype=torch.long), full_rows, w_of_s, prefs, t_doms

    fit_w_sub, fit_tix, fit_fr, fit_wos, fit_pr, fit_sdoms = _pick_balanced_subset(plan_v2_nq["splits"]["fit"], 0, 120)
    val_w_sub, val_tix, val_fr, val_wos, val_pr, val_sdoms = _pick_balanced_subset(plan_v2_nq["splits"]["val"], n_fit_v2, 40)
    col_sf = midprobe.collect_donor_multi_windowed(stack_n, fit_fr, fit_wos, fit_pr, N_DONOR_LAYERS, pad=pad_n, win_batch=16)
    col_sv = midprobe.collect_donor_multi_windowed(stack_n, val_fr, val_wos, val_pr, N_DONOR_LAYERS, pad=pad_n, win_batch=16)
    H_sf = _stack_family_raw(col_sf, N_DONOR_LAYERS, "moe_cum")
    H_sv = _stack_family_raw(col_sv, N_DONOR_LAYERS, "moe_cum")
    del col_sf, col_sv

    # Fit balanced N->N WP4 ridges on fit_tix / val_tix
    W_nn_l: dict[int, list[torch.Tensor]] = {l: [] for l in N_READER_LAYERS}
    b_nn_l: dict[int, list[torch.Tensor]] = {l: [] for l in N_READER_LAYERS}
    y_sf = {l: ra_nq["all"]["layers"][l]["x"][fit_tix].to(dev) for l in N_READER_LAYERS}
    y_sv = {l: ra_nq["all"]["layers"][l]["x"][val_tix].to(dev) for l in N_READER_LAYERS}
    for k_idx in range(len(N_DONOR_LAYERS)):
        rk, _ = md.fit_mid_ridge_balanced(
            H_sf[:, k_idx, :].float().to(dev), y_sf, fit_sdoms,
            H_sv[:, k_idx, :].float().to(dev), y_sv, val_sdoms,
        )
        for l in N_READER_LAYERS:
            W_nn_l[l].append(rk[l][0].cpu())
            b_nn_l[l].append(rk[l][1].cpu())
    W_nn = {l: torch.stack(W_nn_l[l], dim=0) for l in N_READER_LAYERS}
    b_nn = {l: torch.stack(b_nn_l[l], dim=0) for l in N_READER_LAYERS}
    x_sf_cpu = {l: y_sf[l].cpu() for l in N_READER_LAYERS}
    del y_sf, y_sv, ra_nq

    # Train 3-seed SelfDonor_N_to_N (`GeomScalarGate`) on the exact balanced subset!
    sf_rows = [[int(x) for x in vn_v2[w["window"]].ids] for w in fit_w_sub]
    sf_pos = [[int(s[0]) for s in w["samples"]] for w in fit_w_sub]
    sf_tgts = [[r[t + 1] for t in ps] for r, ps in zip(sf_rows, sf_pos)]
    sf_wdoms = [w["domain"] for w in fit_w_sub]
    sv_rows = [[int(x) for x in vn_v2[w["window"]].ids] for w in val_w_sub]
    sv_pos = [[int(s[0]) for s in w["samples"]] for w in val_w_sub]
    sv_tgts = [[r[t + 1] for t in ps] for r, ps in zip(sv_rows, sv_pos)]
    trs_self = {}
    for sd in (0, 1, 2):
        torch.manual_seed(sd + 1200)
        ms = lt.GeomScalarGate(N_READER_LAYERS, stack_n.d_model, stack_n.d_model, len(N_DONOR_LAYERS), W_nn, b_nn, conf_dim=3, null_bias_init=3.5)
        ms.set_x_rms(x_sf_cpu)
        trs_self[f"s{sd}"] = ms.to(dev)
    self_ckpt_p = out_dir / "self_donor_nn_3s_ckpt.pt"
    if self_ckpt_p.exists():
        sds = torch.load(self_ckpt_p, map_location="cpu", weights_only=False)
        for sd in (0, 1, 2):
            trs_self[f"s{sd}"].load_state_dict({k: v.to(dev) for k, v in sds[f"s{sd}"].items()}, strict=False)
    else:
        lt.train_translators_ce(
            stack_n, trs_self, sf_rows, sf_pos, sf_tgts, sf_wdoms,
            sv_rows, sv_pos, sv_tgts, val_sdoms, N_READER_LAYERS,
            {k: H_sf for k in trs_self}, {k: torch.zeros(len(fit_sdoms), 3) for k in trs_self},
            {k: H_sv for k in trs_self}, {k: torch.zeros(len(val_sdoms), 3) for k in trs_self},
            {k: 0.15 for k in trs_self}, pad_n,
            H_fit_raw={k: H_sf for k in trs_self}, H_val_raw={k: H_sv for k in trs_self},
            steps=args.geom_steps, batch_windows=8, lr=8e-3, weight_decay=0.05, val_every=50, seed=88, use_checkpoint=True,
        )
        torch.save({k: {pn: pv.cpu() for pn, pv in m.state_dict().items() if not pn.startswith(("W_", "b_"))} for k, m in trs_self.items()}, self_ckpt_p)
    self_nq_models = [trs_self[f"s{sd}"].eval() for sd in (0, 1, 2)]
    print(f"[sealed_v3/B] Trained 3-seed SelfDonor_N_to_N cleanly!", flush=True)

    # (iii) ONE-SHOT EVALUATION ON UNTOUCHED sealed_v3 (Q -> N)!
    print(f"\n[sealed_v3/B] Evaluating pre-registered Q->N arms ONCE on untouched sealed_v3 (750 docs, 4,500 tokens)...", flush=True)
    H_q_s3_raw = qc["H_q_raw"]
    C_q_s3_raw = qc["C_q_raw"]
    H_q_s3_dm_raw = torch.cat([dm_q_by_dom[d] for d in n_doms], dim=0).to(torch.bfloat16)
    H_q_s3_wr_raw = H_q_s3_raw[n_wr_perm]
    C_q_s3_wr_raw = C_q_s3_raw[n_wr_perm]

    # Load frozen 3-seed XXS, L_geom, and vgru_vertical from v2!
    nq_nats: dict[str, list[torch.Tensor]] = {}
    nq_gates: dict[str, list[float]] = {}
    s0_logits_for_test_b: dict[str, torch.Tensor] = {}
    base_nats_n = None
    base_logits_n = None

    for sd in (0, 1, 2):
        b_xxs = load_bridge_side("nq", NQ_DIR, "XXS", str(sd), ckpt_file="latent_dt_scale_geom3s_ckpt.pt", device=dev)
        b_lg = load_bridge_side("nq", NQ_DIR, "L_geom", str(sd), ckpt_file="latent_dt_scale_geom3s_ckpt.pt", device=dev)
        st = b_xxs.stats
        Hn_real = ((H_q_s3_raw.float() - st.h_mu.float()) / st.h_rms.float()).to(torch.bfloat16)
        Hn_dm = ((H_q_s3_dm_raw.float() - st.h_mu.float()) / st.h_rms.float()).to(torch.bfloat16)
        Hn_wr = Hn_real[n_wr_perm]
        Cn_real = (C_q_s3_raw.float() - st.conf_mu.float()) / st.conf_sd.float()
        Cn_dm = torch.cat([dm_c_by_dom[d] for d in n_doms], dim=0)
        Cn_wr = Cn_real[n_wr_perm]

        tr_map = {
            "XXS_real": b_xxs.module, "XXS_dm": b_xxs.module, "XXS_wr": b_xxs.module,
            "L_geom_real": b_lg.module, "L_geom_dm": b_lg.module, "L_geom_wr": b_lg.module,
            "GeomScalar_real": gs_nq_models[sd], "GeomScalar_dm": gs_nq_models[sd], "GeomScalar_wr": gs_nq_models[sd],
        }
        hd_map = {
            "XXS_real": Hn_real, "XXS_dm": Hn_dm, "XXS_wr": Hn_wr,
            "L_geom_real": Hn_real, "L_geom_dm": Hn_dm, "L_geom_wr": Hn_wr,
            "GeomScalar_real": H_q_s3_raw, "GeomScalar_dm": H_q_s3_dm_raw, "GeomScalar_wr": H_q_s3_wr_raw,
        }
        hdr_map = {
            "XXS_real": H_q_s3_raw, "XXS_dm": H_q_s3_dm_raw, "XXS_wr": H_q_s3_wr_raw,
            "L_geom_real": H_q_s3_raw, "L_geom_dm": H_q_s3_dm_raw, "L_geom_wr": H_q_s3_wr_raw,
            "GeomScalar_real": H_q_s3_raw, "GeomScalar_dm": H_q_s3_dm_raw, "GeomScalar_wr": H_q_s3_wr_raw,
        }
        cf_map = {
            "XXS_real": Cn_real, "XXS_dm": Cn_dm, "XXS_wr": Cn_wr,
            "L_geom_real": Cn_real, "L_geom_dm": Cn_dm, "L_geom_wr": Cn_wr,
            "GeomScalar_real": Cn_real, "GeomScalar_dm": Cn_dm, "GeomScalar_wr": Cn_wr,
        }
        if self_nq_models is not None:
            tr_map["SelfDonor_real"] = self_nq_models[sd]
            tr_map["SelfDonor_wr"] = self_nq_models[sd]
            hd_map["SelfDonor_real"] = nc["H_n_self"]
            hd_map["SelfDonor_wr"] = nc["H_n_self"][n_wr_perm]
            hdr_map["SelfDonor_real"] = nc["H_n_self"]
            hdr_map["SelfDonor_wr"] = nc["H_n_self"][n_wr_perm]
            cf_map["SelfDonor_real"] = torch.zeros(len(n_srcs), 3)
            cf_map["SelfDonor_wr"] = torch.zeros(len(n_srcs), 3)

        keep_lg = {"XXS_real", "XXS_dm", "XXS_wr", "L_geom_real", "L_geom_dm", "L_geom_wr", "GeomScalar_real", "GeomScalar_dm", "GeomScalar_wr"} if sd == 0 else set()
        ev = _eval_translators_with_full_logits(
            stack_n, tr_map, n_rows, n_pos, n_tgts, N_READER_LAYERS, hd_map, cf_map, pad_n,
            donor_raw_tensors=hdr_map, batch_windows=12, cond_batch=3, keep_logits_for=keep_lg,
        )
        if base_nats_n is None:
            base_nats_n = ev["nats"]["base"]
            base_logits_n = ev["logits_fp16"]["base"].float()
        if sd == 0:
            for k in keep_lg:
                s0_logits_for_test_b[k] = ev["logits_fp16"][k].float()
        for k, v in ev["nats"].items():
            if k != "base":
                nq_nats.setdefault(k, []).append(v)
                nq_gates.setdefault(k, []).append(ev["mean_gate"][k])

        # Also evaluate vgru_vertical router (seed sd) cleanly via midrouter.eval_mid_routers!
        b_vg = load_bridge_side("nq", NQ_DIR, "vgru_vertical", str(sd), device=dev)
        C_vg_real = (C_q_s3_raw.float() - b_vg.stats.conf_mu.float()) / b_vg.stats.conf_sd.float()
        C_vg_dm = torch.cat([dm_c_by_dom[d] for d in n_doms], dim=0)
        C_vg_wr = C_vg_real[n_wr_perm]
        projs = {
            "vgru_vertical_real": midrouter.SlotProjector(H_q_s3_raw, b_vg.W_eff, b_vg.b_eff, extra_gate=C_vg_real),
            "vgru_vertical_dm": midrouter.SlotProjector(H_q_s3_dm_raw, b_vg.W_eff, b_vg.b_eff, extra_gate=C_vg_dm),
            "vgru_vertical_wr": midrouter.SlotProjector(H_q_s3_wr_raw, b_vg.W_eff, b_vg.b_eff, extra_gate=C_vg_wr),
        }
        nats_vg, _ = midrouter.eval_mid_routers(
            stack_n, {k: b_vg.module for k in projs}, n_rows, n_pos, n_tgts, N_READER_LAYERS, projs, pad=pad_n, batch_windows=12
        )
        for k in projs:
            nq_nats.setdefault(k, []).append(nats_vg[k].cpu())
        print(f"  [sealed_v3/B Q->N seed {sd}] XXS={(nq_nats['XXS_real'][-1].mean()-base_nats_n.mean())/LN2:+.5f} | L_geom={(nq_nats['L_geom_real'][-1].mean()-base_nats_n.mean())/LN2:+.5f} | GeomScalar={(nq_nats['GeomScalar_real'][-1].mean()-base_nats_n.mean())/LN2:+.5f} | vgru={(nq_nats['vgru_vertical_real'][-1].mean()-base_nats_n.mean())/LN2:+.5f}", flush=True)

    # Compute Q->N contrasts (using paired `(target, donor)` clusters for ALL WrongDonor contrasts!)
    base_n_3s = base_nats_n.unsqueeze(0).expand(3, -1)
    nq_contrasts: dict[str, Any] = {}
    for arm in ("XXS", "L_geom", "GeomScalar", "vgru_vertical"):
        r3 = torch.stack(nq_nats[f"{arm}_real"], dim=0)
        d3 = torch.stack(nq_nats[f"{arm}_dm"], dim=0)
        w3 = torch.stack(nq_nats[f"{arm}_wr"], dim=0)
        nq_contrasts[f"{arm}_real_vs_solo"] = _paired_ci_summary(r3, base_n_3s, n_srcs, n_doms)
        nq_contrasts[f"{arm}_real_vs_dm"] = _paired_ci_summary(r3, d3, n_srcs, n_doms)
        nq_contrasts[f"{arm}_real_vs_wr_paired_cluster"] = _paired_ci_summary(r3, w3, n_wr_srcs, n_doms)
        nq_contrasts[f"{arm}_wr_vs_solo_paired_cluster"] = _paired_ci_summary(w3, base_n_3s, n_wr_srcs, n_doms)
    # Key head-to-head contrasts: XXS / L_geom vs 241-param GeomScalarGate & vs SelfDonor!
    nq_contrasts["XXS_minus_GeomScalar"] = _paired_ci_summary(
        torch.stack(nq_nats["XXS_real"], 0), torch.stack(nq_nats["GeomScalar_real"], 0), n_srcs, n_doms
    )
    nq_contrasts["L_geom_minus_GeomScalar"] = _paired_ci_summary(
        torch.stack(nq_nats["L_geom_real"], 0), torch.stack(nq_nats["GeomScalar_real"], 0), n_srcs, n_doms
    )
    if "SelfDonor_real" in nq_nats:
        sd3 = torch.stack(nq_nats["SelfDonor_real"], 0)
        nq_contrasts["SelfDonor_N_to_N_vs_solo"] = _paired_ci_summary(sd3, base_n_3s, n_srcs, n_doms)
        nq_contrasts["XXS_minus_SelfDonor"] = _paired_ci_summary(torch.stack(nq_nats["XXS_real"], 0), sd3, n_srcs, n_doms)

    # Spec Test B (Q -> N Divergence-Transport on sealed_v3!)
    n_tgts_flat = torch.tensor([t for ts in n_tgts for t in ts], dtype=torch.long)
    test_b_nq = _compute_test_b_divergence_transport(
        base_logits_n, s0_logits_for_test_b, n_tgts_flat, q_top1_in_n, n_srcs, n_doms
    )
    print(f"\n[sealed_v3/B] SPEC TEST B (Q->N Partner-Wrong Divergence-Transport):", flush=True)
    for k, v in test_b_nq.get("partner_wrong_disagree", {}).items():
        if isinstance(v, dict) and "delta_log2p_vs_solo" in v:
            d = v["delta_log2p_vs_solo"]
            print(f"  {k:18s}: Δlog2P(y_Q_wrong)={d['diff']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}] | top1_adopt={v['top1_adopt_rate']:.4f}", flush=True)

    # Save N-side L_geom seed-0 nats for AlwaysOn_Bi joint calculation, then free Nemotron!
    lg_n_s0_nats = nq_nats["L_geom_real"][0].clone()
    del lm_n, stack_n, gs_nq_models, self_nq_models, base_logits_n, s0_logits_for_test_b
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # =========================================================================
    # STEP 2C: Load Qwen3-30B ONCE on GPU 0 -> Reverse N->Q + AlwaysOn_Bi + Reverse Test B!
    # =========================================================================
    print(f"\n[sealed_v3/C] Loading frozen Qwen3-30B-A3B-Base on {dev} for N->Q + AlwaysOn_Bi + Reverse Test B...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev)
    stack_q = HFStack(lm_q)

    # Map Nemotron's solo top-1 predicted token string -> exact single token ID in Qwen3's vocab (for Reverse Test B!)
    n_top1_in_q: list[int | None] = []
    for tid in nc["n_solo_top1_at_q"].tolist():
        piece = tok_n.decode([tid], skip_special_tokens=False)
        q_enc = tok_q.encode(piece, add_special_tokens=False)
        n_top1_in_q.append(int(q_enc[0]) if len(q_enc) == 1 and tok_q.decode(q_enc, skip_special_tokens=False) == piece else None)

    # Build v2 QN fit-only domain means + train 3-seed GeomScalarGate_QN (251 params) strictly on v2 fit/val!
    plan_v2_qn = json.loads((QN_DIR / "plan.json").read_text())
    n_fit_qn = sum(len(w["samples"]) for w in plan_v2_qn["splits"]["fit"])
    n_val_qn = sum(len(w["samples"]) for w in plan_v2_qn["splits"]["val"])
    da_qn = torch.load(QN_DIR / "donor_all.pt", map_location="cpu", weights_only=False, mmap=True)
    da_qn_all = da_qn["all"]
    H_qn_all = _stack_family_raw(da_qn_all, N_DONOR_LAYERS, "moe_cum")
    C_qn_all = da_qn_all.get("conf")
    b_mg = load_bridge_side("qn", QN_DIR, "M_geom", "0", ckpt_file="latent_dt_scale_geom_qn_ckpt.pt", device=dev)
    b_xxs_q = load_bridge_side("qn", QN_DIR, "XXS", "0", ckpt_file="latent_dt_scale_geom_qn_ckpt.pt", device=dev)
    b_lg_q = load_bridge_side("qn", QN_DIR, "L_geom", "0", ckpt_file="latent_dt_scale_geom_qn_ckpt.pt", device=dev)
    st_q = b_mg.stats
    if C_qn_all is None:
        C_qn_fit = torch.zeros(n_fit_qn, 3)
        C_qn_val = torch.zeros(n_val_qn, 3)
    else:
        C_qn_fit = (C_qn_all[:n_fit_qn].float() - st_q.conf_mu.float()) / st_q.conf_sd.float()
        C_qn_val = (C_qn_all[n_fit_qn : n_fit_qn + n_val_qn].float() - st_q.conf_mu.float()) / st_q.conf_sd.float()
    H_qn_fit = H_qn_all[:n_fit_qn].clone()
    H_qn_val = H_qn_all[n_fit_qn : n_fit_qn + n_val_qn].clone()
    fit_doms_qn = [w["domain"] for w in plan_v2_qn["splits"]["fit"] for _ in w["samples"]]
    dm_n_by_dom = {d: H_qn_fit[[i for i, x in enumerate(fit_doms_qn) if x == d]].float().mean(0, keepdim=True) for d in md.DOMAINS_5}
    dm_cn_by_dom = {d: C_qn_fit[[i for i, x in enumerate(fit_doms_qn) if x == d]].float().mean(0, keepdim=True) for d in md.DOMAINS_5}
    del da_qn, da_qn_all, H_qn_all, C_qn_all

    rg_qn = torch.load(QN_DIR / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
    gs_qn_models = _train_geom_scalar_3s(
        stack_q, QN_DIR, Q_READER_LAYERS, N_DONOR_LAYERS, rg_qn["W_eff"], rg_qn["b_eff"],
        H_qn_fit, C_qn_fit, H_qn_val, C_qn_val, pad_q, steps=args.geom_steps, dev=dev,
        cache_path=out_dir / "geom_scalar_qn_3s_ckpt.pt",
    )

    H_n_s3_raw = nc["H_n_for_q"]
    C_n_s3_raw = nc["C_n_for_q"]
    H_n_s3_dm_raw = torch.cat([dm_n_by_dom[d] for d in q_doms], dim=0).to(torch.bfloat16)
    H_n_s3_wr_raw = H_n_s3_raw[q_wr_perm]
    Hn_q_real = ((H_n_s3_raw.float() - st_q.h_mu.float()) / st_q.h_rms.float()).to(torch.bfloat16)
    Hn_q_dm = ((H_n_s3_dm_raw.float() - st_q.h_mu.float()) / st_q.h_rms.float()).to(torch.bfloat16)
    Hn_q_wr = Hn_q_real[q_wr_perm]
    Cn_q_real = (C_n_s3_raw.float() - st_q.conf_mu.float()) / st_q.conf_sd.float()
    Cn_q_dm = torch.cat([dm_cn_by_dom[d] for d in q_doms], dim=0)
    Cn_q_wr = Cn_q_real[q_wr_perm]

    tr_q_map = {
        "M_geom_real": b_mg.module, "M_geom_dm": b_mg.module, "M_geom_wr": b_mg.module,
        "XXS_real": b_xxs_q.module, "XXS_wr": b_xxs_q.module,
        "L_geom_real": b_lg_q.module, "L_geom_wr": b_lg_q.module,
        "GeomScalar_QN_s0_real": gs_qn_models[0], "GeomScalar_QN_s0_dm": gs_qn_models[0], "GeomScalar_QN_s0_wr": gs_qn_models[0],
        "GeomScalar_QN_s1_real": gs_qn_models[1], "GeomScalar_QN_s1_dm": gs_qn_models[1], "GeomScalar_QN_s1_wr": gs_qn_models[1],
        "GeomScalar_QN_s2_real": gs_qn_models[2], "GeomScalar_QN_s2_dm": gs_qn_models[2], "GeomScalar_QN_s2_wr": gs_qn_models[2],
    }
    hd_q_map = {
        "M_geom_real": Hn_q_real, "M_geom_dm": Hn_q_dm, "M_geom_wr": Hn_q_wr,
        "XXS_real": Hn_q_real, "XXS_wr": Hn_q_wr, "L_geom_real": Hn_q_real, "L_geom_wr": Hn_q_wr,
    }
    hdr_q_map = {
        "M_geom_real": H_n_s3_raw, "M_geom_dm": H_n_s3_dm_raw, "M_geom_wr": H_n_s3_wr_raw,
        "XXS_real": H_n_s3_raw, "XXS_wr": H_n_s3_wr_raw, "L_geom_real": H_n_s3_raw, "L_geom_wr": H_n_s3_wr_raw,
    }
    cf_q_map = {
        "M_geom_real": Cn_q_real, "M_geom_dm": Cn_q_dm, "M_geom_wr": Cn_q_wr,
        "XXS_real": Cn_q_real, "XXS_wr": Cn_q_wr, "L_geom_real": Cn_q_real, "L_geom_wr": Cn_q_wr,
    }
    for sd in (0, 1, 2):
        hd_q_map[f"GeomScalar_QN_s{sd}_real"] = H_n_s3_raw
        hd_q_map[f"GeomScalar_QN_s{sd}_dm"] = H_n_s3_dm_raw
        hd_q_map[f"GeomScalar_QN_s{sd}_wr"] = H_n_s3_wr_raw
        hdr_q_map[f"GeomScalar_QN_s{sd}_real"] = H_n_s3_raw
        hdr_q_map[f"GeomScalar_QN_s{sd}_dm"] = H_n_s3_dm_raw
        hdr_q_map[f"GeomScalar_QN_s{sd}_wr"] = H_n_s3_wr_raw
        cf_q_map[f"GeomScalar_QN_s{sd}_real"] = Cn_q_real
        cf_q_map[f"GeomScalar_QN_s{sd}_dm"] = Cn_q_dm
        cf_q_map[f"GeomScalar_QN_s{sd}_wr"] = Cn_q_wr

    keep_q_lg = {"M_geom_real", "M_geom_dm", "M_geom_wr", "GeomScalar_QN_s0_real", "GeomScalar_QN_s0_dm", "GeomScalar_QN_s0_wr"}
    ev_q = _eval_translators_with_full_logits(
        stack_q, tr_q_map, q_rows, q_pos, q_tgts, Q_READER_LAYERS, hd_q_map, cf_q_map, pad_q,
        donor_raw_tensors=hdr_q_map, batch_windows=12, cond_batch=4, keep_logits_for=keep_q_lg,
    )
    base_q = ev_q["nats"]["base"]
    qn_contrasts: dict[str, Any] = {
        "M_geom_real_vs_solo": _paired_ci_summary(ev_q["nats"]["M_geom_real"].unsqueeze(0), base_q.unsqueeze(0), q_srcs, q_doms),
        "M_geom_real_vs_dm": _paired_ci_summary(ev_q["nats"]["M_geom_real"].unsqueeze(0), ev_q["nats"]["M_geom_dm"].unsqueeze(0), q_srcs, q_doms),
        "M_geom_real_vs_wr_paired_cluster": _paired_ci_summary(ev_q["nats"]["M_geom_real"].unsqueeze(0), ev_q["nats"]["M_geom_wr"].unsqueeze(0), q_wr_srcs, q_doms),
        "XXS_real_vs_solo": _paired_ci_summary(ev_q["nats"]["XXS_real"].unsqueeze(0), base_q.unsqueeze(0), q_srcs, q_doms),
        "L_geom_real_vs_solo": _paired_ci_summary(ev_q["nats"]["L_geom_real"].unsqueeze(0), base_q.unsqueeze(0), q_srcs, q_doms),
    }
    gs_q_r3 = torch.stack([ev_q["nats"][f"GeomScalar_QN_s{sd}_real"] for sd in (0, 1, 2)], 0)
    gs_q_d3 = torch.stack([ev_q["nats"][f"GeomScalar_QN_s{sd}_dm"] for sd in (0, 1, 2)], 0)
    gs_q_w3 = torch.stack([ev_q["nats"][f"GeomScalar_QN_s{sd}_wr"] for sd in (0, 1, 2)], 0)
    base_q_3s = base_q.unsqueeze(0).expand(3, -1)
    qn_contrasts["GeomScalar_QN_real_vs_solo"] = _paired_ci_summary(gs_q_r3, base_q_3s, q_srcs, q_doms)
    qn_contrasts["GeomScalar_QN_real_vs_dm"] = _paired_ci_summary(gs_q_r3, gs_q_d3, q_srcs, q_doms)
    qn_contrasts["GeomScalar_QN_real_vs_wr_paired_cluster"] = _paired_ci_summary(gs_q_r3, gs_q_w3, q_wr_srcs, q_doms)

    # Exact AlwaysOn_Bi Joint contrast on aligned sealed_v3 tokens!
    idx_al = torch.tensor(n_flat_of_q_aligned, dtype=torch.long)
    joint_bi = 0.5 * (lg_n_s0_nats[idx_al] + ev_q["nats"]["M_geom_real"])
    joint_solo = 0.5 * (base_nats_n[idx_al] + base_q)
    qn_contrasts["AlwaysOn_Bi_Joint_vs_Solo"] = _paired_ci_summary(joint_bi.unsqueeze(0), joint_solo.unsqueeze(0), q_srcs, q_doms)

    # Reverse Spec Test B (N -> Q Divergence-Transport on Nemotron-WRONG positions!)
    q_tgts_flat = torch.tensor([t for ts in q_tgts for t in ts], dtype=torch.long)
    q_lg_map = {
        "M_geom_real": ev_q["logits_fp16"]["M_geom_real"].float(),
        "M_geom_dm": ev_q["logits_fp16"]["M_geom_dm"].float(),
        "M_geom_wr": ev_q["logits_fp16"]["M_geom_wr"].float(),
        "GeomScalar_QN_real": ev_q["logits_fp16"]["GeomScalar_QN_s0_real"].float(),
        "GeomScalar_QN_dm": ev_q["logits_fp16"]["GeomScalar_QN_s0_dm"].float(),
        "GeomScalar_QN_wr": ev_q["logits_fp16"]["GeomScalar_QN_s0_wr"].float(),
    }
    test_b_qn = _compute_test_b_divergence_transport(
        ev_q["logits_fp16"]["base"].float(), q_lg_map, q_tgts_flat, n_top1_in_q, q_srcs, q_doms
    )

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "gpu_name": torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
        "sealed_v3_meta": {
            "n_docs": len(wins),
            "n_pos_nemotron": len(n_srcs),
            "n_pos_qwen_aligned": len(q_srcs),
            "n_prior_sources_excluded": plan["n_touched_excluded"],
            "zero_source_overlap": True,
            "zero_200char_shingle_overlap": True,
            "counts": plan["counts"],
        },
        "geom_scalar_params": {"nq": 241, "qn": 251},
        "nq_contrasts_bpt": nq_contrasts,
        "nq_mean_gates": {k: round(sum(v) / len(v), 4) for k, v in nq_gates.items()},
        "qn_and_bi_contrasts_bpt": qn_contrasts,
        "qn_mean_gates": ev_q["mean_gate"],
        "spec_test_b_divergence_transport": {"Q_to_N": test_b_nq, "N_to_Q": test_b_qn},
    }
    out_p = out_dir / "sealed_v3_confirm_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print("\n=== SEALED_V3 CONFIRMATION HEADLINES (b/t) ===", flush=True)
    for k, v in nq_contrasts.items():
        p = v["pooled"]
        print(f"  [Q->N] {k:42s} {p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]", flush=True)
    for k, v in qn_contrasts.items():
        p = v["pooled"]
        print(f"  [N->Q] {k:42s} {p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]", flush=True)
    print(f"\n[sealed_v3] Done in {summary['elapsed_s']}s -> {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
