"""Definitive partner-shift evaluation for trained Rung-1 routers (``blammoe/pilot/shift.py``).

Answers definitively whether merging Qwen's routed MoE experts (or residuals) via our trained
multi-layer routers changes Nemotron's output distribution specifically toward Qwen — independent
of whether CE improves — across native 131k token space, exact 256-way common next-byte space,
and multi-byte continuation compatibility, plus concrete real token-flip examples.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \\
      scripts/pilot_midrouter_shift.py configs/pilot_qn.yaml probe_nq_zh2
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
from blammoe.pilot import midprobe, midrouter, probe, shift
from blammoe.pilot import vocab_bridge as vb
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_midprobe import _auto_bw, _donor_multi_carriers, _split_train_sources, _window_inputs
from scripts.pilot_probe import _check_data, _rows, hf_id_of, splits
from scripts.pilot_probe_bridge import known_bytes

TOP_K = 128


@torch.no_grad()
def _partner_eval_ruler(
    resid_norm: torch.Tensor,
    q_head_w: torch.Tensor,
    spell_r: list[bytes],
    spell_d: list[bytes],
    known: list[bytes],
    dev: torch.device,
    batch: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, vb.MassTable]:
    """Compute Qwen's exact next-token top-K, exact 256-way next-byte probs (over ALL 152k tokens),
    and ``MassTable`` compatibility against Nemotron's 131k vocab (purely as an evaluation ruler)."""
    bid_d, has_d = shift.first_byte_index(spell_d)
    w = q_head_w.float().to(dev)
    top_ps, top_is, p_bytes = [], [], []
    for s in range(0, len(resid_norm), batch):
        logits = F.linear(resid_norm[s:s + batch].float().to(dev), w)
        probs = F.softmax(logits, dim=-1)
        tp, ti = probs.topk(min(TOP_K, probs.shape[-1]), dim=-1)
        top_ps.append(tp.cpu())
        top_is.append(ti.cpu())
        p_bytes.append(shift.project_first_byte(probs, bid_d, has_d).cpu())
    top_p = torch.cat(top_ps)
    top_i = torch.cat(top_is)
    p_byte = torch.cat(p_bytes)

    trie = vb.ByteTrie(spell_r)
    items = []
    for i in range(len(resid_norm)):
        dlist = [(spell_d[int(top_i[i, k])], float(top_p[i, k])) for k in range(top_i.shape[1])]
        items.append(vb.compatible_mass(trie, dlist, known[i]))
    table = vb.MassTable(trie, items)
    return top_i, top_p, p_byte, table


def _decode_b(b: bytes) -> str:
    return b.decode("utf-8", errors="replace").replace("\n", "\\n")


def _extract_examples(
    raw: dict[str, torch.Tensor],
    weights_ok: dict[int, torch.Tensor],
    wins: list[dict],
    texts: dict[int, str],
    spell_r: list[bytes],
    spell_d: list[bytes],
    known: list[bytes],
    donor_top1: list[int],
    tgts_flat: list[int],
    r_layers: list[int],
    max_examples: int = 12,
) -> list[dict]:
    """Find concrete real positions where solo top-1 disagreed with Qwen top-1 and merging flipped
    Nemotron's greedy top-1 output specifically into agreement with Qwen's top-1."""
    ts, tm, t0 = raw["top1_solo"].tolist(), raw["top1_merged"].tolist(), raw["top1_mean"].tolist()
    js_v = raw["js_shift"].tolist()
    meta = [(r["window"], r["source"], s[1]) for r in wins for s in r["samples"]]
    cands = []
    for i in range(len(ts)):
        if ts[i] == tm[i] or len(known[i]) != 0:
            continue
        b_s, b_m, b_0, b_q = spell_r[ts[i]], spell_r[tm[i]], spell_r[t0[i]], spell_d[donor_top1[i]]
        if not b_s or not b_m or not b_q:
            continue
        solo_eq = shift.tokens_compatible(b_s, b"", b_q)
        merg_eq = shift.tokens_compatible(b_m, b"", b_q)
        mean_eq = shift.tokens_compatible(b_0, b"", b_q)
        if (not solo_eq) and merg_eq and (not mean_eq):
            cands.append((js_v[i], i))
    cands.sort(reverse=True)
    seen_src = set()
    out = []
    for js_i, i in cands:
        w, src, p = meta[i]
        if src in seen_src:
            continue
        seen_src.add(src)
        prefix = texts[w][max(0, p - 24):p].replace("\n", "\\n")
        gates = {str(l): round(1.0 - float(weights_ok[l][i, 0]), 3) for l in r_layers}
        out.append({
            "source": src,
            "prefix_tail": prefix,
            "solo_top1": _decode_b(spell_r[ts[i]]),
            "merged_top1": _decode_b(spell_r[tm[i]]),
            "mean_top1": _decode_b(spell_r[t0[i]]),
            "qwen_top1": _decode_b(spell_d[donor_top1[i]]),
            "true_next": _decode_b(spell_r[tgts_flat[i]]),
            "js_bits": round(js_i, 4),
            "gates_open": gates,
        })
        if len(out) >= max_examples:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Definitive partner-shift evaluation for Rung-1 routers.")
    ap.add_argument("config")
    ap.add_argument("probe")
    ap.add_argument("--max-samples", type=int, default=140)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = PilotConfig.from_yaml(args.config)
    spec = cfg.probe(args.probe)
    out = Path(cfg.out_dir) / spec.name
    mid_dir = out / "midprobe"
    P = json.loads((out / "plan.json").read_text())
    _check_data(cfg, spec, P)

    J_rtr = json.loads((mid_dir / "midrouter.json").read_text())
    ckpt = torch.load(mid_dir / "midrouter_ckpt.pt", map_location="cpu", weights_only=False)
    MD = torch.load(mid_dir / "mid_donor.pt", map_location="cpu", weights_only=False)
    MR = torch.load(mid_dir / "mid_reader.pt", map_location="cpu", weights_only=False)

    r_layers = J_rtr["reader_layers"]
    d_layers = J_rtr["donor_layers"]
    slot_sets = J_rtr["slot_sets"]
    d_proj = J_rtr["train_args"]["d_proj"]
    dropout = J_rtr["train_args"]["dropout"]

    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.reader]))
    tok_d = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[spec.donor]))
    pad = pad_id(tok_r)

    tr_wins, ev_wins = _rows(P, "train"), _rows(P, "eval")
    wsp, ssp = _split_train_sources(tr_wins, spec.seed, 0.1, 0.1)
    fit_i, val_i, vir_i = ssp["fit"], ssp["val"], ssp["virgin"]
    vir_wins = [tr_wins[i] for i in wsp["virgin"]]

    sp = splits(cfg, spec)
    tr_jl, _, tr_texts, _ = sp["train"]
    ev_jl, _, ev_texts, _ = sp["eval"]
    tr_vr, tr_vd = load_views(views_path(tr_jl, spec.reader)), load_views(views_path(tr_jl, spec.donor))
    ev_vr, ev_vd = load_views(views_path(ev_jl, spec.reader)), load_views(views_path(ev_jl, spec.donor))

    vir_rows, vir_pos, vir_tgts = _window_inputs(vir_wins, tr_vr)
    ev_rows, ev_pos, ev_tgts = _window_inputs(ev_wins, ev_vr)
    vir_wlist = [r["window"] for r in vir_wins for _ in r["samples"]]
    vir_wrong, vir_clusters = probe.pair_partner(vir_wlist, {r["window"]: r["source"] for r in vir_wins}, spec.pair_seeds[0])
    ev_wlist = [r["window"] for r in ev_wins for _ in r["samples"]]
    ev_wrong, ev_clusters = probe.pair_partner(ev_wlist, {r["window"]: r["source"] for r in ev_wins}, spec.pair_seeds[0])
    vir_wt, ev_wt = torch.tensor(vir_wrong, dtype=torch.long), torch.tensor(ev_wrong, dtype=torch.long)
    vir_srcs = [r["source"] for r in vir_wins for _ in r["samples"]]
    ev_srcs = [r["source"] for r in ev_wins for _ in r["samples"]]

    # Load Qwen's lm_head weight ONLY (fast, no 30B Qwen load!) to build exact partner eval ruler
    q_dense = torch.load(Path(cfg.models[spec.donor]) / "dense.pt", map_location="cpu", weights_only=True)
    q_head_w = q_dense["lm_head.weight"]
    n_head_r = json.loads((Path(cfg.models[spec.reader]) / "config.json").read_text())["vocab_size"]
    spell_r = vb.vocab_bytes(tok_r, n_head_r)
    spell_d = vb.vocab_bytes(tok_d, q_head_w.shape[0])

    kb_vir = known_bytes(vir_wins, tr_texts, tr_vr, tr_vd, spell_r, spell_d)["fresh"]
    kb_ev = known_bytes(ev_wins, ev_texts, ev_vr, ev_vd, spell_r, spell_d)["fresh"]
    print(f"Building exact Qwen eval rulers (virgin aligned={sum(len(k)==0 for k in kb_vir)}/{len(kb_vir)}, "
          f"eval aligned={sum(len(k)==0 for k in kb_ev)}/{len(kb_ev)})...", flush=True)
    ruler_vir = _partner_eval_ruler(MD["train"]["resid_norm"][vir_i], q_head_w, spell_r, spell_d, kb_vir, dev)
    ruler_ev = _partner_eval_ruler(MD["eval"]["resid_norm"], q_head_w, spell_r, spell_d, kb_ev, dev)
    del q_dense, q_head_w
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Refit the deterministic WP4 ridge projections on fit_i (exact same seed/data as pilot_midrouter.py)
    c_tr_all = _donor_multi_carriers(MD["train"], d_layers)
    c_ev = _donor_multi_carriers(MD["eval"], d_layers)
    variant_specs = [
        ("moe_cum_geom", "moe_cum", True),
        ("moe_cum_content", "moe_cum", False),
        ("moe_cum_safe", "moe_cum", False),
        ("resid_content", "resid", False),
        ("resid_safe", "resid", False),
    ]
    needed_c = sorted({cn for ss in ("moe_cum", "resid") for cn in slot_sets[ss]})
    p_vir_c, p_ev_c, p_vir_m, p_ev_m, p_vir_w, p_ev_w = {}, {}, {}, {}, {}, {}
    for ell in r_layers:
        x_tr = MR["train"]["layers"][ell]["x"].float()
        xf, xv = x_tr[fit_i].to(dev), x_tr[val_i].to(dev)
        for cn in needed_c:
            mod, _ = midprobe.fit_mid_ridge(
                c_tr_all[cn][fit_i].to(dev), xf, c_tr_all[cn][val_i].to(dev), xv,
                lambdas=(500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
            )
            mc = {k: v.cpu() for k, v in mod.items()}
            pv = midprobe.predict_mid_ridge(mc, c_tr_all[cn][vir_i])
            pe = midprobe.predict_mid_ridge(mc, c_ev[cn])
            pm = midprobe.predict_mid_ridge(mc, c_tr_all[cn][fit_i].mean(0, keepdim=True))
            p_vir_c[(ell, cn)] = pv.to(torch.bfloat16)
            p_ev_c[(ell, cn)] = pe.to(torch.bfloat16)
            p_vir_w[(ell, cn)] = pv[vir_wt].to(torch.bfloat16)
            p_ev_w[(ell, cn)] = pe[ev_wt].to(torch.bfloat16)
            p_vir_m[(ell, cn)] = pm.expand_as(pv).to(torch.bfloat16)
            p_ev_m[(ell, cn)] = pm.expand_as(pe).to(torch.bfloat16)
        del xf, xv
    del c_tr_all, c_ev, MD
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    def _stk(src, ss):
        return {ell: torch.stack([src[(ell, cn)] for cn in slot_sets[ss]], dim=1) for ell in r_layers}

    # Reconstruct trained routers from checkpoint
    routers = {}
    for vn, ss, gonly in variant_specs:
        rtr = midrouter.MultiLayerMidRouter(
            r_layers, MR["d"], n_slots=len(slot_sets[ss]),
            geom_only=gonly, d_proj=d_proj, dropout=dropout, null_bias_init=2.2,
        )
        rtr.load_state_dict(ckpt["routers"][vn])
        rtr.to(dev).eval()
        routers[vn] = rtr

    # Load frozen 30B Nemotron once and stream all logits through ShiftAccumulator!
    from blammoe.models.loader import load_quantized
    stack = HFStack(load_quantized(cfg.models[spec.reader], dev))
    min_l = r_layers[0]

    results = {"probe": spec.name, "reader_layers": r_layers, "donor_layers": d_layers, "splits": {}}
    for sp_name, wins_s, rows_s, pos_s, tgts_s, texts_s, kb_s, ruler_s, p_ok_d, p_mn_d, p_wr_d, srcs_s, cl_s in [
        ("virgin_test", vir_wins, vir_rows, vir_pos, vir_tgts, tr_texts, kb_vir, ruler_vir, p_vir_c, p_vir_m, p_vir_w, vir_srcs, vir_clusters),
        ("std_eval", ev_wins, ev_rows, ev_pos, ev_tgts, ev_texts, kb_ev, ruler_ev, p_ev_c, p_ev_m, p_ev_w, ev_srcs, ev_clusters),
    ]:
        top_i, top_p, p_byte, table = ruler_s
        p_ok = {vn: _stk(p_ok_d, ss) for vn, ss, _ in variant_specs}
        p_mn = {vn: _stk(p_mn_d, ss) for vn, ss, _ in variant_specs}
        p_wr = {vn: _stk(p_wr_d, ss) for vn, ss, _ in variant_specs}
        accs = {vn: shift.ShiftAccumulator(spell_r, spell_d, kb_s, top_i, top_p, p_byte, table) for vn, _, _ in variant_specs}
        w_ok_acc = {vn: {l: [] for l in r_layers} for vn, _, _ in variant_specs}

        bw = _auto_bw(wins_s, max_samples=args.max_samples)
        nonempty = [(r, ps, ts) for r, ps, ts in zip(rows_s, pos_s, tgts_s, strict=True) if ps]
        print(f"\nStreaming shift eval on {sp_name} ({len(nonempty)} windows, {len(kb_s)} samples, bw={bw})...", flush=True)
        off = 0
        with torch.no_grad():
            for s in range(0, len(nonempty), bw):
                chunk = nonempty[s:s + bw]
                rb = [c[0] for c in chunk]
                pb = [c[1] for c in chunk]
                M = sum(len(p) for p in pb)
                x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                    stack, rb, pb, [min_l], min_l + 1, pad
                )
                base_h = x_clean[min_l]
                # Solo logits
                hb = base_h.unsqueeze(0)
                for li in range(min_l + 1, stack.n_blocks):
                    hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
                logits_solo = stack.head(hb[0])
                del hb

                # Each variant's [ok, mean, wrong] propagated together as [3, M, D]
                for vn, _, _ in variant_specs:
                    rtr = routers[vn]
                    p_list = [
                        {l: pd[vn][l][off:off + M].to(device=dev, dtype=base_h.dtype) for l in r_layers}
                        for pd in (p_ok, p_mn, p_wr)
                    ]
                    h3, w_acc = midrouter._propagate_routers_batch(
                        stack, [rtr, rtr, rtr], base_h, past, win_idx, pos_idx, p_list, r_layers, return_weights=True
                    )
                    for l in r_layers:
                        w_ok_acc[vn][l].append(w_acc[l][0])
                    accs[vn].update(logits_solo, stack.head(h3[0]), stack.head(h3[1]), stack.head(h3[2]))
                    del h3, w_acc, p_list
                del logits_solo, past, x_clean, base_h
                off += M

        sp_res = {}
        tgts_flat = [t for ts in tgts_s for t in ts]
        donor_top1 = top_i[:, 0].tolist()
        for vn, _, _ in variant_specs:
            sm, raw = accs[vn].finalize(srcs_s, cl_s, targets=tgts_flat)
            w_cat = {l: torch.cat(w_ok_acc[vn][l]) for l in r_layers}
            sm["examples"] = _extract_examples(
                raw, w_cat, wins_s, texts_s, spell_r, spell_d, kb_s, donor_top1, tgts_flat, r_layers, max_examples=10
            )
            sp_res[vn] = sm
            ts_m = sm["token_space"]
            bs_m = sm["byte_space"]
            cc_m = sm["continuation_compat"]
            v = sm["verdict"]
            print(f"  [{sp_name:11s}] {vn:16s} | DEFINITIVE={v['DEFINITIVE_PARTNER_SHIFT']} "
                  f"| JS={ts_m['js_shift']['diff']:.4f} (spec={ts_m['js_specificity_vs_mean']['diff']:.4f}, dep={ts_m['js_dependence_vs_wrong']['diff']:.4f}) "
                  f"| top1_flip={ts_m['top1_flip']['diff']:.1%} "
                  f"| byte_attr={bs_m['attraction']['diff']:+.4f} (net={bs_m['net_attraction_vs_mean']['diff']:+.4f} [{bs_m['net_attraction_vs_mean']['lo']:+.4f},{bs_m['net_attraction_vs_mean']['hi']:+.4f}]) "
                  f"| compat={cc_m['gain_vs_solo']['diff']:+.4f} (vs_mean={cc_m['gain_vs_mean']['diff']:+.4f}) "
                  f"| adopt_disagree={cc_m['top1_adopt_on_disagree_merged']:.1%} vs mean={cc_m['top1_adopt_on_disagree_mean']:.1%} wr={cc_m['top1_adopt_on_disagree_wrong']:.1%}",
                  flush=True)
        results["splits"][sp_name] = sp_res

    # Print concrete virgin_test flip examples for pure routed-only MoE (moe_cum_safe)
    print("\n=== Concrete virgin_test Top-1 Flips Toward Qwen (100% Pure Routed-Only MoE: moe_cum_safe) ===", flush=True)
    for ex in results["splits"]["virgin_test"]["moe_cum_safe"]["examples"][:8]:
        print(f"  [{ex['source']}] ...{ex['prefix_tail']!r} | solo={ex['solo_top1']!r} -> merged={ex['merged_top1']!r} "
              f"(qwen={ex['qwen_top1']!r}, true={ex['true_next']!r}, mean={ex['mean_top1']!r}) | JS={ex['js_bits']:.3f} gates={ex['gates_open']}",
              flush=True)

    (mid_dir / "midrouter_shift.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    if dev.type == "cuda":
        print(f"\npeak VRAM {torch.cuda.max_memory_allocated(dev) / 1e9:.1f} GB", flush=True)
    print(f"MIDROUTER-SHIFT-DONE {spec.name} {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
