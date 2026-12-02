"""Parameter-Scaling Sweep for 30B↔30B Split-Composition Activation-Space Latent Transformer.

Sweeps `LatentTransformerHybrid30B` across a 6-point parameter ladder (~150k -> ~10M trainable params)
strictly on `b_train` paired activation alignment (ZERO `G_B`, ZERO `b_test`, ZERO text at inference),
evaluating on BOTH:
  - `cum_routed_only`: 100% frozen Qwen3-30B routed MoE experts ONLY (ZERO dense adapter delta — Rule 8 clean!)
  - `cum_combined`: `cum_routed_only + cum_adapter_delta` (reference)
Reports `UNSEEN_B` (384 queries, chance 3.85%, uniform CE 4.700 bits) with 24-bridge cluster-bootstrap
95% CIs, `cal_CE`, `raw_CE`, `seen_b`, and zero-shot Nemotron `L42` `(color, animal)` probes.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_split30b_param_scale.py configs/pilot_qn.yaml --seeds 0,1,2
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import midprobe, split_compose_30b as sc30
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id
from blammoe.toy.compose import fit_val_temperature
from scripts.pilot_probe import hf_id_of
from scripts.pilot_split30b_rule8_decomp import _bridge_cluster_bootstrap, _extract_decomposed_qwen
from scripts.pilot_split_compose_30b import (
    NEMO_HUB,
    NEMO_UPPER_MOE,
    QWEN_DONOR_LAYERS,
    QWEN_LORA_LAYERS,
    _step_nemo_upper,
)

LN2 = math.log(2.0)

TIERS = [
    ("XXS_2L_d16_r8",   dict(d_lat=16,  n_heads=2, n_enc=1, n_dec=1, rank=8,   self_rank=8)),
    ("XS_2L_d32_r16",   dict(d_lat=32,  n_heads=4, n_enc=1, n_dec=1, rank=16,  self_rank=8)),
    ("S_4L_d64_r24",    dict(d_lat=64,  n_heads=4, n_enc=2, n_dec=2, rank=24,  self_rank=8)),
    ("M_4L_d128_r48",   dict(d_lat=128, n_heads=4, n_enc=2, n_dec=2, rank=48,  self_rank=8)),
    ("L_6L_d256_r96",   dict(d_lat=256, n_heads=8, n_enc=3, n_dec=3, rank=96,  self_rank=8)),
    ("XL_8L_d384_r192", dict(d_lat=384, n_heads=8, n_enc=4, n_dec=4, rank=192, self_rank=8)),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="30B↔30B Split-Composition Parameter Scaling Sweep")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/split_compose_30b")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = sc30.NaturalSplitWorld30B.build(seed=42, ent_per_b=4)
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    ans_ids_n = [tok_n.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_t_n = torch.tensor(ans_ids_n, dtype=torch.long, device=dev)
    recs = {
        "train": world.comp_records(world.e_train, use_g_b=True),
        "val": world.comp_records(world.e_val, use_g_b=True),
        "seen_b": world.comp_records(world.e_test_seen_b, use_g_b=True),
        "unseen_b": world.comp_records(world.e_test_unseen_b, use_g_b=True),
    }

    # Extract & cache 100% Rule-8 frozen routed-only Qwen3 stream once (~25s)
    ro_cache_p = out_dir / "donor_a_routed_only_cache.pt"
    if ro_cache_p.exists():
        decomp = torch.load(ro_cache_p, map_location="cpu", weights_only=False)
    else:
        dc = torch.load(out_dir / "donor_a_30b_cache.pt", map_location="cpu", weights_only=False)
        lm_q = load_quantized(cfg.models["q"], dev)
        stack_q = HFStack(lm_q)
        lora_a = sc30.MoELoRAAdapter(QWEN_LORA_LAYERS, stack_q.d_model, rank=192, dropout=0.05).to(dev)
        lora_a.load_state_dict({k: v.to(dev) for k, v in dc["lora_a"].items()})
        lora_a.eval()
        decomp = {}
        for sp in ("train", "val", "seen_b", "unseen_b"):
            d_sp = _extract_decomposed_qwen(
                stack_q, [r["prompt"] for r in recs[sp]], [world.comp_prefix(r["e"]) for r in recs[sp]],
                tok_q, pad_q, QWEN_DONOR_LAYERS, lora_a,
            )
            decomp[sp] = {"cum_routed_only": d_sp["cum_routed_only"], "cum_combined": d_sp["cum_combined"]}
        torch.save(decomp, ro_cache_p)
        del lm_q, stack_q, lora_a
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)
    rc = torch.load(out_dir / "recv_b_upper_lora.pt", map_location="cpu", weights_only=False)
    lora_b = sc30.MoELoRAAdapter(NEMO_UPPER_MOE, stack_n.d_model, rank=128, dropout=0.05).to(dev)
    lora_b.load_state_dict({k: v.to(dev) for k, v in rc["lora_b"].items()})
    lora_b.eval()
    for p in lora_b.parameters():
        p.requires_grad_(False)

    with torch.no_grad(), lora_b.attach(stack_n):
        nat_p = [world.direct_op_prompt(b, op, use_g_b=True)[0] for b in range(world.n_bridge) for op in range(world.n_op)]
        nat_rows = [tok_n.encode(p, add_special_tokens=False) for p in nat_p]
        nat_pos = [[len(r) - 1] for r in nat_rows]
        xc_nat, _, _, _, _ = midprobe._clean_pass_with_past(stack_n, nat_rows, nat_pos, [NEMO_HUB], NEMO_HUB + 1, pad_n)
        h42_nat = xc_nat[NEMO_HUB].detach().float()

        rcache = {}
        for sp in ("train", "val", "seen_b", "unseen_b"):
            rows_s = [tok_n.encode(r["prompt"], add_special_tokens=False) for r in recs[sp]]
            pos_s = [[len(r) - 1] for r in rows_s]
            h42_l, pi_l, past_chunks = [], [], {}
            for i0 in range(0, len(rows_s), 128):
                xc, past_c, _, _, pi_c = midprobe._clean_pass_with_past(stack_n, rows_s[i0 : i0 + 128], pos_s[i0 : i0 + 128], [NEMO_HUB], NEMO_HUB + 1, pad_n)
                h42_l.append(xc[NEMO_HUB].detach()); pi_l.append(pi_c.detach().cpu())
                for li, pd in past_c.items():
                    past_chunks.setdefault(li, {})
                    for k, v in pd.items():
                        past_chunks[li].setdefault(k, []).append(v.detach().cpu())
            rcache[sp] = {
                "h42": torch.cat(h42_l, 0), "pi": torch.cat(pi_l, 0),
                "past": {li: {k: torch.cat(vs, 0) for k, vs in pd.items()} for li, pd in past_chunks.items()},
                "y": torch.tensor([r["y"] for r in recs[sp]], device=dev),
                "b": [r["b"] for r in recs[sp]],
                "b1": torch.tensor([r["b1"] for r in recs[sp]], device=dev),
                "b2": torch.tensor([r["b2"] for r in recs[sp]], device=dev),
            }

    # Zero-shot Nemotron L42 natural probe (b_train only)
    tr_bset = set(world.b_train)
    nat_b = [b for b in range(world.n_bridge) for _ in range(world.n_op)]
    m_tr = torch.tensor([b in tr_bset for b in nat_b], device=dev)
    nat_b1 = torch.tensor([b // 12 for b in nat_b], device=dev)
    nat_b2 = torch.tensor([b % 12 for b in nat_b], device=dev)
    p_mu = h42_nat[m_tr].mean(0, keepdim=True)
    p_sd = h42_nat[m_tr].std(0, keepdim=True).clamp_min(1e-5)
    p1 = nn.Linear(stack_n.d_model, 12, device=dev)
    p2 = nn.Linear(stack_n.d_model, 12, device=dev)
    op_p = torch.optim.AdamW(list(p1.parameters()) + list(p2.parameters()), lr=1e-2, weight_decay=0.1)
    for _ in range(400):
        op_p.zero_grad()
        xn = (h42_nat[m_tr] - p_mu) / p_sd
        (F.cross_entropy(p1(xn), nat_b1[m_tr]) + F.cross_entropy(p2(xn), nat_b2[m_tr])).backward()
        op_p.step()
    p1.eval(); p2.eval()

    @torch.no_grad()
    def _eval_logits(sp: str, h_in: torch.Tensor) -> torch.Tensor:
        N = len(h_in); outs = []
        with lora_b.attach(stack_n):
            for i0 in range(0, N, 128):
                ix = torch.arange(i0, min(N, i0 + 128))
                spast = {li: {k: v[ix].to(dev) for k, v in pd.items()} for li, pd in rcache[sp]["past"].items()}
                hf = _step_nemo_upper(stack_n, h_in[i0 : i0 + 128].to(torch.bfloat16), spast, torch.arange(len(ix), device=dev), rcache[sp]["pi"][ix].to(dev), NEMO_HUB)
                outs.append(stack_n.head(hf).float()[:, ans_t_n])
        return torch.cat(outs, 0)

    Y_tr = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["train"]]]
    Y_va = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["val"]]]
    y_mu = Y_tr.mean(0)
    D_q = int(decomp["train"]["cum_routed_only"].shape[-1])
    D_n = stack_n.d_model

    results = {}
    for stream in ("cum_routed_only", "cum_combined"):
        hf_tr = decomp["train"][stream][:, 1:].float()
        mu_f = hf_tr.mean(0, keepdim=True)
        rms_f = hf_tr.sub(mu_f).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
        Hn = {sp: ((decomp[sp][stream][:, 1:].float() - mu_f) / rms_f).to(dev) for sp in ("train", "val", "seen_b", "unseen_b")}
        K = int(Hn["train"].shape[1])

        print(f"\n=== 30B↔30B SPLIT-COMPOSITION PARAMETER SCALING ({stream}, {len(seeds)} seeds, UNSEEN_B=384, chance=3.85%) ===", flush=True)
        results[stream] = {}
        for tname, kw in TIERS:
            seed_rows = []
            corr_all, ce_cal_all = [], []
            for sd in seeds:
                torch.manual_seed(sd)
                mod = sc30.LatentTransformerHybrid30B(D_q, D_n, K, dropout=0.25, **kw).to(dev)
                with torch.no_grad():
                    mod.self_u.bias.copy_(y_mu)
                n_params = sum(p.numel() for p in mod.parameters() if p.requires_grad)
                opt = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=0.1)
                gen = torch.Generator(device=dev).manual_seed(sd + 101)
                best_vl, best_step = 1e18, 0
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                for stp in range(1, args.steps + 1):
                    prog = (stp - 1) / max(1, args.steps)
                    cur_lr = 2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr
                    ix = torch.randint(0, len(Y_tr), (128,), generator=gen, device=dev)
                    mod.train(); opt.zero_grad(set_to_none=True)
                    ph = mod(rcache["train"]["h42"][ix].float(), Hn["train"][ix])
                    loss = F.mse_loss(ph, Y_tr[ix]) + 0.5 * (1.0 - F.cosine_similarity(ph, Y_tr[ix], dim=-1).mean())
                    loss.backward(); torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0); opt.step()
                    if stp % 100 == 0 or stp == args.steps:
                        mod.eval()
                        with torch.no_grad():
                            vl = float(F.mse_loss(mod(rcache["val"]["h42"].float(), Hn["val"]), Y_va))
                        if vl < best_vl:
                            best_vl, best_step = vl, stp
                            best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
                mod.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); mod.eval()
                with torch.no_grad():
                    h_va = mod(rcache["val"]["h42"].float(), Hn["val"])
                    h_se = mod(rcache["seen_b"]["h42"].float(), Hn["seen_b"])
                    h_un = mod(rcache["unseen_b"]["h42"].float(), Hn["unseen_b"])
                    l_va = _eval_logits("val", h_va)
                    l_se = _eval_logits("seen_b", h_se)
                    l_un = _eval_logits("unseen_b", h_un)
                tv = fit_val_temperature(l_va, rcache["val"]["y"])
                with torch.no_grad():
                    y_un = rcache["unseen_b"]["y"]
                    corr = (l_un.argmax(-1) == y_un).float()
                    ce_cal_q = F.cross_entropy(l_un / tv, y_un, reduction="none") / LN2
                    ce_raw = float(F.cross_entropy(l_un, y_un) / LN2)
                    acc_se = float((l_se.argmax(-1) == rcache["seen_b"]["y"]).float().mean())
                    xn_u = (h_un.float() - p_mu) / p_sd
                    pj = float(((p1(xn_u).argmax(-1) == rcache["unseen_b"]["b1"]) & (p2(xn_u).argmax(-1) == rcache["unseen_b"]["b2"])).float().mean())
                corr_all.append(corr.cpu()); ce_cal_all.append(ce_cal_q.cpu())
                seed_rows.append({
                    "seed": sd, "best_step": best_step, "val_mse": round(best_vl, 5), "val_temp": round(tv, 4),
                    "unseen_acc": round(float(corr.mean()), 5), "unseen_ce_cal": round(float(ce_cal_q.mean()), 5),
                    "unseen_ce_raw": round(ce_raw, 5), "seen_acc": round(acc_se, 5), "zs_probe": round(pj, 4),
                })

            # Seed-averaged per-query correctness/CE -> 24-bridge cluster-bootstrap 95% CI!
            boot = _bridge_cluster_bootstrap(torch.stack(corr_all, 0).mean(0), torch.stack(ce_cal_all, 0).mean(0), rcache["unseen_b"]["b"])
            acc_m = sum(r["unseen_acc"] for r in seed_rows) / len(seed_rows)
            ce_m = sum(r["unseen_ce_cal"] for r in seed_rows) / len(seed_rows)
            raw_m = sum(r["unseen_ce_raw"] for r in seed_rows) / len(seed_rows)
            se_m = sum(r["seen_acc"] for r in seed_rows) / len(seed_rows)
            pr_m = sum(r["zs_probe"] for r in seed_rows) / len(seed_rows)
            vm_m = sum(r["val_mse"] for r in seed_rows) / len(seed_rows)
            results[stream][tname] = {
                "n_params": n_params, "config": kw,
                "unseen_acc_mean": round(acc_m, 5), "unseen_acc_bridge_ci95": boot["acc_ci95"],
                "unseen_ce_cal_mean": round(ce_m, 5), "unseen_ce_cal_bridge_ci95": boot["ce_ci95"],
                "unseen_ce_raw_mean": round(raw_m, 5), "seen_acc_mean": round(se_m, 5),
                "zs_probe_mean": round(pr_m, 4), "val_mse_mean": round(vm_m, 5),
                "per_seed": seed_rows,
            }
            print(
                f"  {tname:18s} | params={n_params:>10,d} | val_mse={vm_m:.4f} | "
                f"unseen_acc={acc_m*100:5.2f}% [{boot['acc_ci95'][0]*100:5.2f}%, {boot['acc_ci95'][1]*100:5.2f}%] | "
                f"cal_CE={ce_m:.3f} (raw={raw_m:.2f}) | seen={se_m*100:5.1f}% | probe={pr_m*100:5.1f}%",
                flush=True,
            )

    out_p = out_dir / "split30b_param_scale_summary.json"
    out_p.write_text(json.dumps({"seeds": seeds, "steps": args.steps, "results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"\nSaved {out_p} in {round(time.time() - t0, 1)}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
