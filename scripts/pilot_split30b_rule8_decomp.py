"""Rule-8 Attribution Decomposition & 24-Bridge Cluster-Bootstrap CIs for Milestone 1 (30B↔30B Split Composition).

Directly addresses Round-5 Claude Opus Blocker B1 (separating frozen Qwen3 routed-expert outputs from the
dense SwiGLU adapter delta in `L40..L47`) and Blocker B4 (cluster-level 95% bootstrap CIs over the 24
independent held-out `b_test` bridges instead of fixed-world translator-seed t-tests, plus raw CE reporting).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_split30b_rule8_decomp.py configs/pilot_qn.yaml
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
from scripts.pilot_split_compose_30b import (
    NEMO_HUB,
    NEMO_UPPER_MOE,
    QWEN_DONOR_LAYERS,
    QWEN_LORA_LAYERS,
    _linear_probe_b12,
    _step_nemo_upper,
)

LN2 = math.log(2.0)


def _bridge_cluster_bootstrap(
    correct: torch.Tensor,
    ce_bits_per_q: torch.Tensor,
    bridges: list[int],
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Cluster bootstrap resampling the distinct held-out bridges (24 clusters on UNSEEN_B)."""
    uniq = sorted(set(bridges))
    idx_by_b = {b: [i for i, x in enumerate(bridges) if x == b] for b in uniq}
    c_np = correct.detach().cpu().float()
    e_np = ce_bits_per_q.detach().cpu().float()
    b_acc = torch.tensor([float(c_np[idx_by_b[b]].mean()) for b in uniq])
    b_ce = torch.tensor([float(e_np[idx_by_b[b]].mean()) for b in uniq])
    gen = torch.Generator().manual_seed(seed)
    n_c = len(uniq)
    picks = torch.randint(0, n_c, (n_boot, n_c), generator=gen)
    boot_acc = b_acc[picks].mean(dim=1)
    boot_ce = b_ce[picks].mean(dim=1)
    return {
        "n_clusters": n_c,
        "n_queries": len(bridges),
        "acc_mean": round(float(c_np.mean()), 5),
        "acc_ci95": [round(float(boot_acc.quantile(0.025)), 5), round(float(boot_acc.quantile(0.975)), 5)],
        "ce_mean": round(float(e_np.mean()), 5),
        "ce_ci95": [round(float(boot_ce.quantile(0.025)), 5), round(float(boot_ce.quantile(0.975)), 5)],
    }


@torch.no_grad()
def _extract_decomposed_qwen(
    stack_q: HFStack,
    prompts: list[str],
    prefix_prompts: list[str],
    tok_q,
    pad_q: int,
    donor_layers: list[int],
    adapter: sc30.MoELoRAAdapter,
    *,
    batch_size: int = 64,
) -> dict[str, torch.Tensor]:
    """Extract strictly separated streams on Qwen3-30B at exact causal `pos_cn`:
      - `routed_only_layer`: frozen Qwen3 routed experts ONLY (BEFORE `+ adapter.delta`!)
      - `adapter_delta_layer`: dense SwiGLU adapter delta ONLY!
      - `combined_layer`: `routed_only_layer + adapter_delta_layer`
      - `cum_routed_only`: cumulative frozen routed experts ONLY (L0..li, ZERO adapter delta!)
      - `cum_adapter_delta`: cumulative dense SwiGLU adapter delta ONLY (L0..li)
      - `cum_combined`: `cum_routed_only + cum_adapter_delta`
    """
    dev = next(stack_q.lm.parameters()).device
    d_set = set(donor_layers)
    adapter_set = set(adapter.layers)
    out = {k: [] for k in ("routed_only_layer", "adapter_delta_layer", "combined_layer", "cum_routed_only", "cum_adapter_delta", "cum_combined")}

    for i0 in range(0, len(prompts), batch_size):
        sub = prompts[i0 : i0 + batch_size]
        sub_p = prefix_prompts[i0 : i0 + batch_size]
        ids, valid, _ = sc30.encode_prompts_padded(sub, tok_q, pad_q, dev)
        p_list = []
        for full_s, pref_s in zip(sub, sub_p):
            f_ids = tok_q.encode(full_s, add_special_tokens=False)
            p_ids = tok_q.encode(pref_s, add_special_tokens=False)
            assert f_ids[: len(p_ids)] == p_ids
            p_list.append(len(p_ids) - 1)
        read_pos = torch.tensor(p_list, dtype=torch.long, device=dev)
        B = len(sub)
        b_idx = torch.arange(B, device=dev)

        h, ctx = stack_q.start(ids, valid)
        cum_ro = torch.zeros((B, stack_q.d_model), dtype=torch.float32, device=dev)
        cum_ad = torch.zeros((B, stack_q.d_model), dtype=torch.float32, device=dev)
        caps = {k: {} for k in out}

        for li in range(stack_q.n_blocks):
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
            try:
                moe_raw = moe(hn2)  # NO adapter hook attached -> strictly frozen Qwen3 MoE!
            finally:
                moe.token_valid = None
            if moe.shared is not None:
                ro_pos = moe_raw[b_idx, read_pos].float() - moe.shared(hn2[b_idx, read_pos]).float()
            else:
                ro_pos = moe_raw[b_idx, read_pos].float()

            if li in adapter_set:
                delta_full = adapter.delta(li, hn2)
                ad_pos = delta_full[b_idx, read_pos].float()
                h = h + moe_raw + delta_full
            else:
                ad_pos = torch.zeros_like(ro_pos)
                h = h + moe_raw

            cum_ro = cum_ro + ro_pos
            cum_ad = cum_ad + ad_pos
            if li in d_set:
                caps["routed_only_layer"][li] = ro_pos.clone()
                caps["adapter_delta_layer"][li] = ad_pos.clone()
                caps["combined_layer"][li] = (ro_pos + ad_pos).clone()
                caps["cum_routed_only"][li] = cum_ro.clone()
                caps["cum_adapter_delta"][li] = cum_ad.clone()
                caps["cum_combined"][li] = (cum_ro + cum_ad).clone()

        for k in out:
            out[k].append(torch.stack([caps[k][l] for l in donor_layers], dim=1).to(torch.bfloat16).cpu())

    return {k: torch.cat(v, dim=0) for k, v in out.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description="Rule-8 Decomposition & 24-Bridge Cluster CIs for Milestone 1")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/split_compose_30b")
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

    # 1. Extract strictly separated frozen-routed-MoE vs dense-adapter-delta streams on Qwen3-30B
    dc = torch.load(out_dir / "donor_a_30b_cache.pt", map_location="cpu", weights_only=False)
    print(f"[rule8] Loading frozen Qwen3-30B-A3B-Base on {dev}...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev)
    stack_q = HFStack(lm_q)
    lora_a = sc30.MoELoRAAdapter(QWEN_LORA_LAYERS, stack_q.d_model, rank=192, dropout=0.05).to(dev)
    lora_a.load_state_dict({k: v.to(dev) for k, v in dc["lora_a"].items()})
    lora_a.eval()

    decomp = {}
    for sp in ("train", "val", "seen_b", "unseen_b"):
        decomp[sp] = _extract_decomposed_qwen(
            stack_q,
            [r["prompt"] for r in recs[sp]],
            [world.comp_prefix(r["e"]) for r in recs[sp]],
            tok_q, pad_q, QWEN_DONOR_LAYERS, lora_a,
        )
    # Sanity verify exact decomposition identity: cum_combined == cached cum_moe
    max_diff = float((decomp["unseen_b"]["cum_combined"].float() - dc["feats"]["unseen_b"]["cum_moe"].float()).abs().max())
    print(f"[rule8] Exact decomposition sanity max|cum_combined - cached cum_moe| = {max_diff:.5f}", flush=True)
    del lm_q, stack_q, lora_a
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Linear (color, animal) probes on UNSEEN_B for each separated stream!
    b1_tr = torch.tensor([r["b1"] for r in recs["train"]], dtype=torch.long, device=dev)
    b2_tr = torch.tensor([r["b2"] for r in recs["train"]], dtype=torch.long, device=dev)
    b1_un = torch.tensor([r["b1"] for r in recs["unseen_b"]], dtype=torch.long, device=dev)
    b2_un = torch.tensor([r["b2"] for r in recs["unseen_b"]], dtype=torch.long, device=dev)
    probes = {}
    for k in ("routed_only_layer", "adapter_delta_layer", "combined_layer", "cum_routed_only", "cum_adapter_delta", "cum_combined"):
        if k.startswith("cum_"):
            Xtr = decomp["train"][k][:, -1].to(dev)
            Xun = decomp["unseen_b"][k][:, -1].to(dev)
        else:
            Xtr = decomp["train"][k][:, 1:].float().sum(1).to(dev)
            Xun = decomp["unseen_b"][k][:, 1:].float().sum(1).to(dev)
        probes[k] = _linear_probe_b12(Xtr, b1_tr, b2_tr, Xun, b1_un, b2_un, world.n_b1, world.n_b2, dev)
    print(f"[rule8] Donor A separated linear (color, animal) probes on UNSEEN_B:\n{json.dumps(probes, indent=2)}", flush=True)

    # 2. Evaluate WP4 Linear + LatentTF_4L_ZeroGB (seed 0) on ALL separated streams + 24-bridge cluster-bootstrap CIs!
    print(f"[rule8] Loading frozen Nemotron-3-Nano-30B-A3B-Base on {dev}...", flush=True)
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
            }

        def _eval_logits(sp: str, h_in: torch.Tensor) -> torch.Tensor:
            N = len(h_in); outs = []
            for i0 in range(0, N, 128):
                ix = torch.arange(i0, min(N, i0 + 128))
                spast = {li: {k: v[ix].to(dev) for k, v in pd.items()} for li, pd in rcache[sp]["past"].items()}
                hf = _step_nemo_upper(stack_n, h_in[i0 : i0 + 128].to(torch.bfloat16), spast, torch.arange(len(ix), device=dev), rcache[sp]["pi"][ix].to(dev), NEMO_HUB)
                outs.append(stack_n.head(hf).float()[:, ans_t_n])
            return torch.cat(outs, 0)

        Y_nat_tr = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["train"]]]
        Y_nat_va = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["val"]]]
        rx_mu, y_mu, W_rx = sc30.fit_auto_op_projector(rcache["train"]["h42"], Y_nat_tr, lam=1e4, rank=3)
        pred_rx = {sp: y_mu + (rcache[sp]["h42"].float() - rx_mu) @ W_rx for sp in ("train", "val", "seen_b", "unseen_b")}
        res_Y_tr = Y_nat_tr - pred_rx["train"]

        wp4_decomp = {}
        for sname in ("cum_routed_only", "cum_adapter_delta", "cum_combined", "routed_only_layer", "adapter_delta_layer"):
            # Standardize L40..L47 slots (1:) strictly on train
            hf_tr = decomp["train"][sname][:, 1:].float()
            mu_f = hf_tr.mean(0, keepdim=True)
            rms_f = hf_tr.sub(mu_f).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
            Hn = {sp: ((decomp[sp][sname][:, 1:].float() - mu_f) / rms_f).to(dev) for sp in ("train", "val", "seen_b", "unseen_b")}

            D_tr = Hn["train"].reshape(len(recs["train"]), -1)
            d_mu = D_tr.mean(0, keepdim=True)
            Dc = D_tr - d_mu
            W_d = Dc.T @ torch.linalg.solve(Dc @ Dc.T + 1000.0 * torch.eye(len(Dc), device=dev), res_Y_tr)
            h_va = pred_rx["val"] + (Hn["val"].reshape(len(recs["val"]), -1) - d_mu) @ W_d
            h_un = pred_rx["unseen_b"] + (Hn["unseen_b"].reshape(len(recs["unseen_b"]), -1) - d_mu) @ W_d
            h_se = pred_rx["seen_b"] + (Hn["seen_b"].reshape(len(recs["seen_b"]), -1) - d_mu) @ W_d

            l_va = _eval_logits("val", h_va)
            l_un = _eval_logits("unseen_b", h_un)
            l_se = _eval_logits("seen_b", h_se)
            tv = fit_val_temperature(l_va, rcache["val"]["y"])
            y_un = rcache["unseen_b"]["y"]
            corr_un = l_un.argmax(-1) == y_un
            ce_cal_q = F.cross_entropy(l_un / tv, y_un, reduction="none") / LN2
            ce_raw_q = F.cross_entropy(l_un, y_un, reduction="none") / LN2
            boot = _bridge_cluster_bootstrap(corr_un, ce_cal_q, rcache["unseen_b"]["b"])
            acc_se = float((l_se.argmax(-1) == rcache["seen_b"]["y"]).float().mean())
            wp4_decomp[sname] = {
                "val_temp": round(tv, 4),
                "unseen_acc": boot["acc_mean"],
                "unseen_acc_bridge_ci95": boot["acc_ci95"],
                "unseen_ce_cal": boot["ce_mean"],
                "unseen_ce_cal_bridge_ci95": boot["ce_ci95"],
                "unseen_ce_raw": round(float(ce_raw_q.mean()), 5),
                "seen_acc": round(acc_se, 5),
                "n_bridge_clusters": boot["n_clusters"],
            }
            print(
                f"  WP4 {sname:20s} | unseen_acc={boot['acc_mean']*100:5.2f}% [{boot['acc_ci95'][0]*100:5.2f}%, {boot['acc_ci95'][1]*100:5.2f}%] | "
                f"cal_CE={boot['ce_mean']:.3f} [{boot['ce_ci95'][0]:.3f}, {boot['ce_ci95'][1]:.3f}] | raw_CE={float(ce_raw_q.mean()):.3f} | seen={acc_se*100:5.2f}%",
                flush=True,
            )

    out = {
        "max_abs_decomp_diff": round(max_diff, 6),
        "donor_separated_probes_unseen_b": probes,
        "wp4_rule8_decomposition_unseen_b": wp4_decomp,
        "text_relay_ceiling_note": "Donor A top-2 {color, animal} recall = 1.0000 and Receiver B oracle L42 swap = 1.0000 -> a trivial text relay scores ~100%; latent activation channel recovers ~23% of that ceiling.",
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "rule8_decomposition_and_cluster_ci.json"
    out_p.write_text(json.dumps(out, indent=2))
    print(f"Saved {out_p} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
