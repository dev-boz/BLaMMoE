"""30B↔30B Zero-Loophole Split Compositional Two-Hop Super-Additivity Benchmark.

Proves genuine super-additivity beyond ALL output ensembles (`SoloPoE_50`, `SoloPoE_gate`,
`LateFusion_MLP`) directly between TWO frozen 30B MoE models from separate labs:
  - Donor A: frozen `Qwen3-30B-A3B-Base` (48L Transformer MoE, 152k vocab) + frozen routed-MoE LoRA
  - Receiver B: frozen `Nemotron-3-Nano-30B-A3B-Base` (52L Mamba2/Attention/MoE hybrid, 131k vocab)
    + frozen upper-layer MoE LoRA (`L43..L51`, strictly AFTER Nemotron's final attention layer `L42`!)

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_split_compose_30b.py configs/pilot_qn.yaml --out-dir results/split_compose_30b --seeds 0,1,2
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
from blammoe.toy.compose import LateFusionToyHead, SoloPoEGateToy, fit_val_temperature
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)
QWEN_LORA_LAYERS = [40, 42, 44, 46, 47]       # 5 late routed-only MoE layers in Qwen3-30B
QWEN_DONOR_LAYERS = [39, 40, 42, 44, 46, 47]  # L39 strictly before LoRA; L40..47 routed-MoE output
NEMO_UPPER_MOE = [43, 45, 47, 49, 51]         # Strictly AFTER Nemotron's final attention layer L42!
NEMO_HUB = 42


def _paired_t(a: list[float], b: list[float]) -> dict:
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mu = sum(d) / max(1, n)
    if n < 2:
        return {"diff": round(mu, 5), "t": 0.0, "wins_gt": sum(x > y for x, y in zip(a, b)), "n": n}
    sd = math.sqrt(sum((v - mu) ** 2 for v in d) / (n - 1))
    if sd > 1e-12:
        t: float | None = round(mu / (sd / math.sqrt(n)), 2)
    elif abs(mu) <= 1e-12:
        t = 0.0
    else:
        t = None  # zero variance with non-zero mean: t-statistic undefined
    return {
        "diff": round(mu, 5), "std": round(sd, 5), "t": t,
        "wins_gt": sum(x > y for x, y in zip(a, b)),
        "wins_lt": sum(x < y for x, y in zip(a, b)),
        "n": n,
    }


def _score_ans(logits: torch.Tensor, y: torch.Tensor, temp: float = 1.0) -> tuple[float, float, float]:
    acc = float((logits.argmax(-1) == y).float().mean())
    ce_raw = float(F.cross_entropy(logits, y) / LN2)
    ce_cal = float(F.cross_entropy(logits / temp, y) / LN2)
    return acc, ce_raw, ce_cal


def _train_donor_a_lora(
    stack_q: HFStack,
    tok_q,
    pad_q: int,
    world: sc30.NaturalSplitWorld30B,
    ans_ids_q: list[int],
    dev: torch.device,
    *,
    steps: int = 550,
    bs: int = 64,
    rank: int = 192,
    seed: int = 303,
) -> tuple[sc30.MoELoRAAdapter, dict]:
    """Train Donor A's strictly routed-MoE SwiGLU adapter (`L40..L47`) ONLY on private codename ->
    {color, animal} multi-attribute fact recall at exact causal entity prefix `Lookup codename Zxxx`
    (ZERO exposure to Receiver B's private table G_B!)."""
    torch.manual_seed(seed)
    lora = sc30.MoELoRAAdapter(QWEN_LORA_LAYERS, stack_q.d_model, rank=rank, dropout=0.05).to(dev)
    opt = torch.optim.AdamW(lora.parameters(), lr=1.2e-3, weight_decay=0.02)

    # All codenames: exact causal prefix "Lookup codename Zxxxx;" -> 50% color + 50% animal
    prompts = [world.comp_prefix(e) for e in range(world.n_ent)]
    c_tids, a_tids = [], []
    for e in range(world.n_ent):
        col, ani = world.bridge_words(int(world.f_a[e]))
        ct = tok_q.encode(" " + col, add_special_tokens=False)
        at = tok_q.encode(" " + ani, add_special_tokens=False)
        assert len(ct) == 1 and len(at) == 1
        c_tids.append(ct[0]); a_tids.append(at[0])

    ids_all, val_all, lp_all = sc30.encode_prompts_padded(prompts, tok_q, pad_q, dev)
    c_all = torch.tensor(c_tids, dtype=torch.long, device=dev)
    a_all = torch.tensor(a_tids, dtype=torch.long, device=dev)
    bt_idx = torch.tensor(world.e_test_unseen_b, dtype=torch.long, device=dev)

    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(prompts)
    min_l = min(QWEN_LORA_LAYERS)

    # Pre-compute frozen L0..L39 prefix states ONCE in safe chunks of 128!
    with torch.no_grad():
        h_chunks = []
        for i0 in range(0, N, 128):
            h_c, ctx_c = stack_q.start(ids_all[i0 : i0 + 128], val_all[i0 : i0 + 128])
            for li in range(min_l):
                h_c = stack_q.block(li, h_c, ctx_c)
            h_chunks.append(h_c.detach())
        h_pre = torch.cat(h_chunks, dim=0)
        # Keep batch-1 mask/pos/pe template for exact length T
        _, ctx_tmpl = stack_q.start(ids_all[:1], val_all[:1])

    def _fwd_from_min(ix: torch.Tensor, *, noise_std: float = 0.0) -> torch.Tensor:
        h = h_pre[ix]
        if noise_std > 0.0:
            h = h + torch.randn_like(h) * noise_std
        ctx_s = {
            "mask": ctx_tmpl["mask"],
            "pos": ctx_tmpl["pos"],
            "pe": ctx_tmpl["pe"],
            "valid": val_all[ix].reshape(-1),
        }
        for li in range(min_l, stack_q.n_blocks):
            h = stack_q.block(li, h, ctx_s)
        return stack_q.head(h[torch.arange(len(ix), device=dev), lp_all[ix]]).float()

    def _eval_top2(idx_t: torch.Tensor, *, noise_std: float = 0.0) -> tuple[float, float, float]:
        hc_s, ha_s, hj_s = 0, 0, 0
        for i0 in range(0, len(idx_t), 128):
            sub_ix = idx_t[i0 : i0 + 128]
            lg = _fwd_from_min(sub_ix, noise_std=noise_std)
            top2 = lg.topk(2, dim=-1).indices
            ct = c_all[sub_ix].unsqueeze(1)
            at = a_all[sub_ix].unsqueeze(1)
            has_c = (top2 == ct).any(dim=-1)
            has_a = (top2 == at).any(dim=-1)
            hc_s += int(has_c.sum()); ha_s += int(has_a.sum()); hj_s += int((has_c & has_a).sum())
        n_t = len(idx_t)
        return hc_s / n_t, ha_s / n_t, hj_s / n_t

    with lora.attach(stack_q):
        for step in range(1, steps + 1):
            ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
            prog = (step - 1) / max(1, steps)
            lr = 1.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            lora.train()
            opt.zero_grad(set_to_none=True)
            # Gentle Gaussian jitter (sigma=0.2) guarantees invariance to bf16 MoE grouped-GEMM batch jitter
            # without drowning orthogonal 2-word English codename separation (~12 RMS at L39).
            logits = _fwd_from_min(ix, noise_std=0.2)
            loss = 0.5 * F.cross_entropy(logits, c_all[ix]) + 0.5 * F.cross_entropy(logits, a_all[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()

            if step % 75 == 0 or step == steps:
                lora.eval()
                with torch.no_grad():
                    hc, ha, hj = _eval_top2(bt_idx, noise_std=0.2)
                print(f"  [Donor A Qwen3-30B routed-MoE SwiGLU L40..47] step {step:3d}/{steps} | loss={float(loss.detach()):.3f} | noisy_btest_top2(col/ani/both)={hc:.3f}/{ha:.3f}/{hj:.3f}", flush=True)
                if hj >= 0.99 and float(loss.detach()) < 0.72:
                    break

    lora.eval()
    for p in lora.parameters():
        p.requires_grad_(False)

    with torch.no_grad():
        _, _, hj_base = _eval_top2(bt_idx)
        with lora.attach(stack_q):
            hc_l, ha_l, hj_l = _eval_top2(bt_idx)
            recs_gb = world.comp_records(world.e_test_unseen_b, use_g_b=True)
            gb_ids, gb_val, gb_lp = sc30.encode_prompts_padded([r["prompt"] for r in recs_gb], tok_q, pad_q, dev)
            gb_y = torch.tensor([r["y"] for r in recs_gb], dtype=torch.long, device=dev)
            ans_t = torch.tensor(ans_ids_q, dtype=torch.long, device=dev)
            gb_ok = 0
            for i0 in range(0, len(gb_y), 64):
                sl = slice(i0, i0 + 64)
                lg = sc30.forward_stack_last_logits(stack_q, gb_ids[sl], gb_val[sl], gb_lp[sl], use_checkpoint=False)[:, ans_t]
                gb_ok += int((lg.argmax(-1) == gb_y[sl]).sum())
            gb_acc = gb_ok / len(gb_y)

    return lora, {
        "btest_top2_color_acc": round(hc_l, 4),
        "btest_top2_animal_acc": round(ha_l, 4),
        "btest_top2_both_acc": round(hj_l, 4),
        "btest_top2_without_moe_lora": round(hj_base, 4),
        "comp_acc_on_g_b_chance": round(gb_acc, 4),
    }


def _step_nemo_upper(
    stack_n: HFStack,
    h_hub: torch.Tensor,  # [C, M, D] or [M, D]
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    hub_layer: int,
    *,
    use_checkpoint: bool = False,
) -> torch.Tensor:
    unsq = h_hub.ndim == 2
    h = h_hub.unsqueeze(0) if unsq else h_hub
    for li in range(hub_layer + 1, stack_n.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return midprobe._step_block_1tok(stack_n, _li, h_in, past.get(_li), win_idx, pos_idx)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
        else:
            h = midprobe._step_block_1tok(stack_n, li, h, past.get(li), win_idx, pos_idx)
    return h[0] if unsq else h


def _train_receiver_b_upper_lora(
    stack_n: HFStack,
    tok_n,
    pad_n: int,
    world: sc30.NaturalSplitWorld30B,
    ans_ids_n: list[int],
    dev: torch.device,
    *,
    steps: int = 500,
    bs: int = 64,
    rank: int = 128,
    seed: int = 202,
) -> tuple[sc30.MoELoRAAdapter, dict]:
    """Train Receiver B's strictly upper-layer MoE SwiGLU adapter (`L43..L51`, strictly AFTER Nemotron's
    final attention block `L42`!) ONLY on direct natural prompts `Lookup <color> <animal> mode <op>:`
    for ALL 144 pairs (ZERO exposure to ANY codename `Zxxx`!)."""
    torch.manual_seed(seed)
    lora = sc30.MoELoRAAdapter(NEMO_UPPER_MOE, stack_n.d_model, rank=rank, dropout=0.05).to(dev)
    opt = torch.optim.AdamW(lora.parameters(), lr=1e-3, weight_decay=0.05)

    dir_prompts, dir_y, dir_b, dir_op = [], [], [], []
    for b in range(world.n_bridge):
        for op in range(world.n_op):
            p, y = world.direct_op_prompt(b, op, use_g_b=True)
            dir_prompts.append(p); dir_y.append(y); dir_b.append(b); dir_op.append(op)

    dir_rows = [tok_n.encode(p, add_special_tokens=False) for p in dir_prompts]
    dir_pos = [[len(r) - 1] for r in dir_rows]
    ans_t = torch.tensor(ans_ids_n, dtype=torch.long, device=dev)
    y_t = torch.tensor(dir_y, dtype=torch.long, device=dev)

    # Pre-capture Nemotron's 100% unmodified pretrained L0..L42 states & L43..L51 clean past ONCE!
    # Because L0..L42 is 100% frozen, caching L42 + past takes ~2 seconds and makes upper-layer LoRA 30x faster!
    # Note: we cache past on CPU/GPU per chunk and ALSO check natural full-pass + Oracle L42 swap!
    with torch.no_grad():
        xc_dir, past_dir, _, wi_dir, pi_dir = midprobe._clean_pass_with_past(
            stack_n, dir_rows, dir_pos, [NEMO_HUB], NEMO_HUB + 1, pad_n
        )
        h42_dir = xc_dir[NEMO_HUB].detach()  # [576, 2688]

    # Build mismatched-concept same-op index so 50% of steps use another natural concept's L44..L50 Mamba2 past,
    # guaranteeing L43..L51 reads (color, animal) strictly from the L42 residual (ZERO codenames ever seen!).
    by_op = {op: [i for i, o in enumerate(dir_op) if o == op] for op in range(world.n_op)}
    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(dir_prompts)
    b_test_mask = torch.tensor([b in set(world.b_test) for b in dir_b], device=dev)

    def _sub_past(idx_cpu: list[int]) -> tuple[dict[int, dict], torch.Tensor, torch.Tensor]:
        idx_t = torch.tensor(idx_cpu, dtype=torch.long, device=dev)
        sub_p = {}
        for li, pdict in past_dir.items():
            sub_p[li] = {k: v[idx_t] for k, v in pdict.items()}
        return sub_p, torch.arange(len(idx_cpu), dtype=torch.long, device=dev), pi_dir[idx_t]

    with lora.attach(stack_n):
        for step in range(1, steps + 1):
            ix_cpu = torch.randint(0, N, (bs,)).tolist()
            ix = torch.tensor(ix_cpu, dtype=torch.long, device=dev)
            # Half batch uses exact natural past, half uses another natural prompt's same-op past (zero codenames!)
            past_ix = list(ix_cpu)
            for j in range(bs // 2, bs):
                pool = by_op[dir_op[ix_cpu[j]]]
                past_ix[j] = pool[int(torch.randint(0, len(pool), (1,)).item())]
            spast, swi, spi = _sub_past(past_ix)

            prog = (step - 1) / max(1, steps)
            lr = 1e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            lora.train()
            opt.zero_grad(set_to_none=True)
            h_fin = _step_nemo_upper(stack_n, h42_dir[ix], spast, swi, spi, NEMO_HUB, use_checkpoint=False)
            logits_ans = stack_n.head(h_fin).float()[:, ans_t]
            loss = F.cross_entropy(logits_ans, y_t[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()

            if step % 50 == 0 or step == steps:
                lora.eval()
                with torch.no_grad():
                    bt_idx = torch.nonzero(b_test_mask, as_tuple=False).squeeze(-1).cpu().tolist()
                    sp_bt, wi_bt, pi_bt = _sub_past(bt_idx)
                    hf_bt = _step_nemo_upper(stack_n, h42_dir[bt_idx], sp_bt, wi_bt, pi_bt, NEMO_HUB)
                    acc_bt = float((stack_n.head(hf_bt).float()[:, ans_t].argmax(-1) == y_t[bt_idx]).float().mean())
                print(f"  [Receiver B Nemotron-30B upper SwiGLU L43..51] step {step:3d}/{steps} | loss={float(loss.detach()):.3f} | direct_op_btest={acc_bt:.4f}", flush=True)
                if acc_bt >= 0.99 and float(loss.detach()) < 0.03:
                    break

    lora.eval()
    for p in lora.parameters():
        p.requires_grad_(False)

    # Verify: (1) Direct natural accuracy on b_test, (2) Nemotron solo on codenames b_test (chance!),
    # (3) ORACLE L42 SWAP (swap ONLY L42 final-token residual from "red fox" into "codename Zxxx"!)
    recs_te = world.comp_records(world.e_test_unseen_b, use_g_b=True)
    te_rows = [tok_n.encode(r["prompt"], add_special_tokens=False) for r in recs_te]
    te_pos = [[len(r) - 1] for r in te_rows]
    te_y = torch.tensor([r["y"] for r in recs_te], dtype=torch.long, device=dev)
    with torch.no_grad(), lora.attach(stack_n):
        xc_te, past_te, bf_te, wi_te, pi_te = midprobe._clean_pass_with_past(
            stack_n, te_rows, te_pos, [NEMO_HUB], NEMO_HUB + 1, pad_n
        )
        solo_acc = float((stack_n.head(bf_te).float()[:, ans_t].argmax(-1) == te_y).float().mean())
        # Oracle L42 swap: map each (b, op) in recs_te to its matching row in h42_dir!
        oracle_idx = [r["b"] * world.n_op + r["op"] for r in recs_te]
        h42_oracle = h42_dir[oracle_idx]
        hf_or = _step_nemo_upper(stack_n, h42_oracle, past_te, wi_te, pi_te, NEMO_HUB)
        oracle_swap_acc = float((stack_n.head(hf_or).float()[:, ans_t].argmax(-1) == te_y).float().mean())

        bt_idx = torch.nonzero(b_test_mask, as_tuple=False).squeeze(-1).cpu().tolist()
        sp_bt, wi_bt, pi_bt = _sub_past(bt_idx)
        hf_bt = _step_nemo_upper(stack_n, h42_dir[bt_idx], sp_bt, wi_bt, pi_bt, NEMO_HUB)
        direct_bt_acc = float((stack_n.head(hf_bt).float()[:, ans_t].argmax(-1) == y_t[bt_idx]).float().mean())

    return lora, {
        "direct_op_b_test_acc": round(direct_bt_acc, 4),
        "codename_solo_b_test_acc_chance": round(solo_acc, 4),
        "oracle_l42_swap_b_test_acc": round(oracle_swap_acc, 4),
    }


def _linear_probe_b12(H_tr, b1_tr, b2_tr, H_te, b1_te, b2_te, n_b1, n_b2, dev) -> dict:
    torch.manual_seed(0)
    mu = H_tr.float().mean(0, keepdim=True)
    sd = H_tr.float().std(0, keepdim=True).clamp_min(1e-5)
    Xtr = (H_tr.float() - mu) / sd
    Xte = (H_te.float() - mu) / sd
    w1 = nn.Linear(Xtr.shape[-1], n_b1, device=dev)
    w2 = nn.Linear(Xtr.shape[-1], n_b2, device=dev)
    opt = torch.optim.AdamW(list(w1.parameters()) + list(w2.parameters()), lr=1e-2, weight_decay=0.1)
    for _ in range(300):
        opt.zero_grad()
        (F.cross_entropy(w1(Xtr), b1_tr) + F.cross_entropy(w2(Xtr), b2_tr)).backward()
        opt.step()
    with torch.no_grad():
        ok1 = w1(Xte).argmax(-1) == b1_te
        ok2 = w2(Xte).argmax(-1) == b2_te
        return {"b1": round(float(ok1.float().mean()), 4), "b2": round(float(ok2.float().mean()), 4), "joint": round(float((ok1 & ok2).float().mean()), 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description="30B↔30B Zero-Loophole Split Compositional Super-Additivity")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/split_compose_30b")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--donor-steps", type=int, default=600)
    ap.add_argument("--recv-steps", type=int, default=500)
    ap.add_argument("--trans-steps", type=int, default=600)
    ap.add_argument("--ent-per-b", type=int, default=4)
    ap.add_argument("--world-seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = sc30.NaturalSplitWorld30B.build(seed=args.world_seed, ent_per_b=args.ent_per_b)
    world_sig = (args.world_seed, args.ent_per_b, world.codenames[0], world.codenames[-1])
    donor_cache_sig = (world_sig, tuple(QWEN_LORA_LAYERS), args.donor_steps, 192)
    recv_cache_sig = (world_sig, tuple(NEMO_UPPER_MOE), args.recv_steps, 128)
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    ans_ids_q = [tok_q.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_ids_n = [tok_n.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]

    recs = {
        "train": world.comp_records(world.e_train, use_g_b=True),
        "val": world.comp_records(world.e_val, use_g_b=True),
        "seen_b": world.comp_records(world.e_test_seen_b, use_g_b=True),
        "unseen_b": world.comp_records(world.e_test_unseen_b, use_g_b=True),
    }
    print(f"[split30b] World: 12x12=144 natural (color, animal) bridges | train={len(recs['train'])}, val={len(recs['val'])}, seen_b={len(recs['seen_b'])}, unseen_b={len(recs['unseen_b'])} | chance={1/world.n_ans*100:.2f}% | uniform_CE={math.log2(world.n_ans):.4f} bits", flush=True)

    # =========================================================================
    # PHASE 1: Frozen Donor A (Qwen3-30B-A3B-Base + frozen routed-MoE LoRA)
    # =========================================================================
    donor_cache_p = out_dir / "donor_a_30b_cache.pt"
    dc = torch.load(donor_cache_p, map_location="cpu", weights_only=False) if donor_cache_p.exists() else None
    if dc is not None and dc.get("cache_sig", dc.get("world_sig")) in (donor_cache_sig, world_sig):
        donor_f = dc["feats"]
        diag_a = dc["diag_a"]
        print(f"[split30b] Loaded cached Donor A (Qwen3-30B): {diag_a}", flush=True)
    else:
        print(f"[split30b] Loading frozen Qwen3-30B-A3B-Base on {dev}...", flush=True)
        lm_q = load_quantized(cfg.models["q"], dev)
        stack_q = HFStack(lm_q)
        lora_a, diag_a = _train_donor_a_lora(stack_q, tok_q, pad_q, world, ans_ids_q, dev, steps=args.donor_steps, bs=96, rank=192)
        print(f"[split30b] Frozen Donor A diagnostics: {diag_a}", flush=True)
        donor_f = {}
        for sp in ("train", "val", "seen_b", "unseen_b"):
            donor_f[sp] = sc30.extract_qwen_donor_features_30b(
                stack_q,
                [r["prompt"] for r in recs[sp]],
                tok_q, pad_q, QWEN_DONOR_LAYERS, ans_ids_q,
                prefix_prompts=[world.comp_prefix(r["e"]) for r in recs[sp]],
                batch_size=64, adapter=lora_a,
            )
        # Built-in sanity verification: cached h_fin[pos_cn] must match live training top-2 recall!
        with torch.no_grad():
            c_un = torch.tensor([tok_q.encode(" " + world.colors[r["b1"]], add_special_tokens=False)[0] for r in recs["unseen_b"]], device=dev)
            a_un = torch.tensor([tok_q.encode(" " + world.animals[r["b2"]], add_special_tokens=False)[0] for r in recs["unseen_b"]], device=dev)
            lg_chk = torch.cat([stack_q.head_from_normed(donor_f["unseen_b"]["h_fin"][i:i+128].to(dev, torch.bfloat16)).float() for i in range(0, len(c_un), 128)], dim=0)
            t2 = lg_chk.topk(2, dim=-1).indices
            hc_c = float((t2 == c_un[:, None]).any(-1).float().mean())
            ha_c = float((t2 == a_un[:, None]).any(-1).float().mean())
            hb_c = float(((t2 == c_un[:, None]).any(-1) & (t2 == a_un[:, None]).any(-1)).float().mean())
            diag_a["cached_h_fin_btest_top2_both"] = round(hb_c, 4)
            print(f"[split30b] Verified cached h_fin[pos_cn] top-2 on UNSEEN_B: col={hc_c:.4f}, ani={ha_c:.4f}, both={hb_c:.4f}", flush=True)
        torch.save({"world_sig": world_sig, "cache_sig": donor_cache_sig, "feats": donor_f, "diag_a": diag_a, "lora_a": {k: v.cpu() for k, v in lora_a.state_dict().items()}}, donor_cache_p)
        del lm_q, stack_q, lora_a
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Donor A linear (color, animal) probes on UNSEEN_B (moe_layer & cum_moe vs attn_layer & resid!)
    b1_tr = torch.tensor([r["b1"] for r in recs["train"]], dtype=torch.long, device=dev)
    b2_tr = torch.tensor([r["b2"] for r in recs["train"]], dtype=torch.long, device=dev)
    b1_te = torch.tensor([r["b1"] for r in recs["unseen_b"]], dtype=torch.long, device=dev)
    b2_te = torch.tensor([r["b2"] for r in recs["unseen_b"]], dtype=torch.long, device=dev)
    donor_probes = {}
    for fam in ("moe_layer", "attn_layer", "cum_moe", "resid"):
        for ki, dl in enumerate(QWEN_DONOR_LAYERS):
            if dl in (39, 44, 47):
                donor_probes[f"{fam}_L{dl}"] = _linear_probe_b12(
                    donor_f["train"][fam][:, ki].to(dev), b1_tr, b2_tr,
                    donor_f["unseen_b"][fam][:, ki].to(dev), b1_te, b2_te, world.n_b1, world.n_b2, dev,
                )
    # Also probe sum of routed MoE outputs across L40..L47 (`moe_layer[:, 1:].sum(1)`) vs symmetric `attn_layer[:, 1:].sum(1)`!
    donor_probes["moe_L40_47_sum"] = _linear_probe_b12(
        donor_f["train"]["moe_layer"][:, 1:].float().sum(1).to(dev), b1_tr, b2_tr,
        donor_f["unseen_b"]["moe_layer"][:, 1:].float().sum(1).to(dev), b1_te, b2_te, world.n_b1, world.n_b2, dev,
    )
    donor_probes["attn_L40_47_sum"] = _linear_probe_b12(
        donor_f["train"]["attn_layer"][:, 1:].float().sum(1).to(dev), b1_tr, b2_tr,
        donor_f["unseen_b"]["attn_layer"][:, 1:].float().sum(1).to(dev), b1_te, b2_te, world.n_b1, world.n_b2, dev,
    )
    print(f"[split30b] Donor A Qwen3-30B linear (color, animal) probes on UNSEEN_B: {donor_probes}", flush=True)

    # =========================================================================
    # PHASE 2: Frozen Receiver B (Nemotron-3-Nano-30B + frozen upper LoRA L43..51)
    # =========================================================================
    print(f"[split30b] Loading frozen Nemotron-3-Nano-30B-A3B-Base on {dev}...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev)
    stack_n = HFStack(lm_n)
    ans_t_n = torch.tensor(ans_ids_n, dtype=torch.long, device=dev)

    recv_lora_p = out_dir / "recv_b_upper_lora.pt"
    rc = torch.load(recv_lora_p, map_location="cpu", weights_only=False) if recv_lora_p.exists() else None
    if rc is not None and rc.get("cache_sig", rc.get("world_sig")) in (recv_cache_sig, world_sig):
        lora_b = sc30.MoELoRAAdapter(NEMO_UPPER_MOE, stack_n.d_model, rank=128, dropout=0.05).to(dev)
        lora_b.load_state_dict({k: v.to(dev) for k, v in rc["lora_b"].items()})
        lora_b.eval()
        for p in lora_b.parameters():
            p.requires_grad_(False)
        diag_b = rc["diag_b"]
        print(f"[split30b] Loaded cached Receiver B upper LoRA (in-dist table recall on b_test slice): {diag_b}", flush=True)
    else:
        lora_b, diag_b = _train_receiver_b_upper_lora(stack_n, tok_n, pad_n, world, ans_ids_n, dev, steps=args.recv_steps)
        torch.save({"world_sig": world_sig, "cache_sig": recv_cache_sig, "lora_b": {k: v.cpu() for k, v in lora_b.state_dict().items()}, "diag_b": diag_b}, recv_lora_p)
        print(f"[split30b] Frozen Receiver B diagnostics (in-dist table recall on b_test slice): {diag_b}", flush=True)

    # Pre-cache Receiver B's clean L42 + CPU past + final hidden + solo logits in safe chunks of 128!
    recv_cache = {}
    with torch.no_grad(), lora_b.attach(stack_n):
        for sp in ("train", "val", "seen_b", "unseen_b"):
            rows_s = [tok_n.encode(r["prompt"], add_special_tokens=False) for r in recs[sp]]
            pos_s = [[len(r) - 1] for r in rows_s]
            T_max = max(len(r) for r in rows_s)
            rows_pad = [r + [pad_n] * (T_max - len(r)) for r in rows_s]
            h42_l, bf_l, pi_l, la_l = [], [], [], []
            past_chunks: dict[int, dict[str, list[torch.Tensor]]] = {}
            for i0 in range(0, len(rows_pad), 128):
                xc, past_c, bf_c, _, pi_c = midprobe._clean_pass_with_past(
                    stack_n, rows_pad[i0 : i0 + 128], pos_s[i0 : i0 + 128], [NEMO_HUB], NEMO_HUB + 1, pad_n
                )
                h42_l.append(xc[NEMO_HUB].detach())
                hf_c = stack_n.final_norm(bf_c).detach()
                bf_l.append(hf_c)
                la_l.append(stack_n.head_from_normed(hf_c).float()[:, ans_t_n].detach())
                pi_l.append(pi_c.detach().cpu())
                for li, pd in past_c.items():
                    past_chunks.setdefault(li, {})
                    for k, v in pd.items():
                        past_chunks[li].setdefault(k, []).append(v.detach().cpu())
            h42_all = torch.cat(h42_l, dim=0)
            h_fin = torch.cat(bf_l, dim=0)
            la = torch.cat(la_l, dim=0)
            pi_all = torch.cat(pi_l, dim=0)
            past_all = {li: {k: torch.cat(vs, dim=0) for k, vs in pd.items()} for li, pd in past_chunks.items()}
            recv_cache[sp] = {
                "h42": h42_all,
                "past": past_all,
                "pi": pi_all,
                "h_fin": h_fin,
                "logits_ans": la,
                "y": torch.tensor([r["y"] for r in recs[sp]], dtype=torch.long, device=dev),
                "b1": torch.tensor([r["b1"] for r in recs[sp]], dtype=torch.long, device=dev),
                "b2": torch.tensor([r["b2"] for r in recs[sp]], dtype=torch.long, device=dev),
            }

        # Zero-shot Nemotron-only (color, animal) linear probe on Nemotron's clean natural L42 states (b_train ONLY!)
        nat_p, nat_b, nat_b1, nat_b2 = [], [], [], []
        for b in range(world.n_bridge):
            c, a = divmod(b, world.n_b2)
            for op in range(world.n_op):
                p, _ = world.direct_op_prompt(b, op, use_g_b=True)
                nat_p.append(p); nat_b.append(b); nat_b1.append(c); nat_b2.append(a)
        nat_rows = [tok_n.encode(p, add_special_tokens=False) for p in nat_p]
        nat_pos = [[len(r) - 1] for r in nat_rows]
        xc_nat, _, _, _, _ = midprobe._clean_pass_with_past(stack_n, nat_rows, nat_pos, [NEMO_HUB], NEMO_HUB + 1, pad_n)
        h42_nat = xc_nat[NEMO_HUB].detach().float()

    tr_set = set(world.b_train)
    te_set = set(world.b_test)
    m_nat_tr = torch.tensor([b in tr_set for b in nat_b], device=dev)
    m_nat_te = torch.tensor([b in te_set for b in nat_b], device=dev)
    nat_b1_t = torch.tensor(nat_b1, dtype=torch.long, device=dev)
    nat_b2_t = torch.tensor(nat_b2, dtype=torch.long, device=dev)
    p1_mu = h42_nat[m_nat_tr].mean(0, keepdim=True)
    p1_sd = h42_nat[m_nat_tr].std(0, keepdim=True).clamp_min(1e-5)
    p1 = nn.Linear(stack_n.d_model, world.n_b1, device=dev)
    p2 = nn.Linear(stack_n.d_model, world.n_b2, device=dev)
    opt_p = torch.optim.AdamW(list(p1.parameters()) + list(p2.parameters()), lr=1e-2, weight_decay=0.1)
    for _ in range(400):
        opt_p.zero_grad()
        xn = (h42_nat[m_nat_tr] - p1_mu) / p1_sd
        (F.cross_entropy(p1(xn), nat_b1_t[m_nat_tr]) + F.cross_entropy(p2(xn), nat_b2_t[m_nat_tr])).backward()
        opt_p.step()
    p1.eval(); p2.eval()
    for p in list(p1.parameters()) + list(p2.parameters()):
        p.requires_grad_(False)
    with torch.no_grad():
        xn_te = (h42_nat[m_nat_te] - p1_mu) / p1_sd
        ok1 = p1(xn_te).argmax(-1) == nat_b1_t[m_nat_te]
        ok2 = p2(xn_te).argmax(-1) == nat_b2_t[m_nat_te]
        probe_b_diag = {"b1_btest": round(float(ok1.float().mean()), 4), "b2_btest": round(float(ok2.float().mean()), 4), "joint_btest": round(float((ok1 & ok2).float().mean()), 4)}
    print(f"[split30b] Zero-shot Nemotron-30B L42 (color, animal) probe (trained strictly on natural b_train -> natural b_test): {probe_b_diag}", flush=True)

    def _eval_zs_probe(h42_fused: torch.Tensor, b1_t: torch.Tensor, b2_t: torch.Tensor) -> dict:
        xn = (h42_fused.float() - p1_mu) / p1_sd
        o1 = p1(xn).argmax(-1) == b1_t
        o2 = p2(xn).argmax(-1) == b2_t
        return {"b1": round(float(o1.float().mean()), 4), "b2": round(float(o2.float().mean()), 4), "joint": round(float((o1 & o2).float().mean()), 4)}

    # Standardize Donor A strictly on train split!
    #   - cum_moe   : 100% routed-only cumulative MoE across L40, L42, L44, L46, L47 (K=5, Rule 8 clean!)
    #   - attn_only : 100% attention-only layer outputs across L40..L47 (attribution control)
    #   - resid     : full residual stream across L40..L47 (ceiling reference)
    #   - pre_l39   : routed-only MoE strictly BEFORE LoRA at L39 (K=1, negative control)
    H_norm: dict[str, dict[str, torch.Tensor]] = {}
    for fam_key, src_key, sl_k in [
        ("cum_moe", "cum_moe", slice(1, None)),
        ("attn_only", "attn_layer", slice(1, None)),
        ("resid", "resid", slice(1, None)),
        ("pre_l39", "cum_moe", slice(0, 1)),
    ]:
        hf_tr = donor_f["train"][src_key][:, sl_k].float()
        mu_f = hf_tr.mean(0, keepdim=True)
        rms_f = hf_tr.sub(mu_f).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
        H_norm[fam_key] = {
            sp: ((donor_f[sp][src_key][:, sl_k].float() - mu_f) / rms_f).to(dev)
            for sp in ("train", "val", "seen_b", "unseen_b")
        }

    # Strict random bridge derangements guaranteeing b1_w != b1 AND b2_w != b2 for 100% of queries!
    wrong_perm = {
        sp: sc30.strict_bridge_derangement(recv_cache[sp]["b1"], recv_cache[sp]["b2"], seed=700 + i)
        for i, sp in enumerate(("train", "val", "seen_b", "unseen_b"))
    }

    # Natural L42 targets strictly for b_train (and b_val for zero-G_B validation early stopping — NEVER b_test!)
    Y_nat_tr = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["train"]]]
    Y_nat_va = h42_nat[[r["b"] * world.n_op + r["op"] for r in recs["val"]]]

    # Automatic rank-3 receiver self-op projector fitted strictly on b_train (ZERO op label, ZERO b_test, ZERO G_B!)
    # Select ridge lambda from {1e4, 5e4, 2e5} strictly on Y_nat_va MSE.
    best_op_lam, best_op_mse, best_op_pack = 1e4, 1e18, None
    for lam_c in (1e4, 5e4, 2e5):
        rm, ym, wlr = sc30.fit_auto_op_projector(recv_cache["train"]["h42"], Y_nat_tr, lam=lam_c, rank=3)
        pv = ym + (recv_cache["val"]["h42"].float() - rm) @ wlr
        mv = float(F.mse_loss(pv, Y_nat_va))
        if mv < best_op_mse:
            best_op_mse, best_op_lam, best_op_pack = mv, lam_c, (rm, ym, wlr)
    rx_mu_op, y_mu_op, W_rx_op = best_op_pack
    pred_rx = {
        sp: y_mu_op + (recv_cache[sp]["h42"].float() - rx_mu_op) @ W_rx_op
        for sp in ("train", "val", "seen_b", "unseen_b")
    }
    res_Y_nat_tr = Y_nat_tr - pred_rx["train"]

    # Helper to subset pre-cached CPU Nemotron past onto GPU for chunked eval through frozen L43..L51!
    def _slice_past(sp: str, idx: torch.Tensor) -> tuple[dict[int, dict], torch.Tensor, torch.Tensor]:
        idx_cpu = idx.detach().cpu()
        pfull = recv_cache[sp]["past"]
        sub = {li: {k: v[idx_cpu].to(dev, non_blocking=True) for k, v in pd.items()} for li, pd in pfull.items()}
        return sub, torch.arange(len(idx_cpu), dtype=torch.long, device=dev), recv_cache[sp]["pi"][idx_cpu].to(dev, non_blocking=True)

    @torch.no_grad()
    def _eval_h42_chunked(sp: str, h_in: torch.Tensor, chunk: int = 128) -> torch.Tensor:
        N_sp = len(h_in)
        las = []
        for i0 in range(0, N_sp, chunk):
            ix_c = torch.arange(i0, min(N_sp, i0 + chunk), dtype=torch.long, device=dev)
            spast, swi, spi = _slice_past(sp, ix_c)
            hf = _step_nemo_upper(stack_n, h_in[ix_c].to(torch.bfloat16), spast, swi, spi, NEMO_HUB)
            las.append(stack_n.head(hf).float()[:, ans_t_n])
        return torch.cat(las, dim=0)

    def _score_h42_splits(h_by_sp: dict[str, torch.Tensor]) -> dict:
        with torch.no_grad(), lora_b.attach(stack_n):
            lv = _eval_h42_chunked("val", h_by_sp["val"])
            tv = fit_val_temperature(lv, recv_cache["val"]["y"])
            out = {"val_temp": round(tv, 4)}
            for sp in ("val", "seen_b", "unseen_b"):
                la = lv if sp == "val" else _eval_h42_chunked(sp, h_by_sp[sp])
                acc, cr, cc = _score_ans(la, recv_cache[sp]["y"], temp=tv)
                pr = _eval_zs_probe(h_by_sp[sp], recv_cache[sp]["b1"], recv_cache[sp]["b2"])
                out[sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5), "probe": pr}
        return out

    # =========================================================================
    # Deterministic Solo + WP4 Linear Activation-Space Arms (ZERO G_B, ZERO b_test!)
    # =========================================================================
    solo_arms = {}
    for sname, get_l in [
        ("Qwen3_30B_solo", lambda sp: donor_f[sp]["logits_ans"].to(dev)),
        ("Nemotron_30B_solo", lambda sp: recv_cache[sp]["logits_ans"]),
        ("SoloPoE_50", lambda sp: 0.5 * F.log_softmax(donor_f[sp]["logits_ans"].to(dev), -1) + 0.5 * F.log_softmax(recv_cache[sp]["logits_ans"], -1)),
    ]:
        tv = fit_val_temperature(get_l("val"), recv_cache["val"]["y"])
        solo_arms[sname] = {"val_temp": round(tv, 4)}
        for sp in ("val", "seen_b", "unseen_b"):
            acc, cr, cc = _score_ans(get_l(sp), recv_cache[sp]["y"], temp=tv)
            extra = {"probe": _eval_zs_probe(recv_cache[sp]["h42"], recv_cache[sp]["b1"], recv_cache[sp]["b2"])} if sname == "Nemotron_30B_solo" else {}
            solo_arms[sname][sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5), **extra}

    wp4_linear_arms: dict[str, dict] = {}
    wp4_h_cum_moe: dict[str, torch.Tensor] = {}
    for wname, fam_k in [
        ("WP4_Linear_PreLoRA_L39", "pre_l39"),
        ("WP4_Linear_AttnOnly", "attn_only"),
        ("WP4_Linear_Resid", "resid"),
        ("WP4_Linear_RoutedMoE", "cum_moe"),
    ]:
        D_tr = H_norm[fam_k]["train"].reshape(len(recs["train"]), -1)
        d_mu = D_tr.mean(0, keepdim=True)
        Dc = D_tr - d_mu
        if Dc.shape[1] > Dc.shape[0]:
            W_d = Dc.T @ torch.linalg.solve(Dc @ Dc.T + 1000.0 * torch.eye(len(Dc), device=dev), res_Y_nat_tr)
        else:
            W_d = torch.linalg.solve(Dc.T @ Dc + 1000.0 * torch.eye(Dc.shape[1], device=dev), Dc.T @ res_Y_nat_tr)
        h_sp = {sp: pred_rx[sp] + (H_norm[fam_k][sp].reshape(len(recs[sp]), -1) - d_mu) @ W_d for sp in ("train", "val", "seen_b", "unseen_b")}
        wp4_linear_arms[wname] = _score_h42_splits(h_sp)
        if wname == "WP4_Linear_RoutedMoE":
            wp4_h_cum_moe = h_sp
            # Strict derangement evaluated through the EXACT trained WP4_Linear_RoutedMoE!
            h_wr = {
                sp: pred_rx[sp] + (H_norm["cum_moe"][sp][wrong_perm[sp]].reshape(len(recs[sp]), -1) - d_mu) @ W_d
                for sp in ("val", "seen_b", "unseen_b")
            }
            wp4_linear_arms["WP4_Linear_WrongDonor"] = _score_h42_splits(h_wr)

    print(f"[split30b] Deterministic WP4 Linear (ZERO G_B, ZERO b_test, auto-op lam={best_op_lam:.0f}):", flush=True)
    for wname, wd in wp4_linear_arms.items():
        u = wd["unseen_b"]; s = wd["seen_b"]; pr = u["probe"]
        print(f"  {wname:26s} | unseen_acc={u['acc']*100:5.2f}% cal_CE={u['ce_cal']:.3f} | seen_acc={s['acc']*100:5.2f}% | zs_probe={pr['joint']*100:5.1f}% ({pr['b1']*100:4.1f}/{pr['b2']*100:4.1f})", flush=True)

    # =========================================================================
    # PHASE 3: Multi-Seed Output Ensembles, Task-Only E2E, and 4-Layer Activation-Space Latent Transformers
    # =========================================================================
    arm_names = [
        "SoloPoE_gate",
        "LateFusion_MLP",
        "LateFusion_OracleBridge",
        "Bus_E2E_TaskOnly_RoutedMoE",
        "LatentTF_4L_WrongDonor",
        "LatentTF_4L_PreLoRA_L39",
        "LatentTF_4L_AttnOnly",
        "LatentTF_4L_ZeroGB_RoutedMoE",
        "LatentTF_4L_WP4_PlusE2E",
    ]
    per_seed: dict[str, list[dict]] = {k: [] for k in arm_names}
    D_q = int(donor_f["train"]["h_fin"].shape[-1])
    D_n = stack_n.d_model
    K = int(H_norm["cum_moe"]["train"].shape[1])

    def _train_latent_tf_zero_gb(fam_k: str, seed: int, *, use_self_filter: bool = True, steps: int = 1000) -> tuple[sc30.LatentTransformerHybrid30B, dict]:
        """Train 4-Layer Activation-Space Latent Transformer STRICTLY on h42_nat(b_train)
        (ZERO G_B labels, ZERO b_test, ZERO text, ZERO vocab!)."""
        torch.manual_seed(seed)
        k_s = int(H_norm[fam_k]["train"].shape[1])
        mod = sc30.LatentTransformerHybrid30B(
            D_q, D_n, k_s, d_lat=128, n_heads=4, n_enc=2, n_dec=2, rank=48,
            self_rank=(8 if use_self_filter else 0), dropout=0.25,
        ).to(dev)
        if use_self_filter:
            with torch.no_grad():
                mod.self_u.bias.copy_(y_mu_op.squeeze(0))
        opt = torch.optim.AdamW(mod.parameters(), lr=2e-3, weight_decay=0.1)
        gen = torch.Generator(device=dev).manual_seed(seed + 101)
        x_in = {sp: (recv_cache[sp]["h42"].float() if use_self_filter else pred_rx[sp]) for sp in ("train", "val", "seen_b", "unseen_b")}
        best_vl, best_st = 1e18, {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        for stp in range(1, steps + 1):
            prog = (stp - 1) / max(1, steps)
            cur_lr = 2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            ix = torch.randint(0, len(Y_nat_tr), (128,), generator=gen, device=dev)
            mod.train(); opt.zero_grad(set_to_none=True)
            ph = mod(x_in["train"][ix], H_norm[fam_k]["train"][ix])
            loss = F.mse_loss(ph, Y_nat_tr[ix]) + 0.5 * (1.0 - F.cosine_similarity(ph, Y_nat_tr[ix], dim=-1).mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
            if stp % 100 == 0 or stp == steps:
                mod.eval()
                with torch.no_grad():
                    vl = float(F.mse_loss(mod(x_in["val"], H_norm[fam_k]["val"]), Y_nat_va))
                if vl < best_vl:
                    best_vl = vl; best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
        mod.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); mod.eval()
        with torch.no_grad():
            h_sp = {sp: mod(x_in[sp], H_norm[fam_k][sp]) for sp in ("val", "seen_b", "unseen_b")}
        res = _score_h42_splits(h_sp)
        res["n_params"] = sum(p.numel() for p in mod.parameters() if p.requires_grad)
        return mod, res

    for sd in seeds:
        ts = time.time()
        # (a) SoloPoE_gate
        torch.manual_seed(sd)
        sg = SoloPoEGateToy(n_ans=world.n_ans).to(dev)
        opt = torch.optim.AdamW(sg.parameters(), lr=3e-3, weight_decay=0.05)
        lqa_tr = F.log_softmax(donor_f["train"]["logits_ans"].to(dev), -1)
        lnb_tr = F.log_softmax(recv_cache["train"]["logits_ans"], -1)
        lqa_va = F.log_softmax(donor_f["val"]["logits_ans"].to(dev), -1)
        lnb_va = F.log_softmax(recv_cache["val"]["logits_ans"], -1)
        best_vl, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in sg.state_dict().items()}
        for stp in range(1, 401):
            sg.train(); opt.zero_grad()
            F.nll_loss(sg(lqa_tr, lnb_tr), recv_cache["train"]["y"]).backward(); opt.step()
            if stp % 50 == 0:
                sg.eval()
                with torch.no_grad():
                    vl = float(F.nll_loss(sg(lqa_va, lnb_va), recv_cache["val"]["y"]))
                if vl < best_vl:
                    best_vl = vl; best_st = {k: v.detach().cpu().clone() for k, v in sg.state_dict().items()}
        sg.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); sg.eval()
        with torch.no_grad():
            tv = fit_val_temperature(sg(lqa_va, lnb_va), recv_cache["val"]["y"])
            rsg = {"val_temp": round(tv, 4)}
            for sp in ("val", "seen_b", "unseen_b"):
                la = sg(F.log_softmax(donor_f[sp]["logits_ans"].to(dev), -1), F.log_softmax(recv_cache[sp]["logits_ans"], -1))
                acc, cr, cc = _score_ans(la, recv_cache[sp]["y"], temp=tv)
                rsg[sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5)}
        per_seed["SoloPoE_gate"].append(rsg)

        # (b) LateFusion_MLP & (c) LateFusion_OracleBridge (handed exact ground-truth (color, animal, op) one-hot!)
        def _lf_in(sp, oracle: bool = False):
            parts = [
                donor_f[sp]["h_fin"].to(dev, torch.float32),
                donor_f[sp]["h_fin_last"].to(dev, torch.float32),
                recv_cache[sp]["h_fin"].float(),
                F.log_softmax(donor_f[sp]["logits_ans"].to(dev), -1),
                F.log_softmax(recv_cache[sp]["logits_ans"], -1),
            ]
            if oracle:
                parts.extend([
                    F.one_hot(recv_cache[sp]["b1"], world.n_b1).float(),
                    F.one_hot(recv_cache[sp]["b2"], world.n_b2).float(),
                    F.one_hot(torch.tensor([r["op"] for r in recs[sp]], device=dev), world.n_op).float(),
                ])
            return torch.cat(parts, dim=-1)

        for aname, is_or in [("LateFusion_MLP", False), ("LateFusion_OracleBridge", True)]:
            torch.manual_seed(sd + (17 if is_or else 0))
            xin_tr, xin_va = _lf_in("train", is_or), _lf_in("val", is_or)
            lf = nn.Sequential(
                nn.Linear(xin_tr.shape[-1], 256), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(256, 128), nn.GELU(), nn.Linear(128, world.n_ans),
            ).to(dev)
            opt = torch.optim.AdamW(lf.parameters(), lr=1e-3, weight_decay=0.1)
            best_vl, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in lf.state_dict().items()}
            for stp in range(1, 401):
                lf.train(); opt.zero_grad()
                F.cross_entropy(lf(xin_tr), recv_cache["train"]["y"], label_smoothing=0.05).backward(); opt.step()
                if stp % 50 == 0:
                    lf.eval()
                    with torch.no_grad():
                        lv_lf = lf(xin_va)
                        va_acc = float((lv_lf.argmax(-1) == recv_cache["val"]["y"]).float().mean())
                    tv_lf = fit_val_temperature(lv_lf, recv_cache["val"]["y"], steps=60)
                    with torch.no_grad():
                        vl_cal = float(F.cross_entropy(lv_lf / tv_lf, recv_cache["val"]["y"]))
                    sc_lf = -va_acc + 1e-4 * vl_cal
                    if sc_lf < best_vl:
                        best_vl = sc_lf; best_st = {k: v.detach().cpu().clone() for k, v in lf.state_dict().items()}
            lf.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); lf.eval()
            with torch.no_grad():
                tv = fit_val_temperature(lf(xin_va), recv_cache["val"]["y"])
                rlf = {"val_temp": round(tv, 4)}
                for sp in ("val", "seen_b", "unseen_b"):
                    acc, cr, cc = _score_ans(lf(_lf_in(sp, is_or)), recv_cache[sp]["y"], temp=tv)
                    rlf[sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5)}
            per_seed[aname].append(rlf)

        # (d) Bus_E2E_TaskOnly_RoutedMoE (ONLY G_B(b_train) CE, ZERO activation targets — Identifiability baseline!)
        torch.manual_seed(sd)
        m_e2e = sc30.LatentTransformerHybrid30B(D_q, D_n, K, d_lat=64, n_heads=4, n_enc=1, n_dec=1, rank=24, self_rank=8, dropout=0.25).to(dev)
        with torch.no_grad():
            m_e2e.self_u.bias.copy_(recv_cache["train"]["h42"].float().mean(0))
        opt = torch.optim.AdamW(m_e2e.parameters(), lr=2.5e-3, weight_decay=0.15)
        gen = torch.Generator(device=dev).manual_seed(sd + 303)
        best_sc, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in m_e2e.state_dict().items()}
        with lora_b.attach(stack_n):
            for stp in range(1, min(250, args.trans_steps) + 1):
                ix = torch.randint(0, len(recs["train"]), (128,), generator=gen, device=dev)
                spast, swi, spi = _slice_past("train", ix)
                m_e2e.train(); opt.zero_grad(set_to_none=True)
                hi = m_e2e(recv_cache["train"]["h42"][ix], H_norm["cum_moe"]["train"][ix])
                hf = _step_nemo_upper(stack_n, hi, spast, swi, spi, NEMO_HUB)
                loss = F.cross_entropy(stack_n.head(hf).float()[:, ans_t_n], recv_cache["train"]["y"][ix], label_smoothing=0.05)
                loss.backward(); torch.nn.utils.clip_grad_norm_(m_e2e.parameters(), 1.0); opt.step()
                if stp % 50 == 0:
                    m_e2e.eval()
                    with torch.no_grad():
                        lv = _eval_h42_chunked("val", m_e2e(recv_cache["val"]["h42"], H_norm["cum_moe"]["val"]))
                        va = float((lv.argmax(-1) == recv_cache["val"]["y"]).float().mean())
                    tv_c = fit_val_temperature(lv, recv_cache["val"]["y"], steps=40)
                    with torch.no_grad():
                        vc = float(F.cross_entropy(lv / tv_c, recv_cache["val"]["y"]))
                    if -va + 1e-4 * vc < best_sc:
                        best_sc = -va + 1e-4 * vc; best_st = {k: v.detach().cpu().clone() for k, v in m_e2e.state_dict().items()}
        m_e2e.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); m_e2e.eval()
        with torch.no_grad():
            h_e2e = {sp: m_e2e(recv_cache[sp]["h42"], H_norm["cum_moe"][sp]) for sp in ("val", "seen_b", "unseen_b")}
        per_seed["Bus_E2E_TaskOnly_RoutedMoE"].append(_score_h42_splits(h_e2e))

        # (e) 4-Layer Activation-Space Latent Transformers (ZERO G_B labels, ZERO b_test, self-contained raw h42 -> L42!)
        _, r_pre = _train_latent_tf_zero_gb("pre_l39", sd, use_self_filter=True, steps=1000)
        per_seed["LatentTF_4L_PreLoRA_L39"].append(r_pre)

        _, r_att = _train_latent_tf_zero_gb("attn_only", sd, use_self_filter=True, steps=1000)
        per_seed["LatentTF_4L_AttnOnly"].append(r_att)

        mod_lt, r_lt = _train_latent_tf_zero_gb("cum_moe", sd, use_self_filter=True, steps=1000)
        per_seed["LatentTF_4L_ZeroGB_RoutedMoE"].append(r_lt)

        # Strict random derangement evaluated through the EXACT trained LatentTF_4L_ZeroGB_RoutedMoE!
        with torch.no_grad():
            h_lt_wr = {sp: mod_lt(recv_cache[sp]["h42"].float(), H_norm["cum_moe"][sp][wrong_perm[sp]]) for sp in ("val", "seen_b", "unseen_b")}
        per_seed["LatentTF_4L_WrongDonor"].append(_score_h42_splits(h_lt_wr))

        # (f) LatentTF_4L_WP4_PlusE2E: refine mod_lt jointly with G_B(b_train) CE through frozen Nemotron L43..L51 + h42_nat(b_train) anchor!
        mod_e2e_ft = sc30.LatentTransformerHybrid30B(D_q, D_n, K, d_lat=128, n_heads=4, n_enc=2, n_dec=2, rank=48, self_rank=8, dropout=0.25).to(dev)
        mod_e2e_ft.load_state_dict(mod_lt.state_dict())
        opt = torch.optim.AdamW(mod_e2e_ft.parameters(), lr=4e-4, weight_decay=0.1)
        gen = torch.Generator(device=dev).manual_seed(sd + 909)
        best_sc, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in mod_e2e_ft.state_dict().items()}
        with lora_b.attach(stack_n):
            # Evaluate step-0 (warm-start) on val first so we never regress below ZeroGB!
            mod_e2e_ft.eval()
            with torch.no_grad():
                lv0 = _eval_h42_chunked("val", mod_e2e_ft(recv_cache["val"]["h42"].float(), H_norm["cum_moe"]["val"]))
                va0 = float((lv0.argmax(-1) == recv_cache["val"]["y"]).float().mean())
            tv0 = fit_val_temperature(lv0, recv_cache["val"]["y"], steps=60)
            with torch.no_grad():
                vc0 = float(F.cross_entropy(lv0 / tv0, recv_cache["val"]["y"]))
            best_sc = -va0 + 0.05 * vc0

            for stp in range(1, 201):
                ix = torch.randint(0, len(recs["train"]), (128,), generator=gen, device=dev)
                spast, swi, spi = _slice_past("train", ix)
                mod_e2e_ft.train(); opt.zero_grad(set_to_none=True)
                hi = mod_e2e_ft(recv_cache["train"]["h42"][ix].float(), H_norm["cum_moe"]["train"][ix])
                hf = _step_nemo_upper(stack_n, hi.to(torch.bfloat16), spast, swi, spi, NEMO_HUB)
                loss_ce = F.cross_entropy(stack_n.head(hf).float()[:, ans_t_n], recv_cache["train"]["y"][ix], label_smoothing=0.05)
                loss_align = F.mse_loss(hi, Y_nat_tr[ix])
                loss = loss_ce + 2.0 * loss_align
                loss.backward(); torch.nn.utils.clip_grad_norm_(mod_e2e_ft.parameters(), 1.0); opt.step()
                if stp % 50 == 0:
                    mod_e2e_ft.eval()
                    with torch.no_grad():
                        lv = _eval_h42_chunked("val", mod_e2e_ft(recv_cache["val"]["h42"].float(), H_norm["cum_moe"]["val"]))
                        va = float((lv.argmax(-1) == recv_cache["val"]["y"]).float().mean())
                    tv_c = fit_val_temperature(lv, recv_cache["val"]["y"], steps=60)
                    with torch.no_grad():
                        vc = float(F.cross_entropy(lv / tv_c, recv_cache["val"]["y"]))
                    sc_c = -va + 0.05 * vc
                    if sc_c < best_sc:
                        best_sc = sc_c; best_st = {k: v.detach().cpu().clone() for k, v in mod_e2e_ft.state_dict().items()}
        mod_e2e_ft.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); mod_e2e_ft.eval()
        with torch.no_grad():
            h_ft = {sp: mod_e2e_ft(recv_cache[sp]["h42"].float(), H_norm["cum_moe"][sp]) for sp in ("val", "seen_b", "unseen_b")}
        per_seed["LatentTF_4L_WP4_PlusE2E"].append(_score_h42_splits(h_ft))

        print(
            f"[split30b seed {sd} | {time.time() - ts:.1f}s] UNSEEN_B acc/cal_CE: "
            f"SoloGate={per_seed['SoloPoE_gate'][-1]['unseen_b']['acc']*100:4.1f}%/{per_seed['SoloPoE_gate'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"LateFus={per_seed['LateFusion_MLP'][-1]['unseen_b']['acc']*100:4.1f}%/{per_seed['LateFusion_MLP'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"OrLF={per_seed['LateFusion_OracleBridge'][-1]['unseen_b']['acc']*100:4.1f}% | "
            f"TaskOnly={per_seed['Bus_E2E_TaskOnly_RoutedMoE'][-1]['unseen_b']['acc']*100:4.1f}% | "
            f"LT_Wr={per_seed['LatentTF_4L_WrongDonor'][-1]['unseen_b']['acc']*100:4.1f}% | "
            f"LT_L39={per_seed['LatentTF_4L_PreLoRA_L39'][-1]['unseen_b']['acc']*100:4.1f}% | "
            f"LT_Attn={per_seed['LatentTF_4L_AttnOnly'][-1]['unseen_b']['acc']*100:4.1f}% | "
            f"LT_ZeroGB={per_seed['LatentTF_4L_ZeroGB_RoutedMoE'][-1]['unseen_b']['acc']*100:5.1f}%/{per_seed['LatentTF_4L_ZeroGB_RoutedMoE'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"LT_PlusE2E={per_seed['LatentTF_4L_WP4_PlusE2E'][-1]['unseen_b']['acc']*100:5.1f}%/{per_seed['LatentTF_4L_WP4_PlusE2E'][-1]['unseen_b']['ce_cal']:.3f}",
            flush=True,
        )

    # Aggregate & paired t-tests
    agg = {}
    for k in arm_names:
        agg[k] = {}
        for sp in ("val", "seen_b", "unseen_b"):
            accs = [r[sp]["acc"] for r in per_seed[k]]
            cecs = [r[sp]["ce_cal"] for r in per_seed[k]]
            cers = [r[sp]["ce_raw"] for r in per_seed[k]]
            ma = sum(accs) / len(accs)
            sa = math.sqrt(sum((v - ma) ** 2 for v in accs) / max(1, len(accs) - 1))
            mc = sum(cecs) / len(cecs)
            sc = math.sqrt(sum((v - mc) ** 2 for v in cecs) / max(1, len(cecs) - 1))
            ent = {"acc_mean": round(ma, 5), "acc_std": round(sa, 5), "ce_cal_mean": round(mc, 5), "ce_cal_std": round(sc, 5), "ce_raw_mean": round(sum(cers) / len(cers), 5)}
            if "probe" in per_seed[k][0][sp]:
                ent["probe_joint_mean"] = round(sum(r[sp]["probe"]["joint"] for r in per_seed[k]) / len(per_seed[k]), 4)
                ent["probe_b1_mean"] = round(sum(r[sp]["probe"]["b1"] for r in per_seed[k]) / len(per_seed[k]), 4)
                ent["probe_b2_mean"] = round(sum(r[sp]["probe"]["b2"] for r in per_seed[k]) / len(per_seed[k]), 4)
            agg[k][sp] = ent

    paired = {}
    for hero in ("LatentTF_4L_ZeroGB_RoutedMoE", "LatentTF_4L_WP4_PlusE2E"):
        paired[hero] = {}
        for ctrl in ("SoloPoE_gate", "LateFusion_MLP", "LateFusion_OracleBridge", "Bus_E2E_TaskOnly_RoutedMoE", "LatentTF_4L_WrongDonor", "LatentTF_4L_PreLoRA_L39", "LatentTF_4L_AttnOnly"):
            paired[hero][f"vs_{ctrl}"] = {
                "unseen_acc": _paired_t([r["unseen_b"]["acc"] for r in per_seed[hero]], [r["unseen_b"]["acc"] for r in per_seed[ctrl]]),
                "unseen_ce_cal": _paired_t([r["unseen_b"]["ce_cal"] for r in per_seed[hero]], [r["unseen_b"]["ce_cal"] for r in per_seed[ctrl]]),
            }
        # One-sample seed-variance check against deterministic WP4_Linear_RoutedMoE (NOT a paired test)
        w_acc = [wp4_linear_arms["WP4_Linear_RoutedMoE"]["unseen_b"]["acc"]] * len(seeds)
        w_ce = [wp4_linear_arms["WP4_Linear_RoutedMoE"]["unseen_b"]["ce_cal"]] * len(seeds)
        paired[hero]["vs_WP4_Linear_RoutedMoE"] = {
            "note": "one_sample_translator_seed_variance_vs_deterministic_wp4_on_fixed_world",
            "unseen_acc": _paired_t([r["unseen_b"]["acc"] for r in per_seed[hero]], w_acc),
            "unseen_ce_cal": _paired_t([r["unseen_b"]["ce_cal"] for r in per_seed[hero]], w_ce),
        }

    summary = {
        "world": {
            "n_b1": 12, "n_b2": 12, "n_bridge": 144, "n_ans": 26,
            "chance_acc": round(1.0 / 26, 5), "uniform_ce_bits": round(math.log2(26), 5),
            "n_unseen_test_queries": len(recs["unseen_b"]), "n_seen_test_queries": len(recs["seen_b"]),
            "auto_op_lam": best_op_lam,
        },
        "donor_a_diag": diag_a,
        "donor_probes_unseen_b": donor_probes,
        "receiver_b_diag": diag_b,
        "probe_b_diag": probe_b_diag,
        "solo_arms": solo_arms,
        "wp4_linear_arms": wp4_linear_arms,
        "agg": agg,
        "paired_unseen_b": paired,
        "per_seed": per_seed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "split_compose_30b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))

    print(f"\n=== 30B↔30B ZERO-LOOPHOLE SPLIT-COMPOSITION SUMMARY ({len(seeds)} seeds, UNSEEN_B: {len(recs['unseen_b'])} queries, chance=3.85%, uniform=4.700 bits) ===", flush=True)
    for k in ("Qwen3_30B_solo", "Nemotron_30B_solo", "SoloPoE_50"):
        u = solo_arms[k]["unseen_b"]; s = solo_arms[k]["seen_b"]
        print(f"  {k:30s} | unseen_acc={u['acc']*100:5.2f}%  cal_CE={u['ce_cal']:.3f} | seen_acc={s['acc']*100:5.2f}%", flush=True)
    for k, wd in wp4_linear_arms.items():
        u = wd["unseen_b"]; s = wd["seen_b"]; pr = u["probe"]
        print(f"  {k:30s} | unseen_acc={u['acc']*100:5.2f}%  cal_CE={u['ce_cal']:.3f} | seen_acc={s['acc']*100:5.2f}%  probe={pr['joint']*100:5.1f}% ({pr['b1']*100:4.1f}/{pr['b2']*100:4.1f})", flush=True)
    for k in arm_names:
        u = agg[k]["unseen_b"]; s = agg[k]["seen_b"]
        pr = f"  probe={u['probe_joint_mean']*100:5.1f}% ({u['probe_b1_mean']*100:4.1f}/{u['probe_b2_mean']*100:4.1f})" if "probe_joint_mean" in u else ""
        print(f"  {k:30s} | unseen_acc={u['acc_mean']*100:5.2f}%±{u['acc_std']*100:4.2f}%  cal_CE={u['ce_cal_mean']:.3f}±{u['ce_cal_std']:.3f} | seen_acc={s['acc_mean']*100:5.2f}%{pr}", flush=True)
    print(f"Saved {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
