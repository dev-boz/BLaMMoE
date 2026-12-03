"""Attack 1 (Stage 1): 30B↔30B 3-Hop Simultaneous Ping-Pong (`Q → LaM → N → LaM → Q`).

Tests simultaneous multi-stage co-evolution between frozen `Qwen3-30B-A3B-Base` and frozen
`Nemotron-3-Nano-30B-A3B-Base` mediated by ONE shared Latent Attention Model (`LaM`).

Split-composition scope boundary (same protocol as `pilot_split_compose_30b.py`):
  - Each frozen specialist holds its own complete, strictly isolated private knowledge table:
      * Hop 1 (Qwen `L16,18,20,22,24`): all 576 private codenames -> `b1` (ZERO `T_N`, ZERO `G_Q`).
      * Hop 2 (Nemotron `L34,36,38`):   all 144 natural `b1 -> b2=T_N(b1)` (ZERO codenames, ZERO `G_Q`).
      * Hop 3 (Qwen `L40,42,44,46,47`): all 576 natural `(b2, op) -> G_Q` (ZERO codenames, ZERO `T_N`).
  - `UNSEEN_B` (`b_test`, 24 bridges, 384 queries, chance = 3.85%) is strictly held out from the
    cross-model translators (`Exchange 1`, `Exchange 2`, `SharedBidirectionalLaM30B`), which train
    ONLY on `b_train` (108 bridges), select hyperparams on `b_val` (12 bridges), and NEVER see
    `b_test` or `G_Q`.

Usage (single 65 GB CMP 170HX or dual CMP 170HX; defaults match v5, pass `--hop2-mid-aux --hop2-add-prob 0.60 --hop3-add-prob 0.50 --hop3-steps 1000` for v6):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_pingpong_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 0 --out-dir results/pingpong_30b_s42_v5
"""
from __future__ import annotations

import argparse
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
from blammoe.pilot import midprobe, pingpong_30b as pp, split_compose_30b as sc30
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id
from blammoe.toy.compose import LateFusionToyHead, SoloPoEGateToy, fit_val_temperature
from scripts.pilot_probe import hf_id_of
from scripts.pilot_split_compose_30b import _linear_probe_b12, _score_ans, _step_nemo_upper

LN2 = math.log(2.0)


def _train_qwen_hop1_lora(
    stack_q: HFStack,
    tok_q,
    pad_q: int,
    world: pp.PingPongWorld30B,
    dev: torch.device,
    *,
    steps: int = 550,
    bs: int = 64,
    rank: int = 192,
    seed: int = 303,
) -> tuple[sc30.MoELoRAAdapter, dict]:
    """Train Qwen Hop 1 (`L20,22,24,26,28`) ONLY on `Lookup <w1> <w2>;` -> 50% c1 + 50% a1.
    ZERO exposure to `T_N` or `G_Q`! Leaves odd layers `L21,23,25,27,29` 100% unmodified."""
    torch.manual_seed(seed)
    lora = sc30.MoELoRAAdapter(pp.QWEN_HOP1_LORA, stack_q.d_model, rank=rank, dropout=0.05).to(dev)
    opt = torch.optim.AdamW(lora.parameters(), lr=1.5e-3, weight_decay=0.02)

    prompts = [world.comp_prefix(e) for e in range(world.n_ent)]
    c_tids, a_tids = [], []
    for e in range(world.n_ent):
        col, ani = world.bridge_words(int(world.f_q1[e]))
        ct = tok_q.encode(" " + col, add_special_tokens=False)
        at = tok_q.encode(" " + ani, add_special_tokens=False)
        assert len(ct) == 1 and len(at) == 1
        c_tids.append(ct[0]); a_tids.append(at[0])

    ids_all, val_all, lp_all = sc30.encode_prompts_padded(prompts, tok_q, pad_q, dev)
    c_all = torch.tensor(c_tids, dtype=torch.long, device=dev)
    a_all = torch.tensor(a_tids, dtype=torch.long, device=dev)
    bt_idx = torch.tensor(world.e_test_unseen_b, dtype=torch.long, device=dev)

    min_l = min(pp.QWEN_HOP1_LORA)
    with torch.no_grad():
        h_chunks = []
        for i0 in range(0, len(prompts), 128):
            h_c, ctx_c = stack_q.start(ids_all[i0 : i0 + 128], val_all[i0 : i0 + 128])
            for li in range(min_l):
                h_c = stack_q.block(li, h_c, ctx_c)
            h_chunks.append(h_c.detach())
        h_pre = torch.cat(h_chunks, dim=0)
        _, ctx_tmpl = stack_q.start(ids_all[:1], val_all[:1])

    def _fwd(ix: torch.Tensor, *, noise_std: float = 0.0, ckpt: bool = True, return_mid: bool = False):
        h = h_pre[ix]
        if noise_std > 0.0:
            h = h + torch.randn_like(h) * noise_std
        ctx_s = {
            "mask": ctx_tmpl["mask"],
            "pos": ctx_tmpl["pos"],
            "pe": ctx_tmpl["pe"],
            "valid": val_all[ix].reshape(-1),
        }
        h_mid = None
        for li in range(min_l, stack_q.n_blocks):
            if ckpt and torch.is_grad_enabled():
                def _blk(h_in, _li=li):
                    return stack_q.block(_li, h_in, ctx_s)
                h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
            else:
                h = stack_q.block(li, h, ctx_s)
            if li == pp.QWEN_HOP3_HUB:
                h_mid = h[torch.arange(len(ix), device=dev), lp_all[ix]]
        lg_fin = stack_q.head(h[torch.arange(len(ix), device=dev), lp_all[ix]]).float()
        if return_mid:
            return lg_fin, stack_q.head(h_mid).float()
        return lg_fin

    def _eval_top2(idx_t: torch.Tensor, *, noise_std: float = 0.0) -> tuple[float, float, float]:
        hc_s = ha_s = hj_s = 0
        for i0 in range(0, len(idx_t), 128):
            sub_ix = idx_t[i0 : i0 + 128]
            lg = _fwd(sub_ix, noise_std=noise_std, ckpt=False)
            top2 = lg.topk(2, dim=-1).indices
            hc = (top2 == c_all[sub_ix].unsqueeze(1)).any(-1)
            ha = (top2 == a_all[sub_ix].unsqueeze(1)).any(-1)
            hc_s += int(hc.sum()); ha_s += int(ha.sum()); hj_s += int((hc & ha).sum())
        n_t = len(idx_t)
        return hc_s / n_t, ha_s / n_t, hj_s / n_t

    gen = torch.Generator(device=dev).manual_seed(seed)
    N = len(prompts)
    all_idx = torch.arange(N, dtype=torch.long, device=dev)
    with lora.attach(stack_q):
        for step in range(1, steps + 1):
            ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
            prog = (step - 1) / max(1, steps)
            lr = 1.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            lora.train()
            opt.zero_grad(set_to_none=True)
            logits, logits_mid = _fwd(ix, noise_std=0.15, ckpt=True, return_mid=True)
            loss_fin = 0.5 * F.cross_entropy(logits, c_all[ix]) + 0.5 * F.cross_entropy(logits, a_all[ix])
            loss_mid = 0.5 * F.cross_entropy(logits_mid, c_all[ix]) + 0.5 * F.cross_entropy(logits_mid, a_all[ix])
            loss = 0.5 * loss_fin + 0.5 * loss_mid
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()

            if step % 75 == 0 or step == steps:
                lora.eval()
                with torch.no_grad():
                    hc, ha, hj = _eval_top2(all_idx, noise_std=0.15)
                print(
                    f"  [Hop 1 Qwen {pp.QWEN_HOP1_LORA}] step {step:3d}/{steps} | loss={float(loss.detach()):.3f} | "
                    f"all_table_top2(c1/a1/both)={hc:.3f}/{ha:.3f}/{hj:.3f}",
                    flush=True,
                )
                if hj >= 0.99 and float(loss.detach()) < 0.72:
                    break

    lora.eval()
    for p in lora.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        _, _, hj_base = _eval_top2(bt_idx)
        with lora.attach(stack_q):
            hc_l, ha_l, hj_l = _eval_top2(bt_idx)
    return lora, {
        "btest_top2_c1": round(hc_l, 4),
        "btest_top2_a1": round(ha_l, 4),
        "btest_top2_both": round(hj_l, 4),
        "btest_top2_base": round(hj_base, 4),
    }


def _train_qwen_hop3_lora(
    stack_q: HFStack,
    tok_q,
    pad_q: int,
    world: pp.PingPongWorld30B,
    ans_ids_q: list[int],
    dev: torch.device,
    *,
    steps: int = 900,
    bs: int = 64,
    rank: int = 192,
    add_prob: float = 0.70,
    seed: int = 404,
) -> tuple[sc30.MoELoRAAdapter, torch.Tensor, dict]:
    """Train Qwen Hop 3 (`L40,42,44,46,47`) ONLY on natural prompts `Lookup <c2> <a2> mode <op>:`
    -> `G_Q(b2, op)` (ZERO codenames, ZERO `T_N`!). Uses 65% mismatched same-op natural KV past so
    `L40..47` MUST read `(c2, a2)` strictly from the `L39` latent state rather than prompt KV tokens!"""
    torch.manual_seed(seed)
    lora = sc30.MoELoRAAdapter(pp.QWEN_HOP3_LORA, stack_q.d_model, rank=rank, dropout=0.05).to(dev)
    opt = torch.optim.AdamW(lora.parameters(), lr=1.2e-3, weight_decay=0.04)

    dir_prompts, dir_y, dir_b2, dir_op = [], [], [], []
    for b2 in range(world.n_bridge):
        for op in range(world.n_op):
            p, y = world.hop3_direct_prompt(b2, op)
            dir_prompts.append(p); dir_y.append(y); dir_b2.append(b2); dir_op.append(op)

    dir_rows = [tok_q.encode(p, add_special_tokens=False) for p in dir_prompts]
    T_max = max(len(r) for r in dir_rows)
    dir_rows_pad = [r + [pad_q] * (T_max - len(r)) for r in dir_rows]
    dir_pos = [[len(r) - 1] for r in dir_rows]
    ans_t = torch.tensor(ans_ids_q, dtype=torch.long, device=dev)
    y_t = torch.tensor(dir_y, dtype=torch.long, device=dev)

    with torch.no_grad():
        h39_chunks, pi_chunks = [], []
        past_chunks: dict[int, dict[str, list[torch.Tensor]]] = {}
        for i0 in range(0, len(dir_rows_pad), 128):
            xc, past_c, _, _, pi_c = midprobe._clean_pass_with_past(
                stack_q, dir_rows_pad[i0 : i0 + 128], dir_pos[i0 : i0 + 128],
                [pp.QWEN_HOP3_HUB], pp.QWEN_HOP3_HUB + 1, pad_q,
            )
            h39_chunks.append(xc[pp.QWEN_HOP3_HUB].detach())
            pi_chunks.append(pi_c.detach())
            for li, pd in past_c.items():
                past_chunks.setdefault(li, {})
                for k, v in pd.items():
                    past_chunks[li].setdefault(k, []).append(v.detach())
        h39_nat = torch.cat(h39_chunks, dim=0)
        pi_nat = torch.cat(pi_chunks, dim=0)
        past_nat = {li: {k: torch.cat(vs, dim=0) for k, vs in pd.items()} for li, pd in past_chunks.items()}

    by_op = {op: [i for i, o in enumerate(dir_op) if o == op] for op in range(world.n_op)}
    b2_test_set = set(world.t_n[world.b_test].tolist())
    bt_idx = [i for i, b2 in enumerate(dir_b2) if b2 in b2_test_set]

    def _sub_past(idx_cpu: list[int]):
        idx_t = torch.tensor(idx_cpu, dtype=torch.long, device=dev)
        sub_p = {li: {k: v[idx_t] for k, v in pd.items()} for li, pd in past_nat.items()}
        return sub_p, torch.arange(len(idx_cpu), dtype=torch.long, device=dev), pi_nat[idx_t]

    N = len(dir_prompts)
    # Strictly Qwen-internal additive (color + animal | op) decomposition of Qwen's OWN natural h39_nat
    # (ZERO codenames, ZERO T_N, ZERO Nemotron!). Interaction dropout prevents L40..47 from shortcutting
    # on pairwise (c2, a2) token interactions unavailable on unseen compositional bridges!
    h39_f = h39_nat.float().view(world.n_b1, world.n_b2, world.n_op, stack_q.d_model)
    h39_add_4d = (
        h39_f.mean(dim=1, keepdim=True)
        + h39_f.mean(dim=0, keepdim=True)
        - h39_f.mean(dim=(0, 1), keepdim=True)
    )
    h39_add = h39_add_4d.reshape(N, stack_q.d_model)
    h39_int = h39_nat.float() - h39_add
    h39_op_mu = h39_f.mean(dim=(0, 1), keepdim=True).expand_as(h39_f).reshape(N, stack_q.d_model)
    h39_c_rms = float((h39_add - h39_op_mu).pow(2).mean().sqrt().clamp_min(1e-5))
    with lora.attach(stack_q):
        for step in range(1, steps + 1):
            ix_cpu = torch.randint(0, N, (bs,)).tolist()
            ix = torch.tensor(ix_cpu, dtype=torch.long, device=dev)
            past_ix = list(ix_cpu)
            # 75% mismatched same-op natural KV past so L40..47 CANNOT cheat via literal <c2> <a2> KV tokens!
            for j in range(bs // 4, bs):
                pool = by_op[dir_op[ix_cpu[j]]]
                past_ix[j] = pool[int(torch.randint(0, len(pool), (1,)).item())]
            spast, swi, spi = _sub_past(past_ix)

            prog = (step - 1) / max(1, steps)
            lr = 1.2e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            lora.train()
            opt.zero_grad(set_to_none=True)
            # `add_prob` pure additive (beta=0) + remainder exact natural (beta=1)
            beta = (torch.rand((bs, 1), device=dev) >= add_prob).float()
            rad_q3 = torch.empty((bs, 1), device=dev).uniform_(0.45, 1.15)
            base_q3 = h39_op_mu[ix] + rad_q3 * (h39_add[ix] - h39_op_mu[ix]) + beta * h39_int[ix]
            h_in_q3 = (base_q3 + torch.randn_like(base_q3) * (0.12 * h39_c_rms)).to(h39_nat.dtype)
            h_fin = pp.step_qwen_upper(stack_q, h_in_q3, spast, swi, spi, pp.QWEN_HOP3_HUB, use_checkpoint=False)
            logits_ans = stack_q.head(h_fin).float()[:, ans_t]
            loss = F.cross_entropy(logits_ans, y_t[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()

            if step % 75 == 0 or step == steps:
                lora.eval()
                with torch.no_grad():
                    # Check convergence on ALL 576 natural table entries (never early-stop on bt_idx!)
                    all_i = list(range(N))
                    mis_all = [by_op[dir_op[i]][(i + 7) % len(by_op[dir_op[i]])] for i in all_i]
                    sp_m, wi_m, pi_m = _sub_past(mis_all)
                    hf_m = pp.step_qwen_upper(stack_q, h39_nat, sp_m, wi_m, pi_m, pp.QWEN_HOP3_HUB)
                    acc_mis = float((stack_q.head(hf_m).float()[:, ans_t].argmax(-1) == y_t).float().mean())
                    hf_a = pp.step_qwen_upper(stack_q, h39_add.to(h39_nat.dtype), sp_m, wi_m, pi_m, pp.QWEN_HOP3_HUB)
                    acc_add = float((stack_q.head(hf_a).float()[:, ans_t].argmax(-1) == y_t).float().mean())
                print(
                    f"  [Hop 3 Qwen L40..47] step {step:3d}/{steps} | loss={float(loss.detach()):.3f} | "
                    f"mismatched_past_all(nat/add)={acc_mis:.4f}/{acc_add:.4f}",
                    flush=True,
                )
                if acc_mis >= 0.99 and acc_add >= 0.99 and float(loss.detach()) < 0.04:
                    break

    lora.eval()
    for p in lora.parameters():
        p.requires_grad_(False)
    with torch.no_grad(), lora.attach(stack_q):
        sp_ok, wi_ok, pi_ok = _sub_past(bt_idx)
        hf_ok = pp.step_qwen_upper(stack_q, h39_nat[bt_idx], sp_ok, wi_ok, pi_ok, pp.QWEN_HOP3_HUB)
        acc_dir = float((stack_q.head(hf_ok).float()[:, ans_t].argmax(-1) == y_t[bt_idx]).float().mean())
        mis_bt = [by_op[dir_op[i]][(i + 7) % len(by_op[dir_op[i]])] for i in bt_idx]
        sp_m, wi_m, pi_m = _sub_past(mis_bt)
        hf_m = pp.step_qwen_upper(stack_q, h39_nat[bt_idx], sp_m, wi_m, pi_m, pp.QWEN_HOP3_HUB)
        acc_mis = float((stack_q.head(hf_m).float()[:, ans_t].argmax(-1) == y_t[bt_idx]).float().mean())
        hf_a = pp.step_qwen_upper(stack_q, h39_add[bt_idx].to(h39_nat.dtype), sp_m, wi_m, pi_m, pp.QWEN_HOP3_HUB)
        acc_add = float((stack_q.head(hf_a).float()[:, ans_t].argmax(-1) == y_t[bt_idx]).float().mean())

    return lora, h39_nat.detach(), {
        "direct_b2test_acc": round(acc_dir, 4),
        "mismatched_natural_past_b2test_acc": round(acc_mis, 4),
        "mismatched_additive_b2test_acc": round(acc_add, 4),
    }


def _train_nemo_hop2_lora(
    stack_n: HFStack,
    tok_n,
    pad_n: int,
    world: pp.PingPongWorld30B,
    dev: torch.device,
    *,
    steps: int = 750,
    bs: int = 64,
    rank: int = 320,
    add_prob: float = 0.70,
    mid_aux: bool = False,
    seed: int = 202,
) -> tuple[sc30.MoELoRAAdapter, torch.Tensor, dict, dict]:
    """Train Nemotron Hop 2 (`L34, 36, 38` ONLY — leaving `L40,43,45,47,49,51` with ZERO LoRA!) ONLY on the
    144 natural prompts `Transform <c1> <a1>;` -> 50% c2 + 50% a2 (`b2 = T_N(b1)`).
    ZERO codenames, ZERO `G_Q`! Uses 75% mismatched natural Mamba2 past so `L34..51` MUST read
    `(c1, a1)` strictly from the `L33` latent state."""
    torch.manual_seed(seed)
    lora = sc30.MoELoRAAdapter(pp.NEMO_HOP2_LORA, stack_n.d_model, rank=rank, dropout=0.05).to(dev)
    opt = torch.optim.AdamW(lora.parameters(), lr=1.2e-3, weight_decay=0.03)

    nat_prompts, c2_tids, a2_tids = [], [], []
    for b1 in range(world.n_bridge):
        p, b2 = world.hop2_transform_prompt(b1)
        col2, ani2 = world.bridge_words(b2)
        ct = tok_n.encode(" " + col2, add_special_tokens=False)
        at = tok_n.encode(" " + ani2, add_special_tokens=False)
        assert len(ct) == 1 and len(at) == 1
        nat_prompts.append(p); c2_tids.append(ct[0]); a2_tids.append(at[0])

    nat_rows = [tok_n.encode(p, add_special_tokens=False) for p in nat_prompts]
    nat_pos = [[len(r) - 1] for r in nat_rows]
    c2_t = torch.tensor(c2_tids, dtype=torch.long, device=dev)
    a2_t = torch.tensor(a2_tids, dtype=torch.long, device=dev)
    bt_idx = list(world.b_test)

    with torch.no_grad():
        xc_nat, past_nat, _, wi_nat, pi_nat = midprobe._clean_pass_with_past(
            stack_n, nat_rows, nat_pos, [pp.NEMO_HUB], pp.NEMO_HUB + 1, pad_n
        )
        h42_nat = xc_nat[pp.NEMO_HUB].detach()  # [144, 2688]

    def _sub_past(idx_cpu: list[int]):
        idx_t = torch.tensor(idx_cpu, dtype=torch.long, device=dev)
        sub_p = {li: {k: v[idx_t] for k, v in pd.items()} for li, pd in past_nat.items()}
        return sub_p, torch.arange(len(idx_cpu), dtype=torch.long, device=dev), pi_nat[idx_t]

    N = len(nat_prompts)
    # Strictly Nemotron-internal additive (color + animal) decomposition of Nemotron's OWN natural h33_nat
    # (ZERO codenames, ZERO Qwen, ZERO G_Q!). Interaction dropout forces L34..38 to compute T_N(c1, a1)
    # via true nonlinear conjunction of additive (color + animal) coordinates instead of memorizing h_int!
    h42_f = h42_nat.float().view(world.n_b1, world.n_b2, stack_n.d_model)
    h42_mu = h42_nat.float().mean(0, keepdim=True)
    h42_add = (
        h42_f.mean(dim=1, keepdim=True)
        + h42_f.mean(dim=0, keepdim=True)
        - h42_f.mean(dim=(0, 1), keepdim=True)
    ).reshape(N, stack_n.d_model)
    h42_int = h42_nat.float() - h42_add
    h42_c_rms = float((h42_add - h42_mu).pow(2).mean().sqrt().clamp_min(1e-5))
    def _step_nemo_with_mid(h_in: torch.Tensor, spast: dict, swi: torch.Tensor, spi: torch.Tensor, mid_li: int = 40):
        h = h_in.unsqueeze(0)
        h_mid = None
        for li in range(pp.NEMO_HUB + 1, stack_n.n_blocks):
            def _blk(x_in, _li=li):
                return midprobe._step_block_1tok(stack_n, _li, x_in, spast.get(_li), swi, spi)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
            if li == mid_li:
                h_mid = h[0]
        return h[0], h_mid

    with lora.attach(stack_n):
        for step in range(1, steps + 1):
            ix_cpu = torch.randint(0, N, (bs,)).tolist()
            ix = torch.tensor(ix_cpu, dtype=torch.long, device=dev)
            past_ix = list(ix_cpu)
            for j in range(bs // 4, bs):
                past_ix[j] = int(torch.randint(0, N, (1,)).item())
            spast, swi, spi = _sub_past(past_ix)

            prog = (step - 1) / max(1, steps)
            lr = (1.4e-3 if mid_aux else 1.2e-3) * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr
            lora.train()
            opt.zero_grad(set_to_none=True)
            # `add_prob` pure additive (beta=0) + remainder exact natural (beta=1), plus radial scale & mild noise
            beta = (torch.rand((bs, 1), device=dev) >= add_prob).float()
            rad_n2 = torch.empty((bs, 1), device=dev).uniform_(0.40, 1.15)
            base_n2 = h42_mu + rad_n2 * (h42_add[ix] - h42_mu) + beta * h42_int[ix]
            h_in = (base_n2 + torch.randn_like(base_n2) * (0.18 * h42_c_rms)).to(h42_nat.dtype)
            if mid_aux:
                h_fin, h_mid = _step_nemo_with_mid(h_in, spast, swi, spi, mid_li=40)
                logits = stack_n.head(h_fin).float()
                logits_mid = stack_n.head(h_mid).float()
                loss_fin = 0.5 * F.cross_entropy(logits, c2_t[ix]) + 0.5 * F.cross_entropy(logits, a2_t[ix])
                loss_mid = 0.5 * F.cross_entropy(logits_mid, c2_t[ix]) + 0.5 * F.cross_entropy(logits_mid, a2_t[ix])
                loss = 0.5 * loss_fin + 0.5 * loss_mid
            else:
                h_fin = _step_nemo_upper(stack_n, h_in, spast, swi, spi, pp.NEMO_HUB, use_checkpoint=True)
                logits = stack_n.head(h_fin).float()
                loss = 0.5 * F.cross_entropy(logits, c2_t[ix]) + 0.5 * F.cross_entropy(logits, a2_t[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora.parameters(), 1.0)
            opt.step()

            if step % 75 == 0 or step == steps:
                lora.eval()
                with torch.no_grad():
                    # Check convergence on ALL 144 natural table entries (never early-stop on bt_idx!)
                    mis_all = [(b + 37) % N for b in range(N)]
                    sp_m, wi_m, pi_m = _sub_past(mis_all)
                    hf_m = _step_nemo_upper(stack_n, h42_nat, sp_m, wi_m, pi_m, pp.NEMO_HUB)
                    t2 = stack_n.head(hf_m).float().topk(2, dim=-1).indices
                    hc = (t2 == c2_t.unsqueeze(1)).any(-1)
                    ha = (t2 == a2_t.unsqueeze(1)).any(-1)
                    hj = float((hc & ha).float().mean())
                    hf_a = _step_nemo_upper(stack_n, h42_add.to(h42_nat.dtype), sp_m, wi_m, pi_m, pp.NEMO_HUB)
                    t2a = stack_n.head(hf_a).float().topk(2, dim=-1).indices
                    hja = float(((t2a == c2_t.unsqueeze(1)).any(-1) & (t2a == a2_t.unsqueeze(1)).any(-1)).float().mean())
                print(
                    f"  [Hop 2 Nemotron {pp.NEMO_HOP2_LORA}] step {step:3d}/{steps} | loss={float(loss.detach()):.3f} | "
                    f"mismatched_past_all_top2(nat/add)={hj:.3f}/{hja:.3f}",
                    flush=True,
                )
                if hj >= 0.99 and hja >= 0.99 and float(loss.detach()) < 0.72:
                    break

    lora.eval()
    for p in lora.parameters():
        p.requires_grad_(False)

    # Capture Rule-8 decomposed natural Hop-2 outputs (for Modular Exchange 2 + linear (c2, a2) probe!)
    with torch.no_grad():
        sp_all, wi_all, pi_all = _sub_past(list(range(N)))
        nat_decomp = pp.step_nemo_hop2_decomposed(stack_n, h42_nat, sp_all, wi_all, pi_all, lora)
        t2_nat = stack_n.head(nat_decomp["h_fin"]).float().topk(2, dim=-1).indices
        hc_n = (t2_nat[bt_idx] == c2_t[bt_idx].unsqueeze(1)).any(-1)
        ha_n = (t2_nat[bt_idx] == a2_t[bt_idx].unsqueeze(1)).any(-1)
        hj_n = float((hc_n & ha_n).float().mean())
        add_decomp = pp.step_nemo_hop2_decomposed(stack_n, h42_add.to(h42_nat.dtype), sp_all, wi_all, pi_all, lora)
        t2_add = stack_n.head(add_decomp["h_fin"]).float().topk(2, dim=-1).indices
        hj_a = float(((t2_add[bt_idx] == c2_t[bt_idx].unsqueeze(1)).any(-1) & (t2_add[bt_idx] == a2_t[bt_idx].unsqueeze(1)).any(-1)).float().mean())

    return lora, h42_nat.detach(), nat_decomp, {
        "direct_transform_btest_top2_c2": round(float(hc_n.float().mean()), 4),
        "direct_transform_btest_top2_a2": round(float(ha_n.float().mean()), 4),
        "direct_transform_btest_top2_both": round(hj_n, 4),
        "additive_transform_btest_top2_both": round(hj_a, 4),
    }


def _agg_x(X: torch.Tensor, agg: str) -> torch.Tensor:
    xf = X.float()
    if agg == "sum" and xf.ndim == 3:
        return xf.sum(dim=1)
    return xf.reshape(len(xf), -1)


def _fit_ridge(
    X_tr: torch.Tensor, Y_tr: torch.Tensor, X_va: torch.Tensor, Y_va: torch.Tensor,
    lambdas=(100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0, 100000.0, 300000.0, 1000000.0),
    target_ranks=(0, 24, 48),
):
    """Select `(agg, target_rank, lam)` strictly on `val` MSE (ZERO `b_test`, ZERO `G_Q`).
    Tests flattened `concat` vs layer-summed `sum` (when 3D with K>1) and optional top-k SVD
    denoising fitted strictly on `Y_tr - y_mu`. Returns `(pack, meta_str, val_r2)`."""
    Yf = Y_tr.float()
    Yv = Y_va.float()
    y_mu = Yf.mean(0, keepdim=True)
    Yc = Yf - y_mu
    tss_v = float(((Yv - Yv.mean(0, keepdim=True)) ** 2).mean().clamp_min(1e-8))

    _, _, Vh_full = torch.linalg.svd(Yc, full_matrices=False)
    rank_cands: list[tuple[int, torch.Tensor | None, torch.Tensor]] = []
    for rk in target_ranks:
        if rk > 0 and rk < min(Yc.shape):
            V_k = Vh_full[:rk].T
            rank_cands.append((rk, V_k, Yc @ V_k))
        elif rk == 0:
            rank_cands.append((0, None, Yc))

    agg_cands = ("concat", "sum") if (X_tr.ndim == 3 and X_tr.shape[1] > 1) else ("concat",)
    best = (1e18, "", None, -1.0)
    for agg in agg_cands:
        Xf = _agg_x(X_tr, agg)
        Xv = _agg_x(X_va, agg)
        x_mu = Xf.mean(0, keepdim=True)
        Xc = Xf - x_mu
        Xvc = Xv - x_mu
        wide = Xc.shape[1] > Xc.shape[0]
        gram = (Xc @ Xc.T) if wide else (Xc.T @ Xc)
        eye = torch.eye(gram.shape[0], device=Xc.device)
        for lam in lambdas:
            A = gram + lam * eye
            for rk, V_k, Yc_fit in rank_cands:
                if wide:
                    W_sub = Xc.T @ torch.linalg.solve(A, Yc_fit)
                else:
                    W_sub = torch.linalg.solve(A, Xc.T @ Yc_fit)
                W = (W_sub @ V_k.T) if V_k is not None else W_sub
                pv = y_mu + Xvc @ W
                mse = float(F.mse_loss(pv, Yv))
                if mse < best[0]:
                    r2 = 1.0 - mse / tss_v
                    best = (mse, f"agg={agg},rk={rk},lam={lam:.0f}", (agg, x_mu, y_mu, W), r2)
    return best[2], best[1], best[3]


def _apply_ridge(pack, X: torch.Tensor) -> torch.Tensor:
    agg, x_mu, y_mu, W = pack
    return y_mu + (_agg_x(X, agg) - x_mu) @ W


def main() -> int:
    ap = argparse.ArgumentParser(description="30B↔30B 3-Hop Simultaneous Ping-Pong (Q -> LaM -> N -> LaM -> Q)")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/pingpong_30b_s42")
    ap.add_argument("--gpu-q", type=int, default=0, help="CUDA device index for Qwen3-30B")
    ap.add_argument("--gpu-n", type=int, default=0, help="CUDA device index for Nemotron-30B (same or separate GPU)")
    ap.add_argument("--world-seed", type=int, default=42)
    ap.add_argument("--ent-per-b", type=int, default=4)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--hop1-steps", type=int, default=550)
    ap.add_argument("--hop2-steps", type=int, default=750)
    ap.add_argument("--hop3-steps", type=int, default=900)
    ap.add_argument("--hop2-add-prob", type=float, default=0.70)
    ap.add_argument("--hop3-add-prob", type=float, default=0.70)
    ap.add_argument("--hop2-mid-aux", action="store_true", help="Enable Nemotron L40 auxiliary logit-lens loss (v6)")
    ap.add_argument("--lam-steps", type=int, default=650)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_q = torch.device(f"cuda:{args.gpu_q}" if torch.cuda.is_available() else "cpu")
    dev_n = torch.device(f"cuda:{args.gpu_n}" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = pp.PingPongWorld30B.build(seed=args.world_seed, ent_per_b=args.ent_per_b)
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    ans_ids_q = [tok_q.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_ids_n = [tok_n.encode(s, add_special_tokens=False)[0] for s in world.ans_strs]
    ans_t_q = torch.tensor(ans_ids_q, dtype=torch.long, device=dev_q)
    ans_t_n = torch.tensor(ans_ids_n, dtype=torch.long, device=dev_n)

    recs = {
        "train": world.comp_records(world.e_train),
        "val": world.comp_records(world.e_val),
        "seen_b": world.comp_records(world.e_test_seen_b),
        "unseen_b": world.comp_records(world.e_test_unseen_b),
    }
    print(
        f"[pingpong30b] World seed={args.world_seed} | 12x12=144 bridges | non-factorized bijection T_N | "
        f"train={len(recs['train'])} val={len(recs['val'])} seen_b={len(recs['seen_b'])} unseen_b={len(recs['unseen_b'])} | "
        f"chance={100/world.n_ans:.2f}% ({math.log2(world.n_ans):.4f} bits) | dev_q={dev_q} dev_n={dev_n}",
        flush=True,
    )

    # =========================================================================
    # PHASE 1: Load BOTH frozen 30B models simultaneously!
    # =========================================================================
    print(f"[pingpong30b] Loading frozen Qwen3-30B-A3B-Base on {dev_q}...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev_q)
    stack_q = HFStack(lm_q)
    print(f"[pingpong30b] Loading frozen Nemotron-3-Nano-30B-A3B-Base on {dev_n}...", flush=True)
    lm_n = load_quantized(cfg.models["n"], dev_n)
    stack_n = HFStack(lm_n)
    if dev_q.type == "cuda":
        print(
            f"[pingpong30b] BOTH 30B models resident simultaneously! "
            f"VRAM(q)={torch.cuda.memory_allocated(dev_q)/1e9:.2f}GB "
            f"VRAM(n)={torch.cuda.memory_allocated(dev_n)/1e9:.2f}GB",
            flush=True,
        )

    # =========================================================================
    # PHASE 2: Train strictly private per-hop adapters (ZERO cross-hop leakage!)
    # =========================================================================
    print(f"\n[pingpong30b] --- Training Hop 1 (Qwen {pp.QWEN_HOP1_LORA}: codename -> b1, ZERO T_N / G_Q) ---", flush=True)
    lora_q1, diag_h1 = _train_qwen_hop1_lora(stack_q, tok_q, pad_q, world, dev_q, steps=args.hop1_steps)
    print(f"[pingpong30b] Hop 1 diag: {diag_h1}", flush=True)

    print(f"\n[pingpong30b] --- Training Hop 3 (Qwen {pp.QWEN_HOP3_LORA}: natural (b2, op) -> G_Q, ZERO codenames / T_N) ---", flush=True)
    lora_q3, h39_q_nat, diag_h3 = _train_qwen_hop3_lora(
        stack_q, tok_q, pad_q, world, ans_ids_q, dev_q, steps=args.hop3_steps, add_prob=args.hop3_add_prob,
    )
    print(f"[pingpong30b] Hop 3 diag: {diag_h3}", flush=True)

    print(f"\n[pingpong30b] --- Training Hop 2 (Nemotron {pp.NEMO_HOP2_LORA}: natural b1 -> b2=T_N(b1), ZERO codenames / G_Q) ---", flush=True)
    lora_n2, h42_n_nat, n2_nat_decomp, diag_h2 = _train_nemo_hop2_lora(
        stack_n, tok_n, pad_n, world, dev_n, steps=args.hop2_steps, add_prob=args.hop2_add_prob, mid_aux=args.hop2_mid_aux,
    )
    print(f"[pingpong30b] Hop 2 diag: {diag_h2}", flush=True)

    # =========================================================================
    # PHASE 3: Extract real query states + clean KV/Mamba2 past on BOTH models
    # =========================================================================
    q_data, n_data = {}, {}
    for sp in ("train", "val", "seen_b", "unseen_b"):
        q_data[sp] = pp.extract_qwen_hop1_and_query_past(
            stack_q, [r["prompt"] for r in recs[sp]], [r["prefix"] for r in recs[sp]],
            tok_q, pad_q, lora_q1, lora_q3, ans_ids_q, batch_size=64,
        )
        # Nemotron runs on the real query causal prefix `Lookup <w1> <w2>;` for Hop 2 past, AND full query for Solo_N!
        pref_rows = [tok_n.encode(r["prefix"], add_special_tokens=False) for r in recs[sp]]
        T_p = max(len(r) for r in pref_rows)
        pref_pad = [r + [pad_n] * (T_p - len(r)) for r in pref_rows]
        pref_pos = [[len(r) - 1] for r in pref_rows]
        full_rows = [tok_n.encode(r["prompt"], add_special_tokens=False) for r in recs[sp]]
        T_f = max(len(r) for r in full_rows)
        full_pad = [r + [pad_n] * (T_f - len(r)) for r in full_rows]
        full_pos = [[len(r) - 1] for r in full_rows]

        h42_p_l, pi_p_l, n2_solo_ro_l, n2_solo_la_l, n_hfin_l = [], [], [], [], []
        past_p_chunks: dict[int, dict[str, list[torch.Tensor]]] = {}
        with torch.no_grad():
            for i0 in range(0, len(pref_pad), 128):
                sl = slice(i0, i0 + 128)
                xc_p, past_p, _, wi_p, pi_p = midprobe._clean_pass_with_past(
                    stack_n, pref_pad[sl], pref_pos[sl], [pp.NEMO_HUB], pp.NEMO_HUB + 1, pad_n
                )
                h42_p_l.append(xc_p[pp.NEMO_HUB].detach().cpu())
                pi_p_l.append(pi_p.detach().cpu())
                for li, pd in past_p.items():
                    past_p_chunks.setdefault(li, {})
                    for k, v in pd.items():
                        past_p_chunks[li].setdefault(k, []).append(v.detach().cpu())
                # Also capture Solo_N Hop-2 decomposed routed outputs (no Exchange 1 -> Uncoupled_1Hop_NQ control!)
                dec_solo = pp.step_nemo_hop2_decomposed(stack_n, xc_p[pp.NEMO_HUB], past_p, wi_p, pi_p, lora_n2)
                n2_solo_ro_l.append(dec_solo["routed_only"].to(torch.bfloat16).cpu())

                # Solo_N answer logits on the full query prompt
                with lora_n2.attach(stack_n):
                    _, _, bf_f, _, _ = midprobe._clean_pass_with_past(
                        stack_n, full_pad[sl], full_pos[sl], [pp.NEMO_HUB], pp.NEMO_HUB + 1, pad_n
                    )
                hf_n = stack_n.final_norm(bf_f).detach()
                n_hfin_l.append(hf_n.cpu())
                n2_solo_la_l.append(stack_n.head_from_normed(hf_n).float()[:, ans_t_n].detach().cpu())

        n_data[sp] = {
            "h42_query": torch.cat(h42_p_l, dim=0),
            "pi": torch.cat(pi_p_l, dim=0),
            "past": {li: {k: torch.cat(vs, dim=0) for k, vs in pd.items()} for li, pd in past_p_chunks.items()},
            "solo_n2_routed": torch.cat(n2_solo_ro_l, dim=0),
            "h_fin_solo": torch.cat(n_hfin_l, dim=0),
            "solo_logits_ans": torch.cat(n2_solo_la_l, dim=0),
            "y": torch.tensor([r["y"] for r in recs[sp]], dtype=torch.long),
            "b1": torch.tensor([r["b1"] for r in recs[sp]], dtype=torch.long),
            "c1": torch.tensor([r["c1"] for r in recs[sp]], dtype=torch.long),
            "a1": torch.tensor([r["a1"] for r in recs[sp]], dtype=torch.long),
            "b2": torch.tensor([r["b2"] for r in recs[sp]], dtype=torch.long),
            "c2": torch.tensor([r["c2"] for r in recs[sp]], dtype=torch.long),
            "a2": torch.tensor([r["a2"] for r in recs[sp]], dtype=torch.long),
        }

    # Helpers to run live Hop 2 on Nemotron (`dev_n`) and live Hop 3 on Qwen (`dev_q`) in chunks!
    @torch.no_grad()
    def _run_live_hop2_nemo(sp: str, h42_in: torch.Tensor, chunk: int = 128) -> dict[str, torch.Tensor]:
        N_sp = len(h42_in)
        ro_l, cum_l, ad_l, res_l, hfin_l, la_l = [], [], [], [], [], []
        pfull = n_data[sp]["past"]
        for i0 in range(0, N_sp, chunk):
            sl = slice(i0, min(N_sp, i0 + chunk))
            m = sl.stop - sl.start
            spast = {li: {k: v[sl].to(dev_n, non_blocking=True) for k, v in pd.items()} for li, pd in pfull.items()}
            swi = torch.arange(m, dtype=torch.long, device=dev_n)
            spi = n_data[sp]["pi"][sl].to(dev_n, non_blocking=True)
            out = pp.step_nemo_hop2_decomposed(stack_n, h42_in[sl].to(dev_n, torch.bfloat16), spast, swi, spi, lora_n2)
            ro_l.append(out["routed_only"].float())
            cum_l.append(out["cum_routed_only"].float())
            ad_l.append(out["adapter_delta"].float())
            res_l.append(out["resid"].float())
            hfin_l.append(out["h_fin"].float())
            la_l.append(stack_n.head(out["h_fin"]).float()[:, ans_t_n])
        return {
            "routed_only": torch.cat(ro_l, dim=0),
            "cum_routed_only": torch.cat(cum_l, dim=0),
            "adapter_delta": torch.cat(ad_l, dim=0),
            "resid": torch.cat(res_l, dim=0),
            "h_fin": torch.cat(hfin_l, dim=0),
            "logits_ans": torch.cat(la_l, dim=0),
        }

    @torch.no_grad()
    def _run_live_hop3_qwen(sp: str, h39_in: torch.Tensor, chunk: int = 128) -> torch.Tensor:
        N_sp = len(h39_in)
        las = []
        pfull = q_data[sp]["past_40_47"]
        with lora_q3.attach(stack_q):
            for i0 in range(0, N_sp, chunk):
                sl = slice(i0, min(N_sp, i0 + chunk))
                m = sl.stop - sl.start
                spast = {li: {k: v[sl].to(dev_q, non_blocking=True) for k, v in pd.items()} for li, pd in pfull.items()}
                swi = torch.arange(m, dtype=torch.long, device=dev_q)
                spi = q_data[sp]["last_pos"][sl].to(dev_q, non_blocking=True)
                hf = pp.step_qwen_upper(stack_q, h39_in[sl].to(dev_q, torch.bfloat16), spast, swi, spi, pp.QWEN_HOP3_HUB)
                las.append(stack_q.head(hf).float()[:, ans_t_q])
        return torch.cat(las, dim=0)

    # Verify BOTH Oracle swaps on real codename queries (`UNSEEN_B`) right now!
    c2_un = torch.tensor([tok_n.encode(" " + world.colors[r["c2"]], add_special_tokens=False)[0] for r in recs["unseen_b"]], device=dev_n)
    a2_un = torch.tensor([tok_n.encode(" " + world.animals[r["a2"]], add_special_tokens=False)[0] for r in recs["unseen_b"]], device=dev_n)
    h42_oracle_un = h42_n_nat[n_data["unseen_b"]["b1"].to(dev_n)]
    n2_oracle_un = _run_live_hop2_nemo("unseen_b", h42_oracle_un)
    with torch.no_grad():
        t2_or = stack_n.head(n2_oracle_un["h_fin"].to(torch.bfloat16)).float().topk(2, dim=-1).indices
        or_h2_acc = float(((t2_or == c2_un[:, None]).any(-1) & (t2_or == a2_un[:, None]).any(-1)).float().mean())
    h39_oracle_idx = [r["b2"] * world.n_op + r["op"] for r in recs["unseen_b"]]
    lg_or_h3 = _run_live_hop3_qwen("unseen_b", h39_q_nat[h39_oracle_idx])
    or_h3_acc = float((lg_or_h3.argmax(-1) == n_data["unseen_b"]["y"].to(dev_q)).float().mean())
    print(
        f"\n[pingpong30b] ORACLE SWAP VERIFICATION ON REAL CODENAME QUERIES (UNSEEN_B): "
        f"Hop2_Oracle_L42_swap_top2={or_h2_acc*100:.2f}% | Hop3_Oracle_L39_swap_acc={or_h3_acc*100:.2f}%",
        flush=True,
    )

    # Linear probes verifying Rule-8 post-LoRA routed-only signal at Hop 1 (Qwen) and Hop 2 (Nemotron)!
    probes = {}
    probes["qwen_hop1_L15_preLoRA_routed"] = _linear_probe_b12(
        q_data["train"]["routed_only"][:, 0].to(dev_q), n_data["train"]["c1"].to(dev_q), n_data["train"]["a1"].to(dev_q),
        q_data["unseen_b"]["routed_only"][:, 0].to(dev_q), n_data["unseen_b"]["c1"].to(dev_q), n_data["unseen_b"]["a1"].to(dev_q),
        world.n_b1, world.n_b2, dev_q,
    )
    probes["qwen_hop1_L29_39_postLoRA_routed"] = _linear_probe_b12(
        q_data["train"]["routed_only"][:, 1:].float().sum(1).to(dev_q), n_data["train"]["c1"].to(dev_q), n_data["train"]["a1"].to(dev_q),
        q_data["unseen_b"]["routed_only"][:, 1:].float().sum(1).to(dev_q), n_data["unseen_b"]["c1"].to(dev_q), n_data["unseen_b"]["a1"].to(dev_q),
        world.n_b1, world.n_b2, dev_q,
    )
    probes["qwen_hop1_L29_39_resid"] = _linear_probe_b12(
        q_data["train"]["resid"][:, -1].to(dev_q), n_data["train"]["c1"].to(dev_q), n_data["train"]["a1"].to(dev_q),
        q_data["unseen_b"]["resid"][:, -1].to(dev_q), n_data["unseen_b"]["c1"].to(dev_q), n_data["unseen_b"]["a1"].to(dev_q),
        world.n_b1, world.n_b2, dev_q,
    )
    tr_b1 = torch.tensor(world.b_train, dtype=torch.long, device=dev_n)
    te_b1 = torch.tensor(world.b_test, dtype=torch.long, device=dev_n)
    c2_all = (world.t_n // world.n_b2).to(dev_n)
    a2_all = (world.t_n % world.n_b2).to(dev_n)
    probes["nemo_hop2_L40_51_postLoRA_routed_only"] = _linear_probe_b12(
        n2_nat_decomp["routed_only"][tr_b1, 3:].sum(1), c2_all[tr_b1], a2_all[tr_b1],
        n2_nat_decomp["routed_only"][te_b1, 3:].sum(1), c2_all[te_b1], a2_all[te_b1],
        world.n_b1, world.n_b2, dev_n,
    )
    probes["nemo_hop2_L40_51_resid"] = _linear_probe_b12(
        n2_nat_decomp["resid"][tr_b1, -1], c2_all[tr_b1], a2_all[tr_b1],
        n2_nat_decomp["resid"][te_b1, -1], c2_all[te_b1], a2_all[te_b1],
        world.n_b1, world.n_b2, dev_n,
    )
    print(f"[pingpong30b] Rule-8 Post-LoRA Routed-Only Linear Probes (UNSEEN_B): {probes}", flush=True)

    # =========================================================================
    # PHASE 4: Fit Translators STRICTLY on `b_train` (ZERO `b_test`, ZERO `G_Q`!)
    # =========================================================================
    def _std_stream(by_sp: dict[str, torch.Tensor], dev: torch.device) -> dict[str, torch.Tensor]:
        tr = by_sp["train"].float()
        mu = tr.mean(0, keepdim=True)
        rms = tr.sub(mu).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
        return {sp: ((t.float() - mu) / rms).to(dev) for sp, t in by_sp.items()}

    # Pure post-LoRA per-layer routed outputs (ZERO L0..L15 codename noise, ZERO LoRA attached!)
    H_q1_ro = _std_stream({sp: q_data[sp]["routed_only"][:, 1:] for sp in ("train", "val", "seen_b", "unseen_b")}, dev_n)
    H_q1_res = _std_stream({sp: q_data[sp]["resid"][:, 1:] for sp in ("train", "val", "seen_b", "unseen_b")}, dev_n)
    H_q1_pre = _std_stream({sp: q_data[sp]["routed_only"][:, :1] for sp in ("train", "val", "seen_b", "unseen_b")}, dev_n)

    # Natural Nemotron hub (`L33`) targets for Exchange 1 (`train` & `val` ONLY, deduplicated across 4 ops!)
    Y_n42_tr = h42_n_nat[n_data["train"]["b1"].to(dev_n)].float()
    Y_n42_va = h42_n_nat[n_data["val"]["b1"].to(dev_n)].float()
    u_step = world.n_op

    # Exchange 1 (Val-selected Agg + Low-Rank SVD Ridge): Qwen post-LoRA routed-only L29..39 -> Nemotron L33
    pack_ex1, meta_ex1, r2_ex1 = _fit_ridge(H_q1_ro["train"][::u_step], Y_n42_tr[::u_step], H_q1_ro["val"][::u_step], Y_n42_va[::u_step])
    pack_ex1_res, meta_ex1_r, r2_ex1_r = _fit_ridge(H_q1_res["train"][::u_step], Y_n42_tr[::u_step], H_q1_res["val"][::u_step], Y_n42_va[::u_step])
    pack_ex1_pre, _, _ = _fit_ridge(H_q1_pre["train"][::u_step], Y_n42_tr[::u_step], H_q1_pre["val"][::u_step], Y_n42_va[::u_step])

    # Zero-shot Nemotron L33 (c1, a1) probe trained STRICTLY on natural b_train -> check Exchange-1 predictions!
    c1_all_n = (torch.arange(world.n_bridge, device=dev_n) // world.n_b2)
    a1_all_n = (torch.arange(world.n_bridge, device=dev_n) % world.n_b2)
    ex1_zs_probe_ro = _linear_probe_b12(
        h42_n_nat[tr_b1].float(), c1_all_n[tr_b1], a1_all_n[tr_b1],
        _apply_ridge(pack_ex1, H_q1_ro["unseen_b"]), n_data["unseen_b"]["c1"].to(dev_n), n_data["unseen_b"]["a1"].to(dev_n),
        world.n_b1, world.n_b2, dev_n,
    )
    ex1_zs_probe_res = _linear_probe_b12(
        h42_n_nat[tr_b1].float(), c1_all_n[tr_b1], a1_all_n[tr_b1],
        _apply_ridge(pack_ex1_res, H_q1_res["unseen_b"]), n_data["unseen_b"]["c1"].to(dev_n), n_data["unseen_b"]["a1"].to(dev_n),
        world.n_b1, world.n_b2, dev_n,
    )

    # Strict bridge derangements for WrongDonor_Hop1 (b1) and WrongDonor_Hop2 (b2)
    perm_b1 = {sp: sc30.strict_bridge_derangement(n_data[sp]["c1"], n_data[sp]["a1"], seed=700 + i) for i, sp in enumerate(("train", "val", "seen_b", "unseen_b"))}
    perm_b2 = {sp: sc30.strict_bridge_derangement(n_data[sp]["c2"], n_data[sp]["a2"], seed=800 + i) for i, sp in enumerate(("train", "val", "seen_b", "unseen_b"))}

    # Step LIVE Nemotron Hop 2 on Exchange-1 outputs for EVERY split!
    n2_live_lin, n2_live_res, n2_live_pre, n2_live_wr1 = {}, {}, {}, {}
    for sp in ("train", "val", "seen_b", "unseen_b"):
        h_p_ro = _apply_ridge(pack_ex1, H_q1_ro[sp])
        n2_live_lin[sp] = _run_live_hop2_nemo(sp, h_p_ro)
        h_p_res = _apply_ridge(pack_ex1_res, H_q1_res[sp])
        n2_live_res[sp] = _run_live_hop2_nemo(sp, h_p_res)
        if sp != "train":
            n2_live_pre[sp] = _run_live_hop2_nemo(sp, _apply_ridge(pack_ex1_pre, H_q1_pre[sp]))
            n2_live_wr1[sp] = _run_live_hop2_nemo(sp, _apply_ridge(pack_ex1, H_q1_ro[sp][perm_b1[sp].to(dev_n)]))

    # Check live Hop-2 top-2 accuracy + centered RMS ratio on UNSEEN_B AFTER Exchange 1!
    with torch.no_grad():
        hp_ro_un = _apply_ridge(pack_ex1, H_q1_ro["unseen_b"])
        hp_res_un = _apply_ridge(pack_ex1_res, H_q1_res["unseen_b"])
        h42_mu_d = Y_n42_tr.mean(0, keepdim=True)
        nat_rms = float((h42_n_nat.float() - h42_mu_d).pow(2).mean().sqrt().clamp_min(1e-5))
        rr_ro = float((hp_ro_un - h42_mu_d).pow(2).mean().sqrt() / nat_rms)
        rr_res = float((hp_res_un - h42_mu_d).pow(2).mean().sqrt() / nat_rms)
        t2_ex1 = stack_n.head(n2_live_lin["unseen_b"]["h_fin"].to(torch.bfloat16)).float().topk(2, dim=-1).indices
        ex1_h2_acc = float(((t2_ex1 == c2_un[:, None]).any(-1) & (t2_ex1 == a2_un[:, None]).any(-1)).float().mean())
        t2_ex1_r = stack_n.head(n2_live_res["unseen_b"]["h_fin"].to(torch.bfloat16)).float().topk(2, dim=-1).indices
        ex1_h2_acc_r = float(((t2_ex1_r == c2_un[:, None]).any(-1) & (t2_ex1_r == a2_un[:, None]).any(-1)).float().mean())
    print(
        f"[pingpong30b] Exchange 1 (Q L28..39 -> N L{pp.NEMO_HUB}):\n"
        f"  postLoRA_routed({meta_ex1}, val_R2={r2_ex1:.3f}, rms_r={rr_ro:.2f}, zs_probe={ex1_zs_probe_ro}) -> Live Hop2 top2={ex1_h2_acc*100:.2f}%\n"
        f"  resid_ref      ({meta_ex1_r}, val_R2={r2_ex1_r:.3f}, rms_r={rr_res:.2f}, zs_probe={ex1_zs_probe_res}) -> Live Hop2 top2={ex1_h2_acc_r*100:.2f}%",
        flush=True,
    )

    # Zero-label rank-3 auto-op projector for Qwen L39 (fitted strictly on `b_train` activations, ZERO op label, ZERO G_Q!)
    Y_q39_tr = h39_q_nat[[r["b2"] * world.n_op + r["op"] for r in recs["train"]]].float()
    Y_q39_va = h39_q_nat[[r["b2"] * world.n_op + r["op"] for r in recs["val"]]].float()
    best_op_mse, best_op_pack = 1e18, None
    for lam_op in (1e4, 5e4, 2e5):
        rm, ym, wlr = sc30.fit_auto_op_projector(q_data["train"]["h39_query"].to(dev_q), Y_q39_tr, lam=lam_op, rank=3)
        pv = ym + (q_data["val"]["h39_query"].to(dev_q).float() - rm) @ wlr
        mv = float(F.mse_loss(pv, Y_q39_va))
        if mv < best_op_mse:
            best_op_mse, best_op_pack = mv, (rm, ym, wlr)
    rx_mu_q, y_mu_q, W_rx_q = best_op_pack
    pred_rx_q = {sp: y_mu_q + (q_data[sp]["h39_query"].to(dev_q).float() - rx_mu_q) @ W_rx_q for sp in ("train", "val", "seen_b", "unseen_b")}
    res_Y_q39_tr = Y_q39_tr - pred_rx_q["train"]
    res_Y_q39_va = Y_q39_va - pred_rx_q["val"]

    # Score helper with 24-bridge cluster-bootstrap CIs on UNSEEN_B!
    results_arms: dict[str, dict] = {}
    def _record_arm(name: str, logits_by_sp: dict[str, torch.Tensor]) -> None:
        lv = logits_by_sp["val"].to(dev_q).float()
        tv = fit_val_temperature(lv, n_data["val"]["y"].to(dev_q))
        entry: dict = {"val_temp": round(tv, 4)}
        for sp in ("val", "seen_b", "unseen_b"):
            lg = logits_by_sp[sp].to(dev_q).float()
            yt = n_data[sp]["y"].to(dev_q)
            acc, cr, cc = _score_ans(lg, yt, temp=tv)
            entry[sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5)}
            if sp == "unseen_b":
                corr = (lg.argmax(-1) == yt).float()
                ce_q_raw = F.cross_entropy(lg, yt, reduction="none") / LN2
                ce_q_cal = F.cross_entropy(lg / tv, yt, reduction="none") / LN2
                entry["unseen_b_boot_raw"] = pp.bridge_cluster_bootstrap(corr, ce_q_raw, [r["b1"] for r in recs["unseen_b"]])
                entry["unseen_b_boot_cal"] = pp.bridge_cluster_bootstrap(corr, ce_q_cal, [r["b1"] for r in recs["unseen_b"]])
        results_arms[name] = entry
        u = entry["unseen_b"]; s = entry["seen_b"]; ci = entry["unseen_b_boot_cal"]["acc_ci95"]
        print(
            f"  {name:34s} | UNSEEN_B acc={u['acc']*100:6.2f}% [{ci[0]*100:5.1f},{ci[1]*100:5.1f}] "
            f"cal_CE={u['ce_cal']:.3f} raw_CE={u['ce_raw']:.3f} | seen_b={s['acc']*100:6.2f}%",
            flush=True,
        )

    print("\n[pingpong30b] === EVALUATING ALL ARMS ON UNSEEN_B (24 unseen bridges, 384 queries, chance=3.85%) ===", flush=True)

    # 1-3) Solo & deterministic PoE baselines
    _record_arm("Solo_Q", {sp: q_data[sp]["solo_logits_ans"] for sp in ("val", "seen_b", "unseen_b")})
    _record_arm("Solo_N", {sp: n_data[sp]["solo_logits_ans"] for sp in ("val", "seen_b", "unseen_b")})
    _record_arm("SoloPoE_50", {
        sp: 0.5 * F.log_softmax(q_data[sp]["solo_logits_ans"].float(), -1) + 0.5 * F.log_softmax(n_data[sp]["solo_logits_ans"].float(), -1)
        for sp in ("val", "seen_b", "unseen_b")
    })

    # 4-5) Learned Output Ensembles (`SoloPoE_gate` & `LateFusion_MLP`, 3 seeds averaged)
    poe_lg = {sp: [] for sp in ("val", "seen_b", "unseen_b")}
    lf_lg = {sp: [] for sp in ("val", "seen_b", "unseen_b")}
    y_tr_q = n_data["train"]["y"].to(dev_q)
    y_va_q = n_data["val"]["y"].to(dev_q)
    lq_lp = {sp: F.log_softmax(q_data[sp]["solo_logits_ans"].to(dev_q).float(), -1) for sp in ("train", "val", "seen_b", "unseen_b")}
    ln_lp = {sp: F.log_softmax(n_data[sp]["solo_logits_ans"].to(dev_q).float(), -1) for sp in ("train", "val", "seen_b", "unseen_b")}
    lf_x = {
        sp: torch.cat([q_data[sp]["h_fin_solo"].to(dev_q).float(), n_data[sp]["h_fin_solo"].to(dev_q).float(), lq_lp[sp], ln_lp[sp]], dim=-1)
        for sp in ("train", "val", "seen_b", "unseen_b")
    }
    for sd in seeds:
        torch.manual_seed(100 + sd)
        # SoloPoE_gate (exact same module as pilot_split_compose_30b.py!)
        m_poe = SoloPoEGateToy(n_ans=world.n_ans).to(dev_q)
        opt_p = torch.optim.AdamW(m_poe.parameters(), lr=3e-3, weight_decay=0.05)
        best_vp, best_sp = 1e9, None
        for stp in range(1, 351):
            m_poe.train(); opt_p.zero_grad()
            F.nll_loss(m_poe(lq_lp["train"], ln_lp["train"]), y_tr_q).backward(); opt_p.step()
            if stp % 50 == 0:
                m_poe.eval()
                with torch.no_grad():
                    vp = float(F.nll_loss(m_poe(lq_lp["val"], ln_lp["val"]), y_va_q))
                if vp < best_vp:
                    best_vp, best_sp = vp, {k: v.detach().cpu().clone() for k, v in m_poe.state_dict().items()}
        m_poe.load_state_dict({k: v.to(dev_q) for k, v in best_sp.items()}); m_poe.eval()
        with torch.no_grad():
            for sp in ("val", "seen_b", "unseen_b"):
                poe_lg[sp].append(m_poe(lq_lp[sp], ln_lp[sp]))

        # LateFusion_MLP reading BOTH final hidden states + log-probs
        d_lf_in = lf_x["train"].shape[-1]
        m_lf = nn.Sequential(
            nn.LayerNorm(d_lf_in), nn.Linear(d_lf_in, 128), nn.GELU(), nn.Dropout(0.15),
            nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, world.n_ans),
        ).to(dev_q)
        opt_l = torch.optim.AdamW(m_lf.parameters(), lr=2e-3, weight_decay=0.05)
        best_vl, best_sl = 1e9, None
        for stp in range(1, 351):
            m_lf.train(); opt_l.zero_grad()
            F.cross_entropy(m_lf(lf_x["train"]), y_tr_q).backward(); opt_l.step()
            if stp % 50 == 0:
                m_lf.eval()
                with torch.no_grad():
                    vl = float(F.cross_entropy(m_lf(lf_x["val"]), y_va_q))
                if vl < best_vl:
                    best_vl, best_sl = vl, {k: v.detach().cpu().clone() for k, v in m_lf.state_dict().items()}
        m_lf.load_state_dict({k: v.to(dev_q) for k, v in best_sl.items()}); m_lf.eval()
        with torch.no_grad():
            for sp in ("val", "seen_b", "unseen_b"):
                lf_lg[sp].append(m_lf(lf_x[sp]))
    _record_arm("SoloPoE_gate_3s", {sp: torch.stack(poe_lg[sp]).mean(0) for sp in ("val", "seen_b", "unseen_b")})
    _record_arm("LateFusion_MLP_3s", {sp: torch.stack(lf_lg[sp]).mean(0) for sp in ("val", "seen_b", "unseen_b")})

    # 6) Uncoupled 1-Hop Q -> N (Nemotron answer logits after Exchange 1, NO Exchange 2!)
    _record_arm("Uncoupled_1Hop_QN", {sp: n2_live_lin[sp]["logits_ans"] for sp in ("val", "seen_b", "unseen_b")})

    # 7) Direct Shortcut Q1 -> Q3 (SKIPPING Nemotron completely!)
    pack_short, _, _ = _fit_ridge(H_q1_ro["train"].to(dev_q), res_Y_q39_tr, H_q1_ro["val"].to(dev_q), res_Y_q39_va)
    _record_arm("Direct_Shortcut_Q1_to_Q3", {
        sp: _run_live_hop3_qwen(sp, pred_rx_q[sp] + _apply_ridge(pack_short, H_q1_ro[sp].to(dev_q)))
        for sp in ("val", "seen_b", "unseen_b")
    })

    # Helper to build Exchange 2 (Linear Ridge) on any Nemotron layer slice, field & mode (`modular` vs `chained`)!
    def _eval_ex2_linear(name: str, sl_n: slice, *, modular: bool, field: str = "routed_only", live_src=None) -> tuple:
        src = n2_live_lin if live_src is None else live_src
        if modular:
            X_tr_raw = n2_nat_decomp[field][n_data["train"]["b1"].to(dev_n), sl_n].to(dev_q).float()
            X_va_raw = n2_nat_decomp[field][n_data["val"]["b1"].to(dev_n), sl_n].to(dev_q).float()
        else:
            X_tr_raw = src["train"][field][:, sl_n].to(dev_q).float()
            X_va_raw = src["val"][field][:, sl_n].to(dev_q).float()
        mu_n = X_tr_raw.mean(0, keepdim=True)
        rms_n = X_tr_raw.sub(mu_n).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
        std_fn = lambda t: (t[:, sl_n].to(dev_q).float() - mu_n) / rms_n
        X_tr_std = (X_tr_raw - mu_n) / rms_n
        X_va_std = (X_va_raw - mu_n) / rms_n
        pack_ex2, meta2, r2_2 = _fit_ridge(X_tr_std, res_Y_q39_tr, X_va_std, res_Y_q39_va)
        print(f"    [Ex2 {name}] ({meta2}, val_R2={r2_2:.3f})", flush=True)
        logits_sp = {
            sp: _run_live_hop3_qwen(sp, pred_rx_q[sp] + _apply_ridge(pack_ex2, std_fn(src[sp][field])))
            for sp in ("val", "seen_b", "unseen_b")
        }
        _record_arm(name, logits_sp)
        return pack_ex2, std_fn

    # 8-11) Main Rule-8 Post-LoRA Routed-Only + Resid Ceiling Simultaneous 3-Hop Ping-Pong Arms!
    # Note: NEMO_HOP2_MOE = [34, 36, 38, 40, 43, 45, 47, 49, 51] -> slice(3, None) is STRICTLY [40,43,45,47,49,51] (ZERO LoRA, ZERO shared!)
    pack_mod, std_mod = _eval_ex2_linear("PingPong_Linear_PostLoRA_RoutedOnly", slice(3, None), modular=True)
    # Diagnostic separating Exchange 2 quality alone (Oracle Hop 1 -> Live Exchange 2 -> Live Hop 3)
    lg_or1_ex2 = _run_live_hop3_qwen("unseen_b", pred_rx_q["unseen_b"] + _apply_ridge(pack_mod, std_mod(n2_oracle_un["routed_only"])))
    diag_or1_ex2_acc = float((lg_or1_ex2.argmax(-1) == n_data["unseen_b"]["y"].to(dev_q)).float().mean())
    print(f"    [Diag] Oracle_Hop1 -> Live_Ex2_PostLoRA_RoutedOnly -> Live_Hop3 UNSEEN_B acc = {diag_or1_ex2_acc*100:.2f}%", flush=True)
    _eval_ex2_linear("PingPong_Linear_Chained_RoutedOnly", slice(3, None), modular=False)
    _eval_ex2_linear("PingPong_Linear_Resid_Ref", slice(3, None), modular=True, field="resid", live_src=n2_live_res)

    # 12-15) Airtight Negative Controls using the EXACT trained Modular Exchange 2!
    _record_arm("Uncoupled_1Hop_NQ_SoloN", {
        sp: _run_live_hop3_qwen(sp, pred_rx_q[sp] + _apply_ridge(pack_mod, std_mod(n_data[sp]["solo_n2_routed"])))
        for sp in ("val", "seen_b", "unseen_b")
    })
    _record_arm("PingPong_PreLoRA_L15", {
        sp: _run_live_hop3_qwen(sp, pred_rx_q[sp] + _apply_ridge(pack_mod, std_mod(n2_live_pre[sp]["routed_only"])))
        for sp in ("val", "seen_b", "unseen_b")
    })
    _record_arm("PingPong_WrongDonor_Hop1", {
        sp: _run_live_hop3_qwen(sp, pred_rx_q[sp] + _apply_ridge(pack_mod, std_mod(n2_live_wr1[sp]["routed_only"])))
        for sp in ("val", "seen_b", "unseen_b")
    })
    _record_arm("PingPong_WrongDonor_Hop2", {
        sp: _run_live_hop3_qwen(sp, pred_rx_q[sp] + _apply_ridge(pack_mod, std_mod(n2_live_lin[sp]["routed_only"])[perm_b2[sp].to(dev_q)]))
        for sp in ("val", "seen_b", "unseen_b")
    })

    # 16) ONE Shared-Core Bidirectional LaM (`SharedBidirectionalLaM30B`, 3 seeds) mediating BOTH Exchange 1 & Exchange 2!
    X_n2_nat_tr = n2_nat_decomp["routed_only"][n_data["train"]["b1"].to(dev_n), 3:].to(dev_q).float()
    X_n2_nat_va = n2_nat_decomp["routed_only"][n_data["val"]["b1"].to(dev_n), 3:].to(dev_q).float()
    mu_n2 = X_n2_nat_tr.mean(0, keepdim=True)
    rms_n2 = X_n2_nat_tr.sub(mu_n2).pow(2).mean(dim=(0, 2), keepdim=True).sqrt().clamp_min(1e-5)
    std_n2 = lambda t: (t[:, 3:].to(dev_q).float() - mu_n2) / rms_n2
    Hn2_tr_std = (X_n2_nat_tr - mu_n2) / rms_n2
    Hn2_va_std = (X_n2_nat_va - mu_n2) / rms_n2

    y_n42_mu = Y_n42_tr.to(dev_q).mean(0, keepdim=True)
    Y_n42_tr_c = Y_n42_tr.to(dev_q) - y_n42_mu
    Y_n42_va_c = Y_n42_va.to(dev_q) - y_n42_mu

    shared_lam_lg = {sp: [] for sp in ("val", "seen_b", "unseen_b")}
    shared_lam_wr_lg = {sp: [] for sp in ("val", "seen_b", "unseen_b")}
    shared_lam_seed_acc = []
    shared_lam_ex1_h2 = []

    var_n42 = float(Y_n42_tr_c.pow(2).mean().clamp_min(1e-6))
    var_q39 = float(res_Y_q39_tr.pow(2).mean().clamp_min(1e-6))

    for sd in seeds:
        torch.manual_seed(500 + sd)
        lam = pp.SharedBidirectionalLaM30B(
            d_q=stack_q.d_model, d_n=stack_n.d_model, k_q=H_q1_ro["train"].shape[1], k_n=Hn2_tr_std.shape[1],
            d_lat=128, n_heads=4, n_core_layers=2, rank=64, dropout=0.25,
        ).to(dev_q)
        opt_lam = torch.optim.AdamW(lam.parameters(), lr=1.5e-3, weight_decay=0.08)
        best_v, best_sd = 1e18, None
        Hq_tr_q = H_q1_ro["train"].to(dev_q)
        Hq_va_q = H_q1_ro["val"].to(dev_q)
        N_tr = len(Hq_tr_q)

        for step in range(1, args.lam_steps + 1):
            lam.train()
            ix = torch.randint(0, N_tr, (128,), device=dev_q)
            prog = (step - 1) / max(1, args.lam_steps)
            lr = 1.5e-3 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt_lam.param_groups:
                pg["lr"] = lr
            opt_lam.zero_grad(set_to_none=True)
            # Jointly train ONE shared core on Exchange 1 (Q -> N) AND Exchange 2 (N -> Q) strictly on b_train!
            # MSE + centered directional cosine loss preserves semantic vector angle into receiver MoE!
            p1 = lam.forward_qn(Hq_tr_q[ix])
            p2 = lam.forward_nq(Hn2_tr_std[ix])
            l1 = F.mse_loss(p1, Y_n42_tr_c[ix]) / var_n42 + 0.35 * (1.0 - F.cosine_similarity(p1, Y_n42_tr_c[ix], dim=-1).mean())
            l2 = F.mse_loss(p2, res_Y_q39_tr[ix]) / var_q39 + 0.35 * (1.0 - F.cosine_similarity(p2, res_Y_q39_tr[ix], dim=-1).mean())
            (l1 + l2).backward()
            torch.nn.utils.clip_grad_norm_(lam.parameters(), 1.0)
            opt_lam.step()
            if step % 50 == 0 or step == args.lam_steps:
                lam.eval()
                with torch.no_grad():
                    pv1 = lam.forward_qn(Hq_va_q)
                    pv2 = lam.forward_nq(Hn2_va_std)
                    vl = float(
                        F.mse_loss(pv1, Y_n42_va_c) / var_n42 + 0.35 * (1.0 - F.cosine_similarity(pv1, Y_n42_va_c, dim=-1).mean())
                        + F.mse_loss(pv2, res_Y_q39_va) / var_q39 + 0.35 * (1.0 - F.cosine_similarity(pv2, res_Y_q39_va, dim=-1).mean())
                    )
                if vl < best_v:
                    best_v = vl
                    best_sd = {k: v.detach().cpu().clone() for k, v in lam.state_dict().items()}

        lam.load_state_dict({k: v.to(dev_q) for k, v in best_sd.items()})
        lam.eval()
        with torch.no_grad():
            for sp in ("val", "seen_b", "unseen_b"):
                # Live simultaneous 3-hop pass through ONE shared LaM core: Q -> LaM -> N -> LaM -> Q!
                h42_p = (y_n42_mu + lam.forward_qn(H_q1_ro[sp].to(dev_q))).to(dev_n)
                n2_out = _run_live_hop2_nemo(sp, h42_p)
                if sp == "unseen_b":
                    t2_l = stack_n.head(n2_out["h_fin"].to(torch.bfloat16)).float().topk(2, dim=-1).indices
                    h2_l = float(((t2_l == c2_un[:, None]).any(-1) & (t2_l == a2_un[:, None]).any(-1)).float().mean())
                    shared_lam_ex1_h2.append(round(h2_l, 4))
                h39_p = pred_rx_q[sp] + lam.forward_nq(std_n2(n2_out["routed_only"]))
                lg_sp = _run_live_hop3_qwen(sp, h39_p)
                shared_lam_lg[sp].append(lg_sp)
                # Wrong-donor check on the exact same trained SharedLaM!
                h42_wr = (y_n42_mu + lam.forward_qn(H_q1_ro[sp][perm_b1[sp].to(dev_n)].to(dev_q))).to(dev_n)
                n2_wr = _run_live_hop2_nemo(sp, h42_wr)
                h39_wr = pred_rx_q[sp] + lam.forward_nq(std_n2(n2_wr["routed_only"]))
                shared_lam_wr_lg[sp].append(_run_live_hop3_qwen(sp, h39_wr))
            acc_sd = float((shared_lam_lg["unseen_b"][-1].argmax(-1) == n_data["unseen_b"]["y"].to(dev_q)).float().mean())
            shared_lam_seed_acc.append(round(acc_sd, 5))
    print(f"    [SharedLaM Ex1 -> Live Hop2 top2 per seed]: {shared_lam_ex1_h2}", flush=True)

    _record_arm("PingPong_SharedLaM_RoutedOnly_3s", {sp: torch.stack(shared_lam_lg[sp]).mean(0) for sp in ("val", "seen_b", "unseen_b")})
    _record_arm("PingPong_SharedLaM_WrongDonor_3s", {sp: torch.stack(shared_lam_wr_lg[sp]).mean(0) for sp in ("val", "seen_b", "unseen_b")})

    # 16) Oracle ceiling reference
    _record_arm("PingPong_Oracle_BothHops", {
        sp: _run_live_hop3_qwen(sp, h39_q_nat[[r["b2"] * world.n_op + r["op"] for r in recs[sp]]])
        for sp in ("val", "seen_b", "unseen_b")
    })

    summary = {
        "args": vars(args),
        "elapsed_s": round(time.time() - t0, 1),
        "world": {
            "seed": args.world_seed, "n_bridge": world.n_bridge, "n_ent": world.n_ent,
            "n_unseen_b_queries": len(recs["unseen_b"]), "n_unseen_bridges": len(world.b_test),
            "chance_acc": round(1.0 / world.n_ans, 5), "uniform_ce_bits": round(math.log2(world.n_ans), 5),
        },
        "hop_diagnostics": {
            "hop1_qwen": diag_h1,
            "hop2_nemo": diag_h2,
            "hop3_qwen": diag_h3,
            "oracle_h2_l42_swap_top2_unseen_b": round(or_h2_acc, 4),
            "oracle_h3_l39_swap_acc_unseen_b": round(or_h3_acc, 4),
            "diag_oracle_h1_live_ex2_acc_unseen_b": round(diag_or1_ex2_acc, 4),
            "ex1_zs_probe_ro": ex1_zs_probe_ro,
            "ex1_zs_probe_res": ex1_zs_probe_res,
            "live_ex1_to_hop2_top2_unseen_b": round(ex1_h2_acc, 4),
            "live_ex1_resid_to_hop2_top2_unseen_b": round(ex1_h2_acc_r, 4),
            "shared_lam_ex1_to_hop2_top2_unseen_b": shared_lam_ex1_h2,
        },
        "rule8_routed_only_probes": probes,
        "shared_lam_per_seed_unseen_b_acc": shared_lam_seed_acc,
        "arms": results_arms,
    }
    out_p = out_dir / "pingpong_30b_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n[pingpong30b] Saved {out_p} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
