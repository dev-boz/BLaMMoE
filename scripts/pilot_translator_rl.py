"""Verifiable Multi-Token Translator RL (GRPO) on Frozen 30B NemoQwen (Q -> N).

Trains ONLY the tiny `28,776`-parameter pure-geometric `LatentDecisionTransformer` (`XXS`) via
Group Relative Policy Optimization (GRPO) on live multi-token rollouts over a deterministic,
verifiable multi-step arithmetic & word-problem benchmark — keeping both `Qwen3-30B-A3B-Base` and
`Nemotron-3-Nano-30B-A3B-Base` 100% frozen (CLAUDE.md Rules 7 & 8).

Controls (all evaluated on the same untouched `sealed_test` problem set with paired bootstrap CIs):
  1. `Qwen3_solo`: frozen donor alone (reference ceiling on math)
  2. `Nemotron_solo`: frozen receiver alone
  3. `Init_XXS_Persistent`: pre-trained `geom3s` `XXS` before RL (persistent multi-token injection)
  4. `GRPO_Const`: exact same GRPO loop, same prompts, same budget, constant fit-mean donor
     (catches pure receiver-decoding/calibration RL without real donor information!)
  5. `GRPO_Real`: GRPO with live Rule-7 prefix-honest Qwen3 routed-MoE donor features, evaluated
     under `real`, `const`, and `wrong` (deranged-prompt) donor conditions!

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_translator_rl.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 1 --steps 80
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoTokenizer

from blammoe.chat.engine import eos_ids_for
from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_translator as lt, live_gen, vocab_bridge as vb
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id
from scripts.pilot_latent_dt_scale import TIER_SPECS
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)

FEW_SHOT_PREFIX = (
    "请直接写出以下中文算式的阿拉伯数字结果。\n"
    "问：十七乘以六加上二十九等于多少？\n答：131\n"
    "问：二十四乘以八减去五十七等于多少？\n答：135\n"
    "问：三十一乘以七加上四十四等于多少？\n答：261\n"
)

FEW_SHOT_SIGS = frozenset({
    "zh2:17,6,加上,29",
    "zh2:24,8,减去,57",
    "zh2:31,7,加上,44",
})

_ZH_DIG = ["零", "一", "二", "三", "四", "五", "六", "七", "八", "九"]


def int_to_zh(n: int) -> str:
    """Exact Chinese numeral string for integers in [0, 99]."""
    assert 0 <= n <= 99, f"expected 0..99, got {n}"
    if n < 10:
        return _ZH_DIG[n]
    if n < 20:
        return "十" + ("" if n == 10 else _ZH_DIG[n % 10])
    tens, ones = divmod(n, 10)
    return _ZH_DIG[tens] + "十" + ("" if ones == 0 else _ZH_DIG[ones])


def build_verifiable_math_split(n: int, seed: int, *, exclude_sigs: set[str] | None = None) -> list[dict]:
    """Deterministic Chinese-worded 2-step integer arithmetic (`a * b +/- c`) with unique exact
    Arabic-integer ground truth. Always excludes `FEW_SHOT_SIGS` and `exclude_sigs` to guarantee
    zero overlap with prompt exemplars or across train / val / sealed_test."""
    rng = random.Random(seed)
    seen = set(FEW_SHOT_SIGS) | set(exclude_sigs or ())
    out: list[dict] = []
    while len(out) < n:
        a = rng.randint(13, 89)
        b = rng.randint(4, 14)
        c = rng.randint(15, 95)
        is_add = (len(out) % 2 == 0)
        op_zh = "加上" if is_add else "减去"
        ans = a * b + c if is_add else a * b - c
        sig = f"zh2:{a},{b},{op_zh},{c}"
        if sig in seen:
            continue
        seen.add(sig)
        q = f"{int_to_zh(a)}乘以{int_to_zh(b)}{op_zh}{int_to_zh(c)}等于多少？"
        out.append({
            "sig": sig,
            "kind": 0 if is_add else 1,
            "question": q,
            "prompt": FEW_SHOT_PREFIX + f"问：{q}\n答：",
            "answer": int(ans),
        })
    return out


_FIRST_INT_RE = re.compile(r"^\s*(-?\d+)")


def extract_final_int(text: str) -> int | None:
    """Strictly parse the leading exact integer on line 1 (no guessing from trailing chatter)."""
    line = text.split("\n", 1)[0]
    m = _FIRST_INT_RE.match(line)
    return int(m.group(1)) if m else None


def schulman_kl(logp_cur: torch.Tensor, logp_ref: torch.Tensor) -> torch.Tensor:
    """Exact non-negative unbiased KL estimator: exp(ref - cur) - (ref - cur) - 1."""
    diff = (logp_ref - logp_cur).clamp(-20.0, 20.0)
    return torch.exp(diff) - diff - 1.0


@torch.no_grad()
def donor_features_batch(
    stack_q: HFStack,
    q_ids_list: Sequence[list[int]],
    d_layers: Sequence[int],
    pad_q: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched Rule-7 prefix-honest routed-only `moe_cum` features `[B, K, D_d]` and causal
    3-dim confidence `[B, 3]` at each sequence's final valid position."""
    dev = next(stack_q.lm.parameters()).device
    d_layers = list(d_layers)
    layer_set = set(d_layers)
    B = len(q_ids_list)
    T = max(len(q) for q in q_ids_list)
    with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        x = torch.full((B, T), pad_q, dtype=torch.long, device=dev)
        valid = torch.zeros((B, T), dtype=torch.bool, device=dev)
        last_pos = torch.zeros(B, dtype=torch.long, device=dev)
        for bi, q in enumerate(q_ids_list):
            tl = len(q)
            x[bi, :tl] = torch.tensor(q, dtype=torch.long, device=dev)
            valid[bi, :tl] = True
            last_pos[bi] = tl - 1
        b_ar = torch.arange(B, dtype=torch.long, device=dev)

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

        captured: dict[int, torch.Tensor] = {}
        try:
            h, ctx = stack_q.start(x, valid)
            cum = torch.zeros((B, T, stack_q.d_model), dtype=torch.float32, device=dev)
            for li in range(stack_q.n_blocks):
                h = stack_q.block(li, h, ctx)
                if li in last_moe:
                    cum = cum + last_moe.pop(li).float()
                if li in layer_set:
                    captured[li] = cum[b_ar, last_pos].clone()
            logits = stack_q.head(h[b_ar, last_pos]).float()
            log_p = F.log_softmax(logits, dim=-1)
            p = log_p.exp()
            ent = -(p * log_p).sum(dim=-1) / LN2
            top2 = torch.topk(p, k=min(2, p.shape[-1]), dim=-1).values
            max_p = top2[:, 0]
            margin = (top2[:, 0] - top2[:, 1]) if top2.shape[1] >= 2 else top2[:, 0]
            conf = torch.stack([ent, max_p, margin], dim=-1).cpu()  # [B, 3]
        finally:
            for hk in hooks:
                hk.remove()
        H_out = torch.stack([captured[l] for l in d_layers], dim=1).cpu()  # [B, K, D_d]
    return H_out, conf


@torch.no_grad()
def _populate_donor_cache_batch(
    stack_q: HFStack,
    q_ids_needed: list[list[int]],
    d_layers: Sequence[int],
    pad_q: int,
    stats: dict[str, torch.Tensor],
    cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> None:
    """Batch-compute and cache uncached `q_ids` sequences on `stack_q`."""
    uniq: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    for q in q_ids_needed:
        if not q:
            continue
        k = tuple(q)
        if k not in cache and k not in seen:
            seen.add(k)
            uniq.append(q)
    if not uniq:
        return
    h_mu, h_rms, conf_mu, conf_sd = stats["h_mu"], stats["h_rms"], stats["conf_mu"], stats["conf_sd"]
    H_raw_b, c_raw_b = donor_features_batch(stack_q, uniq, d_layers, pad_q)
    for i, q in enumerate(uniq):
        hr = H_raw_b[i : i + 1].to(torch.bfloat16)
        hn = ((H_raw_b[i : i + 1].float() - h_mu) / h_rms).to(torch.bfloat16)
        cn = ((c_raw_b[i : i + 1].float() - conf_mu) / conf_sd).to(torch.float32)
        cache[tuple(q)] = (hn, hr, cn)


@torch.no_grad()
def receiver_step_latent_batch(
    stack_n: HFStack,
    r_ids_list: Sequence[list[int]],
    pad_n: int,
    *,
    translator: lt.LatentDecisionTransformer | None = None,
    hist_H_list: Sequence[dict[int, torch.Tensor]] | None = None,
    hist_Hr_list: Sequence[dict[int, torch.Tensor]] | None = None,
    hist_C_list: Sequence[dict[int, torch.Tensor]] | None = None,
) -> tuple[torch.Tensor, list[float]]:
    """Batched persistent-state forward on `stack_n` for `B` right-padded active sequences.
    Returns `(next_token_logits [B, V] fp32, mean_layer_gate_at_last_pos [B])`."""
    dev = next(stack_n.lm.parameters()).device
    B = len(r_ids_list)
    T = max(len(r) for r in r_ids_list)
    with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        x = torch.full((B, T), pad_n, dtype=torch.long, device=dev)
        valid = torch.zeros((B, T), dtype=torch.bool, device=dev)
        last_pos = torch.zeros(B, dtype=torch.long, device=dev)
        for bi, r in enumerate(r_ids_list):
            tl = len(r)
            x[bi, :tl] = torch.tensor(r, dtype=torch.long, device=dev)
            valid[bi, :tl] = True
            last_pos[bi] = tl - 1
        b_ar = torch.arange(B, dtype=torch.long, device=dev)

        h, ctx = stack_n.start(x, valid)
        inj_b_l, inj_p_l = [], []
        H_l, Hr_l, C_l = [], [], []
        last_flat_idx: dict[int, int] = {}
        state = None
        if translator is not None and hist_H_list is not None:
            for bi in range(B):
                cur_last = int(last_pos[bi].item())
                for p in sorted(hist_H_list[bi].keys()):
                    if p == cur_last:
                        last_flat_idx[bi] = len(inj_b_l)
                    inj_b_l.append(bi)
                    inj_p_l.append(p)
                    H_l.append(hist_H_list[bi][p])
                    if hist_Hr_list is not None:
                        Hr_l.append(hist_Hr_list[bi][p])
                    if hist_C_list is not None:
                        C_l.append(hist_C_list[bi][p])
            if inj_b_l:
                inj_b = torch.tensor(inj_b_l, dtype=torch.long, device=dev)
                inj_p = torch.tensor(inj_p_l, dtype=torch.long, device=dev)
                H_flat = torch.cat(H_l, dim=0).to(device=dev, dtype=torch.float32)
                Hr_flat = torch.cat(Hr_l, dim=0).to(device=dev) if Hr_l else None
                C_flat = torch.cat(C_l, dim=0).to(device=dev, dtype=torch.float32) if C_l else None
                state = translator.begin_pass(H_flat, C_flat, h_donor_raw=Hr_flat)

        gate_sums = [0.0] * B
        gate_cnt = 0
        for li in range(stack_n.n_blocks):
            h = stack_n.block(li, h, ctx)
            if state is not None and translator.is_layer_active(li):
                h_sel = h[inj_b, inj_p]
                h_new, g = translator.step_layer(li, h_sel, state)
                h = h.clone()
                h[inj_b, inj_p] = h_new.to(h.dtype)
                g_cpu = g[:, 0].detach().float().cpu().tolist()
                for bi, fi in last_flat_idx.items():
                    gate_sums[bi] += g_cpu[fi]
                gate_cnt += 1

        logits = stack_n.head(h[b_ar, last_pos]).float()
    mean_gates = [gs / max(1, gate_cnt) if gate_cnt else 0.0 for gs in gate_sums]
    return logits, mean_gates


@torch.no_grad()
def rollout_persistent_batch(
    stack_n: HFStack,
    stack_q: HFStack | None,
    tr: lt.LatentDecisionTransformer | None,
    prompts: Sequence[str],
    tok_n,
    tok_q,
    spell_n: list[bytes],
    eos_n: set[int],
    pad_n: int,
    pad_q: int,
    d_layers: Sequence[int],
    stats: dict[str, torch.Tensor],
    *,
    donor_mode: str = "real",  # "solo" | "const" | "real" | "wrong"
    wrong_prefix_bytes_list: Sequence[bytes | None] | None = None,
    max_new_tokens: int = 44,
    temperature: float = 0.0,
    top_p: float = 0.95,
    gen: torch.Generator | None = None,
    q_cache: dict | None = None,
) -> list[dict]:
    """Batched multi-token persistent rollout for `B` prompts (exact match to `rollout_persistent_one`
    thanks to strictly causal right-padding)."""
    B = len(prompts)
    r_ids_all = [tok_n.encode(p, add_special_tokens=False) for p in prompts]
    prompt_lens = [len(r) for r in r_ids_all]
    bufs = [b"".join(spell_n[t] for t in r) for r in r_ids_all]
    n0s = [len(b) for b in bufs]
    H_cn1, H_cr1, C_c1 = stats["H_const_n1"], stats["H_const_r1"], stats["C_const_1"]
    cache = {} if q_cache is None else q_cache

    hist_H_all: list[dict[int, torch.Tensor]] = [{} for _ in range(B)]
    hist_Hr_all: list[dict[int, torch.Tensor]] = [{} for _ in range(B)]
    hist_C_all: list[dict[int, torch.Tensor]] = [{} for _ in range(B)]
    gen_ids_all: list[list[int]] = [[] for _ in range(B)]
    gates_all: list[list[float]] = [[] for _ in range(B)]
    done = [False] * B

    wrong_feats_all: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None] * B
    if donor_mode == "wrong" and stack_q is not None and wrong_prefix_bytes_list is not None:
        wr_q_list = []
        wr_keys: list[tuple[int, ...] | None] = []
        for wb in wrong_prefix_bytes_list:
            if wb is None:
                wr_keys.append(None)
                continue
            qi = tok_q.encode(live_gen.strict_utf8_prefix(wb), add_special_tokens=False)
            wr_q_list.append(qi)
            wr_keys.append(tuple(qi) if qi else None)
        _populate_donor_cache_batch(stack_q, wr_q_list, d_layers, pad_q, stats, cache)
        for bi, wk in enumerate(wr_keys):
            wrong_feats_all[bi] = (H_cn1, H_cr1, C_c1) if wk is None else cache[wk]

    for _ in range(max_new_tokens):
        active = [bi for bi in range(B) if not done[bi]]
        if not active:
            break
        if donor_mode == "solo" or tr is None:
            logits_b, _ = receiver_step_latent_batch(stack_n, [r_ids_all[bi] for bi in active], pad_n)
            mg_b = [0.0] * len(active)
        else:
            if donor_mode == "real":
                q_needed = []
                q_keys: dict[int, tuple[int, ...] | None] = {}
                for bi in active:
                    qi = tok_q.encode(live_gen.strict_utf8_prefix(bufs[bi]), add_special_tokens=False)
                    q_keys[bi] = tuple(qi) if qi else None
                    if qi:
                        q_needed.append(qi)
                assert stack_q is not None
                _populate_donor_cache_batch(stack_q, q_needed, d_layers, pad_q, stats, cache)
                for bi in active:
                    cur = len(r_ids_all[bi]) - 1
                    qk = q_keys[bi]
                    hn, hr, cn = (H_cn1, H_cr1, C_c1) if qk is None else cache[qk]
                    hist_H_all[bi][cur], hist_Hr_all[bi][cur], hist_C_all[bi][cur] = hn, hr, cn
            elif donor_mode == "const":
                for bi in active:
                    cur = len(r_ids_all[bi]) - 1
                    hist_H_all[bi][cur], hist_Hr_all[bi][cur], hist_C_all[bi][cur] = H_cn1, H_cr1, C_c1
            else:  # wrong
                for bi in active:
                    cur = len(r_ids_all[bi]) - 1
                    wf = wrong_feats_all[bi] or (H_cn1, H_cr1, C_c1)
                    hist_H_all[bi][cur], hist_Hr_all[bi][cur], hist_C_all[bi][cur] = wf

            logits_b, mg_b = receiver_step_latent_batch(
                stack_n,
                [r_ids_all[bi] for bi in active],
                pad_n,
                translator=tr,
                hist_H_list=[hist_H_all[bi] for bi in active],
                hist_Hr_list=[hist_Hr_all[bi] for bi in active],
                hist_C_list=[hist_C_all[bi] for bi in active],
            )

        for idx_a, bi in enumerate(active):
            if donor_mode != "solo" and tr is not None:
                gates_all[bi].append(mg_b[idx_a])
            nxt = live_gen._sample_next_token(logits_b[idx_a], temperature=temperature, top_p=top_p, gen=gen)
            if nxt in eos_n:
                done[bi] = True
                continue
            gen_ids_all[bi].append(nxt)
            r_ids_all[bi].append(nxt)
            bufs[bi] += spell_n[nxt]
            if "\n" in live_gen.strict_utf8_prefix(bufs[bi][n0s[bi]:]):
                done[bi] = True

    out = []
    for bi in range(B):
        text = live_gen.strict_utf8_prefix(bufs[bi][n0s[bi]:])
        out.append({
            "r_ids": r_ids_all[bi],
            "prompt_len": prompt_lens[bi],
            "gen_ids": gen_ids_all[bi],
            "text": text,
            "pred": extract_final_int(text),
            "hist_H": hist_H_all[bi],
            "hist_Hr": hist_Hr_all[bi],
            "hist_C": hist_C_all[bi],
            "mean_gate": sum(gates_all[bi]) / max(1, len(gates_all[bi])) if gates_all[bi] else 0.0,
        })
    return out


@torch.no_grad()
def _donor_feats_cached(
    stack_q: HFStack,
    tok_q,
    d_layers: Sequence[int],
    buf: bytes,
    h_mu: torch.Tensor,
    h_rms: torch.Tensor,
    conf_mu: torch.Tensor,
    conf_sd: torch.Tensor,
    H_cn1: torch.Tensor,
    H_cr1: torch.Tensor,
    C_c1: torch.Tensor,
    cache: dict[tuple[int, ...], tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rule-7 prefix-honest Qwen3 routed-only `moe_cum` features with exact q_ids prefix cache."""
    prefix = live_gen.strict_utf8_prefix(buf)
    q_ids = tok_q.encode(prefix, add_special_tokens=False)
    if not q_ids:
        return H_cn1, H_cr1, C_c1
    key = tuple(q_ids)
    if key in cache:
        return cache[key]
    H_raw, c_raw = live_gen.donor_live_features(stack_q, q_ids, d_layers, family="moe_cum", return_conf=True)
    hr = H_raw.cpu().to(torch.bfloat16)
    hn = ((H_raw.cpu().float() - h_mu) / h_rms).to(torch.bfloat16)
    cn = ((c_raw.cpu().float() - conf_mu) / conf_sd).to(torch.float32)
    cache[key] = (hn, hr, cn)
    return hn, hr, cn


@torch.no_grad()
def rollout_persistent_one(
    stack_n: HFStack,
    stack_q: HFStack | None,
    tr: lt.LatentDecisionTransformer | None,
    prompt: str,
    tok_n,
    tok_q,
    spell_n: list[bytes],
    eos_n: set[int],
    d_layers: Sequence[int],
    stats: dict[str, torch.Tensor],
    *,
    donor_mode: str = "real",  # "solo" | "const" | "real" | "wrong"
    wrong_prefix_bytes: bytes | None = None,
    max_new_tokens: int = 44,
    temperature: float = 0.0,
    top_p: float = 0.95,
    gen: torch.Generator | None = None,
    q_cache: dict | None = None,
) -> dict:
    """Generate one multi-token rollout in persistent mode, recording the exact prefix-honest
    donor features at every generated position so GRPO can re-score differentiably."""
    r_ids = tok_n.encode(prompt, add_special_tokens=False)
    prompt_len = len(r_ids)
    buf = b"".join(spell_n[t] for t in r_ids)
    n0 = len(buf)
    H_cn1, H_cr1, C_c1 = stats["H_const_n1"], stats["H_const_r1"], stats["C_const_1"]
    h_mu, h_rms, conf_mu, conf_sd = stats["h_mu"], stats["h_rms"], stats["conf_mu"], stats["conf_sd"]
    cache = {} if q_cache is None else q_cache

    hist_H: dict[int, torch.Tensor] = {}
    hist_Hr: dict[int, torch.Tensor] = {}
    hist_C: dict[int, torch.Tensor] = {}
    gen_ids: list[int] = []
    gates: list[float] = []
    wrong_feats = None
    if donor_mode == "wrong" and stack_q is not None and wrong_prefix_bytes is not None:
        wrong_feats = _donor_feats_cached(
            stack_q, tok_q, d_layers, wrong_prefix_bytes, h_mu, h_rms, conf_mu, conf_sd, H_cn1, H_cr1, C_c1, cache
        )

    for _ in range(max_new_tokens):
        cur = len(r_ids) - 1
        if donor_mode == "solo" or tr is None:
            logits, _ = live_gen.receiver_step_latent_logits(stack_n, r_ids)
        else:
            if donor_mode == "const":
                hn, hr, cn = H_cn1, H_cr1, C_c1
            elif donor_mode == "wrong" and wrong_feats is not None:
                hn, hr, cn = wrong_feats
            else:
                hn, hr, cn = _donor_feats_cached(
                    stack_q, tok_q, d_layers, buf, h_mu, h_rms, conf_mu, conf_sd, H_cn1, H_cr1, C_c1, cache
                )
            hist_H[cur], hist_Hr[cur], hist_C[cur] = hn, hr, cn
            logits, g_l = live_gen.receiver_step_latent_logits(
                stack_n, r_ids, translator=tr, donor_H_by_pos=hist_H, donor_H_raw_by_pos=hist_Hr, conf_by_pos=hist_C
            )
            if g_l:
                gates.append(sum(g_l.values()) / len(g_l))
        nxt = live_gen._sample_next_token(logits, temperature=temperature, top_p=top_p, gen=gen)
        if nxt in eos_n:
            break
        gen_ids.append(nxt)
        r_ids.append(nxt)
        buf += spell_n[nxt]
        text_now = live_gen.strict_utf8_prefix(buf[n0:])
        if "\n" in text_now:
            break

    text = live_gen.strict_utf8_prefix(buf[n0:])
    return {
        "r_ids": r_ids,
        "prompt_len": prompt_len,
        "gen_ids": gen_ids,
        "text": text,
        "pred": extract_final_int(text),
        "hist_H": hist_H,
        "hist_Hr": hist_Hr,
        "hist_C": hist_C,
        "mean_gate": sum(gates) / max(1, len(gates)) if gates else 0.0,
    }


def score_rollout_logprobs(
    stack_n: HFStack,
    tr: lt.LatentDecisionTransformer | None,
    rollout: dict,
    *,
    temperature: float = 1.0,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Compute exact differentiable per-token log-probabilities `[G_len]` for `rollout['gen_ids']`
    under persistent injection at every generated decision position `prompt_len-1 .. len(r_ids)-2`,
    matching the temperature-scaled (`top_p=1.0`) sampling policy distribution exactly."""
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0 for log-prob scoring, got {temperature}")
    dev = next(stack_n.lm.parameters()).device
    r_ids = rollout["r_ids"]
    p0 = rollout["prompt_len"] - 1
    gen_ids = rollout["gen_ids"]
    G_len = len(gen_ids)
    assert G_len > 0
    in_ids = r_ids[:-1]  # len = p0 + G_len
    pos_list = list(range(p0, p0 + G_len))
    pos_t = torch.tensor(pos_list, dtype=torch.long, device=dev)
    tgts = torch.tensor(gen_ids, dtype=torch.long, device=dev)

    with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        x = torch.tensor([in_ids], dtype=torch.long, device=dev)
        valid = torch.ones_like(x, dtype=torch.bool)
        min_l = tr.layers[0] if tr is not None else stack_n.n_blocks
        with torch.no_grad():
            h, ctx = stack_n.start(x, valid)
            for li in range(min(min_l, stack_n.n_blocks)):
                h = stack_n.block(li, h, ctx)

        if tr is None:
            with torch.no_grad():
                for li in range(min_l, stack_n.n_blocks):
                    h = stack_n.block(li, h, ctx)
                logits = stack_n.head(h[0, pos_t]).float() / temperature
            return F.log_softmax(logits, dim=-1).gather(-1, tgts.unsqueeze(-1)).squeeze(-1)

        H_n = torch.cat([rollout["hist_H"][p] for p in pos_list], dim=0).to(dev)
        H_r = torch.cat([rollout["hist_Hr"][p] for p in pos_list], dim=0).to(dev)
        C_n = torch.cat([rollout["hist_C"][p] for p in pos_list], dim=0).to(dev)
        state = tr.begin_pass(H_n, C_n, h_donor_raw=H_r)

        h = h.detach()
        if torch.is_grad_enabled():
            h.requires_grad_(True)
        for li in range(min_l, stack_n.n_blocks):
            if use_checkpoint and torch.is_grad_enabled():
                def _blk(h_in, _li=li):
                    return stack_n.block(_li, h_in, ctx)
                h = checkpoint(_blk, h, use_reentrant=False)
            else:
                h = stack_n.block(li, h, ctx)
            if tr.is_layer_active(li):
                h_sel = h[0, pos_t, :]
                h_new, _ = tr.step_layer(li, h_sel, state)
                upd = torch.zeros_like(h)
                upd[0, pos_t, :] = h_new.to(h.dtype) - h_sel
                h = h + upd

        logits = stack_n.head(h[0, pos_t]).float() / temperature
        return F.log_softmax(logits, dim=-1).gather(-1, tgts.unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def eval_solo_qwen(
    stack_q: HFStack,
    probs: Sequence[dict],
    tok_q,
    spell_q: list[bytes],
    eos_q: set[int],
    pad_q: int = 0,
    max_new: int = 44,
    batch_size: int = 16,
) -> dict:
    dev = next(stack_q.lm.parameters()).device
    hits: list[int] = []
    for i0 in range(0, len(probs), batch_size):
        sub = probs[i0 : i0 + batch_size]
        B = len(sub)
        ids_all = [tok_q.encode(pr["prompt"], add_special_tokens=False) for pr in sub]
        bufs = [b"".join(spell_q[t] for t in ids) for ids in ids_all]
        n0s = [len(b) for b in bufs]
        done = [False] * B
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            for _ in range(max_new):
                active = [bi for bi in range(B) if not done[bi]]
                if not active:
                    break
                Ba = len(active)
                T = max(len(ids_all[bi]) for bi in active)
                x = torch.full((Ba, T), pad_q, dtype=torch.long, device=dev)
                valid = torch.zeros((Ba, T), dtype=torch.bool, device=dev)
                last_pos = torch.zeros(Ba, dtype=torch.long, device=dev)
                for idx_a, bi in enumerate(active):
                    tl = len(ids_all[bi])
                    x[idx_a, :tl] = torch.tensor(ids_all[bi], dtype=torch.long, device=dev)
                    valid[idx_a, :tl] = True
                    last_pos[idx_a] = tl - 1
                b_ar = torch.arange(Ba, dtype=torch.long, device=dev)
                h, ctx = stack_q.start(x, valid)
                for li in range(stack_q.n_blocks):
                    h = stack_q.block(li, h, ctx)
                nxts = stack_q.head(h[b_ar, last_pos]).float().argmax(dim=-1).cpu().tolist()
                for idx_a, bi in enumerate(active):
                    nxt = int(nxts[idx_a])
                    if nxt in eos_q:
                        done[bi] = True
                        continue
                    ids_all[bi].append(nxt)
                    bufs[bi] += spell_q[nxt]
                    if "\n" in live_gen.strict_utf8_prefix(bufs[bi][n0s[bi]:]):
                        done[bi] = True
        for bi, pr in enumerate(sub):
            pred = extract_final_int(live_gen.strict_utf8_prefix(bufs[bi][n0s[bi]:]))
            hits.append(int(pred == pr["answer"]))
    return {"acc": round(sum(hits) / max(1, len(hits)), 4), "hits": hits}


def paired_acc_bootstrap(hits_a: Sequence[int], hits_b: Sequence[int], n_boot: int = 2000, seed: int = 0) -> dict:
    rng = random.Random(seed)
    n = len(hits_a)
    diff_obs = (sum(hits_a) - sum(hits_b)) / max(1, n)
    bs = []
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        bs.append((sum(hits_a[i] for i in ix) - sum(hits_b[i] for i in ix)) / n)
    bs.sort()
    return {"diff": round(diff_obs, 4), "lo": round(bs[int(0.025 * n_boot)], 4), "hi": round(bs[int(0.975 * n_boot)], 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Verifiable Multi-Token Translator RL (GRPO) on 30B NemoQwen")
    ap.add_argument("config")
    ap.add_argument("--gpu-q", type=int, default=0)
    ap.add_argument("--gpu-n", type=int, default=1)
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-val", type=int, default=48)
    ap.add_argument("--n-seal", type=int, default=96)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--group-size", type=int, default=6)
    ap.add_argument("--batch-eval", type=int, default=16)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--temp", type=float, default=0.80)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--val-every", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / "multidomain_v2_nq"
    dev_q = torch.device(f"cuda:{args.gpu_q}" if torch.cuda.is_available() else "cpu")
    dev_n = torch.device(f"cuda:{args.gpu_n}" if torch.cuda.is_available() else "cpu")

    tr_probs = build_verifiable_math_split(args.n_train, seed=1001)
    sigs = {p["sig"] for p in tr_probs}
    val_probs = build_verifiable_math_split(args.n_val, seed=2002, exclude_sigs=sigs)
    sigs |= {p["sig"] for p in val_probs}
    seal_probs = build_verifiable_math_split(args.n_seal, seed=3003, exclude_sigs=sigs)
    print(f"[grpo_rl] Verifiable math splits: train={len(tr_probs)}, val={len(val_probs)}, seal={len(seal_probs)}", flush=True)

    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    eos_q, eos_n = eos_ids_for(tok_q), eos_ids_for(tok_n)
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    spell_q = vb.vocab_bytes(tok_q, json.loads((Path(cfg.models["q"]) / "config.json").read_text())["vocab_size"])
    spell_n = vb.vocab_bytes(tok_n, json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"])

    print(f"[grpo_rl] Loading frozen Qwen3-30B on {dev_q} and Nemotron-30B on {dev_n}...", flush=True)
    stack_q = HFStack(load_quantized(cfg.models["q"], dev_q).eval())
    stack_n = HFStack(load_quantized(cfg.models["n"], dev_n).eval())

    base_ckpt = torch.load(out_dir / "latent_dt_all_seeds_ckpt.pt", map_location="cpu", weights_only=False)
    geom_ckpt = torch.load(out_dir / "latent_dt_scale_geom3s_ckpt.pt", map_location="cpu", weights_only=False)
    rg = torch.load(out_dir / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)
    r_layers, d_layers = list(base_ckpt["reader_layers"]), list(base_ckpt["donor_layers"])
    d_reader, d_donor, K = int(base_ckpt["d_reader"]), int(base_ckpt["d_donor"]), int(base_ckpt["n_slots"])
    W_eff = {l: rg["W_eff"][l].to(torch.bfloat16) for l in r_layers}
    b_eff = {l: rg["b_eff"][l].to(torch.bfloat16) for l in r_layers}
    del rg
    stats = {k: base_ckpt[k] for k in ("h_mu", "h_rms", "conf_mu", "conf_sd", "H_const_n1", "H_const_r1", "C_const_1")}

    def _build_xxs(init_sd: dict) -> lt.LatentDecisionTransformer:
        sp = TIER_SPECS["XXS"]
        m = lt.LatentDecisionTransformer(
            r_layers, d_reader, d_donor, K, W_eff, b_eff,
            d_lat=sp["d_lat"], n_heads=sp["n_heads"], n_enc=sp["n_enc"], n_dec=sp["n_dec"],
            d_ff=sp["d_ff"], d_recv_proj=sp["d_recv_proj"], conf_dim=3,
            dropout=0.0, null_bias_init=2.2, reset_vertical=False, geom_only=True,
        )
        missing, unexpected = m.load_state_dict(init_sd, strict=False)
        assert not unexpected and all(k.startswith(("W_", "b_")) for k in missing)
        return m.to(dev_n)

    init_sd = geom_ckpt["ckpts_by_seed"][str(args.seed)]["XXS"]
    tr_ref = _build_xxs(init_sd).eval()

    def _eval_split(probs: Sequence[dict], tr_mod, donor_mode: str) -> dict:
        hits, gates = [], []
        q_cache: dict = {}
        n_p = len(probs)
        for i0 in range(0, n_p, args.batch_eval):
            sub = probs[i0 : i0 + args.batch_eval]
            wr_list = [
                probs[(i0 + j + n_p // 2) % n_p]["prompt"].encode("utf-8") if donor_mode == "wrong" else None
                for j in range(len(sub))
            ]
            ros = rollout_persistent_batch(
                stack_n, stack_q, tr_mod, [pr["prompt"] for pr in sub], tok_n, tok_q, spell_n, eos_n,
                pad_n, pad_q, d_layers, stats, donor_mode=donor_mode, wrong_prefix_bytes_list=wr_list,
                max_new_tokens=args.max_new, temperature=0.0, q_cache=q_cache,
            )
            for pr, r in zip(sub, ros):
                hits.append(int(r["pred"] == pr["answer"]))
                gates.append(r["mean_gate"])
        return {"acc": round(sum(hits) / max(1, len(hits)), 4), "mean_gate": round(sum(gates) / max(1, len(gates)), 4), "hits": hits}

    # Phase 0: Baseline solo accuracies on val & sealed_test
    print("[grpo_rl] Phase 0: Evaluating frozen baselines (Qwen3_solo, Nemotron_solo, Init_XXS)...", flush=True)
    q_seal = eval_solo_qwen(stack_q, seal_probs, tok_q, spell_q, eos_q, pad_q=pad_q, max_new=args.max_new, batch_size=args.batch_eval)
    n_val = _eval_split(val_probs, None, "solo")
    n_seal = _eval_split(seal_probs, None, "solo")
    init_val = _eval_split(val_probs, tr_ref, "real")
    init_seal = _eval_split(seal_probs, tr_ref, "real")
    init_seal_wr = _eval_split(seal_probs, tr_ref, "wrong")
    print(f"  sealed_test ({len(seal_probs)} probs): Qwen3_solo={q_seal['acc']*100:.1f}% | Nemotron_solo={n_seal['acc']*100:.1f}% | "
          f"Init_XXS_real={init_seal['acc']*100:.1f}% (g={init_seal['mean_gate']:.3f}) | Init_XXS_wr={init_seal_wr['acc']*100:.1f}%", flush=True)
    print(f"  val ({len(val_probs)} probs): Nemotron_solo={n_val['acc']*100:.1f}% | Init_XXS_real={init_val['acc']*100:.1f}%", flush=True)

    def _run_grpo(arm_name: str, donor_mode: str) -> tuple[lt.LatentDecisionTransformer, dict]:
        tr = _build_xxs(init_sd)
        opt = torch.optim.AdamW([p for p in tr.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.02)
        gen = torch.Generator().manual_seed(args.seed + 3030)
        best_val = init_val["acc"] if donor_mode == "real" else _eval_split(val_probs, tr, "const")["acc"]
        best_step = 0
        best_state = {k: v.detach().cpu().clone() for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
        hist = [{"step": 0, "val_acc": best_val}]
        n_updates, n_skipped = 0, 0
        q_cache_tr: dict = {}

        for step in range(1, args.steps + 1):
            pr = tr_probs[(step - 1) % len(tr_probs)]
            tr.eval()
            ros_all = rollout_persistent_batch(
                stack_n, stack_q, tr, [pr["prompt"]] * args.group_size, tok_n, tok_q, spell_n, eos_n,
                pad_n, pad_q, d_layers, stats, donor_mode=donor_mode, max_new_tokens=args.max_new,
                temperature=args.temp, top_p=1.0, gen=gen, q_cache=q_cache_tr,
            )
            rollouts, rewards = [], []
            for r in ros_all:
                if r["gen_ids"]:
                    rollouts.append(r)
                    rewards.append(1.0 if r["pred"] == pr["answer"] else 0.0)
            if len(rollouts) < 2:
                n_skipped += 1
                continue
            r_t = torch.tensor(rewards, dtype=torch.float32)
            r_std = float(r_t.std().item())
            if r_std < 1e-6:
                n_skipped += 1
            else:
                adv = (r_t - r_t.mean()) / (r_std + 1e-6)
                tr.train()
                opt.zero_grad(set_to_none=True)
                pg_loss_acc = 0.0
                kl_acc = 0.0
                for ro, ai in zip(rollouts, adv.tolist()):
                    with torch.no_grad():
                        lp_ref = score_rollout_logprobs(stack_n, tr_ref, ro, temperature=args.temp, use_checkpoint=False)
                    lp_cur = score_rollout_logprobs(stack_n, tr, ro, temperature=args.temp, use_checkpoint=True)
                    kl_tok = schulman_kl(lp_cur, lp_ref).mean()
                    pg_tok = -(ai * lp_cur.mean())
                    loss_i = (pg_tok + args.kl_beta * kl_tok) / len(rollouts)
                    loss_i.backward()
                    pg_loss_acc += float(pg_tok.detach().item()) / len(rollouts)
                    kl_acc += float(kl_tok.detach().item()) / len(rollouts)
                # Wrong-donor safety anchor on every 4th update for real-donor RL (smooth bounded L2 on log-probs)
                if donor_mode == "real" and (n_updates % 4 == 0):
                    wr_pr = tr_probs[(step + len(tr_probs) // 2) % len(tr_probs)]
                    wr_ro = dict(rollouts[0])
                    wf = _donor_feats_cached(
                        stack_q, tok_q, d_layers, wr_pr["prompt"].encode("utf-8"),
                        stats["h_mu"], stats["h_rms"], stats["conf_mu"], stats["conf_sd"],
                        stats["H_const_n1"], stats["H_const_r1"], stats["C_const_1"], q_cache_tr,
                    )
                    pos_keys = list(wr_ro["hist_H"].keys())
                    wr_ro["hist_H"] = {p: wf[0] for p in pos_keys}
                    wr_ro["hist_Hr"] = {p: wf[1] for p in pos_keys}
                    wr_ro["hist_C"] = {p: wf[2] for p in pos_keys}
                    with torch.no_grad():
                        lp_solo = score_rollout_logprobs(stack_n, None, wr_ro, temperature=args.temp, use_checkpoint=False)
                    lp_wr = score_rollout_logprobs(stack_n, tr, wr_ro, temperature=args.temp, use_checkpoint=True)
                    (0.10 * 0.5 * (lp_wr - lp_solo).pow(2).mean()).backward()
                torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0)
                opt.step()
                n_updates += 1

            if step % args.val_every == 0 or step == args.steps:
                tr.eval()
                ve = _eval_split(val_probs, tr, donor_mode)
                hist.append({"step": step, "val_acc": ve["acc"], "mean_gate": ve["mean_gate"], "updates": n_updates, "skipped": n_skipped})
                if ve["acc"] > best_val:
                    best_val = ve["acc"]
                    best_step = step
                    best_state = {k: v.detach().cpu().clone() for k, v in tr.state_dict().items() if not k.startswith(("W_", "b_"))}
                print(f"  [{arm_name}] step {step:3d}/{args.steps} | val_acc={ve['acc']*100:.1f}% (best={best_val*100:.1f}% @ {best_step}) "
                      f"| g={ve['mean_gate']:.3f} | updates={n_updates} skipped={n_skipped}", flush=True)

        tr.load_state_dict(best_state, strict=False)
        tr.eval()
        return tr, {"best_step": best_step, "best_val_acc": best_val, "n_updates": n_updates, "n_skipped": n_skipped, "hist": hist, "state": best_state}

    print("\n[grpo_rl] Phase 1: Running GRPO_Real (live Qwen3 routed-MoE donor)...", flush=True)
    tr_rl_real, log_real = _run_grpo("GRPO_Real", "real")
    print("\n[grpo_rl] Phase 2: Running GRPO_Const (matched constant-donor control)...", flush=True)
    tr_rl_const, log_const = _run_grpo("GRPO_Const", "const")

    print("\n[grpo_rl] Phase 3: Final sealed_test evaluation...", flush=True)
    ev_rl_real = _eval_split(seal_probs, tr_rl_real, "real")
    ev_rl_real_const = _eval_split(seal_probs, tr_rl_real, "const")
    ev_rl_real_wr = _eval_split(seal_probs, tr_rl_real, "wrong")
    ev_rl_const = _eval_split(seal_probs, tr_rl_const, "const")

    contrasts = {
        "GRPO_Real_vs_Solo": paired_acc_bootstrap(ev_rl_real["hits"], n_seal["hits"]),
        "GRPO_Real_vs_Init_XXS": paired_acc_bootstrap(ev_rl_real["hits"], init_seal["hits"]),
        "GRPO_Real_vs_GRPO_Const": paired_acc_bootstrap(ev_rl_real["hits"], ev_rl_const["hits"]),
        "GRPO_Real_vs_WrongDonor": paired_acc_bootstrap(ev_rl_real["hits"], ev_rl_real_wr["hits"]),
        "GRPO_Const_vs_Solo": paired_acc_bootstrap(ev_rl_const["hits"], n_seal["hits"]),
        "Init_XXS_vs_Solo": paired_acc_bootstrap(init_seal["hits"], n_seal["hits"]),
    }

    torch.save({
        "family": "moe_cum", "reader": "n", "donor": "q",
        "reader_layers": r_layers, "donor_layers": d_layers,
        "ckpts_by_seed": {str(args.seed): {"GRPO_Real_XXS": log_real["state"], "GRPO_Const_XXS": log_const["state"]}},
        "train_args": vars(args),
    }, out_dir / "translator_rl_grpo_ckpt.pt")

    summary = {
        "train_args": vars(args),
        "sealed_acc": {
            "Qwen3_solo": q_seal["acc"],
            "Nemotron_solo": n_seal["acc"],
            "Init_XXS_real": init_seal["acc"],
            "Init_XXS_wr": init_seal_wr["acc"],
            "GRPO_Const": ev_rl_const["acc"],
            "GRPO_Real_real": ev_rl_real["acc"],
            "GRPO_Real_const": ev_rl_real_const["acc"],
            "GRPO_Real_wr": ev_rl_real_wr["acc"],
        },
        "sealed_gates": {
            "Init_XXS_real": init_seal["mean_gate"],
            "GRPO_Const": ev_rl_const["mean_gate"],
            "GRPO_Real_real": ev_rl_real["mean_gate"],
            "GRPO_Real_wr": ev_rl_real_wr["mean_gate"],
        },
        "paired_contrasts_acc": contrasts,
        "train_logs": {
            "GRPO_Real": {k: v for k, v in log_real.items() if k != "state"},
            "GRPO_Const": {k: v for k, v in log_const.items() if k != "state"},
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "translator_rl_grpo_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\n=== TRANSLATOR GRPO RL SUMMARY (sealed_test n={len(seal_probs)}) ===", flush=True)
    for k, v in summary["sealed_acc"].items():
        print(f"  {k:20s}: {v*100:5.1f}%", flush=True)
    print("Paired 95% bootstrap CIs:", flush=True)
    for k, v in contrasts.items():
        print(f"  {k:26s}: {v['diff']*100:+6.2f}% [{v['lo']*100:+6.2f}%, {v['hi']*100:+6.2f}%]", flush=True)
    print(f"Saved {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
