"""Live multi-token autoregressive generation for a fused 30B MoE pair (all-layer routed MoE bus).

Runs BOTH frozen models (donor e.g. Qwen3-30B + receiver e.g. Nemotron-30B) live together in
``no_grad`` inference:
- At every generated receiver token, decodes the exact valid UTF-8 prefix consumed so far
  (strictly prefix-honest, CLAUDE.md rule 7 — never reads incomplete UTF-8 byte pieces or future
  text), runs the donor causally to capture its 100% routed-only MoE outputs (``cum_moe`` across
  ``donor_layers``, rule 8), projects them through folded WP4 ridge maps, and injects them at
  every active receiver MoE layer via the trained ``MultiLayerMidRouter``.
- Supports ``mode="solo"`` (no donor), ``mode="merged"`` (live causal donor), and
  ``mode="mean"`` (constant ``H_mean`` donor control through the exact same router).
- Also provides exact cross-tokenizer continuation scoring (``score_continuations_bpc``:
  exact ``bits/char`` of any generated continuation under frozen donor or receiver) and
  normalized character edit distance so multi-token partner shift can be measured quantitatively.
"""
from __future__ import annotations

import codecs
import contextlib
import math
from typing import Sequence

import torch
import torch.nn.functional as F

from blammoe.models.hf_pair import HFStack
from blammoe.pilot import midrouter

LN2 = math.log(2.0)


def strict_utf8_prefix(raw: bytes) -> str:
    """Decode the longest valid UTF-8 prefix of ``raw``, dropping any trailing incomplete multi-byte
    UTF-8 sequence (so partial CJK byte pieces never leak or corrupt donor tokenization)."""
    dec = codecs.getincrementaldecoder("utf-8")("strict")
    out: list[str] = []
    for i in range(len(raw)):
        try:
            out.append(dec.decode(raw[i:i + 1], final=False))
        except UnicodeDecodeError:
            # Reset decoder cleanly on malformed legacy bytes and skip only the bad byte
            dec = codecs.getincrementaldecoder("utf-8")("strict")
    return "".join(out)


def char_edit_distance(a: str, b: str) -> int:
    """Exact Levenshtein character edit distance between strings ``a`` and ``b``."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[-1]


def normalized_edit_distance(a: str, b: str) -> float:
    denom = max(len(a), len(b), 1)
    return char_edit_distance(a, b) / denom


@torch.no_grad()
def donor_live_features(
    donor_stack: HFStack,
    q_ids: list[int],
    donor_layers: Sequence[int],
    family: str = "moe_cum",
    return_conf: bool = False,
    return_logits: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Run ``donor_stack`` causally on ``q_ids`` (``batch=1``) and return the last-token donor
    feature stack ``[1, K, d_donor]`` for ``family`` (``moe_cum``, ``moe_single``, or ``resid``).
    When ``return_conf=True``, also returns causal 3-dim partner confidence
    ``[1, 3]`` = ``[entropy_bits, max_prob, top1_minus_top2_prob]``.
    When ``return_logits=True``, also returns the clean solo next-token logits ``[V]`` from the
    exact same forward pass (zero extra backbone compute)."""
    dev = next(donor_stack.lm.parameters()).device
    d_layers = list(donor_layers)
    layer_set = set(d_layers)
    with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        x = torch.tensor([q_ids], dtype=torch.long, device=dev)
        valid = torch.ones_like(x, dtype=torch.bool)

        last_moe: dict[int, torch.Tensor] = {}
        hooks = []
        if family in ("moe_cum", "moe_single"):
            for li, moe in donor_stack.moe.items():
                def _mk(layer_i, moe_mod):
                    def _hk(_m, inp, out):
                        routed = out[0, -1]
                        if moe_mod.shared is not None:
                            routed = routed - moe_mod.shared(inp[0][0, -1])
                        last_moe[layer_i] = routed.detach()
                    return _hk
                hooks.append(moe.register_forward_hook(_mk(li, moe)))

        captured: dict[int, torch.Tensor] = {}
        try:
            h, ctx = donor_stack.start(x, valid)
            cum = torch.zeros(donor_stack.d_model, dtype=torch.float32, device=dev)
            for li in range(donor_stack.n_blocks):
                h = donor_stack.block(li, h, ctx)
                if li in last_moe:
                    routed_l = last_moe.pop(li)
                    cum = cum + routed_l.float()
                if li in layer_set:
                    if family == "moe_cum":
                        captured[li] = cum.clone()
                    elif family == "moe_single":
                        captured[li] = routed_l.float()
                    elif family == "resid":
                        captured[li] = h[0, -1].float()
                    else:
                        raise ValueError(f"unknown family {family!r}")
            if family == "resid":
                captured[d_layers[-1]] = donor_stack.final_norm(h[0, -1]).float()
            conf = None
            logits_out = None
            if return_conf or return_logits:
                logits_out = donor_stack.head(h[0, -1]).float()
                if return_conf:
                    log_p = F.log_softmax(logits_out, dim=-1)
                    p = log_p.exp()
                    ent_bits = -(p * log_p).sum() / LN2
                    top2 = torch.topk(p, k=min(2, p.shape[-1])).values
                    max_p = top2[0]
                    margin = (top2[0] - top2[1]) if top2.shape[0] >= 2 else top2[0]
                    conf = torch.stack([ent_bits, max_p, margin]).unsqueeze(0)  # [1, 3]
        finally:
            for hk in hooks:
                hk.remove()
        cols = [captured[l] for l in d_layers]
        H_out = torch.stack(cols, dim=0).unsqueeze(0)  # [1, K, d_donor]
    if return_conf and return_logits:
        return H_out, conf, logits_out
    if return_conf:
        return H_out, conf
    if return_logits:
        return H_out, logits_out
    return H_out


@torch.no_grad()
def receiver_step_logits(
    reader_stack: HFStack,
    r_ids: list[int],
    *,
    router: midrouter.MultiLayerMidRouter | None = None,
    donor_H: torch.Tensor | None = None,
    W_eff: dict[int, torch.Tensor] | None = None,
    b_eff: dict[int, torch.Tensor] | None = None,
    extra_gate: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[int, float]]:
    """Run ``reader_stack`` on ``r_ids`` (``batch=1``), injecting ``router`` at every active layer
    on the final position ``-1`` (strictly causal: earlier positions are untouched).
    Returns ``(next_token_logits [V] fp32, open_gate_by_layer)``."""
    dev = next(reader_stack.lm.parameters()).device
    with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
        x = torch.tensor([r_ids], dtype=torch.long, device=dev)
        valid = torch.ones_like(x, dtype=torch.bool)
        h, ctx = reader_stack.start(x, valid)
        gates_open: dict[int, float] = {}
        H_d = None if donor_H is None else donor_H.to(device=dev, dtype=h.dtype)
        eg_d = None if extra_gate is None else extra_gate.to(device=dev, dtype=torch.float32)
        vstate = (
            router.init_vertical_state(1, dev)
            if (router is not None and hasattr(router, "init_vertical_state"))
            else None
        )

        for li in range(reader_stack.n_blocks):
            h = reader_stack.block(li, h, ctx)
            if router is not None and router.is_layer_active(li):
                assert H_d is not None and W_eff is not None and b_eff is not None
                Wl = W_eff[li].to(device=dev, dtype=h.dtype)
                bl = b_eff[li].to(device=dev, dtype=h.dtype)
                preds_l = torch.einsum("mkd,kdo->mko", H_d, Wl) + bl[None, :, :]  # [1, K, D]
                h_last = h[:, -1, :]  # [1, D]
                if hasattr(router, "step_layer_stateful"):
                    h_new, w, vstate = router.step_layer_stateful(
                        li, h_last, preds_l, extra_gate=eg_d, vstate=vstate
                    )
                else:
                    h_new, w = router.step_layer(li, h_last, preds_l, extra_gate=eg_d)
                h = h.clone()
                h[:, -1, :] = h_new
                gates_open[li] = round(1.0 - float(w[0, 0]), 4)
        logits = reader_stack.head(h[0, -1]).float()
    return logits, gates_open


@torch.no_grad()
def generate_fused_greedy(
    reader_stack: HFStack,
    donor_stack: HFStack | None,
    prompt_text: str,
    tok_r,
    tok_d,
    spell_r: list[bytes],
    *,
    max_new_tokens: int = 32,
    mode: str = "merged",
    router: midrouter.MultiLayerMidRouter | None = None,
    donor_layers: Sequence[int] = (),
    family: str = "moe_cum",
    W_eff: dict[int, torch.Tensor] | None = None,
    b_eff: dict[int, torch.Tensor] | None = None,
    H_mean: torch.Tensor | None = None,
    conf_mu: torch.Tensor | None = None,
    conf_sd: torch.Tensor | None = None,
    conf_mean: torch.Tensor | None = None,
    eos_ids: set[int] | None = None,
) -> dict:
    """Greedy autoregressive rollout for ``mode in ('solo', 'merged', 'mean')``.
    Strictly causal: at step ``t``, the donor sees ONLY the complete valid UTF-8 prefix of the
    prompt + tokens emitted so far, and caches its state whenever a partial UTF-8 byte piece
    leaves the donor's token prefix unchanged."""
    if mode not in ("solo", "merged", "mean"):
        raise ValueError(f"unknown mode {mode!r}")
    r_ids = tok_r.encode(prompt_text, add_special_tokens=False)
    if not r_ids:
        raise ValueError("empty prompt tokenization for receiver")
    buf_bytes = b"".join(spell_r[tid] for tid in r_ids)
    prompt_len_bytes = len(buf_bytes)

    use_conf = router is not None and getattr(router, "extra_gate_dim", 0) > 0
    gen_ids: list[int] = []
    step_gates: list[dict[int, float]] = []
    last_q_ids: list[int] | None = None
    last_H: torch.Tensor | None = None
    last_eg: torch.Tensor | None = None
    q_calls = 0

    for _ in range(max_new_tokens):
        if mode == "solo":
            logits, g_step = receiver_step_logits(reader_stack, r_ids)
        elif mode == "mean":
            logits, g_step = receiver_step_logits(
                reader_stack, r_ids, router=router, donor_H=H_mean, W_eff=W_eff, b_eff=b_eff,
                extra_gate=conf_mean if use_conf else None,
            )
        else:
            assert donor_stack is not None
            prefix_str = strict_utf8_prefix(buf_bytes)
            q_ids = tok_d.encode(prefix_str, add_special_tokens=False)
            if not q_ids:
                H_cur = H_mean
                eg_cur = conf_mean if use_conf else None
            elif q_ids == last_q_ids and last_H is not None:
                H_cur = last_H
                eg_cur = last_eg
            else:
                if use_conf:
                    H_cur, conf_raw = donor_live_features(
                        donor_stack, q_ids, donor_layers, family=family, return_conf=True
                    )
                    mu = conf_mu.to(conf_raw.device) if conf_mu is not None else torch.zeros_like(conf_raw)
                    sd = conf_sd.to(conf_raw.device) if conf_sd is not None else torch.ones_like(conf_raw)
                    eg_cur = (conf_raw - mu) / sd
                else:
                    H_cur = donor_live_features(donor_stack, q_ids, donor_layers, family=family)
                    eg_cur = None
                last_q_ids = q_ids
                last_H = H_cur
                last_eg = eg_cur
                q_calls += 1
            logits, g_step = receiver_step_logits(
                reader_stack, r_ids, router=router, donor_H=H_cur, W_eff=W_eff, b_eff=b_eff,
                extra_gate=eg_cur,
            )
        nxt = int(logits.argmax())
        if eos_ids and nxt in eos_ids:
            break
        gen_ids.append(nxt)
        r_ids.append(nxt)
        buf_bytes += spell_r[nxt]
        step_gates.append(g_step)

    cont_text = strict_utf8_prefix(buf_bytes[prompt_len_bytes:])
    return {
        "mode": mode,
        "gen_ids": gen_ids,
        "continuation": cont_text,
        "n_tokens": len(gen_ids),
        "donor_calls": q_calls,
        "mean_open_sum": round(
            sum(sum(g.values()) for g in step_gates) / max(1, len(step_gates)), 4
        ) if step_gates else 0.0,
    }


@torch.no_grad()
def score_continuation_bpc(
    stack: HFStack,
    tok,
    prompt_text: str,
    continuation_text: str,
) -> tuple[float, int]:
    """Compute exact bits-per-character of ``continuation_text`` given ``prompt_text`` under
    frozen ``stack`` (using strict token boundary scoring over the continuation tokens).
    Returns ``(bits_per_char, n_chars)``."""
    if not continuation_text:
        return float("nan"), 0
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    full_ids = tok.encode(prompt_text + continuation_text, add_special_tokens=False)
    # Find longest common prefix between p_ids and full_ids so boundary merges never leak or crash
    lcp = 0
    while lcp < len(p_ids) and lcp < len(full_ids) and p_ids[lcp] == full_ids[lcp]:
        lcp += 1
    if lcp >= len(full_ids) or len(full_ids) < 2:
        return float("nan"), len(continuation_text)
    dev = next(stack.lm.parameters()).device
    x = torch.tensor([full_ids], dtype=torch.long, device=dev)
    valid = torch.ones_like(x, dtype=torch.bool)
    h, ctx = stack.start(x, valid)
    for li in range(stack.n_blocks):
        h = stack.block(li, h, ctx)
    start = max(1, lcp)
    logits = stack.head(h[0, start - 1 : len(full_ids) - 1]).double()
    tgts = x[0, start:len(full_ids)]
    total_bits = float(F.cross_entropy(logits, tgts, reduction="sum")) / LN2
    return total_bits / max(1, len(continuation_text)), len(continuation_text)
