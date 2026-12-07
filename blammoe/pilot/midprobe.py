"""Mid-layer downstream-propagation probe (Opus 5.5 review §4; CLAUDE.md rules 7-8).

Tests whether Qwen's fresh routed-only MoE expert slots (already cached at mid-layer, rule 8)
transfer useful information when injected into Nemotron's mid-layer residual stream and propagated
through Nemotron's frozen upper layers (Mamba2 + full attention + quantized MoE) to the next-token
head.

Vectorized detached-past single-token propagation (verified bit-accurately against full-prefix
uncached runs on CPU float64):
1. Pass 1 (``no_grad``, full windows batched): runs layers ``0..N-1`` once over a batch of windows,
   capturing clean ``x_l`` at target layers and detached past states right BEFORE each sampled
   position ``(b, t)`` for every upper layer ``> min_l``:
   - ``full_attention``: clean window ``K, V`` (masked to ``s < t`` during 1-token propagation);
   - ``linear_attention`` (Mamba2): clean ``conv_prev`` (``conv_kernel - 1`` prior columns) and
     exact ``ssm_prev`` (chunk-scan state right before token ``t``);
   - ``moe`` / ``mlp``: pointwise in token position, needs no past state.
2. Pass 2 (1-token propagation over ALL ``M`` sampled positions simultaneously as ``[M, 1, D]``):
   each sample ``m`` propagates ONLY through its own token position ``t_m`` against its frozen
   detached past ``< t_m``. Therefore:
   - Zero cross-position interaction (no future-target leakage even when all ``K`` positions of a
     window run together in one batch);
   - ``collect_mid_states_and_grads`` obtains exact prefix-honest ``-dCE(t)/dx_l[t]`` at multiple
     depths simultaneously with ``seq_len = 1`` activation memory;
   - ``eval_mid_injections`` propagates arbitrary additive conditions ``x_l[t] += delta`` through
     frozen upper layers ``l+1..N-1`` at full GPU MoE batch utilization.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
import transformers.models.nemotron_h.modeling_nemotron_h as nh
import transformers.models.qwen3_moe.modeling_qwen3_moe as qm
from transformers.activations import ACT2FN


def _mamba_ssm_prev(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    A: torch.Tensor,
    B_in: torch.Tensor,
    dt_bias: torch.Tensor | None,
    dt_limit: tuple[float, float],
    chunk_size: int,
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
) -> torch.Tensor:
    """Exact Mamba2 SSM recurrent state right BEFORE each sampled position ``(win_idx[m], pos_idx[m])``
    in a batch of sequences ``[B, T, ...]``. Pure chunk-scan + batched intra-chunk GEMM (no T-loop)."""
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    _, T, H, P = x.shape
    G, N = B_in.shape[2], B_in.shape[3]
    dt = dt_raw if dt_bias is None else (dt_raw + dt_bias.to(dt_raw.dtype))
    dt = torch.clamp(F.softplus(dt), min=dt_limit[0], max=dt_limit[1]).to(work_dtype)
    x_dt = x.to(work_dtype) * dt[..., None]                                 # [B, T, H, P]
    A_dt = A.to(work_dtype) * dt                                            # [B, T, H]
    B_exp = B_in.to(work_dtype).repeat_interleave(H // G, dim=2)            # [B, T, H, N]

    L = min(chunk_size, 64)
    pad_size = (L - T % L) % L
    x_c = nh.reshape_into_chunks(x_dt, pad_size, L)                         # [B, C, L, H, P]
    A_c = nh.reshape_into_chunks(A_dt, pad_size, L).permute(0, 3, 1, 2)     # [B, H, C, L]
    B_c = nh.reshape_into_chunks(B_exp, pad_size, L)                        # [B, C, L, H, N]
    A_cs = torch.cumsum(A_c, dim=-1)                                        # [B, H, C, L]

    decay_end = torch.exp(A_cs[:, :, :, -1:] - A_cs)                        # [B, H, C, L]
    B_dec = B_c * decay_end.permute(0, 2, 3, 1)[..., None]                  # [B, C, L, H, N]
    chunk_states = torch.einsum("bclhn,bclhp->bchpn", B_dec, x_c)           # [B, C, H, P, N]
    all_s = torch.cat([torch.zeros_like(chunk_states[:, :1]), chunk_states], dim=1)
    decay_chunk = torch.exp(nh.segment_sum(F.pad(A_cs[:, :, :, -1], (1, 0)))).transpose(1, 3)
    chunk_start = torch.einsum("bzch,bzhpn->bchpn", decay_chunk, all_s)[:, :-1]  # [B, C, H, P, N]

    M = len(win_idx)
    c_idx = pos_idx // L
    l_idx = pos_idx % L
    has_intra = l_idx > 0
    l_prev = (l_idx - 1).clamp_min(0)
    ar_m = torch.arange(M, device=x.device)
    A_cs_m = A_cs[win_idx, :, c_idx, :]                                     # [M, H, L]
    prev_A = torch.where(
        has_intra[:, None],
        A_cs_m[ar_m, :, l_prev],
        torch.zeros(M, H, device=x.device, dtype=work_dtype),
    )
    ssm_prev = chunk_start[win_idx, c_idx] * torch.exp(prev_A)[:, :, None, None]  # [M, H, P, N]
    if has_intra.any():
        s_grid = torch.arange(L, device=x.device)[None, :]
        mask = s_grid < l_idx[:, None]                                      # [M, L]
        diff = (prev_A[:, :, None] - A_cs_m).masked_fill(~mask[:, None, :], float("-inf"))
        decay_s = torch.exp(diff)                                           # [M, H, L]
        x_m = x_c[win_idx, c_idx]                                           # [M, L, H, P]
        B_m = B_c[win_idx, c_idx] * decay_s.transpose(1, 2)[..., None]      # [M, L, H, N]
        intra = torch.matmul(x_m.permute(0, 2, 3, 1), B_m.permute(0, 2, 1, 3))
        ssm_prev = ssm_prev + intra
    return ssm_prev


@torch.no_grad()
def _clean_pass_with_past(
    stack,
    rows_b: Sequence[list[int]],
    pos_b: Sequence[Sequence[int]],
    target_layers: Sequence[int],
    past_from_layer: int,
    pad: int,
) -> tuple[dict[int, torch.Tensor], dict[int, dict], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run one clean ``no_grad`` forward pass over a batch of windows, capturing:
    - ``x_clean[l]``: ``[M, D]`` clean residual output of layer ``l`` for ``l in target_layers``;
    - ``past[li]``: detached past state right before every sampled position ``(win_idx[m], pos_idx[m])``
      for every non-MoE layer ``li >= past_from_layer``;
    - ``final_h``: ``[M, D]`` clean pre-final-norm output of the last block;
    - ``win_idx, pos_idx``: ``[M]`` long tensors mapping each sample to ``(window, token)``."""
    if stack.kind not in ("nemotron_h", "qwen3_moe", "olmoe", "qwen2_moe"):
        raise NotImplementedError(f"midprobe supports nemotron_h/qwen3_moe/olmoe/qwen2_moe stacks, got {stack.kind!r}")
    dev = next(stack.lm.parameters()).device
    T = max(len(r) for r in rows_b)
    x_ids = torch.full((len(rows_b), T), pad, dtype=torch.long, device=dev)
    valid = torch.zeros((len(rows_b), T), dtype=torch.bool, device=dev)
    for i, r in enumerate(rows_b):
        x_ids[i, :len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
        valid[i, :len(r)] = True
    win_idx = torch.tensor([i for i, ps in enumerate(pos_b) for _ in ps], dtype=torch.long, device=dev)
    pos_idx = torch.tensor([t for ps in pos_b for t in ps], dtype=torch.long, device=dev)
    target_set = set(target_layers)

    h, ctx = stack.start(x_ids, valid)
    x_clean: dict[int, torch.Tensor] = {}
    past: dict[int, dict] = {}
    if stack.kind in ("qwen3_moe", "olmoe", "qwen2_moe"):
        cos_all, sin_all = ctx["pe"]  # [1, T, head_dim]
        cos_m = cos_all[0, pos_idx].detach()
        sin_m = sin_all[0, pos_idx].detach()
        for li in range(stack.n_blocks):
            layer = stack.base.layers[li]
            if li >= past_from_layer:
                hn = layer.input_layernorm(h)
                attn = layer.self_attn
                hs = (*hn.shape[:-1], -1, attn.head_dim)
                k_raw = attn.k_proj(hn)
                v_raw = attn.v_proj(hn)
                if stack.kind == "qwen3_moe":
                    K = attn.k_norm(k_raw.view(hs)).transpose(1, 2)
                elif stack.kind == "olmoe":
                    k_n = attn.k_norm(k_raw)
                    clip = getattr(attn.config, "clip_qkv", None)
                    if clip is not None:
                        k_n = k_n.clamp(min=-clip, max=clip)
                        v_raw = v_raw.clamp(min=-clip, max=clip)
                    K = k_n.view(hs).transpose(1, 2)
                else:  # qwen2_moe (no q/k norm)
                    K = k_raw.view(hs).transpose(1, 2)
                K = (K * cos_all.unsqueeze(1) + qm.rotate_half(K) * sin_all.unsqueeze(1)).detach()
                V = v_raw.view(hs).transpose(1, 2).detach()
                past[li] = {"k": K, "v": V, "cos": cos_m, "sin": sin_m}
            h = stack.block(li, h, ctx)
            if li in target_set:
                x_clean[li] = h[win_idx, pos_idx].detach()
        return x_clean, past, h[win_idx, pos_idx].detach(), win_idx, pos_idx

    for li in range(stack.n_blocks):
        layer = stack.base.layers[li]
        btype = layer.block_type
        if li >= past_from_layer and btype == "full_attention":
            hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
            attn = layer.mixer
            hs = (*hn.shape[:-1], -1, attn.head_dim)
            K = attn.k_proj(hn).view(hs).transpose(1, 2).detach()
            V = attn.v_proj(hn).view(hs).transpose(1, 2).detach()
            past[li] = {"k": K, "v": V}
            h = stack.block(li, h, ctx)
        elif li >= past_from_layer and btype == "linear_attention":
            res = h
            hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
            mixer = layer.mixer
            dtype = hn.dtype
            attn_mask = ctx["masks"].get("linear_attention")
            hn = nh.apply_mask_to_padding_states(hn, attn_mask)
            projected = mixer.in_proj(hn)
            gate, u_bc, dt = projected.split([mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1)
            u_t = u_bc.transpose(1, 2)  # [B, conv_dim, T]
            k_prev = mixer.conv_kernel_size - 1
            u_pad = F.pad(u_t, (k_prev, 0))
            cols = pos_idx[:, None] + torch.arange(k_prev, device=dev)[None, :]  # [M, k_prev]
            conv_prev = u_pad[win_idx[:, None], :, cols].transpose(1, 2).contiguous().detach()  # [M, conv_dim, k_prev]

            conv_out = nh.causal_conv1d_fn(
                u_t, mixer.conv1d.weight.squeeze(1), mixer.conv1d.bias, activation=mixer.activation
            )
            conv_out = nh.apply_mask_to_padding_states(conv_out.transpose(1, 2), attn_mask)
            x_ssm, B_ssm, C_ssm = conv_out.split(
                [mixer.intermediate_size, mixer.n_groups * mixer.ssm_state_size, mixer.n_groups * mixer.ssm_state_size],
                dim=-1,
            )
            A = -torch.exp(mixer.A_log.float())
            x_v = x_ssm.view(len(rows_b), T, mixer.num_heads, mixer.head_dim)
            B_v = B_ssm.view(len(rows_b), T, mixer.n_groups, mixer.ssm_state_size)
            C_v = C_ssm.view(len(rows_b), T, mixer.n_groups, mixer.ssm_state_size)
            ssm_prev = _mamba_ssm_prev(
                x_v, dt, A, B_v, mixer.dt_bias, mixer.time_step_limit, mixer.chunk_size, win_idx, pos_idx
            ).detach()
            past[li] = {"conv_prev": conv_prev, "ssm_prev": ssm_prev}
            scan_out = nh.mamba2_chunk_scan(
                x_v, dt, A, B_v, C_v,
                chunk_size=mixer.chunk_size, D=mixer.D, z=None, return_final_states=False,
                dt_bias=mixer.dt_bias, dt_softplus=True, dt_limit=mixer.time_step_limit,
            ).reshape(len(rows_b), T, -1)
            scan_out = mixer.norm(scan_out, gate)
            h = res + mixer.out_proj(scan_out.to(dtype))
        else:
            h = stack.block(li, h, ctx)
        if li in target_set:
            x_clean[li] = h[win_idx, pos_idx].detach()
    return x_clean, past, h[win_idx, pos_idx].detach(), win_idx, pos_idx


def _step_attn_1tok(
    layer, h: torch.Tensor, K_clean: torch.Tensor, V_clean: torch.Tensor,
    win_idx: torch.Tensor, pos_idx: torch.Tensor,
) -> torch.Tensor:
    """Exact 1-token Nemotron-H attention step at ``(win_idx[m], pos_idx[m])`` attending to clean
    detached past keys/values ``s < pos_idx[m]`` plus the live perturbed token at ``pos_idx[m]``.
    ``h`` has shape ``[C, M, D]`` (``C`` independent conditions sharing the clean past)."""
    C, M, _ = h.shape
    hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
    attn = layer.mixer
    q = attn.q_proj(hn).view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)         # [M, H_q, C, d_h]
    k_cur = attn.k_proj(hn).view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)     # [M, H_kv, C, d_h]
    v_cur = attn.v_proj(hn).view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)     # [M, H_kv, C, d_h]
    n_rep = attn.num_key_value_groups
    K_past = nh.repeat_kv(K_clean[win_idx], n_rep)                                # [M, H_q, T, d_h]
    V_past = nh.repeat_kv(V_clean[win_idx], n_rep)                                # [M, H_q, T, d_h]
    k_cur_r = nh.repeat_kv(k_cur, n_rep)                                          # [M, H_q, C, d_h]
    v_cur_r = nh.repeat_kv(v_cur, n_rep)                                          # [M, H_q, C, d_h]
    T = K_clean.shape[2]
    past_mask = torch.arange(T, device=h.device)[None, :] < pos_idx[:, None]      # [M, T]
    scores_past = torch.matmul(q, K_past.transpose(-2, -1)) * attn.scaling        # [M, H_q, C, T]
    scores_past = scores_past.masked_fill(~past_mask[:, None, None, :], float("-inf"))
    score_self = (q * k_cur_r).sum(dim=-1, keepdim=True) * attn.scaling           # [M, H_q, C, 1]
    scores = torch.cat([scores_past, score_self], dim=-1)                         # [M, H_q, C, T+1]
    weights = F.softmax(scores, dim=-1, dtype=torch.float64 if q.dtype == torch.float64 else torch.float32).to(q.dtype)
    out = torch.matmul(weights[..., :T], V_past) + weights[..., T:] * v_cur_r     # [M, H_q, C, d_h]
    out = out.permute(2, 0, 1, 3).contiguous().reshape(C, M, -1)                  # [C, M, H_q*d_h]
    return h + attn.o_proj(out)


def _step_mamba_1tok(
    layer, h: torch.Tensor, conv_prev: torch.Tensor, ssm_prev: torch.Tensor,
) -> torch.Tensor:
    """Exact out-of-place 1-token Nemotron-H Mamba2 step using detached ``(conv_prev, ssm_prev)``.
    ``h`` has shape ``[C, M, D]`` (``C`` independent conditions sharing ``conv_prev, ssm_prev`` with
    zero ``[C, M, H, P, N]`` state materialization via ``(dA * ssm_prev + x_dt @ B^T) @ C =
    dA * (ssm_prev @ C) + x_dt * (B . C)``)."""
    C, M, _ = h.shape
    hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
    mixer = layer.mixer
    dtype = hn.dtype
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    projected = mixer.in_proj(hn)                                                 # [C, M, ...]
    gate, u_bc, dt = projected.split([mixer.intermediate_size, mixer.conv_dim, mixer.num_heads], dim=-1)
    w_conv = mixer.conv1d.weight.squeeze(1)                                       # [conv_dim, K_conv]
    conv_past = (conv_prev.to(w_conv.dtype) * w_conv[None, :, :-1]).sum(dim=-1)   # [M, conv_dim]
    conv_out = conv_past[None, :, :] + u_bc.to(w_conv.dtype) * w_conv[None, None, :, -1]
    if mixer.conv1d.bias is not None:
        conv_out = conv_out + mixer.conv1d.bias
    conv_out = ACT2FN[mixer.activation](conv_out).to(dtype)                       # [C, M, conv_dim]
    x_cur, B_cur, C_cur = conv_out.split(
        [mixer.intermediate_size, mixer.n_groups * mixer.ssm_state_size, mixer.n_groups * mixer.ssm_state_size],
        dim=-1,
    )
    dt_s = dt + mixer.dt_bias.to(dt.dtype)                                        # [C, M, H]
    dt_s = torch.clamp(F.softplus(dt_s), min=mixer.time_step_limit[0], max=mixer.time_step_limit[1]).to(work_dtype)
    A = -torch.exp(mixer.A_log.to(work_dtype))                                    # [H]
    dA = torch.exp(dt_s * A[None, None, :])                                       # [C, M, H]
    x_h = x_cur.view(C, M, mixer.num_heads, mixer.head_dim).to(work_dtype)        # [C, M, H, P]
    n_rep = mixer.num_heads // mixer.n_groups
    B_h = B_cur.view(C, M, mixer.n_groups, mixer.ssm_state_size).to(work_dtype).repeat_interleave(n_rep, dim=2)
    C_h = C_cur.view(C, M, mixer.n_groups, mixer.ssm_state_size).to(work_dtype).repeat_interleave(n_rep, dim=2)
    y_past = torch.matmul(ssm_prev.to(work_dtype), C_h.permute(1, 2, 3, 0)).permute(3, 0, 1, 2)
    bc_dot = (B_h * C_h).sum(dim=-1, keepdim=True)                                # [C, M, H, 1]
    y = dA[..., None] * y_past + (x_h * dt_s[..., None]) * bc_dot                 # [C, M, H, P]
    if mixer.D is not None:
        y = y + x_h * mixer.D.to(work_dtype)[None, None, :, None]
    y = y.reshape(C, M, mixer.intermediate_size)
    scan_out = mixer.norm(y.to(dtype), gate)
    return h + mixer.out_proj(scan_out.to(dtype))


def _step_qwen_block_1tok(
    layer, h: torch.Tensor, past_li: dict,
    win_idx: torch.Tensor, pos_idx: torch.Tensor,
    *, kind: str = "qwen3_moe",
) -> torch.Tensor:
    """Exact 1-token RoPE GQA + MoE block (`qwen3_moe`, `olmoe`, `qwen2_moe`) against detached clean past."""
    C, M, D = h.shape
    hn = layer.input_layernorm(h)
    attn = layer.self_attn
    q_raw = attn.q_proj(hn)
    k_raw = attn.k_proj(hn)
    v_raw = attn.v_proj(hn)
    if kind == "qwen3_moe":
        q = attn.q_norm(q_raw.view(C, M, -1, attn.head_dim)).permute(1, 2, 0, 3)
        k_cur = attn.k_norm(k_raw.view(C, M, -1, attn.head_dim)).permute(1, 2, 0, 3)
    elif kind == "olmoe":
        q_n = attn.q_norm(q_raw)
        k_n = attn.k_norm(k_raw)
        clip = getattr(attn.config, "clip_qkv", None)
        if clip is not None:
            q_n = q_n.clamp(min=-clip, max=clip)
            k_n = k_n.clamp(min=-clip, max=clip)
            v_raw = v_raw.clamp(min=-clip, max=clip)
        q = q_n.view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)
        k_cur = k_n.view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)
    else:  # qwen2_moe (no q/k norm)
        q = q_raw.view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)
        k_cur = k_raw.view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)
    v_cur = v_raw.view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)               # [M, H_kv, C, d_h]
    cos_m = past_li["cos"][:, None, None, :].to(q.dtype)                                    # [M, 1, 1, d_h]
    sin_m = past_li["sin"][:, None, None, :].to(q.dtype)                                    # [M, 1, 1, d_h]
    q = q * cos_m + qm.rotate_half(q) * sin_m
    k_cur = k_cur * cos_m + qm.rotate_half(k_cur) * sin_m

    n_rep = attn.num_key_value_groups
    K_clean, V_clean = past_li["k"], past_li["v"]
    K_past = qm.repeat_kv(K_clean[win_idx], n_rep)                                          # [M, H_q, T, d_h]
    V_past = qm.repeat_kv(V_clean[win_idx], n_rep)                                          # [M, H_q, T, d_h]
    k_cur_r = qm.repeat_kv(k_cur, n_rep)                                                    # [M, H_q, C, d_h]
    v_cur_r = qm.repeat_kv(v_cur, n_rep)                                                    # [M, H_q, C, d_h]
    T = K_clean.shape[2]
    past_mask = torch.arange(T, device=h.device)[None, :] < pos_idx[:, None]                # [M, T]
    scores_past = torch.matmul(q, K_past.transpose(-2, -1)) * attn.scaling                  # [M, H_q, C, T]
    scores_past = scores_past.masked_fill(~past_mask[:, None, None, :], float("-inf"))
    score_self = (q * k_cur_r).sum(dim=-1, keepdim=True) * attn.scaling                     # [M, H_q, C, 1]
    scores = torch.cat([scores_past, score_self], dim=-1)                                   # [M, H_q, C, T+1]
    weights = F.softmax(scores, dim=-1, dtype=torch.float64 if q.dtype == torch.float64 else torch.float32).to(q.dtype)
    out = torch.matmul(weights[..., :T], V_past) + weights[..., T:] * v_cur_r               # [M, H_q, C, d_h]
    out = out.permute(2, 0, 1, 3).contiguous().reshape(C, M, -1)                            # [C, M, H_q*d_h]
    h = h + attn.o_proj(out)

    h2 = layer.post_attention_layernorm(h)
    return h + layer.mlp(h2.reshape(C * M, 1, D)).reshape(C, M, D)


def _step_block_1tok(stack, li: int, h: torch.Tensor, past_li: dict | None,
                     win_idx: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
    """Propagate ``h`` [C, M, D] through layer ``li`` at positions ``(win_idx, pos_idx)``."""
    layer = stack.base.layers[li]
    if stack.kind in ("qwen3_moe", "olmoe", "qwen2_moe"):
        return _step_qwen_block_1tok(layer, h, past_li, win_idx, pos_idx, kind=stack.kind)
    btype = layer.block_type
    if btype == "full_attention":
        return _step_attn_1tok(layer, h, past_li["k"], past_li["v"], win_idx, pos_idx)
    if btype == "linear_attention":
        return _step_mamba_1tok(layer, h, past_li["conv_prev"], past_li["ssm_prev"])
    C, M, D = h.shape
    return layer(h.reshape(C * M, 1, D)).reshape(C, M, D)


def collect_mid_states_and_grads(
    stack,
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    pad: int,
    *,
    batch_windows: int = 8,
    store_dtype: torch.dtype | None = None,
    progress_every: int = 0,
) -> dict:
    """Collect clean mid-layer states ``x_l[t]`` AND exact prefix-honest ``-dCE(t)/dx_l[t]`` at
    every layer ``l`` in ``layers`` simultaneously.

    Strictly causal: every sampled position propagates vertically through ``l+1..N-1`` against its
    own detached past states ``< t``, so no future token or other sampled position can leak into
    either ``x_l[t]`` or ``grad_l[t]``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    layer_set = set(layers)
    xs = {l: [] for l in layers}
    gs = {l: [] for l in layers}
    solo_nats = []
    step_nats = []
    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    done = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        x_clean, past, final_h, win_idx, pos_idx = _clean_pass_with_past(
            stack, rows_b, pos_b, layers, min_l + 1, pad
        )
        with torch.no_grad():
            solo_logits = stack.head(final_h)
            solo_nats.append(F.cross_entropy(solo_logits.double(), tgts_b, reduction="none").cpu())

        # Vectorized 1-token propagation from min_l -> N-1 with autograd on zero deltas at every l in layers
        h = x_clean[min_l].detach().unsqueeze(0)                            # [1, M, D]
        ds = {}
        d0 = torch.zeros_like(h, requires_grad=True)
        ds[min_l] = d0
        h = h + d0
        for li in range(min_l + 1, stack.n_blocks):
            h = _step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
            if li in layer_set:
                dl = torch.zeros_like(h, requires_grad=True)
                ds[li] = dl
                h = h + dl
        logits = stack.head(h[0])
        nats_m = F.cross_entropy(logits.float() if logits.dtype != torch.float64 else logits, tgts_b, reduction="none")
        grads = torch.autograd.grad(nats_m.sum(), [ds[l] for l in layers])
        step_nats.append(nats_m.detach().double().cpu())
        for l, g in zip(layers, grads):
            xc = x_clean[l]
            gn = (-g[0]).detach()
            xs[l].append((xc if store_dtype is None else xc.to(store_dtype)).cpu())
            gs[l].append((gn if store_dtype is None else gn.to(store_dtype)).cpu())
        del past, x_clean, final_h, h, ds, grads, logits
        done += len(chunk)
        if progress_every and (done % progress_every < batch_windows or done == len(nonempty)):
            print(f"  collect {done}/{len(nonempty)} windows", flush=True)
    return {
        "layers": {l: {"x": torch.cat(xs[l]), "grad": torch.cat(gs[l])} for l in layers},
        "solo_nats": torch.cat(solo_nats),
        "step_nats": torch.cat(step_nats),
    }


@torch.no_grad()
def collect_mid_states_only(
    stack,
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    pad: int,
    *,
    batch_windows: int = 16,
    store_dtype: torch.dtype | None = None,
    progress_every: int = 0,
) -> dict:
    """Fast Pass-1-only (``no_grad``) collection of clean residual states ``x_l[t]`` at any set of
    layers (e.g. ALL 23 MoE layers of Nemotron) plus exact ``solo_nats``. Works on any ``HFStack``
    with zero past-state or autograd overhead."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    layer_set = set(layers)
    xs = {l: [] for l in layers}
    solo_nats = []
    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    done = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        T = max(len(r) for r in rows_b)
        x_ids = torch.full((len(rows_b), T), pad, dtype=torch.long, device=dev)
        valid = torch.zeros((len(rows_b), T), dtype=torch.bool, device=dev)
        for i, r in enumerate(rows_b):
            x_ids[i, :len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
            valid[i, :len(r)] = True
        win_idx = torch.tensor([i for i, ps in enumerate(pos_b) for _ in ps], dtype=torch.long, device=dev)
        pos_idx = torch.tensor([t for ps in pos_b for t in ps], dtype=torch.long, device=dev)

        h, ctx = stack.start(x_ids, valid)
        for li in range(stack.n_blocks):
            h = stack.block(li, h, ctx)
            if li in layer_set:
                xc = h[win_idx, pos_idx].detach()
                xs[li].append((xc if store_dtype is None else xc.to(store_dtype)).cpu())
        solo_logits = stack.head(h[win_idx, pos_idx])
        solo_nats.append(F.cross_entropy(solo_logits.double(), tgts_b, reduction="none").cpu())
        del h, ctx, x_ids, valid, solo_logits
        done += len(chunk)
        if progress_every and (done % progress_every < batch_windows or done == len(nonempty)):
            print(f"  collect_states {done}/{len(nonempty)} windows", flush=True)
    return {
        "layers": {l: {"x": torch.cat(xs[l])} for l in layers},
        "solo_nats": torch.cat(solo_nats),
    }


@torch.no_grad()
def eval_mid_injections(
    stack,
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layer: int,
    deltas_by_cond: dict[str, torch.Tensor],
    pad: int,
    *,
    batch_windows: int = 4,
    cond_batch: int = 8,
) -> dict[str, torch.Tensor]:
    """Propagate mid-layer additive perturbations ``x_layer[t] += delta`` through frozen upper layers
    ``layer+1..N-1`` for every condition in ``deltas_by_cond`` (plus ``"base"`` = zero delta).

    Each batch runs layers ``0..layer`` and captures detached upper-layer past states ONCE, then
    propagates chunks of ``cond_batch`` conditions simultaneously as ``[C_b, M, D]`` sharing the
    same clean past states with zero state duplication."""
    dev = next(stack.lm.parameters()).device
    names = ["base"] + [k for k in deltas_by_cond if k != "base"]
    out_nats = {k: [] for k in names}
    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    offset = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        M = len(tgts_b)
        x_clean, past, _, win_idx, pos_idx = _clean_pass_with_past(
            stack, rows_b, pos_b, [layer], layer + 1, pad
        )
        base_h = x_clean[layer]  # [M, D]
        for cs in range(0, len(names), cond_batch):
            c_names = names[cs:cs + cond_batch]
            C_b = len(c_names)
            d_stack = torch.zeros(C_b, M, base_h.shape[-1], device=dev, dtype=base_h.dtype)
            for ci, name in enumerate(c_names):
                if name != "base":
                    d_stack[ci] = deltas_by_cond[name][offset:offset + M].to(device=dev, dtype=base_h.dtype)
            h = base_h.unsqueeze(0) + d_stack                               # [C_b, M, D]
            for li in range(layer + 1, stack.n_blocks):
                h = _step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
            # Score head one condition at a time to avoid materializing [C_b, M, V] logits
            for ci, name in enumerate(c_names):
                logits = stack.head(h[ci]).double()
                out_nats[name].append(F.cross_entropy(logits, tgts_b, reduction="none").cpu())
            del h, d_stack
        del past, x_clean, base_h
        offset += M
    return {k: torch.cat(v) for k, v in out_nats.items()}


@torch.no_grad()
def eval_mid_multi_injections(
    stack,
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    deltas_by_cond: dict[str, dict[int, torch.Tensor]],
    pad: int,
    *,
    batch_windows: int = 4,
    cond_batch: int = 8,
) -> dict[str, torch.Tensor]:
    """Propagate simultaneous multi-layer additive perturbations ``x_l[t] += delta_l`` (for all
    ``l`` present in ``deltas_by_cond[name]``) through frozen upper layers ``min(layers)+1..N-1``
    using detached clean past states ``< t``. Always includes ``"base"`` (all-zero deltas)."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    layer_set = set(layers)
    names = ["base"] + [k for k in deltas_by_cond if k != "base"]
    out_nats = {k: [] for k in names}
    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    offset = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        M = len(tgts_b)
        x_clean, past, _, win_idx, pos_idx = _clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]  # [M, D]
        for cs in range(0, len(names), cond_batch):
            c_names = names[cs:cs + cond_batch]
            C_b = len(c_names)
            def _layer_delta(ell: int) -> torch.Tensor | None:
                has_any = any(name != "base" and ell in deltas_by_cond[name] for name in c_names)
                if not has_any:
                    return None
                ds = torch.zeros(C_b, M, base_h.shape[-1], device=dev, dtype=base_h.dtype)
                for ci, name in enumerate(c_names):
                    if name != "base" and ell in deltas_by_cond[name]:
                        ds[ci] = deltas_by_cond[name][ell][offset:offset + M].to(device=dev, dtype=base_h.dtype)
                return ds
            d0 = _layer_delta(min_l)
            h = base_h.unsqueeze(0).expand(C_b, -1, -1) if d0 is None else (base_h.unsqueeze(0) + d0)
            for li in range(min_l + 1, stack.n_blocks):
                h = _step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
                if li in layer_set:
                    dl = _layer_delta(li)
                    if dl is not None:
                        h = h + dl
            for ci, name in enumerate(c_names):
                logits = stack.head(h[ci]).double()
                out_nats[name].append(F.cross_entropy(logits, tgts_b, reduction="none").cpu())
            del h
        del past, x_clean, base_h
        offset += M
    return {k: torch.cat(v) for k, v in out_nats.items()}


@torch.no_grad()
def collect_donor_multi(
    stack,
    rows: Sequence[list[int]],
    layers: Sequence[int],
    pad: int,
    *,
    batch: int = 24,
    store_dtype: torch.dtype | None = None,
    progress_every: int = 0,
    capture_pre_moe_layers: Sequence[int] = (),
) -> dict:
    """Run donor ``stack`` on length-sorted prefix token lists ``rows``, capturing at the final
    token of every prefix (strictly prefix-honest):
    - for every ``l`` in ``layers`` (must be MoE blocks):
      - ``moe_sum``: exact router-weighted routed-only MoE output ``sum_k w_k * E_k(x)`` (rule 8);
      - ``slots_mean``: unweighted mean of the ``k`` routed expert outputs;
      - ``idx``: active expert IDs ``[N, k]`` (int16);
      - ``cum_moe_sum``: running sum of routed-only MoE outputs across all MoE layers ``0..l``
        (100% routed-only MoE outputs: zero attention, zero embeddings, zero shared expert);
      - ``resid``: full post-block residual stream after block ``l``;
      - ``pre_moe_in`` (optional, for ``l in capture_pre_moe_layers``): normalized pre-MoE input ``inp[0]``;
    - ``resid_norm``: final post-norm residual stream (``stack.final_norm(h_last)``)."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    pre_moe_set = set(capture_pre_moe_layers)
    for l in layers:
        if l not in stack.moe:
            raise ValueError(f"donor layer {l} is not a RecordingMoE block")
    for l in pre_moe_set:
        if l not in stack.moe or l not in set(layers):
            raise ValueError(f"capture_pre_moe_layers entry {l} must be in layers and stack.moe")
    layer_set = set(layers)
    n = len(rows)
    order = sorted(range(n), key=lambda i: len(rows[i]))
    out_dtype = store_dtype or next(stack.lm.parameters()).dtype
    per_l = {
        l: {
            "moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "slots_mean": torch.empty(n, stack.d_model, dtype=out_dtype),
            "cum_moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "resid": torch.empty(n, stack.d_model, dtype=out_dtype),
            "idx": torch.empty(n, stack.top_k, dtype=torch.int16),
        } | ({"pre_moe_in": torch.empty(n, stack.d_model, dtype=out_dtype)} if l in pre_moe_set else {})
        for l in layers
    }
    resid_norm = torch.empty(n, stack.d_model, dtype=out_dtype)

    # Register lightweight hooks on ALL MoE blocks to capture exact routed-only MoE output at last pos
    cur_ar = cur_last = None
    last_moe_out: dict[int, torch.Tensor] = {}
    last_pre_moe: dict[int, torch.Tensor] = {}
    hooks = []
    for li, moe in stack.moe.items():
        def _mk_hook(layer_i, moe_mod):
            def _hk(_mod, inp, out):
                routed = out[cur_ar, cur_last]
                sh = moe_mod.shared_out(inp[0][cur_ar, cur_last])
                if sh is not None:
                    routed = routed - sh
                last_moe_out[layer_i] = routed.detach()
                if layer_i in pre_moe_set:
                    last_pre_moe[layer_i] = inp[0][cur_ar, cur_last].detach()
            return _hk
        hooks.append(moe.register_forward_hook(_mk_hook(li, moe)))

    done = 0
    try:
        for s in range(0, n, batch):
            ix = order[s:s + batch]
            rb = [rows[i] for i in ix]
            T = max(len(r) for r in rb)
            x = torch.full((len(rb), T), pad, dtype=torch.long, device=dev)
            valid = torch.zeros((len(rb), T), dtype=torch.bool, device=dev)
            last_list = []
            for j, r in enumerate(rb):
                x[j, :len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
                valid[j, :len(r)] = True
                last_list.append(len(r) - 1)
            cur_ar = torch.arange(len(rb), device=dev)
            cur_last = torch.tensor(last_list, dtype=torch.long, device=dev)
            idx_t = torch.tensor(ix, dtype=torch.long)

            h, ctx = stack.start(x, valid)
            cum_moe = torch.zeros(len(rb), stack.d_model, dtype=torch.float32, device=dev)
            for li in range(stack.n_blocks):
                moe = stack.moe.get(li)
                want_slots = li in layer_set
                if want_slots:
                    moe.record = True
                try:
                    h = stack.block(li, h, ctx)
                finally:
                    if want_slots:
                        moe.record = False
                if li in last_moe_out:
                    routed_l = last_moe_out.pop(li)
                    cum_moe = cum_moe + routed_l.float()
                if want_slots:
                    sl_mean = moe.last_slots[cur_ar, cur_last].float().mean(dim=1)
                    sl_idx = moe.last_idx[cur_ar, cur_last].to(torch.int16)
                    moe.last_slots = moe.last_idx = None
                    per_l[li]["moe_sum"][idx_t] = routed_l.to(out_dtype).cpu()
                    per_l[li]["slots_mean"][idx_t] = sl_mean.to(out_dtype).cpu()
                    per_l[li]["cum_moe_sum"][idx_t] = cum_moe.to(out_dtype).cpu()
                    per_l[li]["resid"][idx_t] = h[cur_ar, cur_last].to(out_dtype).cpu()
                    per_l[li]["idx"][idx_t] = sl_idx.cpu()
                    if li in pre_moe_set:
                        per_l[li]["pre_moe_in"][idx_t] = last_pre_moe.pop(li).to(out_dtype).cpu()
            resid_norm[idx_t] = stack.final_norm(h[cur_ar, cur_last]).to(out_dtype).cpu()
            done += len(rb)
            if progress_every and (done % progress_every < batch or done == n):
                print(f"  donor_multi {done}/{n} prefixes", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
        for moe in stack.moe.values():
            moe.record = False
            moe.last_slots = moe.last_idx = None
    return {"layers": per_l, "resid_norm": resid_norm, "n_experts": stack.n_experts, "d": stack.d_model}


@torch.no_grad()
def collect_donor_multi_windowed(
    stack,
    full_rows: Sequence[list[int]],
    win_of_sample: Sequence[int],
    sample_prefixes: Sequence[list[int]],
    layers: Sequence[int],
    pad: int,
    *,
    win_batch: int = 16,
    prefix_batch: int = 24,
    store_dtype: torch.dtype | None = None,
    progress_every: int = 0,
    capture_pre_moe_layers: Sequence[int] = (),
) -> dict:
    """Exact prefix-honest multi-depth donor collection exploiting exact-prefix sharing:
    samples whose causal prefix ``pre_i`` is an exact prefix of ``full_rows[win_of_sample[i]]``
    are extracted in ONE causal full-window pass per window; only samples whose open pre-token
    diverges from the full window (``~12%`` on ``zh``) are run as standalone prefixes via
    ``collect_donor_multi``. Mathematically identical to running every prefix standalone."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    pre_moe_set = set(capture_pre_moe_layers)
    for l in layers:
        if l not in stack.moe:
            raise ValueError(f"donor layer {l} is not a RecordingMoE block")
    for l in pre_moe_set:
        if l not in stack.moe or l not in set(layers):
            raise ValueError(f"capture_pre_moe_layers entry {l} must be in layers and stack.moe")
    layer_set = set(layers)
    n = len(sample_prefixes)
    out_dtype = store_dtype or next(stack.lm.parameters()).dtype
    per_l = {
        l: {
            "moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "slots_mean": torch.empty(n, stack.d_model, dtype=out_dtype),
            "cum_moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "resid": torch.empty(n, stack.d_model, dtype=out_dtype),
            "idx": torch.empty(n, stack.top_k, dtype=torch.int16),
        } | ({"pre_moe_in": torch.empty(n, stack.d_model, dtype=out_dtype)} if l in pre_moe_set else {})
        for l in layers
    }
    resid_norm = torch.empty(n, stack.d_model, dtype=out_dtype)

    by_win: dict[int, list[tuple[int, int]]] = {}
    tail_idx: list[int] = []
    for i, (w, pre) in enumerate(zip(win_of_sample, sample_prefixes, strict=True)):
        full = full_rows[w]
        if len(pre) <= len(full) and full[:len(pre)] == pre:
            by_win.setdefault(w, []).append((i, len(pre) - 1))
        else:
            tail_idx.append(i)

    # 1) Exact-prefix samples: ONE causal pass per window
    win_ids = sorted(by_win.keys(), key=lambda w: len(full_rows[w]))
    cur_b = cur_t = None
    last_moe_out: dict[int, torch.Tensor] = {}
    last_pre_moe: dict[int, torch.Tensor] = {}
    hooks = []
    for li, moe in stack.moe.items():
        def _mk_hook(layer_i, moe_mod):
            def _hk(_mod, inp, out):
                routed = out[cur_b, cur_t]
                sh = moe_mod.shared_out(inp[0][cur_b, cur_t])
                if sh is not None:
                    routed = routed - sh
                last_moe_out[layer_i] = routed.detach()
                if layer_i in pre_moe_set:
                    last_pre_moe[layer_i] = inp[0][cur_b, cur_t].detach()
            return _hk
        hooks.append(moe.register_forward_hook(_mk_hook(li, moe)))

    done_w = 0
    try:
        for s in range(0, len(win_ids), win_batch):
            wb = win_ids[s:s + win_batch]
            rb = [full_rows[w] for w in wb]
            T = max(len(r) for r in rb)
            x = torch.full((len(rb), T), pad, dtype=torch.long, device=dev)
            valid = torch.zeros((len(rb), T), dtype=torch.bool, device=dev)
            b_list, t_list, out_i_list = [], [], []
            for j, (w, r) in enumerate(zip(wb, rb)):
                x[j, :len(r)] = torch.tensor(r, dtype=torch.long, device=dev)
                valid[j, :len(r)] = True
                for si, pos in by_win[w]:
                    b_list.append(j)
                    t_list.append(pos)
                    out_i_list.append(si)
            cur_b = torch.tensor(b_list, dtype=torch.long, device=dev)
            cur_t = torch.tensor(t_list, dtype=torch.long, device=dev)
            out_i = torch.tensor(out_i_list, dtype=torch.long)

            h, ctx = stack.start(x, valid)
            cum_moe = torch.zeros(len(out_i_list), stack.d_model, dtype=torch.float32, device=dev)
            for li in range(stack.n_blocks):
                moe = stack.moe.get(li)
                want_slots = li in layer_set
                if want_slots:
                    moe.record = True
                try:
                    h = stack.block(li, h, ctx)
                finally:
                    if want_slots:
                        moe.record = False
                if li in last_moe_out:
                    routed_l = last_moe_out.pop(li)
                    cum_moe = cum_moe + routed_l.float()
                if want_slots:
                    sl_mean = moe.last_slots[cur_b, cur_t].float().mean(dim=1)
                    sl_idx = moe.last_idx[cur_b, cur_t].to(torch.int16)
                    moe.last_slots = moe.last_idx = None
                    per_l[li]["moe_sum"][out_i] = routed_l.to(out_dtype).cpu()
                    per_l[li]["slots_mean"][out_i] = sl_mean.to(out_dtype).cpu()
                    per_l[li]["cum_moe_sum"][out_i] = cum_moe.to(out_dtype).cpu()
                    per_l[li]["resid"][out_i] = h[cur_b, cur_t].to(out_dtype).cpu()
                    per_l[li]["idx"][out_i] = sl_idx.cpu()
                    if li in pre_moe_set:
                        per_l[li]["pre_moe_in"][out_i] = last_pre_moe.pop(li).to(out_dtype).cpu()
            resid_norm[out_i] = stack.final_norm(h[cur_b, cur_t]).to(out_dtype).cpu()
            done_w += len(wb)
            if progress_every and (done_w % progress_every < win_batch or done_w == len(win_ids)):
                print(f"  donor_windowed {done_w}/{len(win_ids)} windows", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
        for moe in stack.moe.values():
            moe.record = False
            moe.last_slots = moe.last_idx = None

    # 2) Divergent open-pre-token samples (~12% on zh): run exact standalone prefixes
    if tail_idx:
        if progress_every:
            print(f"  donor_windowed tail prefixes: {len(tail_idx)}/{n} ({len(tail_idx)/max(1,n):.1%})", flush=True)
        tail_res = collect_donor_multi(
            stack, [sample_prefixes[i] for i in tail_idx], layers, pad,
            batch=prefix_batch, store_dtype=out_dtype,
            progress_every=progress_every * 10 if progress_every else 0,
            capture_pre_moe_layers=capture_pre_moe_layers,
        )
        ti = torch.tensor(tail_idx, dtype=torch.long)
        resid_norm[ti] = tail_res["resid_norm"]
        for l in layers:
            for k in per_l[l]:
                per_l[l][k][ti] = tail_res["layers"][l][k]

    return {"layers": per_l, "resid_norm": resid_norm, "n_experts": stack.n_experts, "d": stack.d_model,
            "n_tail": len(tail_idx), "n_total": n}


def slot_features(slots: torch.Tensor, idx: torch.Tensor, n_experts: int, *, with_ids: bool = False) -> torch.Tensor:
    """Build donor feature vectors from routed-only MoE slots ``[N, k, d]`` and expert IDs ``[N, k]``."""
    mean_s = slots.float().mean(dim=1)
    if not with_ids:
        return mean_s
    oh = torch.zeros(slots.shape[0], n_experts, dtype=torch.float32, device=slots.device)
    oh.scatter_(1, idx.clamp(0, n_experts - 1), 1.0)
    return torch.cat([mean_s, oh], dim=-1)


def fit_mid_ridge(
    h_tr: torch.Tensor, y_tr: torch.Tensor, h_va: torch.Tensor, y_va: torch.Tensor, *,
    lambdas: Sequence[float] = (100.0, 500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0, 100000.0),
) -> tuple[dict, dict]:
    """Closed-form standardized WP4 ridge regression ``h -> y`` (where ``y`` is either the reader's
    layer-l residual ``x_l`` or single-position CE ascent gradient ``-dCE/dx_l``). Selects ``lambda``
    by lowest validation MSE."""
    dev = y_tr.device
    mu_h = h_tr.mean(0, keepdim=True)
    sd_h = h_tr.std(0, keepdim=True)
    sd_h = torch.where(sd_h > 1e-5, sd_h, torch.ones_like(sd_h))
    A = ((h_tr - mu_h) / sd_h).double()
    Av = ((h_va - mu_h) / sd_h).double()
    mu_y = y_tr.mean(0, keepdim=True)
    B = (y_tr - mu_y).double()
    AtA, AtB = A.T @ A, A.T @ B
    eye = torch.eye(A.shape[1], dtype=torch.float64, device=dev)
    best_lam, best_mse, best_W = lambdas[0], float("inf"), None
    for lam in lambdas:
        W = torch.linalg.solve(AtA + lam * eye, AtB).float()
        pv = Av.float() @ W + mu_y
        mse = float((pv - y_va).pow(2).mean())
        if mse < best_mse:
            best_lam, best_mse, best_W = lam, mse, W
    pv = Av.float() @ best_W + mu_y
    denom = float((y_va - mu_y).pow(2).sum())
    r2 = 1.0 - float((pv - y_va).pow(2).sum()) / max(denom, 1e-30)
    cos = float(F.cosine_similarity(pv, y_va, dim=-1).mean())
    model = {"mu_h": mu_h, "sd_h": sd_h, "W": best_W, "mu_y": mu_y}
    stats = {"lambda": best_lam, "val_mse": best_mse, "val_r2": r2, "val_cos": cos,
             "pred_norm": float(pv.norm(dim=-1).mean()), "target_norm": float(y_va.norm(dim=-1).mean())}
    return model, stats


def predict_mid_ridge(model: dict, h: torch.Tensor) -> torch.Tensor:
    return ((h - model["mu_h"]) / model["sd_h"]) @ model["W"] + model["mu_y"]


def fold_mid_ridge(model: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold standardized ridge ``((h - mu_h) / sd_h) @ W + mu_y`` into a single affine map
    ``h @ W_eff + b_eff`` in float64, returning float32 ``(W_eff [D_in, D_out], b_eff [D_out])``."""
    mu_h = model["mu_h"].double()
    sd_h = model["sd_h"].double()
    W = model["W"].double()
    mu_y = model["mu_y"].double()
    W_eff = W / sd_h.T
    b_eff = mu_y[0] - (mu_h[0] / sd_h[0]) @ W
    return W_eff.float(), b_eff.float()


@torch.no_grad()
def fit_mid_ridge_multi(
    h_tr: torch.Tensor,
    y_tr_by_l: dict[int, torch.Tensor],
    h_va: torch.Tensor,
    y_va_by_l: dict[int, torch.Tensor],
    *,
    lambdas: Sequence[float] = (500.0, 2000.0, 5000.0, 10000.0, 25000.0, 50000.0),
) -> tuple[dict[int, tuple[torch.Tensor, torch.Tensor]], dict[int, dict]]:
    """Eigendecomposition-accelerated exact WP4 ridge regression from ONE donor matrix ``h`` onto
    ALL target layers ``y_by_l`` simultaneously (selecting each layer's optimal ``lambda`` by
    lowest validation MSE). Mathematically identical to calling ``fit_mid_ridge`` per layer while
    factorizing ``A^T A`` only once.

    Returns ``(affine_by_l, stats_by_l)`` where ``affine_by_l[l] = (W_eff, b_eff)``."""
    dev = h_tr.device
    mu_h = h_tr.mean(0, keepdim=True)
    sd_h = h_tr.std(0, keepdim=True)
    sd_h = torch.where(sd_h > 1e-5, sd_h, torch.ones_like(sd_h))
    A = ((h_tr - mu_h) / sd_h).double()
    Av = ((h_va - mu_h) / sd_h).double()
    AtA = A.T @ A
    evals, Q = torch.linalg.eigh(AtA)
    evals = evals.clamp_min(0.0)
    AvQ = (Av @ Q).float()
    Qt = Q.T
    mu_h_d = mu_h.double()
    sd_h_d = sd_h.double()

    affine_by_l: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    stats_by_l: dict[int, dict] = {}
    for l, y_tr_cpu in y_tr_by_l.items():
        y_tr = y_tr_cpu.to(device=dev, dtype=torch.float32)
        y_va = y_va_by_l[l].to(device=dev, dtype=torch.float32)
        mu_y = y_tr.mean(0, keepdim=True)
        B = (y_tr - mu_y).double()
        QtAtB = Qt @ (A.T @ B)  # [D_in, D_out] float64

        best_lam, best_mse, best_pv = lambdas[0], float("inf"), None
        for lam in lambdas:
            inv = (1.0 / (evals + float(lam)))[:, None]
            pv = AvQ @ (inv * QtAtB).float() + mu_y
            mse = float((pv - y_va).pow(2).mean())
            if mse < best_mse:
                best_lam, best_mse, best_pv = float(lam), mse, pv
        W_d = Q @ ((1.0 / (evals + best_lam))[:, None] * QtAtB)  # [D_in, D_out] float64
        W_eff = (W_d / sd_h_d.T).float()
        b_eff = (mu_y.double()[0] - (mu_h_d[0] / sd_h_d[0]) @ W_d).float()
        denom = float((y_va - mu_y).pow(2).sum())
        r2 = 1.0 - float((best_pv - y_va).pow(2).sum()) / max(denom, 1e-30)
        cos = float(F.cosine_similarity(best_pv, y_va, dim=-1).mean())
        affine_by_l[l] = (W_eff.cpu(), b_eff.cpu())
        stats_by_l[l] = {
            "lambda": best_lam,
            "val_mse": best_mse,
            "val_r2": r2,
            "val_cos": cos,
            "pred_norm": float(best_pv.norm(dim=-1).mean()),
            "target_norm": float(y_va.norm(dim=-1).mean()),
        }
    return affine_by_l, stats_by_l
