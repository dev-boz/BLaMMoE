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
    if stack.kind != "nemotron_h":
        raise NotImplementedError(f"midprobe currently supports nemotron_h stacks, got {stack.kind!r}")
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
    weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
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


def _step_block_1tok(stack, li: int, h: torch.Tensor, past_li: dict | None,
                     win_idx: torch.Tensor, pos_idx: torch.Tensor) -> torch.Tensor:
    """Propagate ``h`` [C, M, D] through layer ``li`` at positions ``(win_idx, pos_idx)``."""
    layer = stack.base.layers[li]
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
