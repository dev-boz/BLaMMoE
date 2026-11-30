"""Per-expert additive write-to-write routing & causal attribution at 30B scale.

Addresses the owner's core goal ("the translator is also trained to choose which experts to use")
and the Claude Opus 5.5 + Codex GPT architectural recommendations:
1. Captures individual active routed expert outputs ``slots [N, k, D_d]``, native normalized
   router weights ``top_w [N, k]``, and expert IDs ``idx [N, k]`` at target donor layers, plus
   exact residual decomposition ``resid = embed + cum_attn + cum_moe`` (enabling the ``cum_attn``
   vs ``cum_moe`` control).
2. Fits ONE shared write-to-write WP4 linear map ``T_{l,d}: Qwen moe_sum_d -> Nemotron routed
   MoE write m_l`` per ``(reader_layer l, donor_layer d)`` pair. Because ``T_{l,d}`` is linear,
   setting candidate weights ``a_{d,k} = w_{d,k}`` reproduces additive ``moe_single`` identically.
3. ``AdditiveExpertLayerRouter`` scores all ``C = len(donor_layers) * k`` individual active
   partner experts per token via native log-weight, bilinear content match, learned per-expert ID
   bias ``b[d, eid]``, and layer bias ``u[d]``, with optional discrete ``sparse_top_r`` selection
   and additive gated injection ``x_l' = x_l + g_l * sum_c a_c * T(s_c)``.
4. Built-in causal interventions for airtight attribution: ``native`` vs ``uniform`` vs
   ``learned`` (dense & sparse), ``shuffle_ids``, ``shuffle_weights``, ``hide_top_k`` vs
   ``hide_bottom_k`` per token, and ``hide_global_eids`` for 128-expert leave-one-out ΔCE.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.pilot import midprobe


@torch.no_grad()
def collect_reader_writes_and_states(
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
    """Fast Pass-1-only capture of BOTH clean post-block residual ``x[l]`` AND routed-only MoE
    write ``moe_write[l]`` (excluding shared expert per CLAUDE.md rule 8) at MoE layers ``layers``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    for l in layers:
        if l not in stack.moe:
            raise ValueError(f"reader layer {l} is not a RecordingMoE block")
    layer_set = set(layers)
    xs = {l: [] for l in layers}
    ms = {l: [] for l in layers}
    solo_nats = []

    cur_w = cur_p = None
    captured_m: dict[int, torch.Tensor] = {}
    hooks = []
    for li in layers:
        moe = stack.moe[li]
        def _mk(layer_i, moe_mod):
            def _hk(_mod, inp, out):
                routed = out[cur_w, cur_p]
                if moe_mod.shared is not None:
                    routed = routed - moe_mod.shared(inp[0][cur_w, cur_p])
                captured_m[layer_i] = routed.detach()
            return _hk
        hooks.append(moe.register_forward_hook(_mk(li, moe)))

    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    done = 0
    try:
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
            cur_w = torch.tensor([i for i, ps in enumerate(pos_b) for _ in ps], dtype=torch.long, device=dev)
            cur_p = torch.tensor([t for ps in pos_b for t in ps], dtype=torch.long, device=dev)

            h, ctx = stack.start(x_ids, valid)
            for li in range(stack.n_blocks):
                h = stack.block(li, h, ctx)
                if li in layer_set:
                    xc = h[cur_w, cur_p].detach()
                    mc = captured_m.pop(li)
                    xs[li].append((xc if store_dtype is None else xc.to(store_dtype)).cpu())
                    ms[li].append((mc if store_dtype is None else mc.to(store_dtype)).cpu())
            solo_logits = stack.head(h[cur_w, cur_p])
            solo_nats.append(F.cross_entropy(solo_logits.double(), tgts_b, reduction="none").cpu())
            del h, ctx, x_ids, valid, solo_logits
            done += len(chunk)
            if progress_every and (done % progress_every < batch_windows or done == len(nonempty)):
                print(f"  reader_writes {done}/{len(nonempty)} windows", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
    return {
        "layers": {l: {"x": torch.cat(xs[l]), "moe_write": torch.cat(ms[l])} for l in layers},
        "solo_nats": torch.cat(solo_nats),
    }


@torch.no_grad()
def _native_router_weights(moe, pre_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact native normalized top-k router weights and indices for ``RecordingMoE``
    on ``pre_in`` [M, D] (returns ``weights [M, k] fp32, idx [M, k] long``)."""
    if moe.kind == "qwen3_moe":
        _, w, idx = moe.gate(pre_in.to(moe.gate.weight.dtype))
        return w.float(), idx
    _, w, idx = moe.gate(pre_in.unsqueeze(1).to(moe.gate.weight.dtype))
    return w.reshape(-1, moe.top_k).float(), idx.reshape(-1, moe.top_k)


@torch.no_grad()
def collect_donor_slots_and_decomp(
    stack,
    rows: Sequence[list[int]],
    layers: Sequence[int],
    pad: int,
    *,
    batch: int = 24,
    store_dtype: torch.dtype | None = None,
    progress_every: int = 0,
) -> dict:
    """Standalone prefix-honest donor collection capturing per-slot individual routed expert
    outputs ``slots [N, k, D]``, native router weights ``top_w [N, k]``, expert IDs ``idx [N, k]``,
    AND exact residual stream decomposition ``resid = embed + cum_attn + cum_moe`` (for Qwen3-MoE)."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    for l in layers:
        if l not in stack.moe:
            raise ValueError(f"donor layer {l} is not a RecordingMoE block")
    layer_set = set(layers)
    n = len(rows)
    order = sorted(range(n), key=lambda i: len(rows[i]))
    out_dtype = store_dtype or next(stack.lm.parameters()).dtype

    per_l = {
        l: {
            "slots": torch.empty(n, stack.top_k, stack.d_model, dtype=out_dtype),
            "top_w": torch.empty(n, stack.top_k, dtype=torch.float32),
            "idx": torch.empty(n, stack.top_k, dtype=torch.int16),
            "moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "cum_moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "cum_attn_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "resid": torch.empty(n, stack.d_model, dtype=out_dtype),
        }
        for l in layers
    }
    embed_out = torch.empty(n, stack.d_model, dtype=out_dtype)
    resid_norm = torch.empty(n, stack.d_model, dtype=out_dtype)

    cur_ar = cur_last = None
    last_moe_out: dict[int, torch.Tensor] = {}
    last_pre_moe: dict[int, torch.Tensor] = {}
    last_attn_out: dict[int, torch.Tensor] = {}
    hooks = []
    for li, moe in stack.moe.items():
        def _mk_moe(layer_i, moe_mod):
            def _hk(_mod, inp, out):
                routed = out[cur_ar, cur_last]
                if moe_mod.shared is not None:
                    routed = routed - moe_mod.shared(inp[0][cur_ar, cur_last])
                last_moe_out[layer_i] = routed.detach()
                if layer_i in layer_set:
                    last_pre_moe[layer_i] = inp[0][cur_ar, cur_last].detach()
            return _hk
        hooks.append(moe.register_forward_hook(_mk_moe(li, moe)))
    if stack.kind == "qwen3_moe":
        for li in range(stack.n_blocks):
            attn = stack.base.layers[li].self_attn
            def _mk_attn(layer_i):
                def _hk(_mod, _inp, out):
                    ao = out[0] if isinstance(out, tuple) else out
                    last_attn_out[layer_i] = ao[cur_ar, cur_last].detach()
                return _hk
            hooks.append(attn.register_forward_hook(_mk_attn(li)))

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
            embed_out[idx_t] = h[cur_ar, cur_last].to(out_dtype).cpu()
            cum_moe = torch.zeros(len(rb), stack.d_model, dtype=torch.float32, device=dev)
            cum_attn = torch.zeros(len(rb), stack.d_model, dtype=torch.float32, device=dev)
            for li in range(stack.n_blocks):
                moe = stack.moe.get(li)
                want = li in layer_set
                if want:
                    moe.record = True
                try:
                    h = stack.block(li, h, ctx)
                finally:
                    if want:
                        moe.record = False
                if li in last_attn_out:
                    cum_attn = cum_attn + last_attn_out.pop(li).float()
                if li in last_moe_out:
                    routed_l = last_moe_out.pop(li)
                    cum_moe = cum_moe + routed_l.float()
                if want:
                    sl = moe.last_slots[cur_ar, cur_last]
                    sl_idx = moe.last_idx[cur_ar, cur_last].to(torch.int16)
                    moe.last_slots = moe.last_idx = None
                    tw, _ = _native_router_weights(moe, last_pre_moe.pop(li))
                    per_l[li]["slots"][idx_t] = sl.to(out_dtype).cpu()
                    per_l[li]["top_w"][idx_t] = tw.cpu()
                    per_l[li]["idx"][idx_t] = sl_idx.cpu()
                    per_l[li]["moe_sum"][idx_t] = routed_l.to(out_dtype).cpu()
                    per_l[li]["cum_moe_sum"][idx_t] = cum_moe.to(out_dtype).cpu()
                    per_l[li]["cum_attn_sum"][idx_t] = cum_attn.to(out_dtype).cpu()
                    per_l[li]["resid"][idx_t] = h[cur_ar, cur_last].to(out_dtype).cpu()
            resid_norm[idx_t] = stack.final_norm(h[cur_ar, cur_last]).to(out_dtype).cpu()
            done += len(rb)
            if progress_every and (done % progress_every < batch or done == n):
                print(f"  donor_slots {done}/{n} prefixes", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
        for moe in stack.moe.values():
            moe.record = False
            moe.last_slots = moe.last_idx = None
    return {
        "layers": per_l, "embed": embed_out, "resid_norm": resid_norm,
        "n_experts": stack.n_experts, "top_k": stack.top_k, "d": stack.d_model,
    }


@torch.no_grad()
def collect_donor_slots_windowed(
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
) -> dict:
    """Exact prefix-honest windowed collection of individual routed expert slots, native router
    weights, expert IDs, and exact residual decomposition (``embed + cum_attn + cum_moe``)."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    for l in layers:
        if l not in stack.moe:
            raise ValueError(f"donor layer {l} is not a RecordingMoE block")
    layer_set = set(layers)
    n = len(sample_prefixes)
    out_dtype = store_dtype or next(stack.lm.parameters()).dtype
    per_l = {
        l: {
            "slots": torch.empty(n, stack.top_k, stack.d_model, dtype=out_dtype),
            "top_w": torch.empty(n, stack.top_k, dtype=torch.float32),
            "idx": torch.empty(n, stack.top_k, dtype=torch.int16),
            "moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "cum_moe_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "cum_attn_sum": torch.empty(n, stack.d_model, dtype=out_dtype),
            "resid": torch.empty(n, stack.d_model, dtype=out_dtype),
        }
        for l in layers
    }
    embed_out = torch.empty(n, stack.d_model, dtype=out_dtype)
    resid_norm = torch.empty(n, stack.d_model, dtype=out_dtype)

    by_win: dict[int, list[tuple[int, int]]] = {}
    tail_idx: list[int] = []
    for i, (w, pre) in enumerate(zip(win_of_sample, sample_prefixes, strict=True)):
        full = full_rows[w]
        if len(pre) <= len(full) and full[:len(pre)] == pre:
            by_win.setdefault(w, []).append((i, len(pre) - 1))
        else:
            tail_idx.append(i)

    win_ids = sorted(by_win.keys(), key=lambda w: len(full_rows[w]))
    cur_b = cur_t = None
    last_moe_out: dict[int, torch.Tensor] = {}
    last_pre_moe: dict[int, torch.Tensor] = {}
    last_attn_out: dict[int, torch.Tensor] = {}
    hooks = []
    for li, moe in stack.moe.items():
        def _mk_moe(layer_i, moe_mod):
            def _hk(_mod, inp, out):
                routed = out[cur_b, cur_t]
                if moe_mod.shared is not None:
                    routed = routed - moe_mod.shared(inp[0][cur_b, cur_t])
                last_moe_out[layer_i] = routed.detach()
                if layer_i in layer_set:
                    last_pre_moe[layer_i] = inp[0][cur_b, cur_t].detach()
            return _hk
        hooks.append(moe.register_forward_hook(_mk_moe(li, moe)))
    if stack.kind == "qwen3_moe":
        for li in range(stack.n_blocks):
            attn = stack.base.layers[li].self_attn
            def _mk_attn(layer_i):
                def _hk(_mod, _inp, out):
                    ao = out[0] if isinstance(out, tuple) else out
                    last_attn_out[layer_i] = ao[cur_b, cur_t].detach()
                return _hk
            hooks.append(attn.register_forward_hook(_mk_attn(li)))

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
            embed_out[out_i] = h[cur_b, cur_t].to(out_dtype).cpu()
            cum_moe = torch.zeros(len(out_i_list), stack.d_model, dtype=torch.float32, device=dev)
            cum_attn = torch.zeros(len(out_i_list), stack.d_model, dtype=torch.float32, device=dev)
            for li in range(stack.n_blocks):
                moe = stack.moe.get(li)
                want = li in layer_set
                if want:
                    moe.record = True
                try:
                    h = stack.block(li, h, ctx)
                finally:
                    if want:
                        moe.record = False
                if li in last_attn_out:
                    cum_attn = cum_attn + last_attn_out.pop(li).float()
                if li in last_moe_out:
                    routed_l = last_moe_out.pop(li)
                    cum_moe = cum_moe + routed_l.float()
                if want:
                    sl = moe.last_slots[cur_b, cur_t]
                    sl_idx = moe.last_idx[cur_b, cur_t].to(torch.int16)
                    moe.last_slots = moe.last_idx = None
                    tw, _ = _native_router_weights(moe, last_pre_moe.pop(li))
                    per_l[li]["slots"][out_i] = sl.to(out_dtype).cpu()
                    per_l[li]["top_w"][out_i] = tw.cpu()
                    per_l[li]["idx"][out_i] = sl_idx.cpu()
                    per_l[li]["moe_sum"][out_i] = routed_l.to(out_dtype).cpu()
                    per_l[li]["cum_moe_sum"][out_i] = cum_moe.to(out_dtype).cpu()
                    per_l[li]["cum_attn_sum"][out_i] = cum_attn.to(out_dtype).cpu()
                    per_l[li]["resid"][out_i] = h[cur_b, cur_t].to(out_dtype).cpu()
            resid_norm[out_i] = stack.final_norm(h[cur_b, cur_t]).to(out_dtype).cpu()
            done_w += len(wb)
            if progress_every and (done_w % progress_every < win_batch or done_w == len(win_ids)):
                print(f"  donor_slots_win {done_w}/{len(win_ids)} windows", flush=True)
    finally:
        for hk in hooks:
            hk.remove()
        for moe in stack.moe.values():
            moe.record = False
            moe.last_slots = moe.last_idx = None

    if tail_idx:
        if progress_every:
            print(f"  donor_slots tail prefixes: {len(tail_idx)}/{n} ({len(tail_idx)/max(1,n):.1%})", flush=True)
        tail_res = collect_donor_slots_and_decomp(
            stack, [sample_prefixes[i] for i in tail_idx], layers, pad,
            batch=prefix_batch, store_dtype=out_dtype,
            progress_every=progress_every * 10 if progress_every else 0,
        )
        ti = torch.tensor(tail_idx, dtype=torch.long)
        embed_out[ti] = tail_res["embed"]
        resid_norm[ti] = tail_res["resid_norm"]
        for l in layers:
            for k in per_l[l]:
                per_l[l][k][ti] = tail_res["layers"][l][k]

    return {
        "layers": per_l, "embed": embed_out, "resid_norm": resid_norm,
        "n_experts": stack.n_experts, "top_k": stack.top_k, "d": stack.d_model,
        "n_tail": len(tail_idx), "n_total": n,
    }


class ExpertSlotProjector:
    """On-the-fly write-to-write shared linear projector mapping ``slots [N, D_L, k, D_in]`` into
    reader write space ``[M, D_L, k, D_out]`` via one linear map ``(W_eff[l]: [D_L, D_in, D_out],
    b_eff[l]: [D_L, D_out])`` shared across all ``k`` active experts of each donor layer."""

    def __init__(
        self,
        slots: torch.Tensor,
        top_w: torch.Tensor,
        eids: torch.Tensor,
        W_eff: dict[int, torch.Tensor],
        b_eff: dict[int, torch.Tensor],
        *,
        is_constant: bool = False,
        index_map: torch.Tensor | None = None,
    ):
        self.slots = slots          # [N, D_L, k, D_in] (or [1, D_L, k, D_in] if constant)
        self.top_w = top_w          # [N, D_L, k]
        self.eids = eids            # [N, D_L, k] int16/long
        self.W_eff = W_eff          # {l: [D_L, D_in, D_out]}
        self.b_eff = b_eff          # {l: [D_L, D_out]}
        self.is_constant = is_constant
        self.index_map = index_map

    def for_batch(
        self, layers: Sequence[int], idx: torch.Tensor | slice, device: torch.device, dtype: torch.dtype
    ) -> tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]:
        if self.is_constant:
            M = (idx.stop - idx.start) if isinstance(idx, slice) else len(idx)
            Sb = self.slots.to(device=device, dtype=dtype)  # [1, D_L, k, D_in]
            wb = self.top_w.to(device=device, dtype=torch.float32).expand(M, -1, -1)
            eb = self.eids.to(device=device, dtype=torch.long).expand(M, -1, -1)
            preds = {}
            for l in layers:
                Wl = self.W_eff[l].to(device=device, dtype=dtype)
                bl = self.b_eff[l].to(device=device, dtype=dtype)
                p1 = torch.einsum("mdki,dio->mdko", Sb, Wl) + bl[None, :, None, :]
                preds[l] = p1.expand(M, -1, -1, -1)
            return preds, wb, eb
        sel = self.index_map[idx] if self.index_map is not None else idx
        Sb = self.slots[sel].to(device=device, dtype=dtype)
        wb = self.top_w[sel].to(device=device, dtype=torch.float32)
        eb = self.eids[sel].to(device=device, dtype=torch.long)
        preds = {}
        for l in layers:
            Wl = self.W_eff[l].to(device=device, dtype=dtype)
            bl = self.b_eff[l].to(device=device, dtype=dtype)
            preds[l] = torch.einsum("mdki,dio->mdko", Sb, Wl) + bl[None, :, None, :]
        return preds, wb, eb


class AdditiveExpertLayerRouter(nn.Module):
    """Per-token additive router over ``D_L * k`` individual active partner experts at one layer.

    ``x_out = x + g * sum_{d,k} a_{d,k} * p_{d,k}`` where ``p_{d,k} = T_{l,d}(s_{d,k})`` is a
    write-to-write projected partner expert output. Setting ``mode="native"`` uses the donor's own
    weights ``w_{d,k}`` (exact additive ``moe_single``); ``mode="uniform"`` uses ``1/k``;
    ``mode="learned"`` learns per-expert selection via content match + per-expert ID bias ``b[d,eid]``
    + layer bias + native log-weight, optionally sparsified to exact ``sparse_top_r`` experts."""

    def __init__(
        self,
        d_model: int,
        n_donor_layers: int,
        top_k: int,
        n_experts: int,
        *,
        mode: str = "learned",
        d_proj: int = 24,
        d_hidden: int = 16,
        dropout: float = 0.1,
        gate_bias_init: float = -2.5,
        max_scale: float = 1.0,
        sparse_top_r: int | None = None,
    ):
        super().__init__()
        if mode not in ("native", "uniform", "learned"):
            raise ValueError(f"unknown mode {mode!r}")
        self.d_model = d_model
        self.n_donor_layers = n_donor_layers
        self.top_k = top_k
        self.n_experts = n_experts
        self.mode = mode
        self.max_scale = float(max_scale)
        self.sparse_top_r = sparse_top_r
        self.register_buffer("x_rms", torch.tensor(1.0))

        self.layer_bias = nn.Parameter(torch.zeros(n_donor_layers))
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias_init)))
        self.gate_lin = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.gate_lin.weight)
        self.gate_mlp = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        self.drop = nn.Dropout(dropout)

        if mode == "learned":
            self.nat_alpha = nn.Parameter(torch.tensor(1.0))
            self.expert_bias = nn.Parameter(torch.zeros(n_donor_layers, n_experts))
            self.ln_x = nn.LayerNorm(d_model)
            self.ln_p = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_proj, bias=False)
            self.k_proj = nn.Linear(d_model, d_proj, bias=False)
            self.content_scale = nn.Parameter(torch.zeros(1))
            self.gate_q = nn.Linear(d_proj, 1, bias=False)
            nn.init.zeros_(self.gate_q.weight)

    @torch.no_grad()
    def set_x_rms(self, x_fit: torch.Tensor) -> None:
        rms = float(x_fit.float().norm(dim=-1).mean().clamp_min(1e-6))
        self.x_rms.fill_(rms)

    def _geom_feats(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        wd = self.layer_bias.dtype
        xf, df = x.to(wd), delta.to(wd)
        xn = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dn = df.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = F.cosine_similarity(xf, df, dim=-1, eps=1e-6).unsqueeze(-1)
        log_nr = torch.log(dn / xn)
        rel = (xf + df).norm(dim=-1, keepdim=True) / xn
        log_xn = torch.log(xn / self.x_rms.to(wd).clamp_min(1e-6))
        return torch.cat([cos, log_nr, rel, log_xn], dim=-1)  # [M, 4]

    def expert_weights(
        self,
        x: torch.Tensor,
        slot_preds: torch.Tensor,
        top_w: torch.Tensor,
        eids: torch.Tensor,
        *,
        shuffle_ids_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute normalized weights ``a [M, D_L, k]`` across all ``D_L * k`` active partner experts."""
        wd = self.layer_bias.dtype
        M, D_L, k, _ = slot_preds.shape
        if self.mode == "native":
            lp = F.softmax(self.layer_bias, dim=-1)  # [D_L]
            w_n = top_w.to(wd)
            w_n = w_n / w_n.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            return lp[None, :, None] * w_n, None
        if self.mode == "uniform":
            lp = F.softmax(self.layer_bias, dim=-1)
            return (lp[None, :, None] / float(k)).expand(M, D_L, k), None

        xf = x.to(wd)
        pf = slot_preds.to(wd)
        q = self.drop(self.q_proj(self.ln_x(xf)))                          # [M, d_p]
        kv = self.k_proj(self.ln_p(pf))                                    # [M, D_L, k, d_p]
        bilin = (q[:, None, None, :] * kv).sum(dim=-1) / math.sqrt(q.shape[-1])
        e_in = shuffle_ids_perm.to(eids.device)[eids] if shuffle_ids_perm is not None else eids
        d_idx = torch.arange(D_L, device=eids.device)[None, :, None].expand_as(e_in)
        b_eid = self.expert_bias[d_idx, e_in]                              # [M, D_L, k]
        log_w = torch.log(top_w.to(wd).clamp_min(1e-5))
        z = self.nat_alpha * log_w + self.content_scale * bilin + b_eid + self.layer_bias[None, :, None]
        probs = F.softmax(z.reshape(M, D_L * k), dim=-1)                   # [M, C]
        if self.sparse_top_r is not None and self.sparse_top_r < D_L * k:
            _, top_i = probs.topk(self.sparse_top_r, dim=-1)
            mask = torch.zeros_like(probs).scatter_(1, top_i, 1.0)
            masked = probs * mask
            probs = masked / masked.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return probs.reshape(M, D_L, k), q

    def forward(
        self,
        x: torch.Tensor,
        slot_preds: torch.Tensor,
        top_w: torch.Tensor,
        eids: torch.Tensor,
        *,
        shuffle_ids_perm: torch.Tensor | None = None,
        shuffle_weights_perm: torch.Tensor | None = None,
        hide_mode: str | None = None,
        hide_k: int = 0,
        hide_global_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(x_out [M, D], gate [M, 1], a_eff [M, D_L, k])``."""
        wd = self.layer_bias.dtype
        M, D_L, k, _ = slot_preds.shape
        a, q = self.expert_weights(x, slot_preds, top_w, eids, shuffle_ids_perm=shuffle_ids_perm)
        a_eff = a
        if shuffle_weights_perm is not None:
            a_eff = a_eff.reshape(M, D_L * k)[:, shuffle_weights_perm.to(a.device)].reshape(M, D_L, k)
        if hide_mode is not None and hide_k > 0:
            af = a_eff.reshape(M, D_L * k)
            largest = (hide_mode == "top_k")
            _, h_idx = af.topk(min(hide_k, D_L * k), dim=-1, largest=largest)
            keep = torch.ones_like(af).scatter_(1, h_idx, 0.0)
            a_eff = (af * keep).reshape(M, D_L, k)
        if hide_global_mask is not None:
            # hide_global_mask: [D_L, n_experts] bool (True = hide!)
            d_idx = torch.arange(D_L, device=eids.device)[None, :, None].expand_as(eids)
            h_m = hide_global_mask.to(eids.device)[d_idx, eids]
            a_eff = a_eff.masked_fill(h_m, 0.0)

        delta = (a_eff.unsqueeze(-1) * slot_preds.to(wd)).sum(dim=(1, 2))   # [M, D]
        geom = self._geom_feats(x, delta)
        s_g = self.gate_lin(geom) + self.gate_mlp(geom) + self.gate_bias
        if q is not None:
            s_g = s_g + self.gate_q(q)
        g = self.max_scale * torch.sigmoid(s_g)                             # [M, 1]
        x_out = x + (g * delta).to(x.dtype)
        return x_out, g, a_eff


class MultiLayerExpertRouter(nn.Module):
    def __init__(
        self,
        layers: Sequence[int],
        d_model: int,
        n_donor_layers: int,
        top_k: int,
        n_experts: int,
        *,
        mode: str = "learned",
        d_proj: int = 24,
        d_hidden: int = 16,
        dropout: float = 0.1,
        gate_bias_init: float = -2.5,
        max_scale: float = 1.0,
        sparse_top_r: int | None = None,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self.routers = nn.ModuleDict({
            str(l): AdditiveExpertLayerRouter(
                d_model, n_donor_layers, top_k, n_experts,
                mode=mode, d_proj=d_proj, d_hidden=d_hidden, dropout=dropout,
                gate_bias_init=gate_bias_init, max_scale=max_scale, sparse_top_r=sparse_top_r,
            )
            for l in self.layers
        })

    def set_x_rms(self, x_by_l: dict[int, torch.Tensor]) -> None:
        for l in self.layers:
            if l in x_by_l:
                self.routers[str(l)].set_x_rms(x_by_l[l])

    def step_layer(self, layer: int, x, slot_preds, top_w, eids, **kw):
        return self.routers[str(layer)](x, slot_preds, top_w, eids, **kw)


def _propagate_expert_batch(
    stack,
    routers: Sequence[MultiLayerExpertRouter],
    x_clean_min: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    preds_batch: Sequence[tuple[dict[int, torch.Tensor], torch.Tensor, torch.Tensor]],
    layers: Sequence[int],
    *,
    interventions: Sequence[dict] | None = None,
    return_meta: bool = False,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None, dict[int, list[torch.Tensor]] | None]:
    C = len(routers)
    min_l = layers[0]
    layer_set = set(layers)
    gates_acc = {l: [] for l in layers} if return_meta else None
    aw_acc = {l: [] for l in layers} if return_meta else None

    def _apply_all(ell: int, h_cm: torch.Tensor) -> torch.Tensor:
        outs = []
        for ci, rtr in enumerate(routers):
            if ell in rtr._layer_set:
                sp_d, tw, ei = preds_batch[ci]
                kw = {} if interventions is None else interventions[ci]
                ho, g, aw = rtr.step_layer(ell, h_cm[ci], sp_d[ell], tw, ei, **kw)
                outs.append(ho)
                if return_meta:
                    gates_acc[ell].append(g.detach().cpu())
                    aw_acc[ell].append(aw.detach().cpu())
            else:
                outs.append(h_cm[ci])
        return torch.stack(outs, dim=0)

    h = x_clean_min.detach().unsqueeze(0).expand(C, -1, -1)
    h = _apply_all(min_l, h)
    for li in range(min_l + 1, stack.n_blocks):
        h = midprobe._step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
        if li in layer_set:
            h = _apply_all(li, h)
    return h, gates_acc, aw_acc


@torch.no_grad()
def eval_expert_routers(
    stack,
    conds: dict[str, dict],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    pad: int,
    *,
    batch_windows: int = 8,
    cond_batch: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor]]]:
    """Evaluate named conditions ``conds[name] = {"router": ..., "proj": ExpertSlotProjector, "kw": {...}}``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    c_names_all = [k for k in conds if k != "base"]
    for c in conds.values():
        c["router"].eval()

    out_nats: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in c_names_all}
    out_g: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in c_names_all}
    out_a: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in c_names_all}

    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    offset = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        M = len(tgts_b)
        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        out_nats["base"].append(F.cross_entropy(stack.head(hb[0]).double(), tgts_b, reduction="none").cpu())
        del hb

        sl = slice(offset, offset + M)
        p_cache: dict[int, tuple] = {}
        for cs in range(0, len(c_names_all), cond_batch):
            c_names = c_names_all[cs:cs + cond_batch]
            r_list = [conds[k]["router"] for k in c_names]
            p_list = []
            for k in c_names:
                pr = conds[k]["proj"]
                if id(pr) not in p_cache:
                    p_cache[id(pr)] = pr.for_batch(layers, sl, dev, base_h.dtype)
                p_list.append(p_cache[id(pr)])
            iv_list = [conds[k].get("kw", {}) for k in c_names]
            h_cm, g_acc, a_acc = _propagate_expert_batch(
                stack, r_list, base_h, past, win_idx, pos_idx, p_list, layers,
                interventions=iv_list, return_meta=True,
            )
            for ci, k in enumerate(c_names):
                logits = stack.head(h_cm[ci]).double()
                out_nats[k].append(F.cross_entropy(logits, tgts_b, reduction="none").cpu())
                for l in layers:
                    if l in r_list[ci]._layer_set:
                        out_g[k][l].append(g_acc[l][ci])
                        out_a[k][l].append(a_acc[l][ci])
            del h_cm, g_acc, a_acc
        del p_cache, past, x_clean, base_h
        offset += M

    nats = {k: torch.cat(v) for k, v in out_nats.items()}
    gates = {k: {l: torch.cat(out_g[k][l]) for l in layers if out_g[k][l]} for k in c_names_all}
    weights = {k: {l: torch.cat(out_a[k][l]) for l in layers if out_a[k][l]} for k in c_names_all}
    return nats, gates, weights


def train_expert_routers(
    stack,
    routers: dict[str, MultiLayerExpertRouter],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_tgts: Sequence[Sequence[int]],
    tr_proj: ExpertSlotProjector,
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_tgts: Sequence[Sequence[int]],
    va_proj: ExpertSlotProjector,
    layers: Sequence[int],
    pad: int,
    *,
    steps: int = 360,
    batch_windows: int = 10,
    val_batch_windows: int = 10,
    lr: float = 2e-3,
    fast_lr_mult: float = 6.0,
    weight_decay: float = 0.05,
    expert_bias_wd: float = 0.1,
    warmup: int = 20,
    val_every: int = 60,
    seed: int = 0,
    grad_clip: float = 1.0,
    p_wrong: dict[str, float] | None = None,
) -> dict:
    """Train multiple ``MultiLayerExpertRouter`` variants simultaneously on ``tr_proj``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(routers.keys())
    p_wrong = p_wrong or {}
    for r in routers.values():
        r.to(dev)

    opts = {}
    for k, r in routers.items():
        fast_nd, fast_b, slow_d, slow_nd = [], [], [], []
        for n, p in r.named_parameters():
            if not p.requires_grad:
                continue
            if "expert_bias" in n:
                fast_b.append(p)
            elif any(tok in n for tok in ("gate_bias", "gate_lin", "gate_mlp", "layer_bias", "nat_alpha", "content_scale")):
                fast_nd.append(p)
            else:
                (slow_d if p.ndim >= 2 else slow_nd).append(p)
        groups = []
        for ps, wd, mult in (
            (fast_b, expert_bias_wd, fast_lr_mult),
            (fast_nd, 0.0, fast_lr_mult),
            (slow_d, weight_decay, 1.0),
            (slow_nd, 0.0, 1.0),
        ):
            if ps:
                groups.append({"params": ps, "weight_decay": wd, "lr": lr * mult, "lr_mult": mult})
        opts[k] = torch.optim.AdamW(groups, lr=lr)

    win_slices = []
    off = 0
    for r, ps, ts in zip(tr_rows, tr_pos, tr_tgts, strict=True):
        if ps:
            win_slices.append((r, ps, ts, off, off + len(ps)))
            off += len(ps)
    n_wins = len(win_slices)

    val_conds = {k: {"router": routers[k], "proj": va_proj} for k in names}
    vn0, _, _ = eval_expert_routers(
        stack, val_conds, va_rows, va_pos, va_tgts, layers, pad,
        batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = float(vn0["base"].mean())
    hist = {
        "val_base_nats": val_base,
        "steps": [0],
        "val_nats": {k: [float(vn0[k].mean())] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: float(vn0[k].mean()) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in r.state_dict().items()} for k, r in routers.items()}
    print(f"  step   0 | val base={val_base / math.log(2):.4f} b/t | " +
          " | ".join(f"{k}={(hist['val_nats'][k][0] - val_base) / math.log(2):+.4f}" for k in names), flush=True)

    gen = torch.Generator().manual_seed(seed)
    step = 0
    while step < steps:
        perm = torch.randperm(n_wins, generator=gen).tolist()
        for s in range(0, n_wins, batch_windows):
            if step >= steps:
                break
            chunk = [win_slices[i] for i in perm[s:s + batch_windows]]
            rows_b = [c[0] for c in chunk]
            pos_b = [c[1] for c in chunk]
            tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
            samp_idx = torch.tensor([i for c in chunk for i in range(c[3], c[4])], dtype=torch.long)

            x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                stack, rows_b, pos_b, [min_l], min_l + 1, pad
            )
            base_h = x_clean[min_l]
            M = len(samp_idx)
            roll_shift = max(1, M // 2)
            base_sp, base_tw, base_ei = tr_proj.for_batch(layers, samp_idx, dev, base_h.dtype)

            p_list = []
            for k in names:
                pw = float(p_wrong.get(k, 0.0))
                if pw > 0.0 and M >= 2:
                    mw = (torch.rand(M, generator=gen) < pw).to(dev)
                    if mw.any():
                        sp_k = {l: torch.where(mw[:, None, None, None], v.roll(roll_shift, dims=0), v) for l, v in base_sp.items()}
                        tw_k = torch.where(mw[:, None, None], base_tw.roll(roll_shift, dims=0), base_tw)
                        ei_k = torch.where(mw[:, None, None], base_ei.roll(roll_shift, dims=0), base_ei)
                        p_list.append((sp_k, tw_k, ei_k))
                        continue
                p_list.append((base_sp, base_tw, base_ei))

            if step < warmup:
                cur_lr = lr * (step + 1) / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for k in names:
                routers[k].train()
                opts[k].zero_grad(set_to_none=True)
                for pg in opts[k].param_groups:
                    pg["lr"] = cur_lr * pg["lr_mult"]

            h_cm, _, _ = _propagate_expert_batch(
                stack, [routers[k] for k in names], base_h, past, win_idx, pos_idx, p_list, layers,
                return_meta=False,
            )
            total_loss = 0.0
            for ci in range(len(names)):
                logits = stack.head(h_cm[ci])
                ce = F.cross_entropy(
                    logits.float() if logits.dtype != torch.float64 else logits, tgts_b, reduction="mean"
                )
                total_loss = total_loss + ce
            total_loss.backward()
            for k in names:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(routers[k].parameters(), grad_clip)
                opts[k].step()
            del h_cm, p_list, base_sp, base_tw, base_ei, past, x_clean, base_h, total_loss
            step += 1

            if step % val_every == 0 or step == steps:
                vn, vg, _ = eval_expert_routers(
                    stack, val_conds, va_rows, va_pos, va_tgts, layers, pad,
                    batch_windows=val_batch_windows, cond_batch=len(names),
                )
                hist["steps"].append(step)
                parts = []
                for k in names:
                    m = float(vn[k].mean())
                    hist["val_nats"][k].append(m)
                    if m < hist["best_val_nats"][k]:
                        hist["best_val_nats"][k] = m
                        hist["best_step"][k] = step
                        best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in routers[k].state_dict().items()}
                    g_m = sum(float(vg[k][l].mean()) for l in layers)
                    parts.append(f"{k}={(m - val_base) / math.log(2):+.4f}(g={g_m:.2f})")
                print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    for k, r in routers.items():
        r.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        r.eval()
    return hist


def expert_enrichment(
    aw: torch.Tensor,
    top_w: torch.Tensor,
    eids: torch.Tensor,
    n_experts: int,
) -> list[dict]:
    """Compute exposure-normalized per-expert selection enrichment across all ``n_experts`` for one
    donor layer: ``aw [N, k]`` (normalized within that layer), ``top_w [N, k]`` (native weights),
    ``eids [N, k]``. Enrichment = ``mean(a_given_routed) / mean(w_native_given_routed)``."""
    N, k = eids.shape
    a_sum = torch.zeros(n_experts, dtype=torch.float64)
    w_sum = torch.zeros(n_experts, dtype=torch.float64)
    cnt = torch.zeros(n_experts, dtype=torch.float64)
    # Normalize aw within this donor layer so it is directly comparable to top_w (which sums to 1)
    a_norm = aw.double() / aw.double().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    e_flat = eids.reshape(-1).long()
    a_sum.scatter_add_(0, e_flat, a_norm.reshape(-1))
    w_sum.scatter_add_(0, e_flat, top_w.double().reshape(-1))
    cnt.scatter_add_(0, e_flat, torch.ones_like(e_flat, dtype=torch.float64))
    rows = []
    for e in range(n_experts):
        c = int(cnt[e].item())
        if c == 0:
            continue
        ma = float(a_sum[e] / c)
        mw = float(w_sum[e] / c)
        rows.append({
            "eid": e,
            "count": c,
            "exposure_frac": round(c / N, 4),
            "mean_learned_w": round(ma, 5),
            "mean_native_w": round(mw, 5),
            "enrichment_vs_native": round(ma / max(mw, 1e-9), 4),
        })
    rows.sort(key=lambda r: -r["enrichment_vs_native"])
    return rows
