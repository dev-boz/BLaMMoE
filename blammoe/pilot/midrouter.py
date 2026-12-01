"""Learned per-token multi-layer routing translator (Rung 1; builds on ``midprobe.py``).

Replaces fixed-scale mid-layer injection with a lightweight per-token router at each Nemotron
receiving layer ``l`` (e.g. ``L13, L24, L38``). On every token ``t`` and layer ``l``, the router
scores ``K`` WP4-projected donor candidates ``p_{l,1..K}`` against a ``null`` (stay-solo) option
and outputs convex routing weights ``w = softmax([s_null, s_1, ..., s_K])``:

    x_l' = w_null * x_l + sum_k w_k * p_{l,k} = x_l + sum_k w_k * (p_{l,k} - x_l)

Key properties:
- Trains end-to-end via next-token CE through Nemotron's frozen upper layers (Mamba2 + attention +
  4-bit quantized MoE) using ``midprobe``'s exact detached-past 1-token propagation (zero future
  leakage, ``seq_len = 1`` activation memory).
- Supports ``geom_only=True`` (~150 params/layer: uses only geometric agreement + confidence cues
  ``[cos(x, p_k), log(||p_k||/||x||), ||p_k - x||/||x||, log(||x||)]``) and ``geom_only=False``
  (adds low-rank content bilinear scoring ``q(LN(x)) * k(LN(p_k))``).
- Supports training multiple independent routers simultaneously in one ``[C, M, D]`` forward/backward
  pass so 4-bit MoE weight dequantization and Pass-1 past capture are shared across variants.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.pilot import midprobe


class LayerSlotRouter(nn.Module):
    """Factorized per-token router at one receiving layer over ``{null, slot_1, ..., slot_K}``:
    1. Slot selector: ``slot_probs = softmax(s_slots)`` picks WHICH donor slot(s) to read
       (full softmax gradient across the ``K`` slots without damping by ``w_null``).
    2. Gate: ``g = sigmoid(s_gate(x, p_routed))`` decides WHETHER and HOW MUCH to mix
       ``p_routed = sum_k slot_probs_k * p_k`` into ``x`` (``x_out = x + g * (p_routed - x)``).
    Returns effective convex weights ``[1 - g, g * slot_probs]`` of shape ``[M, 1 + K]``."""

    def __init__(
        self,
        d_model: int,
        n_slots: int,
        *,
        geom_only: bool = False,
        d_proj: int = 32,
        d_hidden: int = 24,
        dropout: float = 0.1,
        null_bias_init: float = 2.2,
        extra_gate_dim: int = 0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.geom_only = geom_only
        self.extra_gate_dim = int(extra_gate_dim)
        self.register_buffer("x_rms", torch.tensor(1.0))
        self.slot_bias = nn.Parameter(torch.zeros(n_slots))
        # Gate bias starts negative (-null_bias_init -> g ~= sigmoid(-2.2) ~= 0.10)
        self.gate_bias = nn.Parameter(torch.tensor(-float(null_bias_init)))
        self.slot_lin = nn.Linear(4, 1, bias=False)
        self.gate_lin = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.slot_lin.weight)
        nn.init.zeros_(self.gate_lin.weight)
        self.slot_geom = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        self.gate_geom = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        # Small non-zero final init so hidden layer gets immediate gradient from step 0 without perturbing init
        nn.init.normal_(self.slot_geom[-1].weight, std=0.01)
        nn.init.zeros_(self.slot_geom[-1].bias)
        nn.init.normal_(self.gate_geom[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_geom[-1].bias)

        if self.extra_gate_dim > 0:
            self.gate_extra_lin = nn.Linear(self.extra_gate_dim, 1, bias=False)
            nn.init.zeros_(self.gate_extra_lin.weight)
            self.gate_extra_mlp = nn.Sequential(
                nn.Linear(self.extra_gate_dim, d_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden, 1),
            )
            nn.init.zeros_(self.gate_extra_mlp[-1].weight)
            nn.init.zeros_(self.gate_extra_mlp[-1].bias)

        if not geom_only:
            self.ln_x = nn.LayerNorm(d_model)
            self.ln_p = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_proj, bias=False)
            self.k_proj = nn.Linear(d_model, d_proj, bias=False)
            self.slot_emb = nn.Parameter(torch.randn(n_slots, d_proj) * 0.02)
            self.content_scale = nn.Parameter(torch.zeros(1))
            self.gate_q = nn.Linear(d_proj, 1, bias=False)
            self.gate_bilin = nn.Parameter(torch.zeros(1))
            nn.init.zeros_(self.gate_q.weight)
            self.drop = nn.Dropout(dropout)

    @torch.no_grad()
    def set_x_rms(self, x_fit: torch.Tensor) -> None:
        rms = float(x_fit.float().norm(dim=-1).mean().clamp_min(1e-6))
        self.x_rms.fill_(rms)

    def _geom_feats(self, x: torch.Tensor, preds: torch.Tensor) -> torch.Tensor:
        """Compute scale-invariant geometric cues ``[M, K, 4]`` in float32."""
        xf = x.float()                                                      # [M, D]
        pf = preds.float()                                                  # [M, K, D]
        x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)              # [M, 1]
        p_norm = pf.norm(dim=-1).clamp_min(1e-6)                            # [M, K]
        cos = F.cosine_similarity(xf.unsqueeze(1), pf, dim=-1)              # [M, K]
        log_nr = torch.log(p_norm / x_norm)                                 # [M, K]
        rel_dist = (pf - xf.unsqueeze(1)).norm(dim=-1) / x_norm             # [M, K]
        log_xn = torch.log(x_norm / self.x_rms.clamp_min(1e-6)).expand_as(cos)  # [M, K]
        return torch.stack([cos, log_nr, rel_dist, log_xn], dim=-1)         # [M, K, 4]

    def route_weights(
        self, x: torch.Tensor, preds: torch.Tensor, extra_gate: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return effective convex weights ``[M, 1 + K]`` (``[1 - g, g * slot_probs]``)."""
        geom = self._geom_feats(x, preds)                                   # [M, K, 4]
        s_slots = (self.slot_lin(geom) + self.slot_geom(geom)).squeeze(-1) + self.slot_bias[None, :]  # [M, K]
        q = k = None
        if not self.geom_only:
            xf = x.float()
            pf = preds.float()
            q = self.drop(self.q_proj(self.ln_x(xf)))                       # [M, d_proj]
            k = self.k_proj(self.ln_p(pf)) + self.slot_emb[None, :, :]      # [M, K, d_proj]
            bilin = (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(q.shape[-1])
            s_slots = s_slots + self.content_scale * bilin
        slot_probs = F.softmax(s_slots, dim=-1)                             # [M, K]

        # Gate inspects geometric, bilinear, and optional partner-confidence cues
        p_routed = (slot_probs.unsqueeze(-1) * preds.float()).sum(dim=1, keepdim=True)  # [M, 1, D]
        g_geom = self._geom_feats(x, p_routed)[:, 0, :]                     # [M, 4]
        s_gate = self.gate_lin(g_geom) + self.gate_geom(g_geom) + self.gate_bias  # [M, 1]
        if self.extra_gate_dim > 0 and extra_gate is not None:
            eg = extra_gate.float()
            s_gate = s_gate + self.gate_extra_lin(eg) + self.gate_extra_mlp(eg)
        if not self.geom_only:
            k_routed = self.k_proj(self.ln_p(p_routed[:, 0]))               # [M, d_proj]
            gb = (q * k_routed).sum(dim=-1, keepdim=True) / math.sqrt(q.shape[-1])
            s_gate = s_gate + self.gate_q(q) + self.gate_bilin * gb
        g = torch.sigmoid(s_gate)                                           # [M, 1]
        return torch.cat([1.0 - g, g * slot_probs], dim=-1)                 # [M, 1 + K]

    def forward(
        self, x: torch.Tensor, preds: torch.Tensor, extra_gate: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply routed blend ``x + sum_k w_k * (preds_k - x)``; returns ``(x_out, weights)``."""
        w = self.route_weights(x, preds, extra_gate=extra_gate)             # [M, 1 + K]
        w_slots = w[:, 1:].to(x.dtype)                                      # [M, K]
        diff = preds.to(x.dtype) - x.unsqueeze(1)                           # [M, K, D]
        delta = (w_slots.unsqueeze(-1) * diff).sum(dim=1)                   # [M, D]
        return x + delta, w


class SlotProjector:
    """Memory-efficient on-the-fly batched affine projector from raw donor features ``H``
    (``[N, K, D_in]``) into per-layer reader spaces ``[M, K, D_out]`` via folded WP4 ridge maps
    ``W_eff[l]: [K, D_in, D_out]`` and ``b_eff[l]: [K, D_out]``.

    Multiple evaluation views (``ok``, constant ``mean``, index-remapped ``wrong``) can share one
    ``(W_eff, b_eff)`` dictionary with zero extra tensor copies, avoiding ``O(L * K * N * D_out)``
    materialization when scaling to all 23 MoE layers."""

    def __init__(
        self,
        H: torch.Tensor,
        W_eff: dict[int, torch.Tensor],
        b_eff: dict[int, torch.Tensor],
        *,
        is_constant: bool = False,
        index_map: torch.Tensor | None = None,
        extra_gate: torch.Tensor | None = None,
    ):
        self.H = H
        self.W_eff = W_eff
        self.b_eff = b_eff
        self.is_constant = is_constant
        self.index_map = index_map
        self.extra_gate = extra_gate

    def for_batch_extra(self, idx: torch.Tensor | slice, device: torch.device) -> torch.Tensor | None:
        if self.extra_gate is None:
            return None
        if self.is_constant:
            M = (idx.stop - idx.start) if isinstance(idx, slice) else len(idx)
            eg = self.extra_gate.to(device=device, dtype=torch.float32)
            if eg.ndim == 1:
                eg = eg.unsqueeze(0)
            return eg.expand(M, -1)
        sel = self.index_map[idx] if self.index_map is not None else idx
        return self.extra_gate[sel].to(device=device, dtype=torch.float32)

    def for_batch(
        self, layers: Sequence[int], idx: torch.Tensor | slice, device: torch.device, dtype: torch.dtype
    ) -> dict[int, torch.Tensor]:
        if self.is_constant:
            M = (idx.stop - idx.start) if isinstance(idx, slice) else len(idx)
            Hb = self.H.to(device=device, dtype=dtype)  # [1, K, D_in]
            out: dict[int, torch.Tensor] = {}
            for l in layers:
                if l not in self.W_eff:
                    continue
                Wl = self.W_eff[l].to(device=device, dtype=dtype)
                bl = self.b_eff[l].to(device=device, dtype=dtype)
                p1 = torch.einsum("mkd,kdo->mko", Hb, Wl) + bl[None, :, :]
                out[l] = p1.expand(M, -1, -1)
            return out
        sel = self.index_map[idx] if self.index_map is not None else idx
        Hb = self.H[sel].to(device=device, dtype=dtype)  # [M, K, D_in]
        out = {}
        for l in layers:
            if l not in self.W_eff:
                continue
            Wl = self.W_eff[l].to(device=device, dtype=dtype)
            bl = self.b_eff[l].to(device=device, dtype=dtype)
            out[l] = torch.einsum("mkd,kdo->mko", Hb, Wl) + bl[None, :, :]
        return out


def _batch_preds(
    src: dict[int, torch.Tensor] | SlotProjector,
    layers: Sequence[int],
    idx: torch.Tensor | slice,
    device: torch.device,
    dtype: torch.dtype,
    cache: dict[int, dict[int, torch.Tensor]] | None = None,
) -> dict[int, torch.Tensor]:
    """Fetch per-layer candidate predictions ``{l: [M, K, D]}`` from either a pre-materialized dict
    or a lazy ``SlotProjector``, optionally deduplicating repeated projector calls within a batch."""
    if isinstance(src, SlotProjector):
        key = id(src)
        if cache is not None and key in cache:
            return cache[key]
        out = src.for_batch(layers, idx, device, dtype)
        if cache is not None:
            cache[key] = out
        return out
    return {l: src[l][idx].to(device=device, dtype=dtype) for l in layers if l in src}


class MaskedRouterView:
    """Zero-copy wrapper restricting a ``MultiLayerMidRouter`` to a subset of ``active_layers``
    (for causal depth-band ablation: inactive layers pass ``h`` unchanged with null weight 1.0)."""

    def __init__(self, router: MultiLayerMidRouter, active_layers: Sequence[int]):
        self.router = router
        self.active_set = set(active_layers) & router._layer_set
        self.n_slots = router.n_slots
        self.layers = sorted(self.active_set)

    def eval(self):
        self.router.eval()
        return self

    def is_layer_active(self, layer: int) -> bool:
        return layer in self.active_set

    def step_layer(
        self, layer: int, x: torch.Tensor, preds: torch.Tensor, extra_gate: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.router.step_layer(layer, x, preds, extra_gate=extra_gate)


class MultiLayerMidRouter(nn.Module):
    """Set of ``LayerSlotRouter`` modules attached to Nemotron receiving layers ``layers``."""

    def __init__(
        self,
        layers: Sequence[int],
        d_model: int,
        n_slots: int,
        *,
        geom_only: bool = False,
        d_proj: int = 32,
        d_hidden: int = 24,
        dropout: float = 0.1,
        null_bias_init: float = 2.5,
        extra_gate_dim: int = 0,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self.n_slots = n_slots
        self.extra_gate_dim = int(extra_gate_dim)
        self.routers = nn.ModuleDict({
            str(l): LayerSlotRouter(
                d_model, n_slots, geom_only=geom_only, d_proj=d_proj,
                d_hidden=d_hidden, dropout=dropout, null_bias_init=null_bias_init,
                extra_gate_dim=extra_gate_dim,
            )
            for l in self.layers
        })

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def masked_view(self, active_layers: Sequence[int]) -> MaskedRouterView:
        return MaskedRouterView(self, active_layers)

    def set_x_rms(self, x_by_layer: dict[int, torch.Tensor]) -> None:
        for l in self.layers:
            if l in x_by_layer:
                self.routers[str(l)].set_x_rms(x_by_layer[l])

    def step_layer(
        self, layer: int, x: torch.Tensor, preds: torch.Tensor, extra_gate: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.routers[str(layer)](x, preds, extra_gate=extra_gate)


def _propagate_routers_batch(
    stack,
    routers: Sequence[MultiLayerMidRouter | MaskedRouterView],
    x_clean_min: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    preds_batch: Sequence[dict[int, torch.Tensor]],
    layers: Sequence[int],
    *,
    return_weights: bool = False,
    use_checkpoint: bool = False,
    extra_batch: Sequence[torch.Tensor | None] | None = None,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None]:
    """Propagate ``C = len(routers)`` routers simultaneously as ``[C, M, D]`` from ``min(layers)``
    to ``stack.n_blocks - 1`` sharing ``past``. Supports mixed active-layer subsets across routers,
    autograd for training, optional block checkpointing, and ``no_grad`` for eval."""
    C = len(routers)
    min_l = layers[0]
    layer_set = set(layers)
    weights_acc = {l: [] for l in layers} if return_weights else None

    def _apply_all(ell: int, h_cm: torch.Tensor, vstates: list[torch.Tensor | None]) -> torch.Tensor:
        outs = []
        M_cur = h_cm.shape[1]
        for ci, rtr in enumerate(routers):
            if rtr.is_layer_active(ell):
                eg = extra_batch[ci] if extra_batch is not None else None
                if hasattr(rtr, "step_layer_stateful"):
                    ho, w, vstates[ci] = rtr.step_layer_stateful(ell, h_cm[ci], preds_batch[ci][ell], extra_gate=eg, vstate=vstates[ci])
                else:
                    ho, w = rtr.step_layer(ell, h_cm[ci], preds_batch[ci][ell], extra_gate=eg)
                outs.append(ho)
                if return_weights:
                    weights_acc[ell].append(w.detach().cpu())
            else:
                outs.append(h_cm[ci])
                if return_weights:
                    w0 = torch.zeros(M_cur, 1 + rtr.n_slots, dtype=torch.float32)
                    w0[:, 0] = 1.0
                    weights_acc[ell].append(w0)
        return torch.stack(outs, dim=0)

    M0 = x_clean_min.shape[0]
    vstates: list[torch.Tensor | None] = [
        rtr.init_vertical_state(M0, x_clean_min.device) if hasattr(rtr, "init_vertical_state") else None
        for rtr in routers
    ]
    h = x_clean_min.detach().unsqueeze(0).expand(C, -1, -1)
    h = _apply_all(min_l, h, vstates)
    for li in range(min_l + 1, stack.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return midprobe._step_block_1tok(stack, _li, h_in, past.get(_li), win_idx, pos_idx)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
        else:
            h = midprobe._step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
        if li in layer_set:
            h = _apply_all(li, h, vstates)
    return h, weights_acc


@torch.no_grad()
def eval_mid_routers(
    stack,
    routers: dict[str, MultiLayerMidRouter | MaskedRouterView],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    preds_by_cond: dict[str, dict[int, torch.Tensor] | SlotProjector],
    pad: int,
    *,
    batch_windows: int = 8,
    cond_batch: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, torch.Tensor]]]:
    """Evaluate named ``(router, preds)`` conditions simultaneously (plus ``"base"``).
    ``routers`` maps each condition name (other than ``"base"``) to its ``MultiLayerMidRouter``
    or ``MaskedRouterView`` (multiple conditions may share one router or ``SlotProjector``).
    Returns ``(nats_by_cond, weights_by_cond)`` where ``weights_by_cond[name][ell]`` is ``[N, 1+K]``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = [k for k in preds_by_cond if k != "base"]
    for r in routers.values():
        r.eval()

    out_nats: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in cond_names}
    out_w: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in cond_names}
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

        # Base (zero delta)
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        out_nats["base"].append(F.cross_entropy(stack.head(hb[0]).double(), tgts_b, reduction="none").cpu())
        del hb

        sl = slice(offset, offset + M)
        for cs in range(0, len(cond_names), cond_batch):
            c_names = cond_names[cs:cs + cond_batch]
            r_list = [routers[k] for k in c_names]
            p_cache: dict[int, dict[int, torch.Tensor]] = {}
            p_list = [
                _batch_preds(preds_by_cond[k], layers, sl, dev, base_h.dtype, cache=p_cache)
                for k in c_names
            ]
            e_list = [
                preds_by_cond[k].for_batch_extra(sl, dev) if isinstance(preds_by_cond[k], SlotProjector) else None
                for k in c_names
            ]
            h_cm, w_acc = _propagate_routers_batch(
                stack, r_list, base_h, past, win_idx, pos_idx, p_list, layers,
                return_weights=True, extra_batch=e_list,
            )
            for ci, k in enumerate(c_names):
                logits = stack.head(h_cm[ci]).double()
                out_nats[k].append(F.cross_entropy(logits, tgts_b, reduction="none").cpu())
                for l in layers:
                    out_w[k][l].append(w_acc[l][ci])
            del h_cm, p_list, p_cache, w_acc
        del past, x_clean, base_h
        offset += M

    nats = {k: torch.cat(v) for k, v in out_nats.items()}
    weights = {k: {l: torch.cat(out_w[k][l]) for l in layers} for k in cond_names}
    return nats, weights


def cross_domain_wrong_indices(
    win_lens: Sequence[int], win_doms: Sequence[str] | None, gen: torch.Generator
) -> torch.Tensor:
    """Build per-sample wrong-donor indices ``[M]`` guaranteed to cross BOTH window AND (whenever
    ``win_doms`` has >= 2 distinct domains) domain — fixing Round-2 audit A4 where rolling a
    5-domain round-robin batch by ``M // 2`` landed 100% same-domain."""
    B = len(win_lens)
    offs = []
    cur = 0
    for ln in win_lens:
        offs.append((cur, cur + ln))
        cur += ln
    M = cur
    if B < 2 or M < 2:
        return torch.arange(M, dtype=torch.long)

    has_multi_dom = win_doms is not None and len(set(win_doms)) >= 2
    idx_out = torch.empty(M, dtype=torch.long)
    for wi, (s, e) in enumerate(offs):
        if has_multi_dom:
            cands = [wj for wj in range(B) if wj != wi and win_doms[wj] != win_doms[wi]]
        else:
            cands = [wj for wj in range(B) if wj != wi]
        # Pick a random donor window from cands and map each position inside [s, e) into it
        pick_w = cands[int(torch.randint(0, len(cands), (1,), generator=gen).item())]
        ds, de = offs[pick_w]
        dlen = max(1, de - ds)
        for k in range(e - s):
            idx_out[s + k] = ds + (k % dlen)
    return idx_out


def train_mid_routers(
    stack,
    routers: dict[str, MultiLayerMidRouter],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_tgts: Sequence[Sequence[int]],
    tr_preds: dict[str, dict[int, torch.Tensor] | SlotProjector],
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_tgts: Sequence[Sequence[int]],
    va_preds: dict[str, dict[int, torch.Tensor] | SlotProjector],
    layers: Sequence[int],
    pad: int,
    *,
    steps: int = 200,
    batch_windows: int = 12,
    val_batch_windows: int = 12,
    lr: float = 3e-3,
    geom_lr_mult: float = 5.0,
    weight_decay: float = 0.05,
    warmup: int = 20,
    val_every: int = 50,
    seed: int = 0,
    grad_clip: float = 1.0,
    p_wrong: dict[str, float] | None = None,
    use_checkpoint: bool = False,
    tr_domains: Sequence[str] | None = None,
    va_domains: Sequence[str] | None = None,
) -> dict:
    """Train multiple independent ``MultiLayerMidRouter`` variants simultaneously on ``tr_*``
    through frozen ``stack``, validating every ``val_every`` steps on ``va_*`` and independently
    restoring each router's best validation checkpoint.

    ``geom_lr_mult`` scales the learning rate on compact slot/gate geometry parameters
    (``slot_bias``, ``gate_bias``, ``slot_geom``, ``gate_geom``) so slot selection sharpens cleanly
    without destabilizing high-dimensional content projections.
    ``p_wrong[name]`` (optional, default 0.0) randomly rolls donor candidates (and any partner-confidence
    ``extra_gate`` features) across windows on that fraction of training tokens so the gate learns
    self-protection against mismatched partners.
    When ``tr_domains`` is provided (one domain label per training window), each batch samples balanced
    windows across domains. When ``va_domains`` is provided (one domain label per val sample), checkpoint
    selection uses domain-macro-averaged validation nats."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(routers.keys())
    p_wrong = p_wrong or {}
    for r in routers.values():
        r.to(dev)

    # Separate AdamW optimizer per router with faster LR on compact slot/gate geometry params
    opts = {}
    for k, r in routers.items():
        fast_decay, fast_nodecay, slow_decay, slow_nodecay = [], [], [], []
        for n, p in r.named_parameters():
            if not p.requires_grad:
                continue
            is_fast = any(tok in n for tok in (
                "slot_bias", "gate_bias", "slot_geom", "gate_geom", "slot_lin", "gate_lin",
            ))
            if is_fast:
                (fast_decay if p.ndim >= 2 else fast_nodecay).append(p)
            else:
                (slow_decay if p.ndim >= 2 else slow_nodecay).append(p)
        groups = []
        for ps, wd, mult in (
            (fast_decay, weight_decay * 0.2, geom_lr_mult),
            (fast_nodecay, 0.0, geom_lr_mult),
            (slow_decay, weight_decay, 1.0),
            (slow_nodecay, 0.0, 1.0),
        ):
            if ps:
                groups.append({"params": ps, "weight_decay": wd, "lr": lr * mult, "lr_mult": mult})
        opts[k] = torch.optim.AdamW(groups, lr=lr)

    # Map each train window to its sample slice inside tr_preds
    win_slices = []
    win_doms = []
    off = 0
    for wi, (r, ps, ts) in enumerate(zip(tr_rows, tr_pos, tr_tgts, strict=True)):
        if ps:
            win_slices.append((r, ps, ts, off, off + len(ps)))
            if tr_domains is not None:
                win_doms.append(tr_domains[wi])
            off += len(ps)
    n_wins = len(win_slices)

    def _val_score(nats_vec: torch.Tensor) -> float:
        if va_domains is None:
            return float(nats_vec.mean())
        dom_vals = {}
        for d_name in sorted(set(va_domains)):
            idx_d = [i for i, dv in enumerate(va_domains) if dv == d_name]
            dom_vals[d_name] = float(nats_vec[idx_d].mean())
        return sum(dom_vals.values()) / max(1, len(dom_vals))

    # Step-0 validation baseline
    val_nats0, _ = eval_mid_routers(
        stack, routers, va_rows, va_pos, va_tgts, layers, va_preds, pad,
        batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = _val_score(val_nats0["base"])
    hist = {
        "val_base_nats": val_base,
        "steps": [0],
        "val_nats": {k: [_val_score(val_nats0[k])] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: _val_score(val_nats0[k]) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in r.state_dict().items()} for k, r in routers.items()}
    print(f"  step   0 | val base={val_base / math.log(2):.4f} b/t | " +
          " | ".join(f"{k}={(hist['val_nats'][k][0] - val_base) / math.log(2):+.4f}" for k in names), flush=True)

    gen = torch.Generator().manual_seed(seed)

    def _batch_iter():
        if not win_doms:
            while True:
                perm = torch.randperm(n_wins, generator=gen).tolist()
                for s in range(0, n_wins, batch_windows):
                    yield ([win_slices[i] for i in perm[s:s + batch_windows]], None)
        else:
            # Domain-balanced round-robin batching (equal windows per domain per step)
            dom_list = sorted(set(win_doms))
            by_dom = {d: [i for i, wd in enumerate(win_doms) if wd == d] for d in dom_list}
            perms = {d: [] for d in dom_list}
            pos_d = {d: 0 for d in dom_list}
            def _next_from(d: str) -> int:
                if pos_d[d] >= len(perms[d]):
                    order = torch.randperm(len(by_dom[d]), generator=gen).tolist()
                    perms[d] = [by_dom[d][j] for j in order]
                    pos_d[d] = 0
                idx_w = perms[d][pos_d[d]]
                pos_d[d] += 1
                return idx_w
            dom_cursor = 0
            while True:
                chunk, c_doms = [], []
                for _ in range(batch_windows):
                    d = dom_list[dom_cursor % len(dom_list)]
                    dom_cursor += 1
                    chunk.append(win_slices[_next_from(d)])
                    c_doms.append(d)
                yield (chunk, c_doms)

    b_iter = _batch_iter()
    for step in range(1, steps + 1):
        chunk, c_doms = next(b_iter)
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        samp_idx = torch.tensor([i for c in chunk for i in range(c[3], c[4])], dtype=torch.long)

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        M = len(samp_idx)
        wrong_idx = cross_domain_wrong_indices([len(p) for p in pos_b], c_doms, gen).to(dev)
        p_cache: dict[int, dict[int, torch.Tensor]] = {}
        p_list = []
        e_list = []
        for k in names:
            pk = _batch_preds(tr_preds[k], layers, samp_idx, dev, base_h.dtype, cache=p_cache)
            ek = tr_preds[k].for_batch_extra(samp_idx, dev) if isinstance(tr_preds[k], SlotProjector) else None
            pw = float(p_wrong.get(k, 0.0))
            if pw > 0.0 and M >= 2:
                mask_w = (torch.rand(M, generator=gen) < pw).to(dev)
                if mask_w.any():
                    pk = {l: torch.where(mask_w[:, None, None], v[wrong_idx], v) for l, v in pk.items()}
                    if ek is not None:
                        ek = torch.where(mask_w[:, None], ek[wrong_idx], ek)
            p_list.append(pk)
            e_list.append(ek)
        # LR warmup + cosine decay
        s0 = step - 1
        if s0 < warmup:
            cur_lr = lr * (s0 + 1) / max(1, warmup)
        else:
            prog = (s0 - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for k in names:
            routers[k].train()
            opts[k].zero_grad(set_to_none=True)
            for pg in opts[k].param_groups:
                pg["lr"] = cur_lr * pg["lr_mult"]

        h_cm, _ = _propagate_routers_batch(
            stack, [routers[k] for k in names], base_h, past, win_idx, pos_idx, p_list, layers,
            return_weights=False, use_checkpoint=use_checkpoint, extra_batch=e_list,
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
        del h_cm, p_list, e_list, p_cache, past, x_clean, base_h, total_loss

        if step % val_every == 0 or step == steps:
            vn, vw = eval_mid_routers(
                stack, routers, va_rows, va_pos, va_tgts, layers, va_preds, pad,
                batch_windows=val_batch_windows, cond_batch=len(names),
            )
            hist["steps"].append(step)
            parts = []
            for k in names:
                m = _val_score(vn[k])
                hist["val_nats"][k].append(m)
                if m < hist["best_val_nats"][k]:
                    hist["best_val_nats"][k] = m
                    hist["best_step"][k] = step
                    best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in routers[k].state_dict().items()}
                # Mean total partner weight (1 - w_null) across active layers
                opens = [1.0 - float(vw[k][l][:, 0].mean()) for l in layers if routers[k].is_layer_active(l)]
                if len(opens) <= 6:
                    open_str = "/".join(f"{o:.2f}" for o in opens)
                else:
                    open_str = f"sum={sum(opens):.2f},max={max(opens):.2f}"
                parts.append(f"{k}={(m - val_base) / math.log(2):+.4f}({open_str})")
            print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    # Restore each router's own best-val checkpoint
    for k, r in routers.items():
        r.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        r.eval()
    return hist
