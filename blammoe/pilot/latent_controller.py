"""Vertical Cross-Layer Latent Controller ("Latent Model v1"; Claude §G + Codex §2).

Upgrades independent per-layer routers (``MultiLayerMidRouter``) into a shared vertical
cross-layer latent controller running UP the receiving model's depth at the current token
(``L_1 -> L_3 -> ... -> L_51``, strictly causal in depth, zero temporal memory across tokens,
zero domain labels at inference):

- Maintains a compact vertical latent state ``z_l in R^{d_ctrl}`` via a shared ``GRUCell``
  that reads each active layer's geometric cues (``4 * K``), a learned receiver-depth
  embedding ``e_l``, and the layer's routing decision ``[slot_probs_l, g_l]``.
- Outputs **zero-initialized** residual deltas ``(delta_slots, delta_gate)`` onto the base
  per-layer router's logits so step 0 is bit-identical to independent ``MultiLayerMidRouter``.
- Supports two built-in causal controls on the EXACT same architecture & parameter count:
  1. ``reset_state=True`` (capacity-matched control): identical parameters and shared MLP,
     except ``z_prev`` is zeroed before every layer (isolates pure vertical cross-layer memory).
  2. ``ShuffledStateView`` (inference causal control): feeds the trained vertical controller
     another token's vertical state ``z_prev`` to verify per-token cross-layer coordination.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.pilot import midrouter


class VerticalGRURouter(nn.Module):
    """Vertical cross-layer GRU controller wrapping ``MultiLayerMidRouter``."""

    def __init__(
        self,
        layers: Sequence[int],
        d_model: int,
        n_slots: int,
        *,
        geom_only: bool = False,
        d_proj: int = 16,
        d_hidden: int = 24,
        dropout: float = 0.15,
        null_bias_init: float = 4.0,
        extra_gate_dim: int = 0,
        d_ctrl: int = 24,
        d_layer_emb: int = 16,
        reset_state: bool = False,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self._layer_to_idx = {l: i for i, l in enumerate(self.layers)}
        self.n_slots = n_slots
        self.extra_gate_dim = int(extra_gate_dim)
        self.d_ctrl = int(d_ctrl)
        self.d_layer_emb = int(d_layer_emb)
        self.reset_state = bool(reset_state)

        self.base = midrouter.MultiLayerMidRouter(
            self.layers, d_model, n_slots,
            geom_only=geom_only, d_proj=d_proj, d_hidden=d_hidden,
            dropout=dropout, null_bias_init=null_bias_init,
            extra_gate_dim=extra_gate_dim,
        )
        u_dim = 4 * n_slots + self.d_layer_emb
        self.layer_emb = nn.Embedding(len(self.layers), self.d_layer_emb)
        nn.init.normal_(self.layer_emb.weight, std=0.05)
        self.v_in_norm = nn.LayerNorm(u_dim)

        # Shared cross-layer latent MLP reading [z_prev, u_norm] -> hidden -> zero-init logit deltas
        self.ctrl_mlp = nn.Sequential(
            nn.Linear(self.d_ctrl + u_dim, self.d_ctrl),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.delta_slots = nn.Linear(self.d_ctrl, n_slots)
        self.delta_gate = nn.Linear(self.d_ctrl, 1)
        nn.init.zeros_(self.delta_slots.weight)
        nn.init.zeros_(self.delta_slots.bias)
        nn.init.zeros_(self.delta_gate.weight)
        nn.init.zeros_(self.delta_gate.bias)

        # Vertical GRU updating latent state z_l after layer l's routing decision
        self.gru = nn.GRUCell(u_dim + n_slots + 1, self.d_ctrl)

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def set_x_rms(self, x_by_layer: dict[int, torch.Tensor]) -> None:
        self.base.set_x_rms(x_by_layer)

    def init_vertical_state(self, M: int, device: torch.device) -> torch.Tensor:
        return torch.zeros((M, self.d_ctrl), dtype=torch.float32, device=device)

    def step_layer_stateful(
        self,
        layer: int,
        x: torch.Tensor,
        preds: torch.Tensor,
        *,
        extra_gate: torch.Tensor | None = None,
        vstate: torch.Tensor | None = None,
        shuffle_state_roll: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run one layer of the vertical controller; returns ``(x_out, weights, z_next)``."""
        lrtr = self.base.routers[str(layer)]
        M = x.shape[0]
        dev = x.device
        if vstate is None or self.reset_state:
            z_prev = torch.zeros((M, self.d_ctrl), dtype=torch.float32, device=dev)
        else:
            z_prev = vstate
        if shuffle_state_roll != 0 and M >= 2:
            shift = (M // 2) if shuffle_state_roll < 0 else shuffle_state_roll
            z_ctrl = z_prev.roll(shift, dims=0)
        else:
            z_ctrl = z_prev

        # Base per-layer geometric + content slot scores
        geom = lrtr._geom_feats(x, preds)  # [M, K, 4]
        s_slots = (lrtr.slot_lin(geom) + lrtr.slot_geom(geom)).squeeze(-1) + lrtr.slot_bias[None, :]
        q = None
        if not lrtr.geom_only:
            xf = x.float()
            pf = preds.float()
            q = lrtr.drop(lrtr.q_proj(lrtr.ln_x(xf)))
            k = lrtr.k_proj(lrtr.ln_p(pf)) + lrtr.slot_emb[None, :, :]
            bilin = (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(q.shape[-1])
            s_slots = s_slots + lrtr.content_scale * bilin

        # Vertical controller modulation (zero-initialized -> exact base equivalence at step 0!)
        li = self._layer_to_idx[layer]
        l_emb = self.layer_emb.weight[li].unsqueeze(0).expand(M, -1)  # [M, d_layer_emb]
        u_raw = torch.cat([geom.reshape(M, -1), l_emb], dim=-1)      # [M, 4*K + d_layer_emb]
        u_norm = self.v_in_norm(u_raw)
        ctrl_h = self.ctrl_mlp(torch.cat([z_ctrl, u_norm], dim=-1))
        s_slots = s_slots + self.delta_slots(ctrl_h)
        slot_probs = F.softmax(s_slots, dim=-1)  # [M, K]

        # Base gate + vertical controller gate delta
        p_routed = (slot_probs.unsqueeze(-1) * preds.float()).sum(dim=1, keepdim=True)  # [M, 1, D]
        g_geom = lrtr._geom_feats(x, p_routed)[:, 0, :]
        s_gate = lrtr.gate_lin(g_geom) + lrtr.gate_geom(g_geom) + lrtr.gate_bias + self.delta_gate(ctrl_h)
        if lrtr.extra_gate_dim > 0 and extra_gate is not None:
            eg = extra_gate.float()
            s_gate = s_gate + lrtr.gate_extra_lin(eg) + lrtr.gate_extra_mlp(eg)
        if not lrtr.geom_only:
            k_routed = lrtr.k_proj(lrtr.ln_p(p_routed[:, 0]))
            gb = (q * k_routed).sum(dim=-1, keepdim=True) / math.sqrt(q.shape[-1])
            s_gate = s_gate + lrtr.gate_q(q) + lrtr.gate_bilin * gb
        g = torch.sigmoid(s_gate)  # [M, 1]

        w = torch.cat([1.0 - g, g * slot_probs], dim=-1)  # [M, 1 + K]
        w_slots = w[:, 1:].to(x.dtype)
        diff = preds.to(x.dtype) - x.unsqueeze(1)
        delta = (w_slots.unsqueeze(-1) * diff).sum(dim=1)
        x_out = x + delta

        # Update vertical latent state z_next (strictly causal in depth!)
        gru_in = torch.cat([u_norm, slot_probs, g], dim=-1)
        z_next = self.gru(gru_in, z_prev)
        return x_out, w, z_next

    def step_layer(
        self, layer: int, x: torch.Tensor, preds: torch.Tensor, extra_gate: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        xo, w, _ = self.step_layer_stateful(layer, x, preds, extra_gate=extra_gate, vstate=None)
        return xo, w


class ShuffledStateView:
    """Inference-only causal control wrapping a trained ``VerticalGRURouter``: feeds each token
    another token's vertical latent state ``z_prev`` at every layer to test per-token state utility."""

    def __init__(self, router: VerticalGRURouter, roll_shift: int = -1):
        self.router = router
        self.roll_shift = int(roll_shift)
        self.n_slots = router.n_slots
        self.layers = router.layers

    def eval(self):
        self.router.eval()
        return self

    def is_layer_active(self, layer: int) -> bool:
        return self.router.is_layer_active(layer)

    def init_vertical_state(self, M: int, device: torch.device) -> torch.Tensor:
        return self.router.init_vertical_state(M, device)

    def step_layer_stateful(
        self, layer: int, x: torch.Tensor, preds: torch.Tensor, *,
        extra_gate: torch.Tensor | None = None, vstate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.router.step_layer_stateful(
            layer, x, preds, extra_gate=extra_gate, vstate=vstate, shuffle_state_roll=self.roll_shift
        )
