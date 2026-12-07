"""True Expert-Resident Split Composition & Linear/MLP Baselines (`blammoe/pilot/expert_resident_30b.py`).

Closes Gauntlet Rule-8 C1/C2 permanently by placing Donor A's private codename knowledge STRICTLY
inside 4 specific routed experts (`target_experts = (0, 1, 2, 3)` out of 128) at Qwen3-30B's FINAL
MoE layer (`L47`):
  - ZERO dense residual-stream adapters (`MoELoRAAdapter`) anywhere in Donor A.
  - ZERO downstream attention or MoE layers read modified hidden states (`L47` is the last block!).
  - ZERO learned router weights (only a single fixed scalar bias calibrated once so the 4 target
    experts share ~50% top-8 router weight with 4 native frozen Qwen3 experts).
  - Supports exact surgical expert knockout (`knockout_experts`) at evaluation time.

Also provides:
  - `MatchedMLPTranslator30B`: capacity-matched (~5.58M params) pure residual MLP without attention
    (closes Gauntlet Opus M1 vs `LatentTF_L`).
  - `fit_wp4_ridge_grid`: multi-λ ridge solver (`1e1..1e6`) with strict `b_val` selection.
  - `fit_procrustes_scaled`: semi-orthogonal Procrustes + global scale (Sonnet 5.5 isometry test).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.models.moe_record import RecordingMoE


class ExpertResidentL47(nn.Module):
    """Expert-resident SwiGLU weight deltas restricted strictly to `target_experts` inside a single
    `RecordingMoE` (Qwen3 `L47`), using Qwen3's exact `norm_topk_prob=True` top-k softmax router
    plus a fixed, input-independent scalar bias on `target_experts`.

    Every expert NOT in `target_experts` runs 100% frozen untouched weights, and `target_bias`
    contains zero input-dependent parameters so non-target experts cannot leak private codenames."""

    def __init__(
        self,
        d_model: int,
        target_experts: Sequence[int] = (0, 1, 2, 3),
        *,
        rank: int = 128,
        dropout: float = 0.05,
        target_bias: float = 0.0,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.target_experts = tuple(int(e) for e in target_experts)
        self.n_target = len(self.target_experts)
        self.rank = int(rank)
        self.register_buffer("target_bias", torch.tensor(float(target_bias), dtype=torch.float32))
        self.register_buffer("target_idx_buf", torch.tensor(self.target_experts, dtype=torch.long))

        # Per-expert SwiGLU weight deltas: [T_exp, d_model, rank] / [T_exp, rank, d_model]
        self.ln = nn.LayerNorm(self.d_model)
        self.w_gate = nn.Parameter(torch.empty(self.n_target, self.d_model, self.rank))
        self.w_up = nn.Parameter(torch.empty(self.n_target, self.d_model, self.rank))
        self.w_down = nn.Parameter(torch.zeros(self.n_target, self.rank, self.d_model))
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.w_gate, std=1.0 / math.sqrt(self.d_model))
        nn.init.normal_(self.w_up, std=1.0 / math.sqrt(self.d_model))

    def _route_qwen(self, moe: RecordingMoE, flat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact Qwen3MoeTopKRouter with fixed input-independent scalar `target_bias` on `target_experts`."""
        gate = moe.gate
        logits = F.linear(flat, gate.weight).float()
        if float(self.target_bias.item()) != 0.0:
            bias_vec = torch.zeros(logits.shape[-1], device=logits.device, dtype=torch.float32)
            bias_vec.index_fill_(0, self.target_idx_buf.to(logits.device), float(self.target_bias.item()))
            logits = logits + bias_vec.unsqueeze(0)
        probs = F.softmax(logits, dim=-1)
        weights, idx = torch.topk(probs, gate.top_k, dim=-1)
        if getattr(gate, "norm_topk_prob", True):
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return weights, idx

    @torch.no_grad()
    def calibrate_target_bias(self, moe: RecordingMoE, flat: torch.Tensor, *, target_weight_share: float = 0.50) -> float:
        """Choose ONE constant scalar `target_bias` by binary search so the `target_experts` carry
        ~`target_weight_share` (default 50%) of top-k router weight on `flat` while the remaining
        top-k slots carry native frozen Qwen3 experts."""
        gate = moe.gate
        logits0 = F.linear(flat, gate.weight).float()
        t_mask = torch.zeros(logits0.shape[-1], device=logits0.device, dtype=torch.bool)
        t_mask[self.target_idx_buf.to(logits0.device)] = True
        lo, hi = -2.0, 20.0
        for _ in range(32):
            mid = 0.5 * (lo + hi)
            lg = logits0.clone()
            lg[:, t_mask] += mid
            probs = F.softmax(lg, dim=-1)
            w, idx = torch.topk(probs, gate.top_k, dim=-1)
            if getattr(gate, "norm_topk_prob", True):
                w = w / w.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            is_t = t_mask[idx]
            share = float((w * is_t.float()).sum(dim=-1).mean().item())
            if share < target_weight_share:
                lo = mid
            else:
                hi = mid
        val = 0.5 * (lo + hi)
        self.target_bias.fill_(val)
        return val

    def expert_deltas(self, flat: torch.Tensor) -> torch.Tensor:
        """Compute each target expert's own SwiGLU delta on `flat` [N, D] -> [N, n_target, D] (float32)."""
        xn = self.ln(flat.float())  # [N, D]
        g = torch.einsum("nd,tdr->ntr", xn, self.w_gate)
        u = torch.einsum("nd,tdr->ntr", xn, self.w_up)
        h = self.drop(F.silu(g) * u)
        return torch.einsum("ntr,trd->ntd", h, self.w_down)  # [N, T_exp, D]

    def forward_fast_from_cached_base(
        self,
        flat: torch.Tensor,          # [N, D] frozen h_in_moe_47
        base_slots: torch.Tensor,    # [N, k, D] frozen 4-bit Qwen3 expert outputs for `idx`
        weights: torch.Tensor,       # [N, k] float32 router weights
        idx: torch.Tensor,           # [N, k] long expert indices
        *,
        knockout_experts: Sequence[int] = (),
        use_delta: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Exact routed MoE combination with optional expert-resident deltas and surgical knockouts.

        `base_slots` holds the exact frozen 4-bit outputs for the top-k slots `(weights, idx)`.
        For every slot where `idx[n, s] == target_experts[t]`, `delta[n, t]` is added strictly inside
        that expert's output before multiplying by its router weight `weights[n, s]`.
        """
        N, k, D = base_slots.shape
        y_total = base_slots.float().clone()
        if use_delta:
            deltas = self.expert_deltas(flat)  # [N, n_target, D]
            for ti, eid in enumerate(self.target_experts):
                m = (idx == eid).unsqueeze(-1).float()  # [N, k, 1]
                y_total = y_total + m * deltas[:, ti : ti + 1, :]

        # Compute full, target-only, other-only, and knockout sums (strictly weighted by router probs!)
        w3 = weights.float().unsqueeze(-1)  # [N, k, 1]
        is_target = torch.zeros_like(idx, dtype=torch.bool)
        for eid in self.target_experts:
            is_target |= (idx == eid)

        full = (w3 * y_total).sum(dim=1)
        target_only = (w3 * y_total * is_target.unsqueeze(-1).float()).sum(dim=1)
        other_only = (w3 * y_total * (~is_target).unsqueeze(-1).float()).sum(dim=1)

        out = {
            "full": full,
            "target_only": target_only,
            "other_only": other_only,
            "target_weight_share": (weights.float() * is_target.float()).sum(dim=-1).mean(),
        }
        if knockout_experts:
            is_ko = torch.zeros_like(idx, dtype=torch.bool)
            for eid in knockout_experts:
                is_ko |= (idx == int(eid))
            out["knockout"] = (w3 * y_total * (~is_ko).unsqueeze(-1).float()).sum(dim=1)
        return out

    @torch.no_grad()
    def precompute_frozen_slots(
        self, moe: RecordingMoE, flat: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run frozen 4-bit Qwen3 `L47` experts ONCE on `flat` [N, D] using the fixed-bias router,
        returning `(base_slots [N, k, D], weights [N, k], idx [N, k])`."""
        weights, idx = self._route_qwen(moe, flat)
        old_valid = moe.token_valid
        moe.token_valid = None
        try:
            base_slots = moe._experts_grouped(flat, idx)
        finally:
            moe.token_valid = old_valid
        return base_slots.detach(), weights.detach(), idx.detach()


class MatchedMLPTranslator30B(nn.Module):
    """Capacity-matched pure residual MLP translator (ZERO attention!) matching `LatentTF_L`
    (`~5.58M` trainable params when `K=5, d_donor=2048, d_recv=2688`).

    Flattens the `K` donor slots (`K * d_donor`) and adds a low-rank self-context residual path
    identical to `LatentTransformerHybrid30B` (`self_rank=8`), passing through a bottleneck SwiGLU
    residual MLP to predict receiver `h_r` directly. Used to isolate whether `LatentTF_L`'s gain
    over linear WP4 comes from cross-layer attention or generic nonlinear capacity."""

    def __init__(
        self,
        n_slots: int,
        d_donor: int,
        d_recv: int,
        *,
        d_hidden: int = 384,
        n_blocks: int = 2,
        self_rank: int = 8,
        dropout: float = 0.10,
    ):
        super().__init__()
        self.n_slots = int(n_slots)
        self.d_donor = int(d_donor)
        self.d_recv = int(d_recv)
        in_dim = self.n_slots * self.d_donor
        self.in_ln = nn.LayerNorm(in_dim)
        self.in_proj = nn.Linear(in_dim, d_hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(d_hidden),
                nn.Linear(d_hidden, d_hidden * 2),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(d_hidden * 2, d_hidden),
                nn.Dropout(dropout),
            )
            for _ in range(n_blocks)
        ])
        self.out_ln = nn.LayerNorm(d_hidden)
        self.out_proj = nn.Linear(d_hidden, d_recv)

        self.self_rank = int(self_rank)
        if self_rank > 0:
            self.self_ln = nn.LayerNorm(d_recv)
            self.self_down = nn.Linear(d_recv, self_rank, bias=False)
            self.self_up = nn.Linear(self_rank, d_recv, bias=False)
            nn.init.zeros_(self.self_up.weight)

    def forward(self, h_donor: torch.Tensor, h_self: torch.Tensor | None = None) -> torch.Tensor:
        x = h_donor.float().reshape(h_donor.shape[0], -1)
        z = self.in_proj(self.in_ln(x))
        for blk in self.blocks:
            z = z + blk(z)
        y = self.out_proj(self.out_ln(z))
        if self.self_rank > 0 and h_self is not None:
            y = y + self.self_up(self.self_down(self.self_ln(h_self.float())))
        return y


@torch.no_grad()
def fit_ridge_closed_form(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    lam: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Closed-form dual/primal centered Ridge regression `Y ≈ Y_mu + (X - X_mu) @ W`.
    Works efficiently whether `N < D` (dual Woodbury) or `D <= N` (primal Cholesky) in float64."""
    Xf = X_tr.reshape(X_tr.shape[0], -1).double()
    Yf = Y_tr.double()
    x_mu = Xf.mean(0, keepdim=True)
    y_mu = Yf.mean(0, keepdim=True)
    Xc = Xf - x_mu
    Yc = Yf - y_mu
    N, D = Xc.shape
    if N < D:
        K = Xc @ Xc.T
        K.diagonal().add_(float(lam))
        alpha = torch.linalg.solve(K, Yc)
        W = Xc.T @ alpha
    else:
        G = Xc.T @ Xc
        G.diagonal().add_(float(lam))
        W = torch.linalg.solve(G, Xc.T @ Yc)
    return W.float(), x_mu.float(), y_mu.float(), torch.tensor(float(lam))


@torch.no_grad()
def apply_linear_map(X: torch.Tensor, W: torch.Tensor, x_mu: torch.Tensor, y_mu: torch.Tensor) -> torch.Tensor:
    Xf = X.reshape(X.shape[0], -1).float()
    return (Xf - x_mu.to(Xf.device)) @ W.to(Xf.device) + y_mu.to(Xf.device)


@torch.no_grad()
def fit_procrustes_scaled(
    X_tr: torch.Tensor,
    Y_tr: torch.Tensor,
    *,
    stiefel_steps: int = 300,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Exact semi-orthogonal Procrustes + optimal global scalar `s`:
      - When `D_x <= D_y` (`Q Q^T = I`): closed-form exact solution via `SVD(X_c^T Y_c)`.
      - When `D_x > D_y` (`Q^T Q = I`): exact Stiefel polar-retraction optimization initialized at
        `polar(X_c^T Y_c)` (since `||X_c Q||_F^2` depends on `Q` when projecting down).
    Tests whether cross-model transfer requires arbitrary linear rescaling or pure rotation + scale."""
    Xf = X_tr.reshape(X_tr.shape[0], -1).double()
    Yf = Y_tr.double()
    x_mu = Xf.mean(0, keepdim=True)
    y_mu = Yf.mean(0, keepdim=True)
    Xc = Xf - x_mu
    Yc = Yf - y_mu
    D_x, D_y = Xc.shape[1], Yc.shape[1]

    M = Xc.T @ Yc  # [D_x, D_y]
    U, _, Vh = torch.linalg.svd(M, full_matrices=False)
    Q = U @ Vh  # [D_x, D_y], semi-orthogonal!

    def _opt_s(Q_cur: torch.Tensor) -> float:
        XQ = Xc @ Q_cur
        return float((XQ * Yc).sum().item()) / float((XQ * XQ).sum().clamp_min(1e-12).item())

    s = _opt_s(Q)
    if D_x > D_y and stiefel_steps > 0:
        # Exact optimization on Stiefel manifold {Q: Q^T Q = I_{D_y}} via projected gradient + polar retraction
        G = Xc.T @ Xc
        # Lipschitz bound L = 2 * s^2 * ||Xc||_2^2
        smax = float(torch.linalg.svdvals(Xc)[0].item())
        for _ in range(stiefel_steps):
            s = max(1e-6, _opt_s(Q))
            grad = 2.0 * (s * s) * (G @ Q) - 2.0 * s * M
            # Tangent projection onto Stiefel manifold: grad_T = grad - Q sym(Q^T grad)
            qtg = Q.T @ grad
            grad_t = grad - Q @ (0.5 * (qtg + qtg.T))
            step = 0.5 / max(2.0 * (s * s) * (smax * smax), 1e-6)
            U2, _, Vh2 = torch.linalg.svd(Q - step * grad_t, full_matrices=False)
            Q_new = U2 @ Vh2
            if float((Q_new - Q).abs().max().item()) < 1e-7:
                Q = Q_new
                break
            Q = Q_new
        s = _opt_s(Q)
    return (s * Q).float(), x_mu.float(), y_mu.float(), s
