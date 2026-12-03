"""End-to-End Trained Cross-Model Expert Decoupling (`DecoupledExpertLaM`, Attack 2).

Tests whether a nonlinear latent translator with a virtual foreign residual stream ``z_l`` can
decouple and directly invoke frozen foreign MoE experts ``B.layers[l].moe`` INSIDE Receiver A's
forward pass — with ZERO Donor B backbone running at inference — by backpropagating end-to-end
straight through Donor B's frozen SwiGLU expert weights.

Controls built into the exact same module (`real`/`permuted`/`random` share exact trainable param parity):
  - ``mode="real"``: calls Donor B's real frozen MoE experts (native or learned meta-router).
  - ``mode="permuted"``: applies a fixed derangement to Donor B's expert indices at eval time.
  - ``mode="random"``: replaces Donor B's frozen experts with random-init experts of identical shape.
  - ``mode="bypass"``: bypasses the foreign experts (identity pass-through inside ``E -> z -> D``;
    omits ``meta_router`` when ``learned_router=False``), catching pure adapter memorization.
"""
from __future__ import annotations

import copy
import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.toy.moe import MoE, ToyMoELM


def extract_frozen_moes(donor: ToyMoELM) -> nn.ModuleList:
    """Deep-copy ONLY Donor B's MoE blocks (``ln2`` + ``moe``) and freeze every parameter.
    No embeddings, no attention, no LM head — Donor B's backbone does not exist at inference."""
    blocks = nn.ModuleList()
    for blk in donor.layers:
        mod = nn.ModuleDict({
            "ln2": copy.deepcopy(blk.ln2),
            "moe": copy.deepcopy(blk.moe),
        })
        for p in mod.parameters():
            p.requires_grad_(False)
        mod.eval()
        blocks.append(mod)
    return blocks


def make_random_frozen_moes(donor: ToyMoELM, seed: int = 999) -> nn.ModuleList:
    """Frozen random-init MoE blocks with exact same architecture and per-tensor weight std as ``donor``."""
    g = torch.Generator().manual_seed(seed)
    blocks = extract_frozen_moes(donor)
    with torch.no_grad():
        for mod in blocks:
            for name, p in mod.named_parameters():
                if "ln2" in name:
                    continue
                std = float(p.float().std().item()) or 0.02
                p.copy_((torch.randn(p.shape, generator=g, dtype=p.dtype) * std).to(p.device))
                p.requires_grad_(False)
    return blocks


def _run_frozen_moe_differentiable(
    moe: MoE,
    u: torch.Tensor,
    *,
    router_logits: torch.Tensor | None = None,
    perm: list[int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run ``moe``'s frozen SwiGLU experts differentiably w.r.t. BOTH ``u`` and ``router_logits``
    with zero host-GPU syncs (fully vectorized across experts).
    Returns ``(y [B, T, d_b], probs [B, T, E])``."""
    shape = u.shape
    flat = u.reshape(-1, shape[-1])  # [N, d]
    n_exp = len(moe.experts)
    logits = moe.router(flat) if router_logits is None else router_logits.reshape(-1, n_exp)
    probs = logits.softmax(dim=-1)
    weights, idx = probs.topk(moe.top_k, dim=-1)  # [N, k]
    # Sparse top-k weight matrix [N, E] (exact top-k weights, zero host syncs!)
    w_sparse = torch.zeros_like(probs).scatter_(-1, idx, weights)
    if perm is not None:
        # Route logical expert e's weight to physical expert perm[e]
        perm_t = torch.tensor(perm, dtype=torch.long, device=flat.device)
        w_phys = torch.zeros_like(w_sparse)
        w_phys.scatter_(-1, perm_t.unsqueeze(0).expand_as(w_sparse), w_sparse)
        w_sparse = w_phys
    # Stack frozen expert weights once per call (tiny [E, f, d] tensors) and evaluate via batched einsum
    w1 = torch.stack([e.w1.weight for e in moe.experts], dim=0)  # [E, f, d]
    w3 = torch.stack([e.w3.weight for e in moe.experts], dim=0)  # [E, f, d]
    w2 = torch.stack([e.w2.weight for e in moe.experts], dim=0)  # [E, d, f]
    h1 = F.silu(torch.einsum("nd,efd->nef", flat, w1)) * torch.einsum("nd,efd->nef", flat, w3)
    y_all = torch.einsum("nef,edf->ned", h1, w2)  # [N, E, d]
    out = torch.einsum("ne,ned->nd", w_sparse, y_all)
    return out.reshape(shape), probs.reshape(*shape[:-1], n_exp)


class DecoupledExpertLaM(nn.Module):
    """Multi-layer nonlinear decoupling translator + virtual foreign latent stream ``z_l``
    operating directly over frozen foreign MoE experts inside frozen Receiver A."""

    def __init__(
        self,
        receiver: ToyMoELM,
        foreign_moes: nn.ModuleList | None,
        *,
        d_foreign: int,
        n_foreign_experts: int,
        d_mid: int = 128,
        mode: str = "real",  # "real" | "bypass"
        learned_router: bool = True,
        gate_init: float = 0.15,
        layers: Sequence[int] | None = None,
    ):
        super().__init__()
        if mode not in ("real", "bypass"):
            raise ValueError(f"mode must be 'real' or 'bypass', got {mode!r}")
        for p in receiver.parameters():
            p.requires_grad_(False)
        self.receiver_ref = [receiver]  # keep frozen receiver out of state_dict / parameters()
        self.foreign_ref = [foreign_moes] if foreign_moes is not None else [None]
        self.mode = mode
        self.learned_router = learned_router
        self.d_recv = receiver.cfg.d_model
        self.d_foreign = int(d_foreign)
        self.n_foreign_experts = int(n_foreign_experts)
        self.active_layers = sorted(layers) if layers is not None else list(range(receiver.cfg.n_layers))
        self.active_set = set(self.active_layers)

        # Per-layer nonlinear decoupling encoder (A -> foreign pre-LN), virtual stream gate,
        # optional meta-router, and nonlinear recoupling decoder (foreign expert out -> A)
        self.enc_ln = nn.ModuleDict()
        self.enc_skip = nn.ModuleDict()
        self.enc_mlp = nn.ModuleDict()
        self.z_gate = nn.ParameterDict()
        self.meta_router = nn.ModuleDict()
        self.dec_ln = nn.ModuleDict()
        self.dec_skip = nn.ModuleDict()
        self.dec_mlp = nn.ModuleDict()
        self.out_gate = nn.ParameterDict()

        g0 = math.atanh(max(-0.95, min(0.95, gate_init)))
        for l in self.active_layers:
            k = str(l)
            self.enc_ln[k] = nn.LayerNorm(self.d_recv)
            self.enc_skip[k] = nn.Linear(self.d_recv, self.d_foreign)
            self.enc_mlp[k] = nn.Sequential(
                nn.Linear(self.d_recv, d_mid),
                nn.GELU(),
                nn.Linear(d_mid, self.d_foreign),
            )
            self.z_gate[k] = nn.Parameter(torch.tensor(0.5))
            if learned_router:
                self.meta_router[k] = nn.Sequential(
                    nn.Linear(self.d_recv + self.d_foreign, d_mid),
                    nn.GELU(),
                    nn.Linear(d_mid, self.n_foreign_experts),
                )
            self.dec_ln[k] = nn.LayerNorm(self.d_foreign)
            self.dec_skip[k] = nn.Linear(self.d_foreign, self.d_recv)
            self.dec_mlp[k] = nn.Sequential(
                nn.Linear(self.d_foreign, d_mid),
                nn.GELU(),
                nn.Linear(d_mid, self.d_recv),
            )
            # Zero-init decoder last weights only? No: small init + open gate so gradients flow cleanly at step 0!
            nn.init.normal_(self.dec_mlp[k][2].weight, std=0.01)
            nn.init.zeros_(self.dec_mlp[k][2].bias)
            nn.init.normal_(self.dec_skip[k].weight, std=0.01)
            nn.init.zeros_(self.dec_skip[k].bias)
            self.out_gate[k] = nn.Parameter(torch.tensor(g0))

        self.bypass_ln = nn.ModuleDict({str(l): nn.LayerNorm(self.d_foreign) for l in self.active_layers})

    @property
    def receiver(self) -> ToyMoELM:
        return self.receiver_ref[0]

    @property
    def foreign_moes(self) -> nn.ModuleList | None:
        return self.foreign_ref[0]

    def forward(
        self,
        ids: torch.Tensor,
        *,
        perm: list[int] | None = None,
        mix_alpha: float | None = None,
        return_latents: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, dict[int, dict[str, torch.Tensor]]]:
        """Run frozen Receiver A with decoupled foreign MoE experts invoked at ``active_layers``.
        Zero Donor B backbone is executed."""
        rec = self.receiver
        fmoes = self.foreign_moes
        T = ids.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)
        x = rec.tok(ids) + rec.pos(torch.arange(T, device=ids.device))
        z: torch.Tensor | None = None
        latents: dict[int, dict[str, torch.Tensor]] = {}

        for li, blk in enumerate(rec.layers):
            h_attn = blk.ln1(x)
            x_mid = x + blk.attn(h_attn, h_attn, h_attn, attn_mask=causal, need_weights=False)[0]
            y_native, _ = _run_frozen_moe_differentiable(blk.moe, blk.ln2(x_mid))

            if li in self.active_set:
                k = str(li)
                hx = self.enc_ln[k](x_mid)
                e_in = self.enc_skip[k](hx) + self.enc_mlp[k](hx)
                if z is not None:
                    e_in = e_in + torch.sigmoid(self.z_gate[k]) * z

                if self.mode == "real":
                    assert fmoes is not None
                    fblk = fmoes[li]
                    u_foreign = fblk["ln2"](e_in)
                    r_logits = None
                    if self.learned_router:
                        # Residual delta on top of Donor B's own frozen router!
                        r_logits = fblk["moe"].router(u_foreign) + self.meta_router[k](torch.cat([hx, u_foreign], dim=-1))
                    y_foreign, probs = _run_frozen_moe_differentiable(
                        fblk["moe"], u_foreign, router_logits=r_logits, perm=perm
                    )
                else:
                    # Routerless bypass control: zero foreign expert weights!
                    u_foreign = self.bypass_ln[k](e_in)
                    y_foreign = u_foreign
                    probs = None

                z = y_foreign if z is None else (z + y_foreign)
                dy = self.dec_ln[k](y_foreign)
                delta_a = self.dec_skip[k](dy) + self.dec_mlp[k](dy)
                if mix_alpha is not None:
                    x = x_mid + (1.0 - mix_alpha) * y_native + mix_alpha * delta_a
                else:
                    g = torch.tanh(self.out_gate[k])
                    x = x_mid + y_native + g * delta_a
                if return_latents:
                    latents[li] = {"u_foreign": u_foreign, "y_foreign": y_foreign, "probs": probs, "delta_a": delta_a}
            else:
                x = x_mid + y_native

        logits = rec.head(rec.ln_f(x))
        return (logits, latents) if return_latents else logits


@torch.no_grad()
def capture_donor_targets(donor: ToyMoELM, ids: torch.Tensor) -> dict[int, dict[str, torch.Tensor]]:
    """Capture Donor B's exact post-LN expert input ``u``, router ``probs``, and MoE output ``y``
    at every layer (used ONLY during Stage-1 calibration alignment, never at inference)."""
    T = ids.shape[1]
    causal = torch.ones(T, T, dtype=torch.bool, device=ids.device).triu(1)
    x = donor.tok(ids) + donor.pos(torch.arange(T, device=ids.device))
    out: dict[int, dict[str, torch.Tensor]] = {}
    for li, blk in enumerate(donor.layers):
        h = blk.ln1(x)
        x_mid = x + blk.attn(h, h, h, attn_mask=causal, need_weights=False)[0]
        u = blk.ln2(x_mid)
        y, probs = _run_frozen_moe_differentiable(blk.moe, u)
        x = x_mid + y
        out[li] = {"u": u.detach(), "probs": probs.detach(), "y": y.detach()}
    return out
