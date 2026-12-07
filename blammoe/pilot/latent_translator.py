"""End-to-End 30B Routed-MoE Translators & True Vertically-Causal Latent Transformer (Zero MSE Ridge).

Breaks free of the frozen WP4 MSE ridge bottleneck (which our Toy Split-Composition benchmark
proved kills cross-model compositional transfer) by operating directly on fit-standardized raw
donor routed-only MoE outputs ``H_raw [M, K, D_donor]`` (Rule 8 clean) with end-to-end task
gradients through the receiver's frozen 4-bit backbone:

1. ``E2ELowRankIndepTranslator``: independent per-layer additive low-rank translator
   ``x_l' = x_l + g_l(x_l, conf) * U_l(GELU(V_l(u_l)))`` with per-layer cross-depth attention
   over ``K`` donor routed-MoE depths (zero vertical cross-layer coordination).
2. ``VerticallyCausalLatentTranslator``: a genuine multi-layer **Latent Transformer** operating
   100% in activation space (zero text, zero vocabulary, zero MSE ridge):
   - **Donor Latent Encoder** (``n_enc=2`` pre-norm Transformer blocks with SwiGLU FFN) encodes
     all ``K`` donor routed-MoE depth tokens (+ optional causal partner confidence token) into
     donor latent memory ``D_enc [M, K_tok, d_lat]``.
   - **Vertically-Causal Receiver Latent Decoder** (``n_dec=2`` pre-norm Transformer decoder
     blocks with causal vertical self-attention across receiver layers ``<= l``, cross-attention
     to ``D_enc``, and SwiGLU FFN) runs strictly online from bottom to top of the receiver stack
     with zero lookahead to upper receiver layers, making training and live generation 100%
     identical!

``E2ELowRankIndepTranslator`` and ``VerticallyCausalLatentTranslator`` zero-initialize their final
output projections (``OutUp`` / ``up``) so step-0 behavior is bit-for-bit identical to the frozen
solo receiver. ``LatentDecisionTransformer`` initializes ``gate_bias = -null_bias_init`` (default
``-2.2 -> g ~= 0.10``) over WP4-aligned predictions (NOT exact step-0 identity).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.pilot import midprobe

LN2 = math.log(2.0)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w2(self.drop(F.silu(self.w1(x)) * self.w3(x))))


class DonorLatentEncoderBlock(nn.Module):
    def __init__(self, d_lat: int, n_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_lat)
        self.attn = nn.MultiheadAttention(d_lat, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_lat)
        self.ffn = SwiGLUFFN(d_lat, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.ln1(x)
        x = x + self.drop(self.attn(xn, xn, xn, need_weights=False)[0])
        x = x + self.ffn(self.ln2(x))
        return x


class VerticallyCausalDecoderBlock(nn.Module):
    """Single vertically-causal Transformer decoder block:
    1. Causal self-attention from current receiver layer token ``z [M, 1, d_lat]`` to the growing
       vertical history ``kv [M, ri+1, d_lat]`` (strictly receiver layers ``<= l``!).
    2. Cross-attention from ``z [M, 1, d_lat]`` to Donor Latent Memory ``mem [M, K_tok, d_lat]``.
    3. SwiGLU FFN."""

    def __init__(self, d_lat: int, n_heads: int, d_ff: int, dropout: float = 0.15):
        super().__init__()
        self.ln_self = nn.LayerNorm(d_lat)
        self.self_attn = nn.MultiheadAttention(d_lat, n_heads, dropout=dropout, batch_first=True)
        self.ln_cross = nn.LayerNorm(d_lat)
        self.cross_attn = nn.MultiheadAttention(d_lat, n_heads, dropout=dropout, batch_first=True)
        self.ln_ffn = nn.LayerNorm(d_lat)
        self.ffn = SwiGLUFFN(d_lat, d_ff, dropout=dropout)
        self.drop = nn.Dropout(dropout)

    def forward_step(
        self, z: torch.Tensor, kv_hist: torch.Tensor, donor_mem: torch.Tensor
    ) -> torch.Tensor:
        zn = self.ln_self(z)
        kvn = self.ln_self(kv_hist)
        z = z + self.drop(self.self_attn(zn, kvn, kvn, need_weights=False)[0])
        z = z + self.drop(self.cross_attn(self.ln_cross(z), donor_mem, donor_mem, need_weights=False)[0])
        z = z + self.ffn(self.ln_ffn(z))
        return z


class E2ELowRankIndepTranslator(nn.Module):
    """Independent per-layer additive low-rank cross-model translator (ZERO MSE ridge, ZERO
    vertical cross-layer coordination). Serves as the direct control against
    ``VerticallyCausalLatentTranslator``."""

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_slots: int,
        *,
        rank: int = 64,
        d_attn: int = 32,
        conf_dim: int = 0,
        dropout: float = 0.15,
        gate_bias_init: float = -1.5,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self.d_reader = d_reader
        self.d_donor = d_donor
        self.n_slots = n_slots
        self.rank = rank
        self.conf_dim = int(conf_dim)

        self.ln_x = nn.ModuleDict({str(l): nn.LayerNorm(d_reader) for l in self.layers})
        self.slot_bias = nn.ParameterDict({str(l): nn.Parameter(torch.zeros(n_slots)) for l in self.layers})
        self.slot_q = nn.ModuleDict({str(l): nn.Linear(d_reader, d_attn, bias=False) for l in self.layers})
        self.slot_k = nn.ModuleDict({str(l): nn.Linear(d_donor, d_attn, bias=False) for l in self.layers})
        self.gate_lin = nn.ModuleDict({str(l): nn.Linear(d_reader + self.conf_dim, 1, bias=True) for l in self.layers})
        self.down = nn.ModuleDict({str(l): nn.Linear(d_donor, rank, bias=True) for l in self.layers})
        self.up = nn.ModuleDict({str(l): nn.Linear(rank, d_reader, bias=False) for l in self.layers})
        self.drop = nn.Dropout(dropout)
        for l in self.layers:
            sl = str(l)
            nn.init.zeros_(self.gate_lin[sl].weight)
            nn.init.constant_(self.gate_lin[sl].bias, gate_bias_init)
            nn.init.zeros_(self.up[sl].weight)  # exact zero delta at step 0

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def begin_pass(self, h_donor: torch.Tensor, conf: torch.Tensor | None = None) -> dict:
        return {"h_donor": h_donor.float(), "conf": None if conf is None else conf.float()}

    def step_layer(
        self, layer: int, x: torch.Tensor, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sl = str(layer)
        xn = self.ln_x[sl](x.float())
        hd = state["h_donor"]
        q = self.drop(self.slot_q[sl](xn))
        k = self.slot_k[sl](hd)
        att_logits = self.slot_bias[sl][None, :] + (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(q.shape[-1])
        a = F.softmax(att_logits, dim=-1)
        u = (a.unsqueeze(-1) * hd).sum(dim=1)
        delta = self.up[sl](self.drop(F.gelu(self.down[sl](self.drop(u)))))
        if self.conf_dim > 0 and state["conf"] is not None:
            g_in = torch.cat([xn, state["conf"]], dim=-1)
        else:
            g_in = xn
        g = torch.sigmoid(self.gate_lin[sl](g_in))
        x_out = x + (g * delta).to(x.dtype)
        return x_out, g


class VerticallyCausalLatentTranslator(nn.Module):
    """True Multi-Layer Latent Transformer operating 100% in activation space (ZERO text,
    ZERO vocabulary, ZERO frozen MSE ridge, strictly vertically causal across receiver layers)."""

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_slots: int,
        *,
        d_lat: int = 256,
        n_heads: int = 4,
        n_enc: int = 2,
        n_dec: int = 2,
        d_ff: int = 512,
        rank: int = 64,
        conf_dim: int = 0,
        dropout: float = 0.15,
        gate_bias_init: float = -1.5,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self._layer_idx = {l: i for i, l in enumerate(self.layers)}
        self.d_reader = d_reader
        self.d_donor = d_donor
        self.n_slots = n_slots
        self.d_lat = d_lat
        self.n_enc = n_enc
        self.n_dec = n_dec
        self.rank = rank
        self.conf_dim = int(conf_dim)

        # Donor Latent Encoder (2 Transformer layers over K donor routed-MoE depths + optional conf token)
        self.donor_proj = nn.Linear(d_donor, d_lat, bias=True)
        self.donor_ln_in = nn.LayerNorm(d_lat)
        self.donor_depth_emb = nn.Parameter(torch.randn(n_slots, d_lat) * 0.02)
        if self.conf_dim > 0:
            self.conf_proj = nn.Linear(self.conf_dim, d_lat, bias=True)
            self.conf_tok_emb = nn.Parameter(torch.randn(1, d_lat) * 0.02)
        self.donor_enc = nn.ModuleList(
            [DonorLatentEncoderBlock(d_lat, n_heads, d_ff, dropout=dropout) for _ in range(n_enc)]
        )
        self.donor_ln_out = nn.LayerNorm(d_lat)

        # Receiver layer low-rank input & output interfaces + depth embeddings
        self.recv_ln_x = nn.ModuleDict({str(l): nn.LayerNorm(d_reader) for l in self.layers})
        self.recv_in_down = nn.ModuleDict({str(l): nn.Linear(d_reader, rank, bias=True) for l in self.layers})
        self.recv_in_up = nn.ModuleDict({str(l): nn.Linear(rank, d_lat, bias=False) for l in self.layers})
        self.recv_depth_emb = nn.Parameter(torch.randn(len(self.layers), d_lat) * 0.02)

        # Vertically-Causal Receiver Latent Decoder (2 Transformer decoder blocks)
        self.dec_blocks = nn.ModuleList(
            [VerticallyCausalDecoderBlock(d_lat, n_heads, d_ff, dropout=dropout) for _ in range(n_dec)]
        )
        self.dec_ln_out = nn.LayerNorm(d_lat)

        # Per-layer low-rank additive output projections (zero-init!) + sigmoid gates
        self.out_down = nn.ModuleDict({str(l): nn.Linear(d_lat, rank, bias=True) for l in self.layers})
        self.out_up = nn.ModuleDict({str(l): nn.Linear(rank, d_reader, bias=False) for l in self.layers})
        self.gate_lin = nn.ModuleDict({str(l): nn.Linear(d_lat, 1, bias=True) for l in self.layers})
        self.drop = nn.Dropout(dropout)

        for l in self.layers:
            sl = str(l)
            nn.init.zeros_(self.out_up[sl].weight)  # exact step-0 parity with solo receiver!
            nn.init.zeros_(self.gate_lin[sl].weight)
            nn.init.constant_(self.gate_lin[sl].bias, gate_bias_init)

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def begin_pass(self, h_donor: torch.Tensor, conf: torch.Tensor | None = None) -> dict:
        """Encode Donor's ``K`` routed-MoE depth states once per forward pass and initialize
        an empty per-decoder-layer vertical KV cache (strictly causal over receiver depth!)."""
        hd = h_donor.float()  # [M, K, D_donor]
        toks = self.donor_ln_in(self.donor_proj(self.drop(hd))) + self.donor_depth_emb.unsqueeze(0)
        if self.conf_dim > 0 and conf is not None:
            ctok = (self.conf_proj(conf.float()) + self.conf_tok_emb).unsqueeze(1)  # [M, 1, d_lat]
            toks = torch.cat([toks, ctok], dim=1)
        for blk in self.donor_enc:
            toks = blk(toks)
        mem = self.donor_ln_out(toks)  # [M, K_tok, d_lat]
        return {
            "donor_mem": mem,
            "vcache": [[] for _ in range(self.n_dec)],
        }

    def step_layer(
        self, layer: int, x: torch.Tensor, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vertically-causal online step at receiver layer ``layer``."""
        sl = str(layer)
        ri = self._layer_idx[layer]
        xn = self.recv_ln_x[sl](x.float())
        q = self.recv_in_up[sl](self.drop(F.gelu(self.recv_in_down[sl](xn)))) + self.recv_depth_emb[ri].unsqueeze(0)
        z = q.unsqueeze(1)  # [M, 1, d_lat]

        mem = state["donor_mem"]
        vcache = state["vcache"]
        for di, blk in enumerate(self.dec_blocks):
            vcache[di].append(z)
            kv = torch.cat(vcache[di], dim=1)  # [M, ri+1, d_lat] — strictly layers <= layer!
            z = blk.forward_step(z, kv, mem)

        z_out = self.dec_ln_out(z.squeeze(1))  # [M, d_lat]
        delta = self.out_up[sl](self.drop(F.gelu(self.out_down[sl](z_out))))  # [M, D_reader]
        g = torch.sigmoid(self.gate_lin[sl](z_out))  # [M, 1]
        x_out = x + (g * delta).to(x.dtype)
        return x_out, g


class VerticallyCausalLatentHybrid(nn.Module):
    """True 4-Layer Vertically-Causal Latent Transformer combining:
    1. A 2-layer Donor Latent Encoder + 2-layer Vertically-Causal Receiver Latent Decoder
       operating 100% in activation space (zero text, zero vocabulary, strict depth causality).
    2. Dual-path injection at each active receiver hub ``l``:
       - Path A: Latent-Transformer-routed mixture over frozen WP4-aligned basis ``p_{l,1..K}``,
         guided by donor latent cross-attention + vertical receiver self-attention + geometric
         agreement cues ``[cos(x, p_k), rel_dist(x, p_k)]``.
       - Path B: Zero-initialized low-rank nonlinear residual ``g_nl * OutUp_l(GELU(OutDown_l(z)))``
         enabling activation-space transformations strictly beyond the frozen MSE ridge convex hull!"""

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_slots: int,
        W_eff: dict[int, torch.Tensor],
        b_eff: dict[int, torch.Tensor],
        *,
        d_lat: int = 128,
        n_heads: int = 4,
        n_enc: int = 2,
        n_dec: int = 2,
        d_ff: int = 256,
        rank: int = 24,
        conf_dim: int = 0,
        dropout: float = 0.20,
        mix_bias_init: float = -2.6,
        nl_bias_init: float = -2.0,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self._layer_idx = {l: i for i, l in enumerate(self.layers)}
        self.d_reader = d_reader
        self.d_donor = d_donor
        self.n_slots = n_slots
        self.d_lat = d_lat
        self.n_enc = n_enc
        self.n_dec = n_dec
        self.rank = rank
        self.conf_dim = int(conf_dim)

        # Register frozen WP4 ridge maps as non-trainable buffers (only for active layers!)
        for l in self.layers:
            self.register_buffer(f"W_{l}", W_eff[l].detach().clone())
            self.register_buffer(f"b_{l}", b_eff[l].detach().clone())

        # Donor Latent Encoder
        self.donor_proj = nn.Linear(d_donor, d_lat, bias=True)
        self.donor_ln_in = nn.LayerNorm(d_lat)
        self.donor_depth_emb = nn.Parameter(torch.randn(n_slots, d_lat) * 0.02)
        if self.conf_dim > 0:
            self.conf_proj = nn.Linear(self.conf_dim, d_lat, bias=True)
            self.conf_tok_emb = nn.Parameter(torch.randn(1, d_lat) * 0.02)
        self.donor_enc = nn.ModuleList(
            [DonorLatentEncoderBlock(d_lat, n_heads, d_ff, dropout=dropout) for _ in range(n_enc)]
        )
        self.donor_ln_out = nn.LayerNorm(d_lat)

        # Receiver interface: compressed x_l + geometric agreement cues [2 * K]
        self.recv_ln_x = nn.ModuleDict({str(l): nn.LayerNorm(d_reader) for l in self.layers})
        self.recv_in_down = nn.ModuleDict({str(l): nn.Linear(d_reader, rank, bias=True) for l in self.layers})
        self.recv_in_up = nn.ModuleDict({str(l): nn.Linear(rank, d_lat, bias=False) for l in self.layers})
        self.geom_proj = nn.ModuleDict({str(l): nn.Linear(2 * n_slots, d_lat, bias=True) for l in self.layers})
        self.recv_depth_emb = nn.Parameter(torch.randn(len(self.layers), d_lat) * 0.02)

        # Vertically-Causal Receiver Latent Decoder
        self.dec_blocks = nn.ModuleList(
            [VerticallyCausalDecoderBlock(d_lat, n_heads, d_ff, dropout=dropout) for _ in range(n_dec)]
        )
        self.dec_ln_out = nn.LayerNorm(d_lat)

        # Dual-path heads: WP4 slot routing + mix gate + zero-init nonlinear residual delta
        self.slot_head = nn.ModuleDict({str(l): nn.Linear(d_lat, n_slots, bias=True) for l in self.layers})
        self.mix_gate = nn.ModuleDict({str(l): nn.Linear(d_lat, 1, bias=True) for l in self.layers})
        self.nl_gate = nn.ModuleDict({str(l): nn.Linear(d_lat, 1, bias=True) for l in self.layers})
        self.out_down = nn.ModuleDict({str(l): nn.Linear(d_lat, rank, bias=True) for l in self.layers})
        self.out_up = nn.ModuleDict({str(l): nn.Linear(rank, d_reader, bias=False) for l in self.layers})
        self.drop = nn.Dropout(dropout)

        for l in self.layers:
            sl = str(l)
            nn.init.normal_(self.slot_head[sl].weight, std=0.01)
            nn.init.zeros_(self.slot_head[sl].bias)
            nn.init.normal_(self.mix_gate[sl].weight, std=0.01)
            nn.init.constant_(self.mix_gate[sl].bias, mix_bias_init)
            nn.init.zeros_(self.nl_gate[sl].weight)
            nn.init.constant_(self.nl_gate[sl].bias, nl_bias_init)
            nn.init.zeros_(self.out_up[sl].weight)  # exact zero nonlinear delta at step 0

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def begin_pass(
        self,
        h_donor: torch.Tensor,
        conf: torch.Tensor | None = None,
        h_donor_raw: torch.Tensor | None = None,
    ) -> dict:
        hd = h_donor.float()
        toks = self.donor_ln_in(self.donor_proj(self.drop(hd))) + self.donor_depth_emb.unsqueeze(0)
        if self.conf_dim > 0 and conf is not None:
            ctok = (self.conf_proj(conf.float()) + self.conf_tok_emb).unsqueeze(1)
            toks = torch.cat([toks, ctok], dim=1)
        for blk in self.donor_enc:
            toks = blk(toks)
        mem = self.donor_ln_out(toks)
        return {
            "donor_mem": mem,
            "h_raw": h_donor if h_donor_raw is None else h_donor_raw,
            "vcache": [[] for _ in range(self.n_dec)],
        }

    def step_layer(
        self, layer: int, x: torch.Tensor, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sl = str(layer)
        ri = self._layer_idx[layer]
        Wl = getattr(self, f"W_{layer}")
        bl = getattr(self, f"b_{layer}")
        h_raw = state["h_raw"].to(device=x.device, dtype=Wl.dtype)
        preds = (torch.einsum("mkd,kdo->mko", h_raw, Wl) + bl[None, :, :]).float()  # [M, K, D_r]
        xf = x.float()
        x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = F.cosine_similarity(xf.unsqueeze(1), preds, dim=-1)  # [M, K]
        rel_d = (preds - xf.unsqueeze(1)).norm(dim=-1) / x_norm    # [M, K]
        g_feat = torch.cat([cos, rel_d], dim=-1)                   # [M, 2K]

        xn = self.recv_ln_x[sl](xf)
        q = (
            self.recv_in_up[sl](self.drop(F.gelu(self.recv_in_down[sl](xn))))
            + self.geom_proj[sl](g_feat)
            + self.recv_depth_emb[ri].unsqueeze(0)
        )
        z = q.unsqueeze(1)
        mem = state["donor_mem"]
        vcache = state["vcache"]
        for di, blk in enumerate(self.dec_blocks):
            vcache[di].append(z)
            kv = torch.cat(vcache[di], dim=1)
            z = blk.forward_step(z, kv, mem)

        z_out = self.dec_ln_out(z.squeeze(1))
        a = F.softmax(self.slot_head[sl](z_out), dim=-1)          # [M, K]
        p_mix = (a.unsqueeze(-1) * preds).sum(dim=1)              # [M, D_r]
        g_mix = torch.sigmoid(self.mix_gate[sl](z_out))           # [M, 1]
        delta_nl = self.out_up[sl](self.drop(F.gelu(self.out_down[sl](z_out))))
        g_nl = torch.sigmoid(self.nl_gate[sl](z_out))             # [M, 1]
        x_out = x + (g_mix * (p_mix - xf) + g_nl * delta_nl).to(x.dtype)
        return x_out, g_mix


class LatentDecisionTransformer(nn.Module):
    """Lean 4-Layer Vertically-Causal Activation-Space Latent Decision Transformer (~430k params for
    23 Nemotron MoE layers; exact count 430,280 with default d_lat=64, d_recv_proj=32).

    Follows the owner's vision of a non-generative latent decision model operating strictly in
    activation space across ALL receiver MoE layers (e.g. all 23 Nemotron MoE layers) without a
    high-dimensional residual memorizer:
    - **Donor Latent Encoder** (``n_enc=2`` Transformer blocks, ``d_lat=64``, 4 heads, SwiGLU)
      synthesizes the donor's ``K`` routed-MoE depth vectors (+ causal confidence token) into
      Donor Latent Memory ``D_enc [M, K_tok, 64]``.
    - **Vertically-Causal Receiver Latent Decoder** (``n_dec=2`` Transformer decoder blocks)
      steps online across receiver layers ``l_0 < l_1 < ... < l_{R-1}``, combining scale-invariant
      geometric agreement ``[cos, log_nr, rel_dist, log_x]`` + shared low-rank receiver summary
      with causal self-attention over earlier receiver layers ``<= l`` (ablated cleanly via
      ``reset_vertical=True``) and cross-attention over ``D_enc``.
    - Outputs per-layer slot routing weights ``w_k`` and gate ``g_l`` over the WP4-aligned
      routed-MoE basis ``p_{l,k}``."""

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_slots: int,
        W_eff: dict[int, torch.Tensor],
        b_eff: dict[int, torch.Tensor],
        *,
        d_lat: int = 64,
        n_heads: int = 4,
        n_enc: int = 2,
        n_dec: int = 2,
        d_ff: int = 128,
        d_recv_proj: int = 32,
        conf_dim: int = 0,
        dropout: float = 0.15,
        null_bias_init: float = 2.2,
        reset_vertical: bool = False,
        geom_only: bool = False,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self._layer_idx = {l: i for i, l in enumerate(self.layers)}
        self.d_reader = d_reader
        self.d_donor = d_donor
        self.n_slots = n_slots
        self.d_lat = d_lat
        self.n_enc = n_enc
        self.n_dec = n_dec
        self.conf_dim = int(conf_dim)
        self.reset_vertical = bool(reset_vertical)
        self.geom_only = bool(geom_only)

        for l in self.layers:
            self.register_buffer(f"W_{l}", W_eff[l].detach().clone())
            self.register_buffer(f"b_{l}", b_eff[l].detach().clone())
            self.register_buffer(f"xrms_{l}", torch.tensor(1.0))

        # Donor Latent Encoder (n_enc Transformer blocks over K donor depths + optional conf token)
        self.donor_proj = nn.Linear(2 if self.geom_only else d_donor, d_lat, bias=True)
        self.donor_ln_in = nn.LayerNorm(d_lat)
        self.donor_depth_emb = nn.Parameter(torch.randn(n_slots, d_lat) * 0.02)
        if self.conf_dim > 0:
            self.conf_proj = nn.Linear(self.conf_dim, d_lat, bias=True)
            self.conf_tok_emb = nn.Parameter(torch.randn(1, d_lat) * 0.02)
        self.donor_enc = nn.ModuleList(
            [DonorLatentEncoderBlock(d_lat, n_heads, d_ff, dropout=dropout) for _ in range(n_enc)]
        )
        self.donor_ln_out = nn.LayerNorm(d_lat)

        # Shared lean receiver encoder + geometric cue encoder + depth embeddings
        if not self.geom_only:
            self.recv_ln = nn.LayerNorm(d_reader)
            self.recv_proj = nn.Linear(d_reader, d_recv_proj, bias=False)
            self.recv_to_lat = nn.Linear(d_recv_proj + 4 * n_slots, d_lat, bias=True)
        else:
            self.recv_ln = None
            self.recv_proj = None
            self.recv_to_lat = nn.Linear(4 * n_slots, d_lat, bias=True)
        self.recv_depth_emb = nn.Parameter(torch.randn(len(self.layers), d_lat) * 0.02)

        # Vertically-Causal Receiver Latent Decoder (2 Transformer decoder blocks)
        self.dec_blocks = nn.ModuleList(
            [VerticallyCausalDecoderBlock(d_lat, n_heads, d_ff, dropout=dropout) for _ in range(n_dec)]
        )
        self.dec_ln_out = nn.LayerNorm(d_lat)

        # Per-layer compact bias + shared geometric MLP + latent decision heads
        self.slot_bias = nn.Parameter(torch.zeros(len(self.layers), n_slots))
        self.gate_bias = nn.Parameter(torch.full((len(self.layers),), -float(null_bias_init)))
        self.slot_geom = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Dropout(dropout), nn.Linear(24, 1))
        self.gate_geom = nn.Sequential(nn.Linear(4, 24), nn.GELU(), nn.Dropout(dropout), nn.Linear(24, 1))
        self.slot_head = nn.Linear(d_lat, n_slots, bias=False)
        self.gate_head = nn.Linear(d_lat, 1, bias=False)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.slot_geom[-1].weight, std=0.01)
        nn.init.zeros_(self.slot_geom[-1].bias)
        nn.init.normal_(self.gate_geom[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_geom[-1].bias)
        nn.init.normal_(self.slot_head.weight, std=0.01)
        nn.init.normal_(self.gate_head.weight, std=0.01)

    @torch.no_grad()
    def set_x_rms(self, x_fit_by_layer: dict[int, torch.Tensor]) -> None:
        for l in self.layers:
            if l in x_fit_by_layer:
                rms = float(x_fit_by_layer[l].float().norm(dim=-1).mean().clamp_min(1e-6))
                getattr(self, f"xrms_{l}").fill_(rms)

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def begin_pass(
        self,
        h_donor: torch.Tensor,
        conf: torch.Tensor | None = None,
        h_donor_raw: torch.Tensor | None = None,
    ) -> dict:
        hd = h_donor.float()
        if self.geom_only:
            rms_d = hd.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt().log()
            abs_d = hd.abs().mean(dim=-1, keepdim=True)
            d_in = torch.cat([rms_d, abs_d], dim=-1)  # [M, K, 2]
        else:
            d_in = self.drop(hd)
        toks = self.donor_ln_in(self.donor_proj(d_in)) + self.donor_depth_emb.unsqueeze(0)
        if self.conf_dim > 0 and conf is not None:
            ctok = (self.conf_proj(conf.float()) + self.conf_tok_emb).unsqueeze(1)
            toks = torch.cat([toks, ctok], dim=1)
        for blk in self.donor_enc:
            toks = blk(toks)
        mem = self.donor_ln_out(toks)
        return {
            "donor_mem": mem,
            "h_raw": h_donor if h_donor_raw is None else h_donor_raw,
            "vcache": [[] for _ in range(self.n_dec)],
        }

    def step_layer(
        self, layer: int, x: torch.Tensor, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ri = self._layer_idx[layer]
        Wl = getattr(self, f"W_{layer}")
        bl = getattr(self, f"b_{layer}")
        xrms = getattr(self, f"xrms_{layer}")
        h_raw = state["h_raw"].to(device=x.device, dtype=Wl.dtype)
        preds = (torch.einsum("mkd,kdo->mko", h_raw, Wl) + bl[None, :, :]).float()  # [M, K, D_r]
        xf = x.float()
        x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_norm = preds.norm(dim=-1).clamp_min(1e-6)
        cos = F.cosine_similarity(xf.unsqueeze(1), preds, dim=-1)
        log_nr = torch.log(p_norm / x_norm)
        rel_d = (preds - xf.unsqueeze(1)).norm(dim=-1) / x_norm
        log_x = torch.log(x_norm / xrms.clamp_min(1e-6)).expand_as(cos)
        gf = torch.stack([cos, log_nr, rel_d, log_x], dim=-1)  # [M, K, 4]

        if self.geom_only:
            q = self.recv_to_lat(gf.reshape(xf.shape[0], -1)) + self.recv_depth_emb[ri].unsqueeze(0)
        else:
            xr = self.drop(self.recv_proj(self.recv_ln(xf)))  # [M, d_recv_proj]
            q = self.recv_to_lat(torch.cat([xr, gf.reshape(xf.shape[0], -1)], dim=-1)) + self.recv_depth_emb[ri].unsqueeze(0)
        z = q.unsqueeze(1)  # [M, 1, d_lat]

        mem = state["donor_mem"]
        vcache = state["vcache"]
        for di, blk in enumerate(self.dec_blocks):
            if self.reset_vertical:
                kv = z  # Ablation: zero vertical cross-layer self-attention memory!
            else:
                vcache[di].append(z)
                kv = torch.cat(vcache[di], dim=1)  # Strictly causal over receiver layers <= layer!
            z = blk.forward_step(z, kv, mem)

        z_out = self.dec_ln_out(z.squeeze(1))  # [M, d_lat]
        s_slots = self.slot_bias[ri][None, :] + self.slot_geom(gf).squeeze(-1) + self.slot_head(z_out)
        a = F.softmax(s_slots, dim=-1)  # [M, K]
        p_mix = (a.unsqueeze(-1) * preds).sum(dim=1)  # [M, D_r]
        g_mix_f = (a.unsqueeze(-1) * gf).sum(dim=1)   # [M, 4]
        g = torch.sigmoid(self.gate_bias[ri] + self.gate_geom(g_mix_f) + self.gate_head(z_out))  # [M, 1]
        x_out = x + (g * (p_mix - xf)).to(x.dtype)
        return x_out, g


class GeomScalarGate(nn.Module):
    """Minimal ~240-parameter linear geometric gate baseline (Gauntlet Opus M3 control).

    Uses the EXACT SAME frozen WP4 ridge buffers (`W_l, b_l, xrms_l`) and 4-dim per-slot geometry
    `[cos, log_nr, rel_d, log_x]` (+ optional 3-dim donor confidence) as `LatentDecisionTransformer`,
    with ZERO Transformer blocks, ZERO donor encoder, ZERO vertical state, and ZERO hidden layers:
      - `s_slots[l, k] = slot_bias[l, k] + gf[k] @ slot_w`
      - `g[l] = sigmoid(gate_bias[l] + g_mix @ gate_w + conf @ gate_conf)`
    Total trainable parameters for 23 Nemotron layers × 9 slots: `23*9 + 4 + 23 + 4 + 3 = 241`."""

    accepts_raw = True

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_slots: int,
        W_eff: dict[int, torch.Tensor],
        b_eff: dict[int, torch.Tensor],
        *,
        conf_dim: int = 3,
        null_bias_init: float = 2.0,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self._layer_idx = {l: i for i, l in enumerate(self.layers)}
        self._layer_set = set(self.layers)
        self.d_reader = int(d_reader)
        self.d_donor = int(d_donor)
        self.n_slots = int(n_slots)
        self.conf_dim = int(conf_dim)

        for l in self.layers:
            self.register_buffer(f"W_{l}", W_eff[l].detach().to(torch.bfloat16).contiguous())
            self.register_buffer(f"b_{l}", b_eff[l].detach().to(torch.bfloat16).contiguous())
            self.register_buffer(f"xrms_{l}", torch.tensor(1.0, dtype=torch.float32))

        self.slot_bias = nn.Parameter(torch.zeros(len(self.layers), self.n_slots))
        self.slot_w = nn.Parameter(torch.zeros(4))
        self.gate_bias = nn.Parameter(torch.full((len(self.layers),), -float(null_bias_init)))
        self.gate_w = nn.Parameter(torch.zeros(4))
        if self.conf_dim > 0:
            self.gate_conf = nn.Parameter(torch.zeros(self.conf_dim))
        else:
            self.gate_conf = None

    @torch.no_grad()
    def set_x_rms(self, x_fit_by_layer: dict[int, torch.Tensor]) -> None:
        for l in self.layers:
            if l in x_fit_by_layer:
                rms = float(x_fit_by_layer[l].float().norm(dim=-1).mean().clamp_min(1e-6))
                getattr(self, f"xrms_{l}").fill_(rms)

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def begin_pass(
        self,
        h_donor: torch.Tensor,
        conf: torch.Tensor | None = None,
        h_donor_raw: torch.Tensor | None = None,
    ) -> dict:
        return {
            "h_raw": h_donor if h_donor_raw is None else h_donor_raw,
            "conf": None if conf is None else conf.float(),
        }

    def step_layer(
        self, layer: int, x: torch.Tensor, state: dict
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ri = self._layer_idx[layer]
        Wl = getattr(self, f"W_{layer}")
        bl = getattr(self, f"b_{layer}")
        xrms = getattr(self, f"xrms_{layer}")
        h_raw = state["h_raw"].to(device=x.device, dtype=Wl.dtype)
        preds = (torch.einsum("mkd,kdo->mko", h_raw, Wl) + bl[None, :, :]).float()
        xf = x.float()
        x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_norm = preds.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = F.cosine_similarity(xf.unsqueeze(1), preds, dim=-1)
        log_nr = torch.log(p_norm.squeeze(-1) / x_norm)
        rel_d = (preds - xf.unsqueeze(1)).norm(dim=-1) / x_norm
        log_x = torch.log(x_norm / xrms.clamp_min(1e-6)).expand_as(cos)
        gf = torch.stack([cos, log_nr, rel_d, log_x], dim=-1)  # [M, K, 4]

        s_slots = self.slot_bias[ri][None, :] + (gf * self.slot_w).sum(dim=-1)
        a = F.softmax(s_slots, dim=-1)
        p_mix = (a.unsqueeze(-1) * preds).sum(dim=1)
        g_mix = (a.unsqueeze(-1) * gf).sum(dim=1)
        g_logit = self.gate_bias[ri] + (g_mix * self.gate_w).sum(dim=-1, keepdim=True)
        if self.gate_conf is not None and state["conf"] is not None:
            g_logit = g_logit + (state["conf"].to(x.device) * self.gate_conf).sum(dim=-1, keepdim=True)
        g = torch.sigmoid(g_logit)
        x_out = x + (g * (p_mix - xf)).to(x.dtype)
        return x_out, g


def propagate_translators_batch(
    stack,
    translators: Sequence[nn.Module],
    base_h: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    h_donors: Sequence[torch.Tensor],
    confs: Sequence[torch.Tensor | None],
    layers: Sequence[int],
    *,
    h_donors_raw: Sequence[torch.Tensor | None] | None = None,
    return_gates: bool = False,
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None]:
    """Propagate ``C`` independent translators simultaneously in one ``[C, M, D]`` forward pass
    through the frozen receiver backbone, sharing Pass-1 past capture & 4-bit weight dequantization."""
    C = len(translators)
    layers = sorted(set(layers))
    min_l = layers[0]
    layer_set = set(layers)
    g_acc = {l: [] for l in layers} if return_gates else None
    states = []
    for ci, tr in enumerate(translators):
        hr = None if h_donors_raw is None else h_donors_raw[ci]
        if isinstance(tr, (VerticallyCausalLatentHybrid, LatentDecisionTransformer)) or getattr(tr, "accepts_raw", False):
            states.append(tr.begin_pass(h_donors[ci], confs[ci], h_donor_raw=hr))
        else:
            states.append(tr.begin_pass(h_donors[ci], confs[ci]))

    def _apply(ell: int, h_cm: torch.Tensor) -> torch.Tensor:
        outs = []
        for ci, tr in enumerate(translators):
            ho, g = tr.step_layer(ell, h_cm[ci], states[ci])
            outs.append(ho)
            if return_gates:
                g_acc[ell].append(g.detach().cpu())
        return torch.stack(outs, dim=0)

    h = base_h.detach().unsqueeze(0).expand(C, -1, -1)
    h = _apply(min_l, h)
    for li in range(min_l + 1, stack.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return midprobe._step_block_1tok(stack, _li, h_in, past.get(_li), win_idx, pos_idx)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
        else:
            h = midprobe._step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
        if li in layer_set:
            h = _apply(li, h)
    return h, g_acc


@torch.no_grad()
def eval_translators(
    stack,
    translators: dict[str, nn.Module],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    tgts: Sequence[Sequence[int]],
    layers: Sequence[int],
    donor_tensors: dict[str, torch.Tensor],  # {cond_name: [N, K, D_donor]} on CPU
    conf_tensors: dict[str, torch.Tensor | None],  # {cond_name: [N, C_conf] | None} on CPU
    pad: int,
    *,
    donor_raw_tensors: dict[str, torch.Tensor | None] | None = None,
    batch_windows: int = 16,
    cond_batch: int = 4,
    return_logits: bool = False,
) -> dict:
    """Evaluate any number of translator conditions + solo ``base`` in matched batches.
    Returns exact per-token NLL (nats), gate openness by layer, and optionally top-1 predictions."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = list(translators.keys())
    for tr in translators.values():
        tr.eval()

    nats_out: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in cond_names}
    top1_out: dict[str, list[torch.Tensor]] = ({"base": []} | {k: [] for k in cond_names}) if return_logits else {}
    gates_sum: dict[str, dict[int, float]] = {k: {l: 0.0 for l in layers} for k in cond_names}
    n_tok_total = 0

    off = 0
    for i0 in range(0, len(rows), batch_windows):
        sub_rows = rows[i0 : i0 + batch_windows]
        sub_pos = pos[i0 : i0 + batch_windows]
        sub_tgts = tgts[i0 : i0 + batch_windows]
        targets = torch.tensor([t for ts in sub_tgts for t in ts], dtype=torch.long, device=dev)
        x_clean, past, base_final, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, sub_rows, sub_pos, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        M = len(targets)
        sl = slice(off, off + M)
        off += M
        n_tok_total += M

        base_logits = stack.head(base_final).float()
        nats_out["base"].append(F.cross_entropy(base_logits, targets, reduction="none").cpu())
        if return_logits:
            top1_out["base"].append(base_logits.argmax(dim=-1).cpu())
        del base_logits, base_final

        for c0 in range(0, len(cond_names), cond_batch):
            sub_k = cond_names[c0 : c0 + cond_batch]
            sub_tr = [translators[k] for k in sub_k]
            sub_hd = [donor_tensors[k][sl].to(dev, non_blocking=True) for k in sub_k]
            sub_hdr = (
                [None if donor_raw_tensors.get(k) is None else donor_raw_tensors[k][sl].to(dev, non_blocking=True) for k in sub_k]
                if donor_raw_tensors is not None else None
            )
            sub_cf = [None if conf_tensors.get(k) is None else conf_tensors[k][sl].to(dev, non_blocking=True) for k in sub_k]
            h_fin, g_acc = propagate_translators_batch(
                stack, sub_tr, base_h, past, win_idx, pos_idx, sub_hd, sub_cf, layers,
                h_donors_raw=sub_hdr, return_gates=True, use_checkpoint=False,
            )
            for ci, k in enumerate(sub_k):
                logits_k = stack.head(h_fin[ci]).float()
                nats_out[k].append(F.cross_entropy(logits_k, targets, reduction="none").cpu())
                if return_logits:
                    top1_out[k].append(logits_k.argmax(dim=-1).cpu())
                for l in layers:
                    gates_sum[k][l] += float(g_acc[l][ci].sum().item())

    out = {
        "nats": {k: torch.cat(v, dim=0) for k, v in nats_out.items()},
        "gates": {
            k: {str(l): round(gates_sum[k][l] / max(1, n_tok_total), 4) for l in layers}
            for k in cond_names
        },
        "mean_gate": {
            k: round(sum(gates_sum[k].values()) / max(1, n_tok_total * len(layers)), 4)
            for k in cond_names
        },
    }
    if return_logits:
        out["top1"] = {k: torch.cat(v, dim=0) for k, v in top1_out.items()}
    return out


def train_translators_ce(
    stack,
    translators: dict[str, nn.Module],
    fit_rows: Sequence[list[int]],
    fit_pos: Sequence[Sequence[int]],
    fit_tgts: Sequence[Sequence[int]],
    fit_win_doms: Sequence[str],
    val_rows: Sequence[list[int]],
    val_pos: Sequence[Sequence[int]],
    val_tgts: Sequence[Sequence[int]],
    val_doms: Sequence[str] | None,
    layers: Sequence[int],
    H_fit: dict[str, torch.Tensor],       # {name: [N_fit, K, D_donor]}
    conf_fit: dict[str, torch.Tensor | None],
    H_val: dict[str, torch.Tensor],       # {name: [N_val, K, D_donor]}
    conf_val: dict[str, torch.Tensor | None],
    p_wrong_by_arm: dict[str, float],
    pad: int,
    *,
    H_fit_raw: dict[str, torch.Tensor | None] | None = None,
    H_val_raw: dict[str, torch.Tensor | None] | None = None,
    steps: int = 600,
    batch_windows: int = 16,
    lr: float = 4e-4,
    weight_decay: float = 0.15,
    val_every: int = 100,
    seed: int = 0,
    use_checkpoint: bool = True,
) -> dict:
    """Train multiple end-to-end translators simultaneously on balanced 5-domain receiver CE
    with cross-domain wrong-donor exposure (``p_wrong_by_arm``) and full-``val`` macro early stopping."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(translators.keys())
    tr_list = [translators[k] for k in names]

    # Window offsets in flattened fit arrays
    win_offs = []
    cur = 0
    for ps in fit_pos:
        win_offs.append((cur, cur + len(ps)))
        cur += len(ps)

    # Domain-stratified window pools for balanced sampling
    dom_pools: dict[str, list[int]] = {}
    for wi, d in enumerate(fit_win_doms):
        dom_pools.setdefault(d, []).append(wi)
    dom_keys = sorted(dom_pools.keys())

    # Precompute cross-domain wrong-donor pool indices per fit position
    pos_dom = [d for d, ps in zip(fit_win_doms, fit_pos) for _ in ps]
    other_dom_idx: dict[str, torch.Tensor] = {}
    for d in dom_keys:
        other_dom_idx[d] = torch.tensor([i for i, x in enumerate(pos_dom) if x != d], dtype=torch.long)

    # Precompute per-domain masks on val for macro-averaged early stopping
    val_dom_idx: dict[str, torch.Tensor] | None = None
    if val_doms is not None:
        val_dom_idx = {}
        for d in sorted(set(val_doms)):
            val_dom_idx[d] = torch.tensor([i for i, x in enumerate(val_doms) if x == d], dtype=torch.long)

    opts = {
        k: torch.optim.AdamW(
            [p for p in translators[k].parameters() if p.requires_grad],
            lr=lr, weight_decay=weight_decay,
        )
        for k in names
    }
    gen = torch.Generator().manual_seed(seed + 4242)
    gen_wr = torch.Generator().manual_seed(seed + 9091)

    best_val = {k: 1e9 for k in names}
    best_step = {k: 0 for k in names}
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in translators[k].state_dict().items()} for k in names}
    hist: list[dict] = []

    def _macro_bpt(nats_t: torch.Tensor) -> float:
        if val_dom_idx is None:
            return float(nats_t.mean().item() / LN2)
        return sum(float(nats_t[ix].mean().item() / LN2) for ix in val_dom_idx.values()) / len(val_dom_idx)

    def _run_val(step_num: int) -> dict:
        ev = eval_translators(
            stack, translators, val_rows, val_pos, val_tgts, layers, H_val, conf_val, pad,
            donor_raw_tensors=H_val_raw, batch_windows=batch_windows, cond_batch=len(names),
        )
        base_b = _macro_bpt(ev["nats"]["base"])
        rec = {"step": step_num, "val_base_bpt": round(base_b, 5)}
        for k in names:
            vb = _macro_bpt(ev["nats"][k])
            rec[f"val_{k}_bpt"] = round(vb, 5)
            rec[f"val_{k}_diff"] = round(vb - base_b, 5)
            rec[f"val_{k}_gate"] = ev["mean_gate"][k]
            if vb < best_val[k]:
                best_val[k] = vb
                best_step[k] = step_num
                best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in translators[k].state_dict().items()}
        hist.append(rec)
        parts = " | ".join(f"{k}={rec[f'val_{k}_diff']:+.4f}(g={rec[f'val_{k}_gate']:.2f})" for k in names)
        print(f"  [e2e seed {seed}] step {step_num:4d}/{steps} | val_base={base_b:.4f} | {parts}", flush=True)
        return rec

    _run_val(0)

    for step in range(1, steps + 1):
        # Balanced random draw across domains
        w_pick: list[int] = []
        for wi in range(batch_windows):
            d = dom_keys[(step * batch_windows + wi) % len(dom_keys)]
            pool = dom_pools[d]
            j = int(torch.randint(0, len(pool), (1,), generator=gen).item())
            w_pick.append(pool[j])

        sub_rows = [fit_rows[w] for w in w_pick]
        sub_pos = [fit_pos[w] for w in w_pick]
        sub_tgts = [fit_tgts[w] for w in w_pick]
        targets = torch.tensor([t for ts in sub_tgts for t in ts], dtype=torch.long, device=dev)
        flat_idx = [p for w in w_pick for p in range(win_offs[w][0], win_offs[w][1])]
        idx_t = torch.tensor(flat_idx, dtype=torch.long)

        # Build per-arm donor batches (shared wrong-donor draw per step so split-GPU runs see identical batches!)
        h_batch: list[torch.Tensor] = []
        hr_batch: list[torch.Tensor | None] = []
        c_batch: list[torch.Tensor | None] = []
        wr_u = torch.rand(len(idx_t), generator=gen_wr)
        wr_pick_pool = {}
        for mi in range(len(idx_t)):
            d_i = pos_dom[int(idx_t[mi])]
            pool_o = other_dom_idx[d_i]
            if len(pool_o) > 0:
                wr_pick_pool[mi] = int(pool_o[int(torch.randint(0, len(pool_o), (1,), generator=gen_wr).item())])
        for k in names:
            pw = p_wrong_by_arm.get(k, 0.0)
            idx_k = idx_t.clone()
            if pw > 0.0:
                for mi in torch.nonzero(wr_u < pw, as_tuple=False).squeeze(-1).tolist():
                    if mi in wr_pick_pool:
                        idx_k[mi] = wr_pick_pool[mi]
            h_batch.append(H_fit[k][idx_k].to(dev, non_blocking=True))
            hr_k = None if H_fit_raw is None else H_fit_raw.get(k)
            hr_batch.append(None if hr_k is None else hr_k[idx_k].to(dev, non_blocking=True))
            cf_k = conf_fit.get(k)
            c_batch.append(None if cf_k is None else cf_k[idx_k].to(dev, non_blocking=True))

        # Cosine LR schedule with short 25-step linear warmup
        if step <= 25:
            cur_lr = lr * (step / 25.0)
        else:
            prog = (step - 25) / max(1, steps - 25)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for k in names:
            translators[k].train()
            opts[k].zero_grad(set_to_none=True)
            for pg in opts[k].param_groups:
                pg["lr"] = cur_lr

        with torch.no_grad():
            x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                stack, sub_rows, sub_pos, [min_l], min_l + 1, pad
            )
            base_h = x_clean[min_l]

        h_fin, _ = propagate_translators_batch(
            stack, tr_list, base_h, past, win_idx, pos_idx, h_batch, c_batch, layers,
            h_donors_raw=(hr_batch if H_fit_raw is not None else None),
            return_gates=False, use_checkpoint=use_checkpoint,
        )
        total_loss = torch.zeros((), device=dev, dtype=torch.float32)
        for ci, k in enumerate(names):
            logits_k = stack.head(h_fin[ci]).float()
            total_loss = total_loss + F.cross_entropy(logits_k, targets)
        total_loss.backward()

        for k in names:
            torch.nn.utils.clip_grad_norm_(translators[k].parameters(), 1.0)
            opts[k].step()

        if step % val_every == 0 or step == steps:
            _run_val(step)

    for k in names:
        translators[k].load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        translators[k].eval()
    return {"history": hist, "best_step": best_step, "best_val_bpt": {k: round(v, 5) for k, v in best_val.items()}}
