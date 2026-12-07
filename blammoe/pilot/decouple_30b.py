"""Attack 2 (Stage 2): 6-Layer Cascaded Virtual-Stream Cross-Model Expert Decoupling on 30B MoEs.

Extracts ONLY 6 consecutive frozen 4-bit Qwen3-30B routed MoE blocks (`Q36, Q37, Q38, Q39, Q40, Q41`
— the exact 6-layer peak band carrying 92.3% of Q->N transfer; ~17.77 GB peak VRAM during initial
6-layer + matched-std Random_MoE extraction before dropping the 48-layer Qwen backbone at inference!) and chains them across Nemotron-3-Nano-30B's peak mid-to-late band
(`N29, N31, N34, N36, N38, N40`, strictly before Nemotron's final full-attention block `L42`!)
through a persistent virtual Qwen residual stream ``z``:

  x_N[l] -> WP4 W_in0 + nonlinear E_l + z_gate * z -> Qwen frozen 4-bit MoE[dl] -> z += y_Q -> W_out0 + D_l -> gate * delta

Includes ALL 4 airtight controls (exact same architecture, VRAM path, and trainable parameter budget):
  1. ``Chain6_Qwen_Live``:      real frozen 4-bit Qwen3-30B experts (`Q36..41`)
  2. ``Chain6_Qwen_Permuted``:  exact same trained weights + 128-expert derangement at eval
  3. ``Chain6_Random_MoE``:     exact same 6x128 4-bit grouped MoE with random-init weights of
                                matched per-tensor std (catches frozen random-feature reservoir!)
  4. ``Chain6_Bypass_Matched``: identical trainable adapter params with zero foreign experts
"""
from __future__ import annotations

import copy
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.models.moe_record import RecordingMoE
from blammoe.models.quant import Packed4, pack4, unpack4
from blammoe.pilot import midprobe

DEFAULT_PAIRS_6 = ((29, 36), (31, 37), (34, 38), (36, 39), (38, 40), (40, 41))


@torch.no_grad()
def make_random_qwen_moe_4bit(orig: RecordingMoE, seed: int = 999) -> RecordingMoE:
    """Create a frozen 4-bit ``RecordingMoE`` with identical shape, group size, and per-tensor
    weight std as ``orig``, but i.i.d. random Gaussian weights (and random router weights)."""
    dev = orig.gate.weight.device
    g = torch.Generator().manual_seed(seed)
    blk = copy.deepcopy(orig)
    for p in blk.parameters():
        p.requires_grad_(False)
    # Randomize router gate with matched std
    gw = blk.gate.weight
    g_std = float(gw.float().std().item()) or 0.02
    gw.copy_((torch.randn(gw.shape, generator=g, dtype=torch.float32) * g_std).to(device=dev, dtype=gw.dtype))
    # Randomize every 4-bit packed expert tensor with matched std & re-pack
    for name, p4 in list(blk.packed.items()):
        w_real = unpack4(p4, torch.float32)
        w_std = float(w_real.std().item()) or 0.02
        del w_real
        w_rand = (torch.randn(p4.shape, generator=g, dtype=torch.float32) * w_std).to(torch.bfloat16)
        p4_rand = pack4(w_rand, p4.group)
        blk.packed[name] = Packed4(
            p4_rand.codes.to(dev), p4_rand.scale.to(dev), p4_rand.minv.to(dev), p4_rand.shape, p4_rand.group
        )
        del w_rand, p4_rand
    blk.eval()
    return blk


class DecoupleStage30B(nn.Module):
    """Single stage of ``CascadedDecoupledChain30B``: nonlinear WP4-warm-started encoder + virtual
    foreign residual stream ``z`` -> frozen 4-bit foreign MoE (or matched bypass) -> nonlinear
    decoder + geometric per-token residual gate."""

    def __init__(
        self,
        d_reader: int,
        d_donor: int,
        donor_moe: RecordingMoE | None,
        *,
        mode: str = "real",  # "real" | "bypass"
        n_experts: int = 128,
        rank: int = 32,
        dropout: float = 0.1,
        gate_bias_init: float = -2.2,
        use_z_in: bool = True,
    ):
        super().__init__()
        if mode not in ("real", "bypass"):
            raise ValueError(f"mode must be 'real' or 'bypass', got {mode!r}")
        if mode == "real" and donor_moe is None:
            raise ValueError("donor_moe required when mode='real'")
        self.d_reader = d_reader
        self.d_donor = d_donor
        self.mode = mode
        self.use_z_in = use_z_in
        self._donor_box = [donor_moe]
        self.n_experts = donor_moe.num_experts if donor_moe is not None else int(n_experts)
        self.top_k = donor_moe.top_k if donor_moe is not None else 8

        # Frozen WP4 ridge warm-start maps (fitted on fit split only)
        self.register_buffer("W_in0", torch.zeros(d_reader, d_donor))
        self.register_buffer("b_in0", torch.zeros(d_donor))
        self.register_buffer("W_out0", torch.zeros(d_donor, d_reader))
        self.register_buffer("b_out0", torch.zeros(d_reader))
        self.register_buffer("x_rms", torch.tensor(1.0))

        # Nonlinear decoupling encoder refinement (zero-init out => exact WP4 ridge at step 0!)
        self.ln_in = nn.LayerNorm(d_reader)
        self.in_a = nn.Linear(d_reader, rank, bias=True)
        self.in_b = nn.Linear(rank, d_donor, bias=False)
        nn.init.zeros_(self.in_b.weight)

        # Virtual foreign residual stream injection (carries Q_{l-1} expert outputs into Q_l!)
        if use_z_in:
            self.ln_z = nn.LayerNorm(d_donor)
            self.z_a = nn.Linear(d_donor, rank, bias=False)
            self.z_b = nn.Linear(rank, d_donor, bias=False)
            nn.init.zeros_(self.z_b.weight)
            self.z_scale = nn.Parameter(torch.tensor(0.0))  # starts closed at step 0, opens via backprop!

        # Residual meta-router refinement on top of Qwen's native router (zero-init => native router at step 0!)
        self.ln_rtr = nn.LayerNorm(d_reader + d_donor)
        self.rtr_a = nn.Linear(d_reader + d_donor, rank, bias=False)
        self.rtr_b = nn.Linear(rank, self.n_experts, bias=True)
        nn.init.zeros_(self.rtr_b.weight)
        nn.init.zeros_(self.rtr_b.bias)

        # Nonlinear recoupling decoder refinement (zero-init out => exact WP4 ridge at step 0!)
        self.ln_out = nn.LayerNorm(d_donor)
        self.out_a = nn.Linear(d_donor, rank, bias=True)
        self.out_b = nn.Linear(rank, d_reader, bias=False)
        nn.init.zeros_(self.out_b.weight)
        self.drop = nn.Dropout(dropout)

        # Per-token geometric gate
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias_init)))
        self.gate_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    @property
    def donor_moe(self) -> RecordingMoE | None:
        return self._donor_box[0]

    @torch.no_grad()
    def set_warmstart(
        self,
        W_in: torch.Tensor,
        b_in: torch.Tensor,
        W_out: torch.Tensor,
        b_out: torch.Tensor,
        x_fit: torch.Tensor,
    ) -> None:
        self.W_in0.copy_(W_in.to(self.W_in0.dtype))
        self.b_in0.copy_(b_in.to(self.b_in0.dtype))
        self.W_out0.copy_(W_out.to(self.W_out0.dtype))
        self.b_out0.copy_(b_out.to(self.b_out0.dtype))
        self.x_rms.fill_(float(x_fit.float().norm(dim=-1).mean().clamp_min(1e-6)))

    def _geom_feats(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        xn = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pn = p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = F.cosine_similarity(x, p, dim=-1, eps=1e-6).unsqueeze(-1)
        log_nr = torch.log(pn / xn)
        rel_dist = (p - x).norm(dim=-1, keepdim=True) / xn
        log_xn = torch.log(xn / self.x_rms.to(x.dtype).clamp_min(1e-6))
        return torch.cat([cos, log_nr, rel_dist, log_xn], dim=-1)

    def _call_foreign_moe(
        self,
        u_hat: torch.Tensor,
        x_f: torch.Tensor,
        *,
        expert_perm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        moe = self.donor_moe
        assert moe is not None
        u_m = u_hat.to(dtype=moe.gate.weight.dtype)
        logits = F.linear(u_m, moe.gate.weight).float()
        r_in = self.ln_rtr(torch.cat([x_f, u_hat], dim=-1))
        logits = logits + self.rtr_b(self.drop(F.gelu(self.rtr_a(r_in))))
        probs = F.softmax(logits, dim=-1)
        top_w, idx = probs.topk(self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        run_idx = expert_perm.to(idx.device)[idx] if expert_perm is not None else idx
        slots_y = moe._experts_grouped(u_m, run_idx)  # [M, k, d_d] (checkpointed 4-bit backward!)
        return (slots_y.float() * top_w.unsqueeze(-1)).sum(dim=1)

    def forward(
        self,
        x: torch.Tensor,
        z_prev: torch.Tensor | None,
        *,
        expert_perm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns ``(x_out [M, d_r], z_next [M, d_d], gate [M, 1])``."""
        x_f = x.float()
        u_hat = (x_f @ self.W_in0 + self.b_in0) + self.in_b(self.drop(F.gelu(self.in_a(self.ln_in(x_f)))))
        if self.use_z_in and z_prev is not None:
            zn = self.ln_z(z_prev.float())
            u_hat = u_hat + torch.tanh(self.z_scale) * (zn + self.z_b(self.drop(self.z_a(zn))))

        if self.mode == "real":
            y_q = self._call_foreign_moe(u_hat, x_f, expert_perm=expert_perm)
        else:
            # Matched-parameter bypass control (exact same router/encoder/decoder param count, zero Qwen experts)
            _r_dummy = self.rtr_b(self.drop(F.gelu(self.rtr_a(self.ln_rtr(torch.cat([x_f, u_hat], dim=-1))))))
            y_q = F.silu(u_hat) + 0.0 * _r_dummy.sum()

        z_next = y_q if z_prev is None else (z_prev.float() + y_q)
        p_hat = (y_q @ self.W_out0 + self.b_out0) + self.out_b(self.drop(F.gelu(self.out_a(self.ln_out(y_q)))))
        g = torch.sigmoid(self.gate_bias + self.gate_mlp(self._geom_feats(x_f, p_hat)))
        x_out = (x_f + g * (p_hat - x_f)).to(x.dtype)
        return x_out, z_next, g


class CascadedDecoupledChain30B(nn.Module):
    """6-layer cascaded virtual-stream cross-model expert chain operating inside frozen Nemotron-30B."""

    def __init__(
        self,
        pairs: Sequence[tuple[int, int]],
        d_reader: int,
        d_donor: int,
        donor_moes: dict[int, RecordingMoE] | None,
        *,
        mode: str = "real",
        n_experts: int = 128,
        rank: int = 32,
        dropout: float = 0.1,
        gate_bias_init: float = -2.2,
    ):
        super().__init__()
        self.pairs = tuple((int(rl), int(dl)) for rl, dl in sorted(pairs))
        self.r_layers = [rl for rl, _ in self.pairs]
        self.d_layers = [dl for _, dl in self.pairs]
        self.mode = mode
        self.stages = nn.ModuleDict()
        for j, (rl, dl) in enumerate(self.pairs):
            dmoe = donor_moes[dl] if (donor_moes is not None and mode == "real") else None
            self.stages[str(rl)] = DecoupleStage30B(
                d_reader, d_donor, dmoe, mode=mode, n_experts=n_experts, rank=rank, dropout=dropout,
                gate_bias_init=gate_bias_init, use_z_in=(j > 0),
            )

    def propagate(
        self,
        stack_r,
        x_start: torch.Tensor,
        past: dict[int, dict],
        win_idx: torch.Tensor,
        pos_idx: torch.Tensor,
        *,
        expert_perms: dict[int, torch.Tensor] | None = None,
        use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, dict[int, float]]:
        """Propagate ``x_start`` (output right AFTER ``r_layers[0]``) through the remaining frozen
        Nemotron blocks ``r_layers[0]+1 .. n_blocks-1``, injecting the cascaded 6-layer Qwen expert
        chain at every ``rl in r_layers``."""
        first_l = self.r_layers[0]
        r_set = set(self.r_layers)
        h = x_start
        z: torch.Tensor | None = None
        gates: dict[int, float] = {}

        # Stage 0 applies right at first_l
        perm0 = expert_perms.get(first_l) if expert_perms else None
        h, z, g0 = self.stages[str(first_l)](h, z, expert_perm=perm0)
        gates[first_l] = float(g0.detach().mean().item())

        h_3d = h.unsqueeze(0)  # [1, M, D]
        for li in range(first_l + 1, stack_r.n_blocks):
            if use_checkpoint and torch.is_grad_enabled():
                def _blk(h_in, _li=li):
                    return midprobe._step_block_1tok(stack_r, _li, h_in, past.get(_li), win_idx, pos_idx)
                h_3d = torch.utils.checkpoint.checkpoint(_blk, h_3d, use_reentrant=False)
            else:
                h_3d = midprobe._step_block_1tok(stack_r, li, h_3d, past.get(li), win_idx, pos_idx)
            if li in r_set:
                perm_l = expert_perms.get(li) if expert_perms else None
                h_out, z, g_l = self.stages[str(li)](h_3d[0], z, expert_perm=perm_l)
                h_3d = h_out.unsqueeze(0)
                gates[li] = float(g_l.detach().mean().item())
        return h_3d[0], gates
