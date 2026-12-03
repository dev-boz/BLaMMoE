"""Attack 1 (Stage 2): True Simultaneous Closed-Loop `Q ⇄ LaM ⇄ N` Co-Evolution on 30B MoEs.

Unlike uncoupled 1-way bridges (`Q_solo -> N` or `N_solo -> Q`), `CoupledStageLaM30B` runs ONE
shared 2-layer Latent Attention Model mediating BOTH frozen 30B models (`Qwen3-30B-A3B` and
`Nemotron-3-Nano-30B-A3B`) simultaneously across 3 synchronized depth stages inside ONE forward pass:

  - Stage 0 (`Q17 ⇄ N20`): Qwen (`L0..17`) and Nemotron (`L0..20`) exchange routed-only MoE bands
  - Stage 1 (`Q35 ⇄ N36`): BOTH models continue (`Q18..35`, `N21..36`) on their MODIFIED streams
                           and exchange LIVE CO-EVOLVED routed-only MoE bands!
  - Stage 2 (`Q41 ⇄ N43`): BOTH models continue (`Q36..41`, `N37..43` through Nemotron's final
                           attention block `L42`!) and exchange LIVE CO-EVOLVED peak-band MoEs!
  - Final Heads (`Q42..47`, `N44..51`): Joint loss `L_N + L_Q` backpropagates across BOTH models
    and ALL 3 stages (e.g., Nemotron's loss gradients flow back through Qwen `L18..41` into
    Stage 0 `N -> Q`, closing the true bidirectional co-evolution loop!).

Strictly follows CLAUDE.md Rules 7 (exact byte-aligned causal prefix `text[:p]`, zero tokenizer
lag) and 8 (routed-only MoE bands, strictly excluding Nemotron's shared expert).
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.pilot import midprobe

STAGES_3 = ((17, 20), (35, 36), (41, 43))  # (qwen_layer, nemotron_layer)


def step_block_1tok_with_routed(
    stack,
    li: int,
    h: torch.Tensor,  # [1, M, D]
    past_li: dict | None,
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Exact 1-token step through layer ``li``, returning ``(h_next [1, M, D], routed_moe_out [M, D] | None)``
    with Nemotron's shared expert strictly excluded from ``routed_moe_out`` (CLAUDE.md Rule 8)."""
    layer = stack.base.layers[li]
    C, M, D = h.shape
    if stack.kind == "qwen3_moe":
        # Exact attention step from midprobe._step_qwen_block_1tok, then explicit routed MoE capture!
        import transformers.models.qwen3_moe.modeling_qwen3_moe as qm
        assert past_li is not None
        hn = layer.input_layernorm(h)
        attn = layer.self_attn
        q = attn.q_norm(attn.q_proj(hn).view(C, M, -1, attn.head_dim)).permute(1, 2, 0, 3)
        k_cur = attn.k_norm(attn.k_proj(hn).view(C, M, -1, attn.head_dim)).permute(1, 2, 0, 3)
        v_cur = attn.v_proj(hn).view(C, M, -1, attn.head_dim).permute(1, 2, 0, 3)
        cos_m = past_li["cos"][:, None, None, :].to(q.dtype)
        sin_m = past_li["sin"][:, None, None, :].to(q.dtype)
        q = q * cos_m + qm.rotate_half(q) * sin_m
        k_cur = k_cur * cos_m + qm.rotate_half(k_cur) * sin_m

        n_rep = attn.num_key_value_groups
        K_clean, V_clean = past_li["k"], past_li["v"]
        K_past = qm.repeat_kv(K_clean[win_idx], n_rep)
        V_past = qm.repeat_kv(V_clean[win_idx], n_rep)
        k_cur_r = qm.repeat_kv(k_cur, n_rep)
        v_cur_r = qm.repeat_kv(v_cur, n_rep)
        T = K_clean.shape[2]
        past_mask = torch.arange(T, device=h.device)[None, :] < pos_idx[:, None]
        scores_past = torch.matmul(q, K_past.transpose(-2, -1)) * attn.scaling
        scores_past = scores_past.masked_fill(~past_mask[:, None, None, :], float("-inf"))
        score_self = (q * k_cur_r).sum(dim=-1, keepdim=True) * attn.scaling
        scores = torch.cat([scores_past, score_self], dim=-1)
        weights = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(weights[..., :T], V_past) + weights[..., T:] * v_cur_r
        out = out.permute(2, 0, 1, 3).contiguous().reshape(C, M, -1)
        h = h + attn.o_proj(out)

        h2 = layer.post_attention_layernorm(h)
        moe_out = layer.mlp(h2.reshape(C * M, 1, D)).reshape(C, M, D)
        return h + moe_out, moe_out[0]

    btype = layer.block_type
    if btype == "moe":
        hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
        moe = stack.moe[li]
        moe.token_valid = None
        moe_raw = moe(hn.reshape(C * M, 1, D)).reshape(C, M, D)
        if moe.shared is not None:
            sh = moe.shared(hn.reshape(C * M, 1, D)).reshape(C, M, D)
            ro = (moe_raw - sh)[0]
        else:
            ro = moe_raw[0]
        return h + moe_raw, ro

    return midprobe._step_block_1tok(stack, li, h, past_li, win_idx, pos_idx), None


def _run_segment(
    stack,
    h_in: torch.Tensor,  # [M, D]
    start_l: int,
    end_l: int,          # inclusive
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    *,
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run layers ``start_l .. end_l`` (inclusive), returning ``(h_out [M, D], routed_band_sum [M, D] fp32)``."""
    h_3d = h_in.unsqueeze(0)
    band_sum = torch.zeros_like(h_in, dtype=torch.float32)
    for li in range(start_l, end_l + 1):
        if use_checkpoint and torch.is_grad_enabled():
            def _fn(h_arg, _li=li):
                h_n, ro = step_block_1tok_with_routed(stack, _li, h_arg, past.get(_li), win_idx, pos_idx)
                if ro is None:
                    return h_n, h_n.new_zeros(h_n.shape[1], h_n.shape[2])
                return h_n, ro
            h_3d, ro_out = torch.utils.checkpoint.checkpoint(_fn, h_3d, use_reentrant=False)
            band_sum = band_sum + ro_out.float()
        else:
            h_3d, ro_out = step_block_1tok_with_routed(stack, li, h_3d, past.get(li), win_idx, pos_idx)
            if ro_out is not None:
                band_sum = band_sum + ro_out.float()
    return h_3d[0], band_sum


class CoupledStageLaM30B(nn.Module):
    """ONE shared 2-layer Latent Attention Model coordinating BOTH `Qwen3-30B` and `Nemotron-30B`
    simultaneously across ``S`` synchronized depth stages with a persistent vertical state ``z_lam``."""

    def __init__(
        self,
        d_q: int,
        d_n: int,
        stages: Sequence[tuple[int, int]] = STAGES_3,
        *,
        d_lat: int = 64,
        n_heads: int = 4,
        n_core_layers: int = 2,
        d_proj: int = 16,
        dropout: float = 0.15,
        gate_bias_init: float = -2.2,
    ):
        super().__init__()
        self.d_q = int(d_q)
        self.d_n = int(d_n)
        self.stages = tuple((int(ql), int(nl)) for ql, nl in stages)
        self.n_stages = len(self.stages)
        self.d_lat = int(d_lat)

        # Frozen WP4 ridge warm-start maps for BOTH directions at EVERY stage
        self.register_buffer("W_qn", torch.zeros(self.n_stages, d_q, d_n))
        self.register_buffer("b_qn", torch.zeros(self.n_stages, d_n))
        self.register_buffer("W_nq", torch.zeros(self.n_stages, d_n, d_q))
        self.register_buffer("b_nq", torch.zeros(self.n_stages, d_q))
        self.register_buffer("q_rms", torch.ones(self.n_stages))
        self.register_buffer("n_rms", torch.ones(self.n_stages))

        # Compact scale-free + low-rank per-stage token encoders into the shared LaM latent space
        self.d_proj = int(d_proj)
        if d_proj > 0:
            self.q_proj = nn.ModuleList([nn.Linear(d_q, d_proj, bias=False) for _ in range(self.n_stages)])
            self.n_proj = nn.ModuleList([nn.Linear(d_n, d_proj, bias=False) for _ in range(self.n_stages)])
        in_dim_q = 4 + (2 * d_proj if d_proj > 0 else 0)
        in_dim_n = 4 + (2 * d_proj if d_proj > 0 else 0)
        self.q_tok_enc = nn.ModuleList([nn.Sequential(nn.Linear(in_dim_q, d_lat), nn.GELU()) for _ in range(self.n_stages)])
        self.n_tok_enc = nn.ModuleList([nn.Sequential(nn.Linear(in_dim_n, d_lat), nn.GELU()) for _ in range(self.n_stages)])

        # Shared 2-layer Latent Attention Core mediating BOTH models simultaneously!
        self.stage_emb = nn.Parameter(torch.randn(self.n_stages, 1, d_lat) * 0.02)
        self.role_emb = nn.Parameter(torch.randn(3, d_lat) * 0.02)  # [Q_side, N_side, LaM_state]
        self.z_init = nn.Parameter(torch.zeros(1, d_lat))
        core_layer = nn.TransformerEncoderLayer(
            d_model=d_lat, nhead=n_heads, dim_feedforward=2 * d_lat,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.shared_core = nn.TransformerEncoder(core_layer, num_layers=n_core_layers, enable_nested_tensor=False)

        # Output gate heads for BOTH directions at EVERY stage
        self.gate_qn_head = nn.ModuleList([nn.Linear(d_lat, 1) for _ in range(self.n_stages)])
        self.gate_nq_head = nn.ModuleList([nn.Linear(d_lat, 1) for _ in range(self.n_stages)])
        for s in range(self.n_stages):
            nn.init.normal_(self.gate_qn_head[s].weight, std=0.01)
            nn.init.constant_(self.gate_qn_head[s].bias, float(gate_bias_init))
            nn.init.normal_(self.gate_nq_head[s].weight, std=0.01)
            nn.init.constant_(self.gate_nq_head[s].bias, float(gate_bias_init))

    @torch.no_grad()
    def set_stage_ridges(
        self,
        stage_idx: int,
        W_qn: torch.Tensor, b_qn: torch.Tensor,
        W_nq: torch.Tensor, b_nq: torch.Tensor,
        q_rms_val: float, n_rms_val: float,
    ) -> None:
        self.W_qn[stage_idx].copy_(W_qn.to(self.W_qn.dtype))
        self.b_qn[stage_idx].copy_(b_qn.to(self.b_qn.dtype))
        self.W_nq[stage_idx].copy_(W_nq.to(self.W_nq.dtype))
        self.b_nq[stage_idx].copy_(b_nq.to(self.b_nq.dtype))
        self.q_rms[stage_idx].fill_(max(1e-6, float(q_rms_val)))
        self.n_rms[stage_idx].fill_(max(1e-6, float(n_rms_val)))

    @staticmethod
    def _geom(x: torch.Tensor, p: torch.Tensor, rms_ref: torch.Tensor) -> torch.Tensor:
        xn = x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pn = p.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = F.cosine_similarity(x, p, dim=-1, eps=1e-6).unsqueeze(-1)
        log_nr = torch.log(pn / xn)
        rel_dist = (p - x).norm(dim=-1, keepdim=True) / xn
        log_xn = torch.log(xn / rms_ref.to(x.dtype).clamp_min(1e-6))
        return torch.cat([cos, log_nr, rel_dist, log_xn], dim=-1)

    def exchange_stage(
        self,
        s: int,
        x_q: torch.Tensor,  # [M, d_q] (may live on dev_q)
        h_q: torch.Tensor,  # [M, d_q] Qwen routed-only MoE band
        x_n: torch.Tensor,  # [M, d_n] (may live on dev_n)
        h_n: torch.Tensor,  # [M, d_n] Nemotron routed-only MoE band
        z_lam: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float]]:
        """Execute ONE simultaneous bidirectional LaM exchange at stage ``s``, moving tiny
        ``[M, D]`` tensors onto the LaM's device and returning updated ``(x_q_next, x_n_next, z_lam_next, gates)``
        on each model's native device with full cross-GPU autograd preserved!"""
        dev_lam = self.W_qn.device
        dev_q, dt_q = x_q.device, x_q.dtype
        dev_n, dt_n = x_n.device, x_n.dtype

        xq_f = x_q.to(device=dev_lam, dtype=torch.float32)
        hq_f = h_q.to(device=dev_lam, dtype=torch.float32)
        xn_f = x_n.to(device=dev_lam, dtype=torch.float32)
        hn_f = h_n.to(device=dev_lam, dtype=torch.float32)

        # WP4 cross-space predictions for BOTH directions
        p_n = hq_f @ self.W_qn[s] + self.b_qn[s]
        p_q = hn_f @ self.W_nq[s] + self.b_nq[s]

        gq = self._geom(xq_f, p_q, self.q_rms[s])
        gn = self._geom(xn_f, p_n, self.n_rms[s])
        if self.d_proj > 0:
            xn_q = xq_f / xq_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dn_q = (p_q - xq_f) / (p_q - xq_f).norm(dim=-1, keepdim=True).clamp_min(1e-6)
            fq = torch.cat([gq, self.q_proj[s](xn_q), self.q_proj[s](dn_q)], dim=-1)
            xn_n = xn_f / xn_f.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dn_n = (p_n - xn_f) / (p_n - xn_f).norm(dim=-1, keepdim=True).clamp_min(1e-6)
            fn = torch.cat([gn, self.n_proj[s](xn_n), self.n_proj[s](dn_n)], dim=-1)
        else:
            fq, fn = gq, gn

        tok_q = self.q_tok_enc[s](fq)
        tok_n = self.n_tok_enc[s](fn)
        z_prev = self.z_init.expand(xq_f.shape[0], -1) if z_lam is None else z_lam
        seq = torch.stack([tok_q, tok_n, z_prev], dim=1) + self.role_emb.unsqueeze(0) + self.stage_emb[s]
        out = self.shared_core(seq)  # [M, 3, d_lat] — Q, N, and z_lam attend to EACH OTHER!

        g_nq = torch.sigmoid(self.gate_nq_head[s](out[:, 0]))  # N -> Q gate
        g_qn = torch.sigmoid(self.gate_qn_head[s](out[:, 1]))  # Q -> N gate
        z_next = out[:, 2]

        xq_out = (xq_f + g_nq * (p_q - xq_f)).to(device=dev_q, dtype=dt_q)
        xn_out = (xn_f + g_qn * (p_n - xn_f)).to(device=dev_n, dtype=dt_n)
        gates = {
            "g_qn": float(g_qn.detach().mean().item()),
            "g_nq": float(g_nq.detach().mean().item()),
        }
        return xq_out, xn_out, z_next, gates

    def forward_coupled(
        self,
        stack_q,
        stack_n,
        x_q0: torch.Tensor,
        h_q0: torch.Tensor,
        past_q: dict[int, dict],
        wi_q: torch.Tensor,
        pi_q: torch.Tensor,
        x_n0: torch.Tensor,
        h_n0: torch.Tensor,
        past_n: dict[int, dict],
        wi_n: torch.Tensor,
        pi_n: torch.Tensor,
        *,
        coupled: bool = True,
        solo_bands_q: list[torch.Tensor] | None = None,
        solo_bands_n: list[torch.Tensor] | None = None,
        perm: torch.Tensor | None = None,
        use_checkpoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
        """Run ALL 3 synchronized stages across BOTH frozen 30B models simultaneously!
        When ``coupled=True``, Stage 1 and Stage 2 exchange the LIVE CO-EVOLVED routed-MoE band
        outputs from each partner's modified stream. When ``coupled=False``, uses clean ``solo_bands``."""
        xq, xn = x_q0, x_n0
        hq_cur = h_q0[perm.to(h_q0.device)] if perm is not None else h_q0
        hn_cur = h_n0[perm.to(h_n0.device)] if perm is not None else h_n0
        z_lam: torch.Tensor | None = None
        stage_gates: list[dict[str, float]] = []

        # Stage 0 exchange right after (q0, n0)
        xq, xn, z_lam, g0 = self.exchange_stage(0, xq, hq_cur, xn, hn_cur, z_lam)
        stage_gates.append(g0)

        # Intermediate stages s = 1 .. S-1
        for s in range(1, self.n_stages):
            q_prev, n_prev = self.stages[s - 1]
            q_cur, n_cur = self.stages[s]
            xq, hq_live = _run_segment(stack_q, xq, q_prev + 1, q_cur, past_q, wi_q, pi_q, use_checkpoint=use_checkpoint)
            xn, hn_live = _run_segment(stack_n, xn, n_prev + 1, n_cur, past_n, wi_n, pi_n, use_checkpoint=use_checkpoint)
            if coupled:
                hq_use, hn_use = hq_live, hn_live
            else:
                assert solo_bands_q is not None and solo_bands_n is not None
                hq_use, hn_use = solo_bands_q[s], solo_bands_n[s]
            if perm is not None:
                hq_use = hq_use[perm.to(hq_use.device)]
                hn_use = hn_use[perm.to(hn_use.device)]
            xq, xn, z_lam, gs = self.exchange_stage(s, xq, hq_use, xn, hn_use, z_lam)
            stage_gates.append(gs)

        # Final segments to LM heads
        q_last, n_last = self.stages[-1]
        xq_fin, _ = _run_segment(stack_q, xq, q_last + 1, stack_q.n_blocks - 1, past_q, wi_q, pi_q, use_checkpoint=use_checkpoint)
        xn_fin, _ = _run_segment(stack_n, xn, n_last + 1, stack_n.n_blocks - 1, past_n, wi_n, pi_n, use_checkpoint=use_checkpoint)
        return xq_fin, xn_fin, stage_gates


@torch.no_grad()
def _run_fullseq_segment(
    stack,
    h: torch.Tensor,  # [1, T, D]
    ctx: dict,
    start_l: int,
    end_l: int,       # inclusive
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run full-sequence ``[1, T, D]`` layers ``start_l .. end_l`` (inclusive) during live single-pass
    coupled generation, returning ``(h_next [1, T, D], last_tok_routed_band [1, D] fp32)`` with
    Nemotron's shared expert strictly excluded (Rule 8)."""
    acc = torch.zeros((1, stack.d_model), dtype=torch.float32, device=h.device)
    for li in range(start_l, end_l + 1):
        layer = stack.base.layers[li]
        if stack.kind == "qwen3_moe":
            hn1 = layer.input_layernorm(h)
            attn_out = layer.self_attn(
                hidden_states=hn1, attention_mask=ctx["mask"], position_ids=ctx["pos"],
                past_key_values=None, use_cache=False, position_embeddings=ctx["pe"],
            )[0]
            h = h + attn_out
            hn2 = layer.post_attention_layernorm(h)
            moe = stack.moe[li]
            moe.token_valid = ctx.get("valid")
            try:
                moe_out = moe(hn2)
            finally:
                moe.token_valid = None
            h = h + moe_out
            acc = acc + moe_out[:, -1].float()
        elif getattr(layer, "block_type", None) == "moe":
            hn = layer.norm(h.to(dtype=layer.norm.weight.dtype))
            moe = stack.moe[li]
            moe.token_valid = ctx.get("valid")
            try:
                moe_out = moe(hn)
            finally:
                moe.token_valid = None
            ro = moe_out[:, -1].float()
            if moe.shared is not None:
                ro = ro - moe.shared(hn[:, -1]).float()
            h = h + moe_out
            acc = acc + ro
        else:
            h = stack.block(li, h, ctx)
    return h, acc


@torch.no_grad()
def coupled_live_step_logits(
    stack_q,
    stack_n,
    q_ids: Sequence[int],
    n_ids: Sequence[int],
    lam: CoupledStageLaM30B | None,
    *,
    inject: bool = True,
    pool=None,
) -> tuple[torch.Tensor, torch.Tensor, list[dict[str, float]]]:
    """Single-pass simultaneous closed-loop ``Q ⇄ LaM ⇄ N`` step for live dual-GPU chat!

    Runs BOTH 30B models from layer 0 to their LM heads ONCE (optionally concurrently across
    GPU 0 and GPU 1 via ``pool``), synchronizing at every stage in ``lam.stages`` to exchange
    live co-evolved routed-only MoE bands in both directions simultaneously.
    Returns ``(logits_q [V_q], logits_n [V_n], stage_gates)``."""
    dev_q = next(stack_q.lm.parameters()).device
    dev_n = next(stack_n.lm.parameters()).device
    ids_q = torch.tensor([list(q_ids)], dtype=torch.long, device=dev_q)
    ids_n = torch.tensor([list(n_ids)], dtype=torch.long, device=dev_n)
    val_q = torch.ones_like(ids_q, dtype=torch.bool)
    val_n = torch.ones_like(ids_n, dtype=torch.bool)

    def _both(fq, fn):
        if pool is None:
            return fq(), fn()
        a = pool.submit(fq)
        b = pool.submit(fn)
        return a.result(), b.result()

    (hq, ctx_q), (hn, ctx_n) = _both(
        lambda: stack_q.start(ids_q, val_q),
        lambda: stack_n.start(ids_n, val_n),
    )

    stages = lam.stages if lam is not None else ()
    q_cur, n_cur = 0, 0
    z_lam: torch.Tensor | None = None
    stage_gates: list[dict[str, float]] = []

    for s, (ql, nl) in enumerate(stages):
        (hq, band_q), (hn, band_n) = _both(
            lambda _hq=hq, _s=q_cur, _e=ql: _run_fullseq_segment(stack_q, _hq, ctx_q, _s, _e),
            lambda _hn=hn, _s=n_cur, _e=nl: _run_fullseq_segment(stack_n, _hn, ctx_n, _s, _e),
        )
        if inject and lam is not None:
            xq_new, xn_new, z_lam, gs = lam.exchange_stage(s, hq[:, -1], band_q, hn[:, -1], band_n, z_lam)
            hq = hq.clone(); hq[:, -1] = xq_new
            hn = hn.clone(); hn[:, -1] = xn_new
            stage_gates.append(gs)
        else:
            stage_gates.append({"g_qn": 0.0, "g_nq": 0.0})
        q_cur, n_cur = ql + 1, nl + 1

    (hq, _), (hn, _) = _both(
        lambda _hq=hq, _s=q_cur: _run_fullseq_segment(stack_q, _hq, ctx_q, _s, stack_q.n_blocks - 1),
        lambda _hn=hn, _s=n_cur: _run_fullseq_segment(stack_n, _hn, ctx_n, _s, stack_n.n_blocks - 1),
    )
    lg_q, lg_n = _both(
        lambda: stack_q.head(hq[:, -1]).squeeze(0),
        lambda: stack_n.head(hn[:, -1]).squeeze(0),
    )
    return lg_q, lg_n, stage_gates
