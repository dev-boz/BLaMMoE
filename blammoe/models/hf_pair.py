"""Lockstep fused pair for real HF MoE checkpoints (pilot P3; spec 1.1, WP6).

The toy ``FusedPair`` (``blammoe/toy/fused.py``) moved onto off-the-shelf models with
different depths. ``HFStack`` steps one frozen HF causal LM a block at a time, reproducing its
own forward exactly (qwen3_moe; nemotron_h, whose blocks are Mamba / attention / MoE).
``HFFusedPair`` runs two stacks side by side and, at each link ``(layer in A, layer in B)``
- both MoE blocks - lets each model's residual stream cross-attend over the other's routed
expert outputs, through the toy ``Link`` (Tx -> expert-tagged bus -> tanh-gated Rx), with the
same read masks, char-distance buckets, ``BusAblation`` controls and gate start.

Depths differ (48 MoE layers in Qwen3-30B-A3B, 23 MoE blocks among Nemotron-3 Nano's 52), so
links pair layers by hand (e.g. by relative depth, ``moe_depths``). Each model runs up to its
side of the next link, the two exchange, and both carry on. Links are numbered by their place
in the list, as the toy's links 0-3 were.

The frozen models are not registered as submodules: ``state_dict()`` holds only the
translator. Gates at 0 = each model exactly as it runs alone.
"""
from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import RecordingMoE, install_recording
from blammoe.toy.fused import NEVER, NO_ABLATION, REL_BUCKETS, BusAblation, Link, char_distance_buckets, read_mask

SUPPORTED = ("qwen3_moe", "nemotron_h", "olmoe", "qwen2_moe")
_STD_DECODER_KINDS = ("qwen3_moe", "olmoe", "qwen2_moe")


class HFStack:
    """One frozen HF causal LM, stepped block by block."""

    def __init__(self, lm: nn.Module):
        self.lm, self.kind = lm, lm.config.model_type
        if self.kind not in SUPPORTED:
            raise ValueError(f"unsupported model type {self.kind}; known: {SUPPORTED}")
        self.base = lm.model
        if self.kind == "nemotron_h":
            route_mamba_kernels()
        found = [m for m in lm.modules() if isinstance(m, RecordingMoE)]
        self.moe: dict[int, RecordingMoE] = (
            install_recording(lm) if not found else
            {int(n.split(".")[n.split(".").index("layers") + 1]): m
             for n, m in lm.named_modules() if isinstance(m, RecordingMoE)}
        )
        for p in lm.parameters():
            p.requires_grad_(False)
        self._mod = sys.modules[type(self.base).__module__]  # the model's own mask builders
        any_moe = next(iter(self.moe.values()))
        self.d_model, self.n_experts, self.top_k = lm.config.hidden_size, any_moe.num_experts, any_moe.top_k
        self.n_blocks = len(self.base.layers)

    def moe_depths(self) -> dict[int, float]:
        """{MoE block index: relative depth (i + 1) / n_blocks}, for choosing links."""
        return {i: (i + 1) / self.n_blocks for i in sorted(self.moe)}

    def start(self, ids: torch.Tensor, valid: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
        """Embeddings and the per-batch context for ``block``. ``valid`` [B, T] (optional): False at
        right-padding, whose MoE blocks then skip the routed experts (``RecordingMoE.token_valid``);
        nothing real reads a pad, so only the pads' own outputs change."""
        h, ctx = self._start(ids)
        ctx["valid"] = None if valid is None else valid.reshape(-1)
        return h, ctx

    def _start(self, ids: torch.Tensor) -> tuple[torch.Tensor, dict]:
        pos = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        cfg = self.lm.config
        if self.kind in _STD_DECODER_KINDS:
            h = self.base.embed_tokens(ids)
            if getattr(cfg, "sliding_window", None) is not None and self.kind == "qwen3_moe":
                raise ValueError("sliding-window Qwen3-MoE configs are not supported")
            mask = self._mod.create_causal_mask(config=cfg, inputs_embeds=h, attention_mask=None,
                                                past_key_values=None, position_ids=pos)
            return h, {"mask": mask, "pos": pos, "pe": self.base.rotary_emb(h, position_ids=pos)}
        h = self.base.embeddings(ids)
        kw = {"config": cfg, "inputs_embeds": h, "attention_mask": None, "past_key_values": None, "position_ids": pos}
        masks = {"full_attention": self._mod.create_causal_mask(**kw),
                 "linear_attention": self._mod.create_recurrent_attention_mask(**kw)}
        return h, {"masks": masks, "pos": pos}

    def block(self, i: int, h: torch.Tensor, ctx: dict) -> torch.Tensor:
        moe = self.moe.get(i)
        if moe is not None:  # set on every call, so a checkpoint recompute sees the same mask
            moe.token_valid = ctx.get("valid")
        try:
            return self._layer(i, h, ctx)
        finally:
            if moe is not None:
                moe.token_valid = None

    def _layer(self, i: int, h: torch.Tensor, ctx: dict) -> torch.Tensor:
        layer = self.base.layers[i]
        if self.kind in _STD_DECODER_KINDS:
            return layer(h, attention_mask=ctx["mask"], position_ids=ctx["pos"], past_key_values=None,
                         use_cache=False, position_embeddings=ctx["pe"])
        return layer(h, attention_mask=ctx["masks"].get(layer.block_type), position_ids=ctx["pos"],
                     past_key_values=None, use_cache=False)

    def final_norm(self, h: torch.Tensor) -> torch.Tensor:
        """The norm after the last block: its output is what the LM head reads."""
        return (self.base.norm if self.kind in _STD_DECODER_KINDS else self.base.norm_f)(h)

    def head_from_normed(self, h_normed: torch.Tensor) -> torch.Tensor:
        """Apply ONLY ``lm_head`` to states that have ALREADY passed through ``final_norm``."""
        logits = self.lm.lm_head(h_normed)
        return logits if logits.dtype == torch.float64 else logits.float()

    def head(self, h: torch.Tensor) -> torch.Tensor:
        """Logits in float32, as HF's Nemotron head returns them (bf16 logits lose too much for
        the loss), but kept in float64 when the model runs in float64 (the leak audit)."""
        return self.head_from_normed(self.final_norm(h))

    def ce(self, h: torch.Tensor, targets: torch.Tensor, chunk: int = 1024) -> torch.Tensor:
        """Mean next-token CE of final hidden states ``h`` [B, T, d] against ``targets`` [B, T]
        (-100 = ignore), same value as CE on ``head(h)``, but the head runs on ``chunk`` tokens at
        a time under activation checkpointing, so the [B, T, vocab] logits never exist at once."""
        keep = targets.flatten() != -100
        hv, tv = h.flatten(0, 1)[keep], targets.flatten()[keep]
        total = h.new_zeros((), dtype=torch.float64 if h.dtype == torch.float64 else torch.float32)
        for k in range(0, hv.shape[0], chunk):
            part = lambda x, y: F.cross_entropy(self.head(x), y, reduction="sum")  # noqa: E731
            hc, tc = hv[k:k + chunk], tv[k:k + chunk]
            total = total + (checkpoint(part, hc, tc, use_reentrant=False) if hc.requires_grad else part(hc, tc))
        return total / max(1, hv.shape[0])


def nearest_moe_block(stack: HFStack, d: float) -> int:
    """The MoE block nearest relative depth ``d`` (ties: the earlier block)."""
    dep = stack.moe_depths()
    return min(dep, key=lambda i: (abs(dep[i] - d), i))


def links_at_depths(A: HFStack, B: HFStack, depths: list[float]) -> list[tuple[int, int]]:
    """For each relative depth, the MoE block nearest to it in A and in B (ties: the earlier
    block). Refuses depths that land two links on the same block."""
    links = [(nearest_moe_block(A, d), nearest_moe_block(B, d)) for d in depths]
    for side in (0, 1):
        layers = [l[side] for l in links]
        if layers != sorted(set(layers)):
            raise ValueError(f"depths {depths} give non-increasing links on model {'AB'[side]}: {links}")
    return links


class HFFusedPair(nn.Module):
    """Two frozen HF MoEs exchanging routed expert outputs at ``links`` [(layer_a, layer_b), ...]."""

    def __init__(self, A: HFStack, B: HFStack, links: list[tuple[int, int]], d_bus: int = 256,
                 n_heads: int = 8, rel_pos: bool = True, safe_mask: bool = True, checkpoint_blocks: bool = False,
                 q_chunk: int = 0, rel_ends: str = "closed", ffn_mult: int = 0):
        """``rel_ends``: what the char-distance feature measures to. "closed" (default for legacy
        checkpoint compatibility): the writer's closed end. "token" (recommended for new runs):
        the writer token's own end, the chars it had actually read. Either way the read mask uses
        closed ends, and a blocked entry's bias is -inf, so the distance of a token that may not
        be read never reaches the output."""
        super().__init__()
        if rel_ends not in ("closed", "token"):
            raise ValueError(f"rel_ends must be 'closed' or 'token', not {rel_ends!r}")
        self.rel_ends = rel_ends
        for side, stack, layers in (("A", A, [a for a, _ in links]), ("B", B, [b for _, b in links])):
            bad = [l for l in layers if l not in stack.moe]
            if bad:
                raise ValueError(f"model {side} links {bad} are not MoE blocks; MoE blocks: {sorted(stack.moe)}")
            if layers != sorted(set(layers)):
                raise ValueError(f"model {side} links must be strictly increasing: {layers}")
        self.A, self.B = A, B  # plain attributes: the frozen models stay out of state_dict()
        self.link_layers = [tuple(l) for l in links]
        self.rel_pos, self.safe_mask, self.checkpoint_blocks = rel_pos, safe_mask, checkpoint_blocks
        self.q_chunk = q_chunk  # >0: readers attend in chunks of this many queries (memory)
        self.links = nn.ModuleList(
            Link(A.d_model, B.d_model, d_bus, n_heads, A.n_experts, B.n_experts, REL_BUCKETS if rel_pos else 0,
                 ffn_mult=ffn_mult)
            for _ in links
        )

    @torch.no_grad()
    def init_recency_prior(self, strong: float = 3.0, decay: float = 1.0, null_bias: float = 2.0) -> None:
        """Initialize every link's char-distance bias with a steep recency prior (overcomes
        log(S_far / S_near) slot-count dilution across thousands of bus entries at step 0)."""
        for lk in self.links:
            lk.rx_a.init_recency_prior(strong, decay, null_bias)
            lk.rx_b.init_recency_prior(strong, decay, null_bias)

    def _block(self, stack: HFStack, i: int, h: torch.Tensor, ctx: dict, link_layers: set[int]) -> torch.Tensor:
        """One block; with ``checkpoint_blocks``, blocks that need grads recompute their
        activations in backward instead of keeping them (link blocks are exempt: they record
        expert slots as a side effect, which a recompute would not repeat)."""
        if self.checkpoint_blocks and torch.is_grad_enabled() and h.requires_grad and i not in link_layers:
            return checkpoint(stack.block, i, h, ctx, use_reentrant=False)
        return stack.block(i, h, ctx)

    def _read(self, rx, x, bus, mask, want, rel):
        """``rx(x, bus, mask, want, rel)``, optionally over chunks of ``q_chunk`` queries (each
        query attends independently, so the result is the same), each chunk checkpointed when
        grads are on: the [queries x (1 + T_partner * k)] attention scores are never all held,
        in forward or for backward."""
        T = x.shape[1]
        if not self.q_chunk or T <= self.q_chunk and not torch.is_grad_enabled():
            return rx(x, bus, mask, want, rel)
        outs, ws = [], []
        for q in range(0, T, self.q_chunk):
            c = slice(q, q + self.q_chunk)
            args = (x[:, c], bus, mask[:, c], want, None if rel is None else rel[:, c])
            grad = torch.is_grad_enabled() and (x.requires_grad or bus.requires_grad
                                                 or any(p.requires_grad for p in rx.parameters()))
            r = checkpoint(rx, *args, use_reentrant=False) if grad else rx(*args)
            if want:
                outs.append(r[0])
                ws.append(r[1])
            else:
                outs.append(r)
        y = torch.cat(outs, 1)
        return (y, torch.cat(ws, 1)) if want else y

    def _link(self, link, xa, xb, sa, sb, mask_a, mask_b, ia, ib, want, rel_a, rel_b, tags_a, tags_b):
        """The toy ``Link.forward`` with each reader going through ``_read``."""
        ra = self._read(link.rx_a, xa, link._bus(link.tx_b, sb, link.eid_b, ib, tags_b), mask_a, want, rel_a)
        rb = self._read(link.rx_b, xb, link._bus(link.tx_a, sa, link.eid_a, ia, tags_a), mask_b, want, rel_b)
        return ra, rb

    def bridge_parameters(self):
        return self.links.parameters()

    def start_gates(self, a: float = 0.0, b: float = 0.0) -> None:
        """Start every reader part-open: tanh(gate) = ``a`` for A's readers, ``b`` for B's."""
        with torch.no_grad():
            for lk in self.links:
                lk.rx_a.gate.fill_(math.atanh(a))
                lk.rx_b.gate.fill_(math.atanh(b))

    def forward(
        self, ids_a: torch.Tensor, ids_b: torch.Tensor, ends_a: torch.Tensor, ends_b: torch.Tensor,
        *, disabled: frozenset[int] = frozenset(), partner_roll: int = 0, attn: dict | None = None,
        write_ends_a: torch.Tensor | None = None, write_ends_b: torch.Tensor | None = None,
        ablate: tuple[BusAblation, BusAblation] = (NO_ABLATION, NO_ABLATION), hidden: bool = False,
        read_sides: tuple[bool, bool] = (True, True),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Same contract as the toy ``FusedPair.forward``. ``ends_*`` [B, T]: chars each position
        has read; ``write_ends_*``: when each position may be read by the partner (pass
        closed-token ends: required when ``safe_mask``). ``disabled``: link numbers switched off.
        ``partner_roll``: each model hears another document's partner (wrong-partner control).
        ``read_sides``: (a_reads_b, b_reads_a); set one side False for one-way wrong-partner controls
        so the partner runs solo and cannot echo the reader's own inputs back at later links.
        ``hidden``: return each model's final hidden states instead of logits (for ``HFStack.ce``)."""
        if self.safe_mask and (write_ends_a is None or write_ends_b is None):
            raise ValueError("safe_mask pair needs closed-token writer ends (write_ends_a / write_ends_b)")
        A, B = self.A, self.B
        ha, ctx_a = A.start(ids_a, valid=ends_a < NEVER)  # pads (ends NEVER) skip the routed experts
        hb, ctx_b = B.start(ids_b, valid=ends_b < NEVER)
        wa = (ends_a if write_ends_a is None else write_ends_a).roll(partner_roll, 0)
        wb = (ends_b if write_ends_b is None else write_ends_b).roll(partner_roll, 0)
        wa, wb = wa.repeat_interleave(A.top_k, 1), wb.repeat_interleave(B.top_k, 1)
        mask_a, mask_b = read_mask(ends_a, wb), read_mask(ends_b, wa)
        rel_a = rel_b = None
        if self.rel_pos:
            da, db = wa, wb
            if self.rel_ends == "token":
                da = ends_a.roll(partner_roll, 0).repeat_interleave(A.top_k, 1)
                db = ends_b.roll(partner_roll, 0).repeat_interleave(B.top_k, 1)
            rel_a, rel_b = char_distance_buckets(ends_a, db), char_distance_buckets(ends_b, da)
        next_a = next_b = 0
        links_a, links_b = {a for a, _ in self.link_layers}, {b for _, b in self.link_layers}
        read_a, read_b = read_sides
        for n, ((la, lb), link) in enumerate(zip(self.link_layers, self.links)):
            active = n not in disabled and (read_a or read_b)
            ma, mb = A.moe[la], B.moe[lb]
            ma.record, mb.record = active and read_b, active and read_a
            try:
                for i in range(next_a, la + 1):
                    ha = self._block(A, i, ha, ctx_a, links_a)
                for i in range(next_b, lb + 1):
                    hb = self._block(B, i, hb, ctx_b, links_b)
            finally:
                ma.record = mb.record = False
            next_a, next_b = la + 1, lb + 1
            if not active:
                continue
            sa = ia = sb = ib = None
            if read_b:
                sa, ia = ma.last_slots.roll(partner_roll, 0), ma.last_idx.roll(partner_roll, 0)
            if read_a:
                sb, ib = mb.last_slots.roll(partner_roll, 0), mb.last_idx.roll(partner_roll, 0)
            ma.last_slots = ma.last_idx = mb.last_slots = mb.last_idx = None  # free the big tensors
            raw = (sa, sb)
            dt = link.rx_a.gate.dtype
            w_ab = w_ba = None
            la_mask = lb_mask = None
            if read_a:
                sb, la_mask = ablate[1].apply(n, sb, ib, mask_a)  # what A may read of B
                out_a = self._read(link.rx_a, ha.to(dt), link._bus(link.tx_b, sb.to(dt), link.eid_b, ib, ablate[1].tags),
                                   la_mask, attn is not None, rel_a)
                if attn is not None:
                    out_a, w_ab = out_a
                ha = out_a.to(ha.dtype)
            if read_b:
                sa, lb_mask = ablate[0].apply(n, sa, ia, mask_b)  # what B may read of A
                out_b = self._read(link.rx_b, hb.to(dt), link._bus(link.tx_a, sa.to(dt), link.eid_a, ia, ablate[0].tags),
                                   lb_mask, attn is not None, rel_b)
                if attn is not None:
                    out_b, w_ba = out_b
                hb = out_b.to(hb.dtype)
            if attn is not None:
                attn[n] = {"a_reads_b": w_ab, "b_reads_a": w_ba, "a_expert_ids": ia, "b_expert_ids": ib,
                           "a_reads_b_blocked": la_mask, "b_reads_a_blocked": lb_mask,
                           "a_expert_out": raw[0], "b_expert_out": raw[1]}
        for i in range(next_a, A.n_blocks):
            ha = self._block(A, i, ha, ctx_a, links_a)
        for i in range(next_b, B.n_blocks):
            hb = self._block(B, i, hb, ctx_b, links_b)
        return (ha, hb) if hidden else (A.head(ha), B.head(hb))
