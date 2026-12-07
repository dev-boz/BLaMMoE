"""Recording MoE blocks for real HF checkpoints (pilot P2; spec 1.1 hook point).

Replaces a model's HF MoE blocks with a wrapper that computes exactly the same output and,
when ``record`` is set, also keeps each routed expert's own output per top-k slot, before
the router weight: ``last_idx`` [B, T, k] and ``last_slots`` [B, T, k, d]. That is the same
interface as the toy MoE (``blammoe/toy/moe.py``), so the per-expert bus in
``blammoe/toy/fused.py`` reads real models the same way. Routed-only by construction
(CLAUDE.md rule 8): an expert's output exists only for the tokens routed to it.

Supported (transformers 5.x, experts fused into 3-D tensors [E, out, in]):
- ``Qwen3MoeSparseMoeBlock`` (qwen3_moe): softmax top-k router, gated experts
  (``gate_up_proj`` -> act(gate) * up -> ``down_proj``), no shared expert.
- ``NemotronHMoE`` (nemotron_h): sigmoid router with scaling, ungated experts
  (``up_proj`` -> act -> ``down_proj``), plus a shared expert that is added to the block
  output but never recorded (it isn't routed). Latent projection is not supported.

``quantize(group)`` swaps the fused expert tensors for 4-bit packs (``blammoe/models/quant.py``).

Two equal ways to run the experts (``grouped``):
- grouped (default): the token-slot pairs are sorted by expert once (one host sync per layer, for
  the counts), the experts are taken in chunks of consecutive ids, each chunk's weights are
  unpacked in one call, and the chunk runs as padded batched matmuls ([experts, max tokens, d]).
  With packed weights each chunk runs under activation checkpointing, so backward unpacks the
  chunk again instead of autograd holding every unpacked expert of every layer behind a link
  (~1.2 GB per Qwen3-30B layer). GPU job 3 (2026-11-04) found the loop below spent ~23 s per
  training step mostly launching ~570k small kernels and ~15k host syncs; this path does a
  few dozen calls per layer.
- loop (``grouped = False``): one expert at a time in ascending id, as the HF eager loop does,
  bit-for-bit equal to HF in float64. Each expert matmul keeps only the packed view for backward
  and unpacks it again there (``_PackedLinear``). Kept as the reference the grouped path is
  tested against (equal to 1e-12 in float64, forward and gradients).
The grouped path also skips padding: ``token_valid`` (set per call by ``HFStack.block``) marks
pad tokens, which get no routed expert (output 0 there, plus Nemotron's shared expert). Random
pilot batches are ~2.15x padding (zh windows are 3-4x longer in tokens), and nothing real reads
a pad. Both accumulate in the same dtype as HF (the
hidden dtype for Qwen, the router's float32 for Nemotron) and add a token's k expert outputs
in ascending expert id, as HF does.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from blammoe.models.quant import Packed4, pack4, unpack4

UNPACK_CHUNK_BYTES = 1 << 29  # float32 working set per chunked unpack (~3x this is transient)


class _PackedLinear(torch.autograd.Function):
    """``F.linear(x, w)`` where ``w`` = ``unpack4(p)`` is frozen: saves only the packed view ``p``
    (no copy: it indexes the stored codes) and unpacks it again for the input gradient."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, p: Packed4) -> torch.Tensor:
        ctx.p = p
        return F.linear(x, w)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        return g @ unpack4(ctx.p, g.dtype), None, None


class _Take(torch.autograd.Function):
    """``x.index_select(0, idx)`` for ``idx`` without repeats; backward scatters the gradient
    back with ``index_copy`` (no atomics, deterministic) instead of ``index_add``."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(idx)
        ctx.n = x.shape[0]
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, g: torch.Tensor):
        (idx,) = ctx.saved_tensors
        return g.new_zeros(ctx.n, *g.shape[1:]).index_copy_(0, idx, g), None


KINDS = {
    "Qwen3MoeSparseMoeBlock": ("qwen3_moe", ("gate_up_proj", "down_proj")),
    "OlmoeSparseMoeBlock": ("olmoe", ("gate_up_proj", "down_proj")),
    "Qwen2MoeSparseMoeBlock": ("qwen2_moe", ("gate_up_proj", "down_proj")),
    "NemotronHMoE": ("nemotron_h", ("up_proj", "down_proj")),
}
_GATED_EXPERT_KINDS = ("qwen3_moe", "olmoe", "qwen2_moe")


class RecordingMoE(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        cls = type(block).__name__
        if cls not in KINDS:
            raise ValueError(f"unsupported MoE block {cls}; known: {sorted(KINDS)}")
        self.kind, self.weight_names = KINDS[cls]
        self.gate, self.experts = block.gate, block.experts
        if self.kind == "nemotron_h":
            self.shared = getattr(block, "shared_experts", None)
            self.shared_gate = None
        elif self.kind == "qwen2_moe":
            self.shared = getattr(block, "shared_expert", None)
            self.shared_gate = getattr(block, "shared_expert_gate", None)
        else:
            self.shared = None
            self.shared_gate = None
        if self.kind == "nemotron_h" and not (
            isinstance(block.fc1_latent_proj, nn.Identity) and isinstance(block.fc2_latent_proj, nn.Identity)
        ):
            raise ValueError("nemotron_h latent MoE projection is not supported")
        self.packed: dict[str, Packed4] = {}
        self.grouped = True
        self.token_valid: torch.Tensor | None = None  # [N] bool; False = padding, no routed experts
        self.record = False
        self.last_idx: torch.Tensor | None = None
        self.last_slots: torch.Tensor | None = None

    @property
    def num_experts(self) -> int:
        return self.experts.num_experts

    @property
    def top_k(self) -> int:
        return self.gate.top_k

    def quantize(self, group: int = 64) -> None:
        """Replace the fused expert tensors with 4-bit packs and free the originals."""
        for n in self.weight_names:
            p = getattr(self.experts, n)
            self.packed[n] = pack4(p.data, group)
            setattr(self.experts, n, nn.Parameter(p.data.new_empty(0), requires_grad=False))

    def _weights(self, es: list[int], dtype: torch.dtype) -> list[dict[str, torch.Tensor]]:
        """Weights of experts ``es``, packed ones unpacked in one call per tensor name."""
        out: list[dict[str, torch.Tensor]] = [{} for _ in es]
        for n in self.weight_names:
            if n in self.packed:
                p = self.packed[n]
                w = unpack4(p[torch.tensor(es, device=p.codes.device)], dtype)
                for i in range(len(es)):
                    out[i][n] = w[i]
            else:  # views of the stored tensor, no copy
                for i, e in enumerate(es):
                    out[i][n] = getattr(self.experts, n)[e]
        return out

    def _chunk(self) -> int:
        """Experts per chunked unpack (all of them when nothing is packed)."""
        if not self.packed:
            return self.num_experts
        per = sum(4 * p.shape[-2] * p.shape[-1] for p in self.packed.values())
        return max(1, UNPACK_CHUNK_BYTES // per)

    def _linear(self, x: torch.Tensor, name: str, e: int, w: torch.Tensor) -> torch.Tensor:
        if name in self.packed:
            return _PackedLinear.apply(x, w, self.packed[name][e])
        return F.linear(x, w)

    def shared_out(self, x: torch.Tensor) -> torch.Tensor | None:
        """Exact shared-expert contribution for ``x`` (gated for ``qwen2_moe``, ungated for
        ``nemotron_h``, ``None`` when the model has no shared expert). Used for Rule-8 subtraction."""
        if self.shared is None:
            return None
        sh = self.shared(x)
        if self.shared_gate is not None:
            sh = F.sigmoid(self.shared_gate(x)) * sh
        return sh

    def expert(self, x: torch.Tensor, e: int, w: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """Expert ``e``'s own output on ``x`` [N, d] (no router weight); ``w`` = its weights if
        already unpacked."""
        w = w if w is not None else self._weights([e], x.dtype)[0]
        act = self.experts.act_fn
        if self.kind in _GATED_EXPERT_KINDS:
            gate, up = self._linear(x, "gate_up_proj", e, w["gate_up_proj"]).chunk(2, dim=-1)
            h = act(gate) * up
        else:
            h = act(self._linear(x, "up_proj", e, w["up_proj"]))
        return self._linear(h, "down_proj", e, w["down_proj"])

    def _range_weights(self, e0: int, e1: int, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Weights of experts e0..e1-1 as [G, out, in] per tensor name (packed ones unpacked)."""
        return {n: unpack4(self.packed[n][e0:e1], dtype) if n in self.packed else getattr(self.experts, n)[e0:e1]
                for n in self.weight_names}

    def _chunk_mlp(self, x: torch.Tensor, e0: int, e1: int, counts: list[int]) -> torch.Tensor:
        """Outputs of experts e0..e1-1 on ``x`` [M, d], rows sorted by expert with ``counts[g]``
        rows for expert e0+g, as padded batched matmuls."""
        G, dev = e1 - e0, x.device
        c = torch.tensor(counts, device=dev)
        g = torch.repeat_interleave(torch.arange(G, device=dev), c)
        r = torch.arange(x.shape[0], device=dev) - (torch.cumsum(c, 0) - c)[g]  # rank within its expert
        cmax, d = max(counts), x.shape[-1]
        rows = g * cmax + r  # flat row in the padded [G * cmax, d] layout
        # index_copy / index_select, not advanced indexing: their backward is a cheap index_select /
        # index_add, where x[i]'s backward is a sorting index_put (GPU job 3b: ~3 s a step)
        xp = x.new_zeros(G * cmax, d).index_copy(0, rows, x).view(G, cmax, d)
        w = self._range_weights(e0, e1, x.dtype)
        act = self.experts.act_fn
        if self.kind in _GATED_EXPERT_KINDS:
            gate, up = torch.bmm(xp, w["gate_up_proj"].transpose(1, 2)).chunk(2, dim=-1)
            h = act(gate) * up
        else:
            h = act(torch.bmm(xp, w["up_proj"].transpose(1, 2)))
        return _Take.apply(torch.bmm(h, w["down_proj"].transpose(1, 2)).reshape(G * cmax, -1), rows)

    def _experts_grouped(self, flat: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """[N, k, d]: each routed expert's own output per (token, slot); 0 for an index equal to
        ``num_experts`` (no expert), as in the loop."""
        N, k = idx.shape
        E = self.num_experts
        order = torch.argsort(idx.reshape(-1), stable=True)  # by expert id, then token, then slot
        counts = torch.bincount(idx.reshape(-1), minlength=E + 1).tolist()  # the one host sync
        # each token k times (backward: a sum over k), then sorted (a permutation)
        xs = _Take.apply(flat.unsqueeze(1).expand(N, k, flat.shape[-1]).reshape(N * k, -1), order)
        step = self._chunk()
        ckpt = bool(self.packed) and torch.is_grad_enabled()
        ys, start = [], 0
        for e0 in range(0, E, step):
            e1 = min(E, e0 + step)
            m = sum(counts[e0:e1])
            if not m:
                continue
            x = xs[start:start + m]
            args = (x, e0, e1, counts[e0:e1])
            ys.append(checkpoint(self._chunk_mlp, *args, use_reentrant=False) if ckpt else self._chunk_mlp(*args))
            start += m
        if start < N * k:  # slots with no expert
            ys.append(flat.new_zeros(N * k - start, flat.shape[-1]))
        y_sorted = torch.cat(ys) if len(ys) > 1 else ys[0]
        inv = torch.empty_like(order)
        inv[order] = torch.arange(N * k, device=order.device)
        return _Take.apply(y_sorted, inv).reshape(N, k, -1)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        if self.kind in _GATED_EXPERT_KINDS:
            _, weights, idx = self.gate(flat)
            acc = torch.zeros_like(flat)
        else:  # nemotron accumulates in the router's dtype (float32), as HF does
            _, weights, idx = self.gate(hidden_states)
            acc = torch.zeros_like(flat, dtype=weights.dtype)
        k = idx.shape[-1]
        run_idx = idx  # pads go to "no expert" (y = 0); the recorded idx stays the router's
        if self.token_valid is not None:
            run_idx = idx.masked_fill(~self.token_valid.reshape(-1, 1), self.num_experts)
        if self.grouped:
            y = self._experts_grouped(flat, run_idx)  # [N, k, d]
            # add a token's experts in ascending id, as HF does (Nemotron sums in float32, where the
            # order shows); the reorder is a permutation, so _Take, not gather (whose scatter-add
            # backward cost ~1 s a step). A slot with no expert has y = 0 and adds exactly 0.
            contrib = (y * weights[..., None]).to(acc.dtype).reshape(-1, flat.shape[-1])
            by_id = torch.argsort(idx, dim=1, stable=True) + torch.arange(0, idx.numel(), k, device=idx.device)[:, None]
            contrib = _Take.apply(contrib, by_id.reshape(-1)).view(-1, k, flat.shape[-1])
            for j in range(k):
                acc = acc + contrib[:, j]
            out = acc.to(flat.dtype).reshape(shape)
            sh = self.shared_out(hidden_states)
            if sh is not None:
                out = out + sh
            if self.record:
                self.last_idx = idx.reshape(*shape[:-1], k)
                self.last_slots = y.reshape(*shape[:-1], k, shape[-1])
            return out
        slots = flat.new_zeros(flat.shape[0], k, flat.shape[-1]) if self.record else None
        with torch.no_grad():  # same visiting order as the HF loops: ascending expert id
            mask = F.one_hot(run_idx, num_classes=self.num_experts + 1).permute(2, 1, 0)
            hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()
        hit = [e for e in hit if e != self.num_experts]
        step = self._chunk()
        for c in range(0, len(hit), step):
            es = hit[c:c + step]
            for e, w in zip(es, self._weights(es, flat.dtype)):
                slot, tok = torch.where(mask[e])
                y = self.expert(flat[tok], e, w)
                if slots is not None:
                    slots = slots.index_put((tok, slot), y)
                acc.index_add_(0, tok, (y * weights[tok, slot, None]).to(acc.dtype))
        out = acc.to(flat.dtype).reshape(shape)
        sh = self.shared_out(hidden_states)
        if sh is not None:
            out = out + sh
        if slots is not None:
            self.last_idx = idx.reshape(*shape[:-1], k)
            self.last_slots = slots.reshape(*shape[:-1], k, shape[-1])
        return out


def install_recording(model: nn.Module) -> dict[int, RecordingMoE]:
    """Swap every supported MoE block in ``model`` for a ``RecordingMoE`` in place.
    Returns {decoder layer index: wrapper}, keyed by the index in ``...layers.<i>...``."""
    found: dict[int, RecordingMoE] = {}
    for name, mod in list(model.named_modules()):
        if type(mod).__name__ not in KINDS:
            continue
        parent_name, _, attr = name.rpartition(".")
        parts = name.split(".")
        layer = int(parts[parts.index("layers") + 1])
        wrapper = RecordingMoE(mod)
        setattr(model.get_submodule(parent_name), attr, wrapper)
        found[layer] = wrapper
    if not found:
        raise ValueError("no supported MoE block found")
    return found
