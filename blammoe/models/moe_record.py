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
The forward unpacks the experts a batch hits in chunks (a few large unpacks per layer instead of
two per expert), and each expert matmul keeps only the packed 4-bit view for backward and unpacks
it again there (``_PackedLinear``). Otherwise autograd would hold every unpacked bf16 expert of
every layer behind a link (~1.2 GB per Qwen3-30B layer) until backward.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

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


KINDS = {
    "Qwen3MoeSparseMoeBlock": ("qwen3_moe", ("gate_up_proj", "down_proj")),
    "NemotronHMoE": ("nemotron_h", ("up_proj", "down_proj")),
}


class RecordingMoE(nn.Module):
    def __init__(self, block: nn.Module):
        super().__init__()
        cls = type(block).__name__
        if cls not in KINDS:
            raise ValueError(f"unsupported MoE block {cls}; known: {sorted(KINDS)}")
        self.kind, self.weight_names = KINDS[cls]
        self.gate, self.experts = block.gate, block.experts
        self.shared = getattr(block, "shared_experts", None) if self.kind == "nemotron_h" else None
        if self.kind == "nemotron_h" and not (
            isinstance(block.fc1_latent_proj, nn.Identity) and isinstance(block.fc2_latent_proj, nn.Identity)
        ):
            raise ValueError("nemotron_h latent MoE projection is not supported")
        self.packed: dict[str, Packed4] = {}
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

    def expert(self, x: torch.Tensor, e: int, w: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        """Expert ``e``'s own output on ``x`` [N, d] (no router weight); ``w`` = its weights if
        already unpacked."""
        w = w if w is not None else self._weights([e], x.dtype)[0]
        act = self.experts.act_fn
        if self.kind == "qwen3_moe":
            gate, up = self._linear(x, "gate_up_proj", e, w["gate_up_proj"]).chunk(2, dim=-1)
            h = act(gate) * up
        else:
            h = act(self._linear(x, "up_proj", e, w["up_proj"]))
        return self._linear(h, "down_proj", e, w["down_proj"])

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        if self.kind == "qwen3_moe":
            _, weights, idx = self.gate(flat)
            acc = torch.zeros_like(flat)
        else:  # nemotron accumulates in the router's dtype (float32), as HF does
            _, weights, idx = self.gate(hidden_states)
            acc = torch.zeros_like(flat, dtype=weights.dtype)
        k = idx.shape[-1]
        slots = flat.new_zeros(flat.shape[0], k, flat.shape[-1]) if self.record else None
        with torch.no_grad():  # same visiting order as the HF loops: ascending expert id
            mask = F.one_hot(idx, num_classes=self.num_experts + 1).permute(2, 1, 0)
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
        if self.shared is not None:
            out = out + self.shared(hidden_states)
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
