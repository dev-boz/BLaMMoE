"""Expert and bridge telemetry for the live NemoQwen / Qwenotron chat (read-only hooks).

Two context managers watch a live generation without changing a single number it computes:

- ``ExpertTelemetryCollector(stack)`` hooks the router (``moe.gate``) of every MoE block of an
  ``HFStack`` (``blammoe/models/hf_pair.py``; spec 1.1 hook point). The router returns
  ``(router_logits [N, E], weights [N, k], idx [N, k])`` for the flattened tokens; the hook keeps
  the LAST row (the newest token of a batch-1 forward), so after one forward it holds, per MoE
  layer, the exact top-k expert ids and routing weights that chose the experts for the token being
  predicted. These are the router's ids, i.e. which experts were routed (CLAUDE.md rule 8: routed
  experts only; Nemotron's shared expert is never routed and never appears here).
- ``BridgeTelemetryCollector(translator)`` wraps the translator's ``step_layer`` on the instance
  (removed on exit, so the class method is untouched) and records, per receiver layer, the gate
  ``g_l`` and, for ``LatentDecisionTransformer`` / ``VerticallyCausalLatentHybrid``, the donor-slot
  attention ``a_{l,k}`` (``blammoe/pilot/latent_translator.py``), recomputed from forward hooks on
  the slot heads exactly as ``step_layer`` forms it. For the multidomain routers
  (``latent_controller.VerticalGRURouter`` and ``midrouter.MultiLayerMidRouter``) it wraps
  ``step_layer_stateful`` / ``step_layer`` instead and reads both off the returned mixing weights
  ``w = [1 - g, g * a_1 .. g * a_K]``: ``g = 1 - w[-1, 0]``, ``a = w[-1, 1:] / sum(w[-1, 1:])``.

``ExpertUsage`` keeps the cumulative per-(layer, expert) routing counts over a conversation.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

LN2 = math.log(2.0)


def _entropy_bits(p: torch.Tensor) -> float:
    p = p.double().clamp_min(0.0)
    s = float(p.sum())
    if s <= 0.0:
        return 0.0
    p = p / s
    nz = p[p > 0]
    return float(-(nz * nz.log()).sum() / LN2)


def router_probs(kind: str, logits: torch.Tensor) -> torch.Tensor:
    """The router's full distribution over experts for one token: softmax for qwen3_moe, normalized
    sigmoid scores for nemotron_h (its router scores experts with a sigmoid)."""
    lf = logits.double()
    if kind == "nemotron_h":
        s = torch.sigmoid(lf)
        return s / s.sum().clamp_min(1e-30)
    return F.softmax(lf, dim=-1)


class ExpertTelemetryCollector:
    """Context manager: forward hooks on ``moe.gate`` of every MoE layer of ``stack``.

    ``layers()`` returns ``{layer: {"ids": [...], "weights": [...]}}`` for the newest token of the
    last forward (``weights`` normalized to sum 1 over the token's top-k; ``raw_weights`` keeps the
    router's own values, e.g. Nemotron's scaled sigmoid weights). ``n_forwards`` counts completed
    router calls on the first MoE layer, so a caller can tell whether a forward happened."""

    def __init__(self, stack: Any):
        self.stack = stack
        self.kind: str = stack.kind
        self.moe_layers: list[int] = sorted(stack.moe)
        self.n_experts: int = int(stack.n_experts)
        self.top_k: int = int(stack.top_k)
        self._last: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self.n_forwards = 0

    def _hook(self, layer: int):
        first = layer == self.moe_layers[0]

        def hk(_mod: nn.Module, _inp: tuple, out: tuple) -> None:
            logits, weights, idx = out[0], out[1], out[2]
            self._last[layer] = (idx[-1].detach(), weights[-1].detach(), logits[-1].detach())
            if first:
                self.n_forwards += 1
        return hk

    def __enter__(self) -> "ExpertTelemetryCollector":
        if self._handles:
            raise RuntimeError("ExpertTelemetryCollector is already active")
        for li in self.moe_layers:
            self._handles.append(self.stack.moe[li].gate.register_forward_hook(self._hook(li)))
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def clear(self) -> None:
        self._last.clear()

    def has_data(self) -> bool:
        return bool(self._last)

    def layers(self, ndigits: int = 4) -> dict[int, dict[str, list]]:
        out: dict[int, dict[str, list]] = {}
        for li in self.moe_layers:
            if li not in self._last:
                continue
            idx, w, _ = self._last[li]
            idx, wf = idx.cpu(), w.cpu().double()  # one transfer per row (GPU stacks)
            tot = float(wf.sum())
            wn = (wf / tot) if tot > 0 else wf
            order = torch.argsort(wn, descending=True, stable=True)
            out[li] = {
                "ids": [int(idx[j]) for j in order],
                "weights": [round(float(wn[j]), ndigits) for j in order],
                "raw_weights": [round(float(wf[j]), ndigits) for j in order],
            }
        return out

    def summary(self, layers: dict[int, dict[str, list]] | None = None) -> dict[str, Any]:
        """Per-token summary: active (layer, expert) slots, distinct expert ids across layers,
        mean routing entropy (full router distribution and within the top-k), and the expert ids
        that were active in the most layers."""
        layers = self.layers() if layers is None else layers
        if not layers:
            return {"n_active": 0, "n_unique": 0, "router_entropy_bits": 0.0, "topk_entropy_bits": 0.0, "top_ids": []}
        counts: dict[int, int] = {}
        for rec in layers.values():
            for e in rec["ids"]:
                counts[e] = counts.get(e, 0) + 1
        r_ent = [_entropy_bits(router_probs(self.kind, self._last[li][2].cpu())) for li in layers if li in self._last]
        k_ent = [_entropy_bits(torch.tensor(rec["weights"])) for rec in layers.values()]
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        return {
            "n_active": sum(len(r["ids"]) for r in layers.values()),
            "n_unique": len(counts),
            "router_entropy_bits": round(sum(r_ent) / max(1, len(r_ent)), 4),
            "topk_entropy_bits": round(sum(k_ent) / max(1, len(k_ent)), 4),
            "top_ids": [[e, c] for e, c in top],
        }


class ExpertUsage:
    """Cumulative routing counts ``[n_layers, n_experts]`` over a conversation, rows in
    ``moe_layers`` order."""

    def __init__(self, moe_layers: list[int], n_experts: int):
        self.moe_layers = list(moe_layers)
        self.n_experts = int(n_experts)
        self._row = {l: i for i, l in enumerate(self.moe_layers)}
        self.counts = [[0] * self.n_experts for _ in self.moe_layers]
        self.n_tokens = 0

    def add(self, layers: dict[Any, dict[str, list]]) -> None:
        for li, rec in layers.items():
            row = self.counts[self._row[int(li)]]
            for e in rec["ids"]:
                row[int(e)] += 1
        self.n_tokens += 1

    def reset(self) -> None:
        self.counts = [[0] * self.n_experts for _ in self.moe_layers]
        self.n_tokens = 0

    def per_expert(self) -> list[int]:
        """Counts summed over layers (the expert-frequency sparkline)."""
        return [sum(r[e] for r in self.counts) for e in range(self.n_experts)]

    def top(self, n: int = 8) -> list[list[int]]:
        """Most-used (layer, expert) cells: ``[[layer, expert, count], ...]``."""
        cells = [(self.moe_layers[i], e, c) for i, r in enumerate(self.counts) for e, c in enumerate(r) if c]
        cells.sort(key=lambda t: (-t[2], t[0], t[1]))
        return [list(t) for t in cells[:n]]

    def to_dict(self) -> dict[str, Any]:
        return {"layers": self.moe_layers, "n_experts": self.n_experts, "n_tokens": self.n_tokens,
                "counts": self.counts}


def bridge_kind(module: Any) -> str:
    """``"latent"`` for begin_pass / step_layer translators (``LatentDecisionTransformer`` & co.),
    ``"router"`` for ``VerticalGRURouter`` / ``MultiLayerMidRouter`` (step_layer on WP4-ridge slot
    predictions), ``"none"`` for no bridge."""
    if module is None:
        return "none"
    if hasattr(module, "begin_pass"):
        return "latent"
    if hasattr(module, "step_layer"):
        return "router"
    raise TypeError(f"{type(module).__name__} is neither a latent translator nor a slot router")


class BridgeTelemetryCollector:
    """Context manager recording the bridge's per-layer gate and donor-slot attention for the
    newest position (row ``-1``) of each layer call.

    ``gates`` = ``{receiver layer: g_l}``, ``slots`` = ``{receiver layer: [a_{l,k}]}`` (only for
    bridges with a slot softmax: every router, ``LatentDecisionTransformer``,
    ``VerticallyCausalLatentHybrid``). The wrapper calls the original method and returns its result
    unchanged."""

    def __init__(self, translator: nn.Module):
        self.tr = translator
        self.gates: dict[int, float] = {}
        self.slots: dict[int, list[float]] = {}
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._seen: dict[str, torch.Tensor] = {}
        self._kind = type(translator).__name__
        self._bridge = bridge_kind(translator)
        self._wrapped: str | None = None

    def _capture(self, name: str):
        def hk(_m: nn.Module, _i: tuple, out: torch.Tensor) -> None:
            self._seen[name] = out.detach()
        return hk

    def _slot_weights(self, layer: int) -> torch.Tensor | None:
        if self._kind == "LatentDecisionTransformer":
            if "slot_head" not in self._seen or "slot_geom" not in self._seen:
                return None
            ri = self.tr._layer_idx[layer]
            s = self.tr.slot_bias[ri][None, :] + self._seen["slot_geom"].squeeze(-1) + self._seen["slot_head"]
            return F.softmax(s, dim=-1)
        if self._kind == "VerticallyCausalLatentHybrid":
            sh = self._seen.get("slot_head")
            return None if sh is None else F.softmax(sh, dim=-1)
        return None

    def _record_router(self, layer: int, w: torch.Tensor) -> None:
        """``w [M, 1 + K] = [1 - g, g * a]`` -> gate and slot attention of the newest row."""
        wl = w.detach().reshape(w.shape[0], -1)[-1].double().cpu()
        self.gates[int(layer)] = float(1.0 - wl[0])
        ws = wl[1:]
        tot = float(ws.sum())
        k = ws.shape[0]
        self.slots[int(layer)] = [float(v) for v in ws / tot] if tot > 0.0 else [1.0 / k] * k

    def __enter__(self) -> "BridgeTelemetryCollector":
        if self._wrapped is not None:
            raise RuntimeError("BridgeTelemetryCollector is already active")
        tr = self.tr
        if self._bridge == "router" and hasattr(tr, "step_layer_stateful"):
            orig_s = type(tr).step_layer_stateful  # VerticalGRURouter: step_layer goes through it too

            def wrapped_s(layer: int, x: torch.Tensor, preds: torch.Tensor, *a, **kw):
                x_out, w, z = orig_s(tr, layer, x, preds, *a, **kw)
                self._record_router(layer, w)
                return x_out, w, z

            tr.step_layer_stateful = wrapped_s
            self._wrapped = "step_layer_stateful"
        elif self._bridge == "router":
            orig_r = type(tr).step_layer

            def wrapped_r(layer: int, x: torch.Tensor, preds: torch.Tensor, *a, **kw):
                x_out, w = orig_r(tr, layer, x, preds, *a, **kw)
                self._record_router(layer, w)
                return x_out, w

            tr.step_layer = wrapped_r
            self._wrapped = "step_layer"
        else:
            orig = type(tr).step_layer

            def wrapped(layer: int, x: torch.Tensor, state: dict, *a, **kw):
                self._seen.clear()
                x_out, g = orig(tr, layer, x, state, *a, **kw)
                self.gates[int(layer)] = float(g.reshape(g.shape[0], -1)[-1, 0])
                sw = self._slot_weights(int(layer))
                if sw is not None:
                    self.slots[int(layer)] = [float(v) for v in sw[-1]]
                return x_out, g

            for name in ("slot_head", "slot_geom"):
                mod = getattr(tr, name, None)
                if isinstance(mod, nn.Module):
                    self._handles.append(mod.register_forward_hook(self._capture(name)))
            tr.step_layer = wrapped  # instance attribute shadows the class method
            self._wrapped = "step_layer"
        return self

    def __exit__(self, *exc) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        if self._wrapped is not None and self._wrapped in self.tr.__dict__:
            delattr(self.tr, self._wrapped)
        self._wrapped = None

    def clear(self) -> None:
        self.gates.clear()
        self.slots.clear()
