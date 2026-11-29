"""Learned per-token multi-layer routing translator (Rung 1; builds on ``midprobe.py``).

Replaces fixed-scale mid-layer injection with a lightweight per-token router at each Nemotron
receiving layer ``l`` (e.g. ``L13, L24, L38``). On every token ``t`` and layer ``l``, the router
scores ``K`` WP4-projected donor candidates ``p_{l,1..K}`` against a ``null`` (stay-solo) option
and outputs convex routing weights ``w = softmax([s_null, s_1, ..., s_K])``:

    x_l' = w_null * x_l + sum_k w_k * p_{l,k} = x_l + sum_k w_k * (p_{l,k} - x_l)

Key properties:
- Trains end-to-end via next-token CE through Nemotron's frozen upper layers (Mamba2 + attention +
  4-bit quantized MoE) using ``midprobe``'s exact detached-past 1-token propagation (zero future
  leakage, ``seq_len = 1`` activation memory).
- Supports ``geom_only=True`` (~150 params/layer: uses only geometric agreement + confidence cues
  ``[cos(x, p_k), log(||p_k||/||x||), ||p_k - x||/||x||, log(||x||)]``) and ``geom_only=False``
  (adds low-rank content bilinear scoring ``q(LN(x)) * k(LN(p_k))``).
- Supports training multiple independent routers simultaneously in one ``[C, M, D]`` forward/backward
  pass so 4-bit MoE weight dequantization and Pass-1 past capture are shared across variants.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.pilot import midprobe


class LayerSlotRouter(nn.Module):
    """Factorized per-token router at one receiving layer over ``{null, slot_1, ..., slot_K}``:
    1. Slot selector: ``slot_probs = softmax(s_slots)`` picks WHICH donor slot(s) to read
       (full softmax gradient across the ``K`` slots without damping by ``w_null``).
    2. Gate: ``g = sigmoid(s_gate(x, p_routed))`` decides WHETHER and HOW MUCH to mix
       ``p_routed = sum_k slot_probs_k * p_k`` into ``x`` (``x_out = x + g * (p_routed - x)``).
    Returns effective convex weights ``[1 - g, g * slot_probs]`` of shape ``[M, 1 + K]``."""

    def __init__(
        self,
        d_model: int,
        n_slots: int,
        *,
        geom_only: bool = False,
        d_proj: int = 32,
        d_hidden: int = 24,
        dropout: float = 0.1,
        null_bias_init: float = 2.2,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_slots = n_slots
        self.geom_only = geom_only
        self.register_buffer("x_rms", torch.tensor(1.0))
        self.slot_bias = nn.Parameter(torch.zeros(n_slots))
        # Gate bias starts negative (-null_bias_init -> g ~= sigmoid(-2.2) ~= 0.10)
        self.gate_bias = nn.Parameter(torch.tensor(-float(null_bias_init)))
        self.slot_lin = nn.Linear(4, 1, bias=False)
        self.gate_lin = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.slot_lin.weight)
        nn.init.zeros_(self.gate_lin.weight)
        self.slot_geom = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        self.gate_geom = nn.Sequential(
            nn.Linear(4, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 1),
        )
        # Small non-zero final init so hidden layer gets immediate gradient from step 0 without perturbing init
        nn.init.normal_(self.slot_geom[-1].weight, std=0.01)
        nn.init.zeros_(self.slot_geom[-1].bias)
        nn.init.normal_(self.gate_geom[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_geom[-1].bias)

        if not geom_only:
            self.ln_x = nn.LayerNorm(d_model)
            self.ln_p = nn.LayerNorm(d_model)
            self.q_proj = nn.Linear(d_model, d_proj, bias=False)
            self.k_proj = nn.Linear(d_model, d_proj, bias=False)
            self.slot_emb = nn.Parameter(torch.randn(n_slots, d_proj) * 0.02)
            self.content_scale = nn.Parameter(torch.zeros(1))
            self.gate_q = nn.Linear(d_proj, 1, bias=False)
            self.gate_bilin = nn.Parameter(torch.zeros(1))
            nn.init.zeros_(self.gate_q.weight)
            self.drop = nn.Dropout(dropout)

    @torch.no_grad()
    def set_x_rms(self, x_fit: torch.Tensor) -> None:
        rms = float(x_fit.float().norm(dim=-1).mean().clamp_min(1e-6))
        self.x_rms.fill_(rms)

    def _geom_feats(self, x: torch.Tensor, preds: torch.Tensor) -> torch.Tensor:
        """Compute scale-invariant geometric cues ``[M, K, 4]`` in float32."""
        xf = x.float()                                                      # [M, D]
        pf = preds.float()                                                  # [M, K, D]
        x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)              # [M, 1]
        p_norm = pf.norm(dim=-1).clamp_min(1e-6)                            # [M, K]
        cos = F.cosine_similarity(xf.unsqueeze(1), pf, dim=-1)              # [M, K]
        log_nr = torch.log(p_norm / x_norm)                                 # [M, K]
        rel_dist = (pf - xf.unsqueeze(1)).norm(dim=-1) / x_norm             # [M, K]
        log_xn = torch.log(x_norm / self.x_rms.clamp_min(1e-6)).expand_as(cos)  # [M, K]
        return torch.stack([cos, log_nr, rel_dist, log_xn], dim=-1)         # [M, K, 4]

    def route_weights(self, x: torch.Tensor, preds: torch.Tensor) -> torch.Tensor:
        """Return effective convex weights ``[M, 1 + K]`` (``[1 - g, g * slot_probs]``)."""
        geom = self._geom_feats(x, preds)                                   # [M, K, 4]
        s_slots = (self.slot_lin(geom) + self.slot_geom(geom)).squeeze(-1) + self.slot_bias[None, :]  # [M, K]
        q = k = None
        if not self.geom_only:
            xf = x.float()
            pf = preds.float()
            q = self.drop(self.q_proj(self.ln_x(xf)))                       # [M, d_proj]
            k = self.k_proj(self.ln_p(pf)) + self.slot_emb[None, :, :]      # [M, K, d_proj]
            bilin = (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(q.shape[-1])
            s_slots = s_slots + self.content_scale * bilin
        slot_probs = F.softmax(s_slots, dim=-1)                             # [M, K]

        # Gate inspects geometric & bilinear agreement of the SELECTED routed vector p_routed
        p_routed = (slot_probs.unsqueeze(-1) * preds.float()).sum(dim=1, keepdim=True)  # [M, 1, D]
        g_geom = self._geom_feats(x, p_routed)[:, 0, :]                     # [M, 4]
        s_gate = self.gate_lin(g_geom) + self.gate_geom(g_geom) + self.gate_bias  # [M, 1]
        if not self.geom_only:
            k_routed = self.k_proj(self.ln_p(p_routed[:, 0]))               # [M, d_proj]
            gb = (q * k_routed).sum(dim=-1, keepdim=True) / math.sqrt(q.shape[-1])
            s_gate = s_gate + self.gate_q(q) + self.gate_bilin * gb
        g = torch.sigmoid(s_gate)                                           # [M, 1]
        return torch.cat([1.0 - g, g * slot_probs], dim=-1)                 # [M, 1 + K]

    def forward(self, x: torch.Tensor, preds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply routed blend ``x + sum_k w_k * (preds_k - x)``; returns ``(x_out, weights)``."""
        w = self.route_weights(x, preds)                                    # [M, 1 + K]
        w_slots = w[:, 1:].to(x.dtype)                                      # [M, K]
        diff = preds.to(x.dtype) - x.unsqueeze(1)                           # [M, K, D]
        delta = (w_slots.unsqueeze(-1) * diff).sum(dim=1)                   # [M, D]
        return x + delta, w


class MultiLayerMidRouter(nn.Module):
    """Set of ``LayerSlotRouter`` modules attached to Nemotron receiving layers ``layers``."""

    def __init__(
        self,
        layers: Sequence[int],
        d_model: int,
        n_slots: int,
        *,
        geom_only: bool = False,
        d_proj: int = 32,
        d_hidden: int = 24,
        dropout: float = 0.1,
        null_bias_init: float = 2.5,
    ):
        super().__init__()
        self.layers = sorted(set(layers))
        self.n_slots = n_slots
        self.routers = nn.ModuleDict({
            str(l): LayerSlotRouter(
                d_model, n_slots, geom_only=geom_only, d_proj=d_proj,
                d_hidden=d_hidden, dropout=dropout, null_bias_init=null_bias_init,
            )
            for l in self.layers
        })

    def set_x_rms(self, x_by_layer: dict[int, torch.Tensor]) -> None:
        for l in self.layers:
            if l in x_by_layer:
                self.routers[str(l)].set_x_rms(x_by_layer[l])

    def step_layer(self, layer: int, x: torch.Tensor, preds: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.routers[str(layer)](x, preds)


def _propagate_routers_batch(
    stack,
    routers: Sequence[MultiLayerMidRouter],
    x_clean_min: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    preds_batch: Sequence[dict[int, torch.Tensor]],
    layers: Sequence[int],
    *,
    return_weights: bool = False,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None]:
    """Propagate ``C = len(routers)`` routers simultaneously as ``[C, M, D]`` from ``min(layers)``
    to ``stack.n_blocks - 1`` sharing ``past``. Supports autograd for training and ``no_grad`` for eval."""
    C = len(routers)
    min_l = layers[0]
    layer_set = set(layers)
    weights_acc = {l: [] for l in layers} if return_weights else None

    def _apply_all(ell: int, h_cm: torch.Tensor) -> torch.Tensor:
        outs = []
        for ci, rtr in enumerate(routers):
            ho, w = rtr.step_layer(ell, h_cm[ci], preds_batch[ci][ell])
            outs.append(ho)
            if return_weights:
                weights_acc[ell].append(w.detach().cpu())
        return torch.stack(outs, dim=0)

    h = x_clean_min.detach().unsqueeze(0).expand(C, -1, -1)
    h = _apply_all(min_l, h)
    for li in range(min_l + 1, stack.n_blocks):
        h = midprobe._step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
        if li in layer_set:
            h = _apply_all(li, h)
    return h, weights_acc


@torch.no_grad()
def eval_mid_routers(
    stack,
    routers: dict[str, MultiLayerMidRouter],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    preds_by_cond: dict[str, dict[int, torch.Tensor]],
    pad: int,
    *,
    batch_windows: int = 8,
    cond_batch: int = 8,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, torch.Tensor]]]:
    """Evaluate named ``(router, preds)`` conditions simultaneously (plus ``"base"``).
    ``routers`` maps each condition name (other than ``"base"``) to its ``MultiLayerMidRouter``
    (multiple conditions like ``foo``, ``foo_mean``, ``foo_wrong`` may share one router instance).
    Returns ``(nats_by_cond, weights_by_cond)`` where ``weights_by_cond[name][ell]`` is ``[N, 1+K]``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = [k for k in preds_by_cond if k != "base"]
    for r in routers.values():
        r.eval()

    out_nats: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in cond_names}
    out_w: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in cond_names}
    nonempty = [(r, ps, ts) for r, ps, ts in zip(rows, pos, targets, strict=True) if ps]
    offset = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        M = len(tgts_b)
        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]

        # Base (zero delta)
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        out_nats["base"].append(F.cross_entropy(stack.head(hb[0]).double(), tgts_b, reduction="none").cpu())
        del hb

        for cs in range(0, len(cond_names), cond_batch):
            c_names = cond_names[cs:cs + cond_batch]
            r_list = [routers[k] for k in c_names]
            p_list = [
                {l: preds_by_cond[k][l][offset:offset + M].to(device=dev, dtype=base_h.dtype) for l in layers}
                for k in c_names
            ]
            h_cm, w_acc = _propagate_routers_batch(
                stack, r_list, base_h, past, win_idx, pos_idx, p_list, layers, return_weights=True
            )
            for ci, k in enumerate(c_names):
                logits = stack.head(h_cm[ci]).double()
                out_nats[k].append(F.cross_entropy(logits, tgts_b, reduction="none").cpu())
                for l in layers:
                    out_w[k][l].append(w_acc[l][ci])
            del h_cm, p_list, w_acc
        del past, x_clean, base_h
        offset += M

    nats = {k: torch.cat(v) for k, v in out_nats.items()}
    weights = {k: {l: torch.cat(out_w[k][l]) for l in layers} for k in cond_names}
    return nats, weights


def train_mid_routers(
    stack,
    routers: dict[str, MultiLayerMidRouter],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_tgts: Sequence[Sequence[int]],
    tr_preds: dict[str, dict[int, torch.Tensor]],
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_tgts: Sequence[Sequence[int]],
    va_preds: dict[str, dict[int, torch.Tensor]],
    layers: Sequence[int],
    pad: int,
    *,
    steps: int = 200,
    batch_windows: int = 12,
    val_batch_windows: int = 12,
    lr: float = 3e-3,
    geom_lr_mult: float = 5.0,
    weight_decay: float = 0.05,
    warmup: int = 20,
    val_every: int = 50,
    seed: int = 0,
    grad_clip: float = 1.0,
    p_wrong: dict[str, float] | None = None,
) -> dict:
    """Train multiple independent ``MultiLayerMidRouter`` variants simultaneously on ``tr_*``
    through frozen ``stack``, validating every ``val_every`` steps on ``va_*`` and independently
    restoring each router's best validation checkpoint.

    ``geom_lr_mult`` scales the learning rate on compact slot/gate geometry parameters
    (``slot_bias``, ``gate_bias``, ``slot_geom``, ``gate_geom``) so slot selection sharpens cleanly
    without destabilizing high-dimensional content projections.
    ``p_wrong[name]`` (optional, default 0.0) randomly rolls donor candidates across windows on that
    fraction of training tokens so the gate learns self-protection against mismatched partners."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(routers.keys())
    p_wrong = p_wrong or {}
    for r in routers.values():
        r.to(dev)

    # Separate AdamW optimizer per router with faster LR on compact slot/gate geometry params
    opts = {}
    for k, r in routers.items():
        fast_decay, fast_nodecay, slow_decay, slow_nodecay = [], [], [], []
        for n, p in r.named_parameters():
            if not p.requires_grad:
                continue
            is_fast = any(tok in n for tok in ("slot_bias", "gate_bias", "slot_geom", "gate_geom", "slot_lin", "gate_lin"))
            if is_fast:
                (fast_decay if p.ndim >= 2 else fast_nodecay).append(p)
            else:
                (slow_decay if p.ndim >= 2 else slow_nodecay).append(p)
        groups = []
        for ps, wd, mult in (
            (fast_decay, weight_decay * 0.2, geom_lr_mult),
            (fast_nodecay, 0.0, geom_lr_mult),
            (slow_decay, weight_decay, 1.0),
            (slow_nodecay, 0.0, 1.0),
        ):
            if ps:
                groups.append({"params": ps, "weight_decay": wd, "lr": lr * mult, "lr_mult": mult})
        opts[k] = torch.optim.AdamW(groups, lr=lr)

    # Map each train window to its sample slice inside tr_preds
    win_slices = []
    off = 0
    for r, ps, ts in zip(tr_rows, tr_pos, tr_tgts, strict=True):
        if ps:
            win_slices.append((r, ps, ts, off, off + len(ps)))
            off += len(ps)
    n_wins = len(win_slices)

    # Step-0 validation baseline
    val_nats0, _ = eval_mid_routers(
        stack, routers, va_rows, va_pos, va_tgts, layers, va_preds, pad,
        batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = float(val_nats0["base"].mean())
    hist = {
        "val_base_nats": val_base,
        "steps": [0],
        "val_nats": {k: [float(val_nats0[k].mean())] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: float(val_nats0[k].mean()) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in r.state_dict().items()} for k, r in routers.items()}
    print(f"  step   0 | val base={val_base / math.log(2):.4f} b/t | " +
          " | ".join(f"{k}={(hist['val_nats'][k][0] - val_base) / math.log(2):+.4f}" for k in names), flush=True)

    gen = torch.Generator().manual_seed(seed)
    step = 0
    while step < steps:
        perm = torch.randperm(n_wins, generator=gen).tolist()
        for s in range(0, n_wins, batch_windows):
            if step >= steps:
                break
            chunk = [win_slices[i] for i in perm[s:s + batch_windows]]
            rows_b = [c[0] for c in chunk]
            pos_b = [c[1] for c in chunk]
            tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
            samp_idx = torch.tensor([i for c in chunk for i in range(c[3], c[4])], dtype=torch.long)

            x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                stack, rows_b, pos_b, [min_l], min_l + 1, pad
            )
            base_h = x_clean[min_l]
            M = len(samp_idx)
            # Roll by half-batch so wrong tokens always come from a different window (when batch_windows >= 2)
            roll_shift = max(1, M // 2)
            p_list = []
            for k in names:
                pk = {l: tr_preds[k][l][samp_idx].to(device=dev, dtype=base_h.dtype) for l in layers}
                pw = float(p_wrong.get(k, 0.0))
                if pw > 0.0 and M >= 2:
                    mask_w = (torch.rand(M, generator=gen) < pw).to(dev)
                    if mask_w.any():
                        pk = {l: torch.where(mask_w[:, None, None], v.roll(roll_shift, dims=0), v) for l, v in pk.items()}
                p_list.append(pk)
            # LR warmup + cosine decay
            if step < warmup:
                cur_lr = lr * (step + 1) / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for k in names:
                routers[k].train()
                opts[k].zero_grad(set_to_none=True)
                for pg in opts[k].param_groups:
                    pg["lr"] = cur_lr * pg["lr_mult"]

            h_cm, _ = _propagate_routers_batch(
                stack, [routers[k] for k in names], base_h, past, win_idx, pos_idx, p_list, layers,
                return_weights=False,
            )
            total_loss = 0.0
            for ci in range(len(names)):
                logits = stack.head(h_cm[ci])
                ce = F.cross_entropy(
                    logits.float() if logits.dtype != torch.float64 else logits, tgts_b, reduction="mean"
                )
                total_loss = total_loss + ce
            total_loss.backward()
            for k in names:
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(routers[k].parameters(), grad_clip)
                opts[k].step()
            del h_cm, p_list, past, x_clean, base_h, total_loss
            step += 1

            if step % val_every == 0 or step == steps:
                vn, vw = eval_mid_routers(
                    stack, routers, va_rows, va_pos, va_tgts, layers, va_preds, pad,
                    batch_windows=val_batch_windows, cond_batch=len(names),
                )
                hist["steps"].append(step)
                parts = []
                for k in names:
                    m = float(vn[k].mean())
                    hist["val_nats"][k].append(m)
                    if m < hist["best_val_nats"][k]:
                        hist["best_val_nats"][k] = m
                        hist["best_step"][k] = step
                        best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in routers[k].state_dict().items()}
                    # Mean total partner weight (1 - w_null) across layers
                    open_str = "/".join(f"{1.0 - float(vw[k][l][:, 0].mean()):.2f}" for l in layers)
                    parts.append(f"{k}={(m - val_base) / math.log(2):+.4f}({open_str})")
                print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    # Restore each router's own best-val checkpoint
    for k, r in routers.items():
        r.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        r.eval()
    return hist
