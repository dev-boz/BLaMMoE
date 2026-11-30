"""Rung 2: Direct Cross-Model Expert Dispatch (``Nemotron state -> Qwen 4-bit experts -> Nemotron``).

Instead of running the donor model's 48-layer backbone in parallel, a ``CrossModelExpertBridge``
translates frozen Nemotron's mid-layer hidden state ``x_l`` directly into Qwen's pre-MoE input
space, invokes Qwen's actual frozen 4-bit routed experts (128 experts per layer), and translates
the expert output back into Nemotron's residual stream — propagating through Nemotron's remaining
frozen upper layers via ``midprobe``'s exact detached-past 1-token engine.

Includes airtight matched controls:
- ``CrossModelExpertBridge`` with ``router_mode="native"`` (Qwen's own frozen router) or
  ``router_mode="learned"`` (learned cross-model expert router choosing which of Qwen's 128
  experts to invoke for each Nemotron token);
- ``expert_perm`` derangement control (same Qwen 4-bit weights, scrambled expert IDs — proves
  routed expert specialization, not a generic random nonlinearity);
- ``MatchedReaderOnlyBridge`` (identical trainable parameter structure and WP4 warm-start without
  Qwen's frozen expert weights — proves Qwen's frozen experts add value beyond a reader-only
  domain adapter).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.models.moe_record import RecordingMoE
from blammoe.pilot import midprobe


def make_derangement(n: int, seed: int = 0) -> torch.Tensor:
    """Return a deterministic permutation of ``0..n-1`` with no fixed points (``perm[i] != i``)."""
    if n < 2:
        raise ValueError(f"derangement requires n >= 2, got {n}")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g)
    for i in range(n):
        if int(perm[i]) == i:
            j = (i + 1) % n
            tmp = int(perm[i])
            perm[i] = perm[j]
            perm[j] = tmp
    assert not (perm == torch.arange(n)).any()
    return perm


class CrossModelExpertBridge(nn.Module):
    """Translates receiver layer state ``x`` [M, d_r] directly into a frozen donor ``RecordingMoE``
    block's input space, routes through ``top_k`` of the donor's frozen experts, and projects the
    expert output back into the receiver's residual stream via a learned per-token gate."""

    def __init__(
        self,
        d_reader: int,
        d_donor: int,
        donor_moe: RecordingMoE | None,
        *,
        router_mode: str = "learned",
        top_k: int | None = None,
        rank_in: int = 32,
        rank_out: int = 32,
        dropout: float = 0.1,
        gate_bias_init: float = -2.2,
        reader_only_nonlin: str = "silu",
    ):
        super().__init__()
        if router_mode not in ("native", "learned", "reader_only"):
            raise ValueError(f"unknown router_mode {router_mode!r}")
        if router_mode != "reader_only" and donor_moe is None:
            raise ValueError("donor_moe is required unless router_mode == 'reader_only'")
        self.d_reader = d_reader
        self.d_donor = d_donor
        self.router_mode = router_mode
        self.reader_only_nonlin = reader_only_nonlin
        # Store donor_moe in a list so nn.Module does not register its frozen params as bridge params
        self._donor_box = [donor_moe]
        self.n_experts = donor_moe.num_experts if donor_moe is not None else 0
        self.top_k = top_k if top_k is not None else (donor_moe.top_k if donor_moe is not None else 0)

        # Frozen WP4 ridge warm-start affine maps (set via set_warmstart)
        self.register_buffer("W_in0", torch.zeros(d_reader, d_donor))
        self.register_buffer("b_in0", torch.zeros(d_donor))
        self.register_buffer("W_out0", torch.zeros(d_donor, d_reader))
        self.register_buffer("b_out0", torch.zeros(d_reader))
        self.register_buffer("x_rms", torch.tensor(1.0))

        # Trainable low-rank input & output residual refinements (zero-init B => exact ridge at step 0)
        self.ln_in = nn.LayerNorm(d_reader)
        self.in_a = nn.Linear(d_reader, rank_in, bias=False)
        self.in_b = nn.Linear(rank_in, d_donor, bias=False)
        nn.init.zeros_(self.in_b.weight)

        self.ln_out = nn.LayerNorm(d_donor)
        self.out_a = nn.Linear(d_donor, rank_out, bias=False)
        self.out_b = nn.Linear(rank_out, d_reader, bias=False)
        nn.init.zeros_(self.out_b.weight)
        self.drop = nn.Dropout(dropout)

        # Cross-model expert router residual (zero-init => starts at Qwen's native router on u_hat)
        if router_mode == "learned":
            self.ln_rtr = nn.LayerNorm(d_reader)
            self.rtr_a = nn.Linear(d_reader, rank_in, bias=False)
            self.rtr_b = nn.Linear(rank_in, self.n_experts, bias=True)
            nn.init.zeros_(self.rtr_b.weight)
            nn.init.zeros_(self.rtr_b.bias)
            self.rtr_scale = nn.Parameter(torch.tensor(1.0))

        # Per-token geometric + content gate deciding WHETHER and HOW MUCH to inject
        self.gate_bias = nn.Parameter(torch.tensor(float(gate_bias_init)))
        self.gate_lin = nn.Linear(4, 1, bias=False)
        nn.init.zeros_(self.gate_lin.weight)
        self.gate_mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(16, 1),
        )
        nn.init.normal_(self.gate_mlp[-1].weight, std=0.01)
        nn.init.zeros_(self.gate_mlp[-1].bias)
        self.gate_q = nn.Linear(rank_in, 1, bias=False)
        nn.init.zeros_(self.gate_q.weight)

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
        rms = float(x_fit.float().norm(dim=-1).mean().clamp_min(1e-6))
        self.x_rms.fill_(rms)

    def _geom_feats(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        wd = self.W_in0.dtype
        xf, pf = x.to(wd), p.to(wd)
        xn = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        pn = pf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        cos = F.cosine_similarity(xf, pf, dim=-1, eps=1e-6).unsqueeze(-1)
        log_nr = torch.log(pn / xn)
        rel_dist = (pf - xf).norm(dim=-1, keepdim=True) / xn
        log_xn = torch.log(xn / self.x_rms.to(wd).clamp_min(1e-6))
        return torch.cat([cos, log_nr, rel_dist, log_xn], dim=-1)  # [M, 4]

    def _call_donor_moe(
        self,
        u_hat: torch.Tensor,
        x_f: torch.Tensor,
        *,
        expert_perm: torch.Tensor | None = None,
        override_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Route ``u_hat`` [M, d_d] through frozen ``donor_moe._experts_grouped``, returning
        ``(y_q [M, d_d], run_idx [M, top_k])``."""
        moe = self.donor_moe
        assert moe is not None
        wd = self.W_in0.dtype
        u_m = u_hat.to(dtype=moe.gate.weight.dtype)
        logits = F.linear(u_m, moe.gate.weight).to(wd)  # [M, E]
        if self.router_mode == "learned":
            r_h = self.drop(self.rtr_a(self.ln_rtr(x_f)))
            logits = logits + self.rtr_scale * self.rtr_b(r_h)
        probs = F.softmax(logits, dim=-1)  # [M, E]
        if override_idx is not None:
            idx = override_idx.to(device=u_hat.device, dtype=torch.long)
            top_w = probs.gather(-1, idx)
        else:
            top_w, idx = probs.topk(self.top_k, dim=-1)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        run_idx = expert_perm.to(idx.device)[idx] if expert_perm is not None else idx
        slots_y = moe._experts_grouped(u_m, run_idx)  # [M, k, d_d]
        y_q = (slots_y.to(wd) * top_w.unsqueeze(-1)).sum(dim=1)  # [M, d_d]
        return y_q, run_idx

    def forward(
        self,
        x: torch.Tensor,
        *,
        expert_perm: torch.Tensor | None = None,
        override_idx: torch.Tensor | None = None,
        constant_u: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Apply direct cross-model expert bridge on ``x`` [M, d_r].
        Returns ``(x_out [M, d_r], gate [M, 1], chosen_eids [M, k] or None)``."""
        wd = self.W_in0.dtype
        xf = x.to(wd)
        q_h = self.drop(self.in_a(self.ln_in(xf)))  # [M, rank_in]
        if constant_u is not None:
            u_hat = constant_u.to(device=x.device, dtype=wd).expand(x.shape[0], -1)
        else:
            u_hat = xf @ self.W_in0 + self.b_in0 + self.in_b(q_h)

        chosen_idx = None
        if self.router_mode == "reader_only":
            if self.reader_only_nonlin == "silu":
                y_q = F.silu(u_hat)
            elif self.reader_only_nonlin == "none":
                y_q = u_hat
            else:
                raise ValueError(f"unknown reader_only_nonlin {self.reader_only_nonlin!r}")
        else:
            y_q, chosen_idx = self._call_donor_moe(
                u_hat, xf, expert_perm=expert_perm, override_idx=override_idx
            )

        p_out = y_q @ self.W_out0 + self.b_out0 + self.out_b(self.drop(self.out_a(self.ln_out(y_q))))
        g_geom = self._geom_feats(xf, p_out)
        s_gate = self.gate_lin(g_geom) + self.gate_mlp(g_geom) + self.gate_bias + self.gate_q(q_h)
        g = torch.sigmoid(s_gate)  # [M, 1]
        x_out = x + (g * (p_out - xf)).to(x.dtype)
        return x_out, g, chosen_idx


class MultiLayerXCall(nn.Module):
    """Collection of ``CrossModelExpertBridge`` modules attached to receiver layers ``layers``."""

    def __init__(self, bridges: dict[int, CrossModelExpertBridge]):
        super().__init__()
        self.layers = sorted(bridges.keys())
        self._layer_set = set(self.layers)
        self.bridges = nn.ModuleDict({str(l): bridges[l] for l in self.layers})

    def step_layer(
        self,
        layer: int,
        x: torch.Tensor,
        *,
        expert_perm: dict[int, torch.Tensor] | None = None,
        override_idx: dict[int, torch.Tensor] | None = None,
        constant_u: dict[int, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self.bridges[str(layer)](
            x,
            expert_perm=None if expert_perm is None else expert_perm.get(layer),
            override_idx=None if override_idx is None else override_idx.get(layer),
            constant_u=None if constant_u is None else constant_u.get(layer),
        )


def _propagate_xcall_batch(
    stack,
    models: Sequence[MultiLayerXCall],
    x_clean_min: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    layers: Sequence[int],
    *,
    perms: Sequence[dict[int, torch.Tensor] | None] | None = None,
    override_idxs: Sequence[dict[int, torch.Tensor] | None] | None = None,
    constant_us: Sequence[dict[int, torch.Tensor] | None] | None = None,
    return_meta: bool = False,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None, dict[int, list[torch.Tensor | None]] | None]:
    """Propagate ``C`` ``MultiLayerXCall`` bridges simultaneously as ``[C, M, D]`` through frozen
    receiver ``stack`` from ``min(layers)`` to ``stack.n_blocks - 1`` sharing ``past``."""
    C = len(models)
    min_l = layers[0]
    layer_set = set(layers)
    gates_acc = {l: [] for l in layers} if return_meta else None
    eids_acc = {l: [] for l in layers} if return_meta else None

    def _apply_all(ell: int, h_cm: torch.Tensor) -> torch.Tensor:
        outs = []
        for ci, mod in enumerate(models):
            if ell in mod._layer_set:
                ho, g, eids = mod.step_layer(
                    ell, h_cm[ci],
                    expert_perm=None if perms is None else perms[ci],
                    override_idx=None if override_idxs is None else override_idxs[ci],
                    constant_u=None if constant_us is None else constant_us[ci],
                )
                outs.append(ho)
                if return_meta:
                    gates_acc[ell].append(g.detach().cpu())
                    eids_acc[ell].append(None if eids is None else eids.detach().cpu())
            else:
                outs.append(h_cm[ci])
                if return_meta:
                    gates_acc[ell].append(torch.zeros(h_cm.shape[1], 1))
                    eids_acc[ell].append(None)
        return torch.stack(outs, dim=0)

    h = x_clean_min.detach().unsqueeze(0).expand(C, -1, -1)
    h = _apply_all(min_l, h)
    for li in range(min_l + 1, stack.n_blocks):
        h = midprobe._step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
        if li in layer_set:
            h = _apply_all(li, h)
    return h, gates_acc, eids_acc


@torch.no_grad()
def eval_xcall(
    stack,
    conds: dict[str, dict],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    pad: int,
    *,
    batch_windows: int = 8,
    cond_batch: int = 6,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, torch.Tensor]], dict[str, dict[int, torch.Tensor | None]]]:
    """Evaluate named xcall conditions simultaneously (plus ``"base"``).
    Each ``conds[name]`` is ``{"model": MultiLayerXCall, "perm": ..., "override_idx": ..., "constant_u": ...}``."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    c_names_all = [k for k in conds if k != "base"]
    for c in conds.values():
        c["model"].eval()

    out_nats: dict[str, list[torch.Tensor]] = {"base": []} | {k: [] for k in c_names_all}
    out_g: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in c_names_all}
    out_e: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in c_names_all}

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
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        out_nats["base"].append(F.cross_entropy(stack.head(hb[0]).double(), tgts_b, reduction="none").cpu())
        del hb

        sl = slice(offset, offset + M)
        for cs in range(0, len(c_names_all), cond_batch):
            c_names = c_names_all[cs:cs + cond_batch]
            mods = [conds[k]["model"] for k in c_names]
            perms = [conds[k].get("perm") for k in c_names]
            ovrs = [
                None if conds[k].get("override_idx") is None else
                {l: v[sl].to(dev) for l, v in conds[k]["override_idx"].items()}
                for k in c_names
            ]
            cons = [conds[k].get("constant_u") for k in c_names]
            h_cm, g_acc, e_acc = _propagate_xcall_batch(
                stack, mods, base_h, past, win_idx, pos_idx, layers,
                perms=perms, override_idxs=ovrs, constant_us=cons, return_meta=True,
            )
            for ci, k in enumerate(c_names):
                logits = stack.head(h_cm[ci]).double()
                out_nats[k].append(F.cross_entropy(logits, tgts_b, reduction="none").cpu())
                for l in layers:
                    out_g[k][l].append(g_acc[l][ci])
                    if e_acc[l][ci] is not None:
                        out_e[k][l].append(e_acc[l][ci])
            del h_cm, g_acc, e_acc
        del past, x_clean, base_h
        offset += M

    nats = {k: torch.cat(v) for k, v in out_nats.items()}
    gates = {k: {l: torch.cat(out_g[k][l]) for l in layers} for k in c_names_all}
    eids = {
        k: {l: (torch.cat(out_e[k][l]) if out_e[k][l] else None) for l in layers}
        for k in c_names_all
    }
    return nats, gates, eids


def train_xcall(
    stack,
    models: dict[str, MultiLayerXCall],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_tgts: Sequence[Sequence[int]],
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_tgts: Sequence[Sequence[int]],
    layers: Sequence[int],
    pad: int,
    *,
    steps: int = 240,
    batch_windows: int = 10,
    val_batch_windows: int = 10,
    lr: float = 2e-3,
    gate_lr_mult: float = 6.0,
    weight_decay: float = 0.05,
    warmup: int = 20,
    val_every: int = 40,
    seed: int = 0,
    grad_clip: float = 1.0,
) -> dict:
    """Train multiple ``MultiLayerXCall`` bridges simultaneously end-to-end through frozen donor
    experts AND frozen receiver upper layers on pure next-token CE."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(models.keys())
    for m in models.values():
        m.to(dev)

    opts = {}
    for k, m in models.items():
        fast_d, fast_nd, slow_d, slow_nd = [], [], [], []
        for n, p in m.named_parameters():
            if not p.requires_grad:
                continue
            is_fast = any(tok in n for tok in ("gate_bias", "gate_lin", "gate_mlp", "rtr_scale", "rtr_b"))
            if is_fast:
                (fast_d if p.ndim >= 2 else fast_nd).append(p)
            else:
                (slow_d if p.ndim >= 2 else slow_nd).append(p)
        groups = []
        for ps, wd, mult in (
            (fast_d, weight_decay * 0.2, gate_lr_mult),
            (fast_nd, 0.0, gate_lr_mult),
            (slow_d, weight_decay, 1.0),
            (slow_nd, 0.0, 1.0),
        ):
            if ps:
                groups.append({"params": ps, "weight_decay": wd, "lr": lr * mult, "lr_mult": mult})
        opts[k] = torch.optim.AdamW(groups, lr=lr)

    win_slices = [(r, ps, ts) for r, ps, ts in zip(tr_rows, tr_pos, tr_tgts, strict=True) if ps]
    n_wins = len(win_slices)

    val_conds = {k: {"model": models[k]} for k in names}
    vn0, _, _ = eval_xcall(
        stack, val_conds, va_rows, va_pos, va_tgts, layers, pad,
        batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = float(vn0["base"].mean())
    hist = {
        "val_base_nats": val_base,
        "steps": [0],
        "val_nats": {k: [float(vn0[k].mean())] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: float(vn0[k].mean()) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in m.state_dict().items()} for k, m in models.items()}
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

            x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
                stack, rows_b, pos_b, [min_l], min_l + 1, pad
            )
            base_h = x_clean[min_l]

            if step < warmup:
                cur_lr = lr * (step + 1) / max(1, warmup)
            else:
                prog = (step - warmup) / max(1, steps - warmup)
                cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for k in names:
                models[k].train()
                opts[k].zero_grad(set_to_none=True)
                for pg in opts[k].param_groups:
                    pg["lr"] = cur_lr * pg["lr_mult"]

            h_cm, _, _ = _propagate_xcall_batch(
                stack, [models[k] for k in names], base_h, past, win_idx, pos_idx, layers,
                return_meta=False,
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
                    torch.nn.utils.clip_grad_norm_(models[k].parameters(), grad_clip)
                opts[k].step()
            del h_cm, past, x_clean, base_h, total_loss
            step += 1

            if step % val_every == 0 or step == steps:
                vn, vg, _ = eval_xcall(
                    stack, val_conds, va_rows, va_pos, va_tgts, layers, pad,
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
                        best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in models[k].state_dict().items()}
                    g_str = "/".join(f"{float(vg[k][l].mean()):.2f}" for l in layers)
                    parts.append(f"{k}={(m - val_base) / math.log(2):+.4f}({g_str})")
                print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    for k, m in models.items():
        m.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        m.eval()
    return hist
