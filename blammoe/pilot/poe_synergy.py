"""Capacity-Matched Byte-PoE Synergy & Differentiable Stage-2 Complementarity Engine.

Implements Round-3 audited Leap A (Claude §2 + Codex #2–4):
1. ``ByteBucketProjector``: exact, numerically stable, fully differentiable 256-way first-byte
   log-probability marginalization from full vocabulary logits ``[M, V]`` using per-bucket
   ``logsumexp`` (zero float32 cumsum underflow; matches ``VocabByteIndex.first_byte_probs``
   to ``< 1e-12`` in float64).
2. ``pair_byte_features``: causal 10-dim byte-distribution summary features
   ``[ent_N, ent_Q, max_p_N, max_p_Q, margin_N, margin_Q, JS, KL(N||Q), KL(Q||N), top1_agree]``.
3. ``BytePoEGateHead`` (~8k params): capacity-matched per-position output-ensemble gate predicting
   free non-negative ``(alpha_t, beta_t)`` temperatures + linear-mix blend ``w_lin_t in [0, 1]``
   initialized at exact fixed 50/50 PoE (``alpha=0.5, beta=0.5, w_lin=0``). Trained strictly on
   ``fit`` with domain-macro ``val`` early-stopping and frozen before scoring ``sealed_v2``.
4. ``LateFusionByteHead`` (Claude's decisive output-fusion control): reads the EXACT same 9 Qwen
   routed-only ``moe_cum`` states (through the same WP4 ridge) + Nemotron's final hidden state
   ``h_N_final`` + 10-dim gate features to output a zero-initialized 256-way byte logit correction
   on top of ``SoloPoE_gate``. If internal mid-layer fusion beats BOTH ``BytePoEGateHead`` AND
   ``LateFusionByteHead``, the synergy genuinely requires routing through the upper 30B layers.
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

LN2 = math.log(2.0)


class ByteBucketProjector:
    """Exact, fully differentiable 256-way first-byte log-probability projector over a tokenizer.

    Sorts valid vocabulary tokens into 256 contiguous byte buckets so ``logits_to_byte_logprobs``
    computes ``log sum_{v: first_byte(v) == b} softmax(logits)[v]`` using stable per-bucket
    ``logsumexp`` without ever losing small probabilities to float32 cumulative subtraction."""

    def __init__(self, spell: Sequence[bytes], eos_ids: set[int] | None = None):
        eos = eos_ids or set()
        buckets: list[list[int]] = [[] for _ in range(256)]
        for tid, b in enumerate(spell):
            if b and tid not in eos:
                buckets[b[0]].append(tid)
        perm: list[int] = []
        starts = [0]
        nonempty_bytes: list[int] = []
        lengths: list[int] = []
        for b in range(256):
            if buckets[b]:
                perm.extend(buckets[b])
                nonempty_bytes.append(b)
                lengths.append(len(buckets[b]))
            starts.append(len(perm))
        self.perm_cpu = torch.tensor(perm, dtype=torch.long)
        self.starts = starts
        self.nonempty_bytes = nonempty_bytes
        self.lengths = lengths
        self.n_valid = len(perm)
        self._perm_cache: dict[torch.device, torch.Tensor] = {}
        self._byte_idx_cache: dict[torch.device, torch.Tensor] = {}
        # Build flat byte-id vector for fast vectorized scatter-max + logsumexp!
        byte_of_perm = []
        for b in range(256):
            byte_of_perm.extend([b] * len(buckets[b]))
        self.byte_of_perm_cpu = torch.tensor(byte_of_perm, dtype=torch.long)
        self.has_byte_cpu = torch.tensor([len(buckets[b]) > 0 for b in range(256)], dtype=torch.bool)

    def _on_dev(self, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if dev not in self._perm_cache:
            self._perm_cache[dev] = self.perm_cpu.to(dev)
            self._byte_idx_cache[dev] = self.byte_of_perm_cpu.to(dev)
        return self._perm_cache[dev], self._byte_idx_cache[dev]

    def logits_to_byte_logprobs(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert full-vocab ``logits [M, V]`` -> exact normalized ``log P(next_byte) [M, 256]``.

        Fully differentiable with respect to ``logits``. Uses shifted per-bucket ``exp`` +
        ``scatter_add`` (exact log-sum-exp trick per row & bucket!) in fp32/fp64 so gradients
        stay exact and fast on GPU without Python loops over 256 buckets."""
        work_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        x = logits.to(work_dtype)
        M = x.shape[0]
        dev = x.device
        perm, b_idx = self._on_dev(dev)
        # Gather valid token logits [M, N_valid]
        xv = x.index_select(1, perm)
        # Global row-wise log_softmax over valid tokens (so byte probs sum strictly to 1 over valid bytes!)
        log_pv = F.log_softmax(xv, dim=-1)  # [M, N_valid]

        # Exact per-bucket max for overflow/underflow-proof log-sum-exp:
        # m_b = max_{i in bucket b} log_pv[:, i]
        idx_exp = b_idx.unsqueeze(0).expand(M, -1)  # [M, N_valid]
        m_b = torch.full((M, 256), -1e30, dtype=work_dtype, device=dev)
        m_b.scatter_reduce_(1, idx_exp, log_pv, reduce="amax", include_self=True)
        # Shifted exp sum per bucket: s_b = sum_{i in bucket b} exp(log_pv[:, i] - m_b[:, b(i)])
        shifted = torch.exp((log_pv - m_b.gather(1, idx_exp)).clamp(max=0.0))
        s_b = torch.zeros((M, 256), dtype=work_dtype, device=dev)
        s_b.scatter_add_(1, idx_exp, shifted)

        has_b = self.has_byte_cpu.to(dev).unsqueeze(0)
        log_pb = torch.where(has_b & (s_b > 0), m_b + torch.log(s_b.clamp_min(1e-38)), torch.full_like(m_b, -1e30))
        return F.log_softmax(log_pb, dim=-1)


@torch.no_grad()
def pair_byte_features(log_p_n: torch.Tensor, log_p_q: torch.Tensor) -> torch.Tensor:
    """Compute causal 10-dim byte-distribution summary features ``[M, 10]`` fp32 from
    normalized byte log-probabilities ``log_p_n, log_p_q [M, 256]``:
    ``[ent_N, ent_Q, max_p_N, max_p_Q, margin_N, margin_Q, JS, KL(N||Q), KL(Q||N), top1_agree]``."""
    ln = F.log_softmax(log_p_n.float(), dim=-1)
    lq = F.log_softmax(log_p_q.float(), dim=-1)
    pn = ln.exp()
    pq = lq.exp()

    ent_n = -(pn * ln).sum(dim=-1) / LN2
    ent_q = -(pq * lq).sum(dim=-1) / LN2
    t2_n = torch.topk(pn, k=2, dim=-1).values
    t2_q = torch.topk(pq, k=2, dim=-1).values
    max_n, mar_n = t2_n[:, 0], t2_n[:, 0] - t2_n[:, 1]
    max_q, mar_q = t2_q[:, 0], t2_q[:, 0] - t2_q[:, 1]

    pm = 0.5 * (pn + pq)
    lm = torch.log(pm.clamp_min(1e-12))
    kl_nm = (pn * (ln - lm)).sum(dim=-1).clamp_min(0.0) / LN2
    kl_qm = (pq * (lq - lm)).sum(dim=-1).clamp_min(0.0) / LN2
    js = 0.5 * (kl_nm + kl_qm)
    kl_nq = (pn * (ln - lq.clamp_min(-30.0))).sum(dim=-1).clamp(0.0, 20.0) / LN2
    kl_qn = (pq * (lq - ln.clamp_min(-30.0))).sum(dim=-1).clamp(0.0, 20.0) / LN2
    agree = (pn.argmax(dim=-1) == pq.argmax(dim=-1)).float()

    return torch.stack([ent_n, ent_q, max_n, max_q, mar_n, mar_q, js, kl_nq, kl_qn, agree], dim=-1)


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(max(y, 1e-6)))


def combine_byte_poe(
    log_p_n: torch.Tensor,
    log_p_q: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    w_lin: torch.Tensor,
) -> torch.Tensor:
    """Numerically stable, underflow-proof log-space PoE + calibrated linear-mix combiner.

    Mathematically identical to ``log((1 - w_lin) * softmax(alpha*ln + beta*lq) +
    w_lin * (wa*exp(ln) + (1 - wa)*exp(lq)))``, computed purely via ``logsumexp`` so tail bytes
    keep exact finite gradients during Stage-2 end-to-end router training."""
    ln = F.log_softmax(log_p_n.float(), dim=-1)
    lq = F.log_softmax(log_p_q.float(), dim=-1)
    log_poe = F.log_softmax(alpha * ln + beta * lq, dim=-1)
    wa = (alpha / (alpha + beta).clamp_min(1e-6)).clamp(1e-6, 1.0 - 1e-6)
    wl = w_lin.clamp(1e-6, 1.0 - 1e-6)
    t_poe = torch.log(1.0 - wl) + log_poe
    t_n = torch.log(wl) + torch.log(wa) + ln
    t_q = torch.log(wl) + torch.log(1.0 - wa) + lq
    return F.log_softmax(torch.logsumexp(torch.stack([t_poe, t_n, t_q], dim=0), dim=0), dim=-1)


class BytePoEGateHead(nn.Module):
    """Capacity-matched per-position output-ensemble gate (~8k params; Claude §2 Stage 1b).

    Predicts free non-negative ``(alpha_t, beta_t)`` PoE temperatures plus a linear-mix weight
    ``w_lin_t in [0, 1]`` from standardized 10-dim causal byte features. Zero-initialized output
    layer ensures step 0 equals exact symmetric 50/50 PoE (``alpha=0.5, beta=0.5, w_lin=0``)."""

    def __init__(self, in_dim: int = 10, hidden: int = 64, dropout: float = 0.15, scalar_only: bool = False):
        super().__init__()
        self.scalar_only = bool(scalar_only)
        self.base_raw = nn.Parameter(torch.tensor([_inv_softplus(0.5), _inv_softplus(0.5), -6.0], dtype=torch.float32))
        if not self.scalar_only:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 3),
            )
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def params_for(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        raw = self.base_raw.unsqueeze(0).expand(feats.shape[0], -1)
        if not self.scalar_only:
            raw = raw + self.net(feats.float())
        alpha = F.softplus(raw[:, 0:1])
        beta = F.softplus(raw[:, 1:2])
        w_lin = torch.sigmoid(raw[:, 2:3])
        return alpha, beta, w_lin

    def forward(
        self, log_p_n: torch.Tensor, log_p_q: torch.Tensor, feats: torch.Tensor
    ) -> torch.Tensor:
        """Return combined normalized log-probabilities ``[M, 256]`` fp32."""
        alpha, beta, w_lin = self.params_for(feats)
        return combine_byte_poe(log_p_n, log_p_q, alpha, beta, w_lin)


class LateFusionByteHead(nn.Module):
    """Claude's decisive output-level fusion control: receives the EXACT same 9 Qwen routed-MoE
    states (projected via the same final WP4 ridge) + Nemotron's final hidden state + 10-dim gate
    features and outputs a zero-initialized 256-way byte logit correction on top of SoloPoE_gate."""

    def __init__(
        self,
        d_reader: int,
        n_slots: int,
        feat_dim: int = 10,
        d_bottleneck: int = 64,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.gate_head = BytePoEGateHead(in_dim=feat_dim, hidden=64, dropout=dropout)
        # Slot attention over Qwen's 9 ridge-projected routed-MoE states
        self.slot_logits = nn.Parameter(torch.zeros(n_slots))
        self.ln_h = nn.LayerNorm(d_reader)
        self.ln_q = nn.LayerNorm(d_reader)
        self.proj_h = nn.Linear(d_reader, d_bottleneck, bias=False)
        self.proj_q = nn.Linear(d_reader, d_bottleneck, bias=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * d_bottleneck + feat_dim, 2 * d_bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d_bottleneck, 256),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(
        self,
        log_p_n: torch.Tensor,
        log_p_q: torch.Tensor,
        feats: torch.Tensor,
        h_n_final: torch.Tensor,
        q_preds_final: torch.Tensor,
    ) -> torch.Tensor:
        """``q_preds_final`` is ``[M, K, d_reader]`` (same WP4-projected 9 Qwen MoE depths)."""
        base_logp = self.gate_head(log_p_n, log_p_q, feats)
        sw = F.softmax(self.slot_logits, dim=0)
        q_mix = (sw[None, :, None] * q_preds_final.float()).sum(dim=1)  # [M, d_reader]
        zh = self.proj_h(self.ln_h(h_n_final.float()))
        zq = self.proj_q(self.ln_q(q_mix))
        delta = self.mlp(torch.cat([zh, zq, feats.float()], dim=-1))
        return F.log_softmax(base_logp + delta, dim=-1)


def train_byte_head(
    model: nn.Module,
    forward_fn,
    targets_fit: torch.Tensor,
    targets_val: torch.Tensor,
    dom_fit: Sequence[str],
    dom_val: Sequence[str],
    *,
    steps: int = 400,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 0.05,
    val_every: int = 25,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict:
    """Train ``BytePoEGateHead`` or ``LateFusionByteHead`` strictly on ``fit``, early-stopping
    by domain-macro validation byte cross-entropy (zero ``sealed_v2`` exposure!)."""
    dev = device or torch.device("cpu")
    model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    gen = torch.Generator().manual_seed(seed)

    fit_doms = sorted(set(dom_fit))
    val_doms = sorted(set(dom_val))
    by_dom = {d: [i for i, x in enumerate(dom_fit) if x == d] for d in fit_doms}
    val_idx_d = {d: torch.tensor([i for i, x in enumerate(dom_val) if x == d], dtype=torch.long, device=dev) for d in val_doms}
    y_fit = targets_fit.to(dev)
    y_val = targets_val.to(dev)

    @torch.no_grad()
    def _eval_val() -> float:
        model.eval()
        logp = forward_fn("val", slice(None), dev)
        nats = F.nll_loss(logp, y_val, reduction="none")
        return sum(float(nats[idx_d].mean()) for idx_d in val_idx_d.values()) / max(1, len(val_idx_d))

    best_val = _eval_val()
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    per_dom = max(1, batch_size // len(fit_doms))
    for step in range(1, steps + 1):
        # Domain-balanced minibatch
        idx_list = []
        for d in fit_doms:
            pool = by_dom[d]
            sel = torch.randint(0, len(pool), (per_dom,), generator=gen).tolist()
            idx_list.extend(pool[j] for j in sel)
        idx_t = torch.tensor(idx_list, dtype=torch.long)

        # Cosine LR decay
        prog = (step - 1) / max(1, steps)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        model.train()
        opt.zero_grad(set_to_none=True)
        logp = forward_fn("fit", idx_t, dev)
        loss = F.nll_loss(logp, y_fit[idx_t.to(dev)])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % val_every == 0 or step == steps:
            v = _eval_val()
            if v < best_val:
                best_val = v
                best_step = step
                best_state = {k: pv.detach().cpu().clone() for k, pv in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    return {"best_step": best_step, "best_val_bpb": round(best_val / LN2, 5)}


@torch.no_grad()
def eval_poe_routers(
    stack,
    routers: dict[str, nn.Module],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    layers: Sequence[int],
    projs: dict[str, object],
    bproj_r: ByteBucketProjector,
    log_p_q: torch.Tensor,    # [N, 256] fp16/fp32
    alpha: torch.Tensor,      # [N, 1] fp32
    beta: torch.Tensor,       # [N, 1] fp32
    w_lin: torch.Tensor,      # [N, 1] fp32
    b_tgt: torch.Tensor,      # [N] long
    pad: int,
    *,
    batch_windows: int = 10,
    cond_batch: int = 6,
    return_logp: bool = False,
) -> dict:
    """Evaluate mid-layer routers under exact 256-way Byte-PoE (frozen gate + fixed 50/50)
    AND exact solo next-byte NLL."""
    from blammoe.pilot import midprobe, midrouter

    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = list(routers.keys())
    for r in routers.values():
        r.eval()

    poe_out: dict[str, list[torch.Tensor]] = {"solo_gate": []} | {k: [] for k in cond_names}
    poe50_out: dict[str, list[torch.Tensor]] = {"solo_poe50": []} | {k: [] for k in cond_names}
    solo_out: dict[str, list[torch.Tensor]] = {"n_solo": []} | {k: [] for k in cond_names}
    logp_out: dict[str, list[torch.Tensor]] | None = ({k: [] for k in cond_names} if return_logp else None)
    w_out: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in cond_names}

    nonempty = [(r, ps) for r, ps in zip(rows, pos, strict=True) if ps]
    offset = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        M = sum(len(p) for p in pos_b)
        sl = slice(offset, offset + M)

        lq_b = log_p_q[sl].to(dev, torch.float32)
        al_b = alpha[sl].to(dev, torch.float32)
        be_b = beta[sl].to(dev, torch.float32)
        wl_b = w_lin[sl].to(dev, torch.float32)
        yb = b_tgt[sl].to(dev, torch.long)

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        ln_base = bproj_r.logits_to_byte_logprobs(stack.head(hb[0]))
        solo_out["n_solo"].append(F.nll_loss(ln_base.double(), yb, reduction="none").cpu())
        poe_out["solo_gate"].append(
            F.nll_loss(combine_byte_poe(ln_base, lq_b, al_b, be_b, wl_b).double(), yb, reduction="none").cpu()
        )
        poe50_out["solo_poe50"].append(
            F.nll_loss(F.log_softmax(0.5 * ln_base + 0.5 * lq_b, dim=-1).double(), yb, reduction="none").cpu()
        )
        del hb, ln_base

        for cs in range(0, len(cond_names), cond_batch):
            c_names = cond_names[cs:cs + cond_batch]
            r_list = [routers[k] for k in c_names]
            p_cache: dict[int, dict[int, torch.Tensor]] = {}
            e_cache: dict[int, torch.Tensor | None] = {}
            p_list, e_list = [], []
            any_e = False
            for k in c_names:
                pr = projs[k]
                pid = id(pr)
                if pid not in p_cache:
                    p_cache[pid] = pr.for_batch(layers, sl, dev, base_h.dtype)
                    e_cache[pid] = pr.for_batch_extra(sl, dev)
                p_list.append(p_cache[pid])
                e_list.append(e_cache[pid])
                if e_cache[pid] is not None:
                    any_e = True
            h_cm, w_acc = midrouter._propagate_routers_batch(
                stack, r_list, base_h, past, win_idx, pos_idx, p_list, layers,
                return_weights=True, extra_batch=(e_list if any_e else None),
            )
            for ci, k in enumerate(c_names):
                ln_k = bproj_r.logits_to_byte_logprobs(stack.head(h_cm[ci]))
                solo_out[k].append(F.nll_loss(ln_k.double(), yb, reduction="none").cpu())
                poe_out[k].append(
                    F.nll_loss(combine_byte_poe(ln_k, lq_b, al_b, be_b, wl_b).double(), yb, reduction="none").cpu()
                )
                poe50_out[k].append(
                    F.nll_loss(F.log_softmax(0.5 * ln_k + 0.5 * lq_b, dim=-1).double(), yb, reduction="none").cpu()
                )
                if logp_out is not None:
                    logp_out[k].append(ln_k.to(torch.float16).cpu())
                for l in layers:
                    w_out[k][l].append(w_acc[l][ci])
            del h_cm, p_list, e_list, p_cache, e_cache, w_acc
        del past, x_clean, base_h
        offset += M

    res = {
        "poe_nats": {k: torch.cat(v) for k, v in poe_out.items()},
        "poe50_nats": {k: torch.cat(v) for k, v in poe50_out.items()},
        "solo_byte_nats": {k: torch.cat(v) for k, v in solo_out.items()},
        "weights": {k: {l: torch.cat(w_out[k][l]) for l in layers} for k in cond_names},
    }
    if logp_out is not None:
        res["log_p_n"] = {k: torch.cat(v, dim=0) for k, v in logp_out.items()}
    return res


def train_poe_routers(
    stack,
    routers: dict[str, nn.Module],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_projs: dict[str, object],
    tr_pack: dict[str, torch.Tensor],  # log_p_q, alpha, beta, w_lin, b_tgt, valid_pos
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_projs: dict[str, object],
    va_pack: dict[str, torch.Tensor],
    layers: Sequence[int],
    bproj_r: ByteBucketProjector,
    pad: int,
    *,
    steps: int = 500,
    batch_windows: int = 10,
    val_batch_windows: int = 10,
    lr: float = 2e-3,
    geom_lr_mult: float = 8.0,
    weight_decay: float = 0.08,
    warmup: int = 30,
    val_every: int = 50,
    seed: int = 0,
    p_wrong: dict[str, float] | None = None,
    solo_reg: float = 0.0,
    tr_domains: Sequence[str] | None = None,
    va_domains: Sequence[str] | None = None,
) -> dict:
    """Train matched mid-layer routers (e.g. ``poe_real`` + mandatory null ``poe_const``)
    end-to-end under exact differentiable 256-way Byte-PoE complementarity loss."""
    from blammoe.pilot import midprobe, midrouter

    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(routers.keys())
    pw_map = {k: float((p_wrong or {}).get(k, 0.0)) for k in names}
    for r in routers.values():
        r.to(dev)

    opts = {}
    for k, r in routers.items():
        fast_d, fast_nd, slow_d, slow_nd = [], [], [], []
        for n, p in r.named_parameters():
            if not p.requires_grad:
                continue
            is_fast = any(tok in n for tok in (
                "slot_bias", "gate_bias", "slot_geom", "gate_geom", "slot_lin", "gate_lin",
            ))
            if is_fast:
                (fast_d if p.ndim >= 2 else fast_nd).append(p)
            else:
                (slow_d if p.ndim >= 2 else slow_nd).append(p)
        groups = []
        for ps_g, wd, mult in (
            (fast_d, weight_decay * 0.2, geom_lr_mult),
            (fast_nd, 0.0, geom_lr_mult),
            (slow_d, weight_decay, 1.0),
            (slow_nd, 0.0, 1.0),
        ):
            if ps_g:
                groups.append({"params": ps_g, "weight_decay": wd, "lr": lr * mult, "lr_mult": mult})
        opts[k] = torch.optim.AdamW(groups, lr=lr)

    win_slices, win_doms = [], []
    off = 0
    for wi, (r, ps_w) in enumerate(zip(tr_rows, tr_pos, strict=True)):
        if ps_w:
            win_slices.append((r, ps_w, off, off + len(ps_w)))
            if tr_domains is not None:
                win_doms.append(tr_domains[wi])
            off += len(ps_w)
    n_wins = len(win_slices)
    va_valid = va_pack["valid_pos"].bool()

    def _val_score(nats_vec: torch.Tensor) -> float:
        nv = nats_vec[va_valid]
        if va_domains is None:
            return float(nv.mean())
        vd = [va_domains[i] for i in range(len(va_domains)) if va_valid[i]]
        ds = sorted(set(vd))
        return sum(float(nv[[i for i, x in enumerate(vd) if x == d]].mean()) for d in ds) / max(1, len(ds))

    ev0 = eval_poe_routers(
        stack, routers, va_rows, va_pos, layers, va_projs, bproj_r,
        va_pack["log_p_q"], va_pack["alpha"], va_pack["beta"], va_pack["w_lin"], va_pack["b_tgt"],
        pad, batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = _val_score(ev0["poe_nats"]["solo_gate"])
    hist = {
        "val_solo_gate_bpb": round(val_base / LN2, 5),
        "steps": [0],
        "val_poe_bpb": {k: [round(_val_score(ev0["poe_nats"][k]) / LN2, 5)] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: _val_score(ev0["poe_nats"][k]) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in r.state_dict().items()} for k, r in routers.items()}
    print(f"  step   0 | val SoloGate={val_base / LN2:.5f} bpb | " +
          " | ".join(f"{k}={(_val_score(ev0['poe_nats'][k]) - val_base) / LN2:+.5f}" for k in names), flush=True)

    gen = torch.Generator().manual_seed(seed)

    def _batch_iter():
        if not win_doms:
            while True:
                perm = torch.randperm(n_wins, generator=gen).tolist()
                for s in range(0, n_wins, batch_windows):
                    yield ([win_slices[i] for i in perm[s:s + batch_windows]], None)
        else:
            dom_list = sorted(set(win_doms))
            by_dom = {d: [i for i, wd in enumerate(win_doms) if wd == d] for d in dom_list}
            perms = {d: [] for d in dom_list}
            pos_d = {d: 0 for d in dom_list}
            def _next_from(d: str) -> int:
                if pos_d[d] >= len(perms[d]):
                    order = torch.randperm(len(by_dom[d]), generator=gen).tolist()
                    perms[d] = [by_dom[d][j] for j in order]
                    pos_d[d] = 0
                idx_w = perms[d][pos_d[d]]
                pos_d[d] += 1
                return idx_w
            cur = 0
            while True:
                chunk, c_doms = [], []
                for _ in range(batch_windows):
                    d = dom_list[cur % len(dom_list)]
                    cur += 1
                    chunk.append(win_slices[_next_from(d)])
                    c_doms.append(d)
                yield (chunk, c_doms)

    b_iter = _batch_iter()
    for step in range(1, steps + 1):
        chunk, c_doms = next(b_iter)
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        samp_idx = torch.tensor([i for c in chunk for i in range(c[2], c[3])], dtype=torch.long)
        valid_b = tr_pack["valid_pos"][samp_idx].to(dev, torch.bool)
        if not valid_b.any():
            continue

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        M = len(samp_idx)
        wrong_idx = midrouter.cross_domain_wrong_indices([len(p) for p in pos_b], c_doms, gen).to(dev)

        p_list, e_list = [], []
        any_e = False
        for k in names:
            pk = tr_projs[k].for_batch(layers, samp_idx, dev, base_h.dtype)
            ek = tr_projs[k].for_batch_extra(samp_idx, dev)
            pw = pw_map[k]
            if pw > 0.0 and M >= 2:
                mw = (torch.rand(M, generator=gen) < pw).to(dev)
                if mw.any():
                    pk = {l: torch.where(mw[:, None, None], v[wrong_idx], v) for l, v in pk.items()}
                    if ek is not None:
                        ek = torch.where(mw[:, None], ek[wrong_idx], ek)
            p_list.append(pk)
            e_list.append(ek)
            if ek is not None:
                any_e = True

        s0 = step - 1
        if s0 < warmup:
            cur_lr = lr * (s0 + 1) / max(1, warmup)
        else:
            prog = (s0 - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for k in names:
            routers[k].train()
            opts[k].zero_grad(set_to_none=True)
            for pg in opts[k].param_groups:
                pg["lr"] = cur_lr * pg["lr_mult"]

        h_cm, _ = midrouter._propagate_routers_batch(
            stack, [routers[k] for k in names], base_h, past, win_idx, pos_idx,
            p_list, layers, return_weights=False, use_checkpoint=True,
            extra_batch=(e_list if any_e else None),
        )
        lq_b = tr_pack["log_p_q"][samp_idx].to(dev, torch.float32)[valid_b]
        al_b = tr_pack["alpha"][samp_idx].to(dev, torch.float32)[valid_b]
        be_b = tr_pack["beta"][samp_idx].to(dev, torch.float32)[valid_b]
        wl_b = tr_pack["w_lin"][samp_idx].to(dev, torch.float32)[valid_b]
        yb = tr_pack["b_tgt"][samp_idx].to(dev, torch.long)[valid_b]

        total_loss = 0.0
        for ci in range(len(names)):
            logits = stack.head(h_cm[ci][valid_b])
            ln_ci = bproj_r.logits_to_byte_logprobs(logits)
            comb = combine_byte_poe(ln_ci, lq_b, al_b, be_b, wl_b)
            loss_ci = F.nll_loss(comb, yb, reduction="mean")
            if solo_reg > 0.0:
                loss_ci = loss_ci + float(solo_reg) * F.nll_loss(ln_ci, yb, reduction="mean")
            total_loss = total_loss + loss_ci
        total_loss.backward()
        for k in names:
            torch.nn.utils.clip_grad_norm_(routers[k].parameters(), 1.0)
            opts[k].step()
        del h_cm, p_list, e_list, past, x_clean, base_h, total_loss

        if step % val_every == 0 or step == steps:
            ev = eval_poe_routers(
                stack, routers, va_rows, va_pos, layers, va_projs, bproj_r,
                va_pack["log_p_q"], va_pack["alpha"], va_pack["beta"], va_pack["w_lin"], va_pack["b_tgt"],
                pad, batch_windows=val_batch_windows, cond_batch=len(names),
            )
            hist["steps"].append(step)
            parts = []
            for k in names:
                m = _val_score(ev["poe_nats"][k])
                hist["val_poe_bpb"][k].append(round(m / LN2, 5))
                if m < hist["best_val_nats"][k]:
                    hist["best_val_nats"][k] = m
                    hist["best_step"][k] = step
                    best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in routers[k].state_dict().items()}
                op = sum(1.0 - float(ev["weights"][k][l][:, 0].mean()) for l in layers)
                parts.append(f"{k}={(m - val_base) / LN2:+.5f}(op={op:.2f})")
            print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    for k, r in routers.items():
        r.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        r.eval()
    return hist


class AdditiveLowRankPoERouter(nn.Module):
    """End-to-end additive low-rank cross-model translator (Round-4 Stage 2b; Claude C2 + Codex).

    Replaces the frozen MSE WP4 ridge convex blend ``x + sum w_k (p_k - x)`` with a purely
    additive, end-to-end-trained low-rank operator ``x_l' = x_l + g_l(x_l) * U_l(GELU(V_l(u_l)))``
    reading standardized raw donor routed-only MoE states ``H_raw [M, K, D_donor]`` directly
    (ZERO MSE projection onto ``x_N``!). ``U_l`` is zero-initialized while ``gate_bias`` starts
    open-ish (``-1.5 -> sigmoid ≈ 0.18``), guaranteeing exact step-0 parity with ``N_solo`` while
    giving immediate non-vanishing gradients to ``U_l``."""

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_slots: int,
        *,
        rank: int = 64,
        d_attn: int = 32,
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

        self.ln_x = nn.ModuleDict({str(l): nn.LayerNorm(d_reader) for l in self.layers})
        self.slot_bias = nn.ParameterDict({str(l): nn.Parameter(torch.zeros(n_slots)) for l in self.layers})
        self.slot_q = nn.ModuleDict({str(l): nn.Linear(d_reader, d_attn, bias=False) for l in self.layers})
        self.slot_k = nn.ModuleDict({str(l): nn.Linear(d_donor, d_attn, bias=False) for l in self.layers})
        self.gate_lin = nn.ModuleDict({str(l): nn.Linear(d_reader, 1, bias=True) for l in self.layers})
        self.down = nn.ModuleDict({str(l): nn.Linear(d_donor, rank, bias=True) for l in self.layers})
        self.up = nn.ModuleDict({str(l): nn.Linear(rank, d_reader, bias=False) for l in self.layers})
        self.drop = nn.Dropout(dropout)
        for l in self.layers:
            sl = str(l)
            nn.init.zeros_(self.gate_lin[sl].weight)
            nn.init.constant_(self.gate_lin[sl].bias, gate_bias_init)
            nn.init.zeros_(self.up[sl].weight)  # exact zero delta at step 0!

    def step_layer_raw(
        self, layer: int, x: torch.Tensor, h_donor: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply additive low-rank donor update at ``layer``.

        ``x``: ``[M, D_reader]``, ``h_donor``: ``[M, K, D_donor]``.
        Returns ``(x_out, gate_open [M, 1])``."""
        sl = str(layer)
        xn = self.ln_x[sl](x.float())
        hd = h_donor.float()
        q = self.drop(self.slot_q[sl](xn))  # [M, d_attn]
        k = self.slot_k[sl](hd)             # [M, K, d_attn]
        att_logits = self.slot_bias[sl][None, :] + (q.unsqueeze(1) * k).sum(dim=-1) / math.sqrt(q.shape[-1])
        a = F.softmax(att_logits, dim=-1)   # [M, K]
        u = (a.unsqueeze(-1) * hd).sum(dim=1)  # [M, D_donor]
        delta = self.up[sl](self.drop(F.gelu(self.down[sl](self.drop(u)))))  # [M, D_reader]
        g = torch.sigmoid(self.gate_lin[sl](xn))  # [M, 1]
        x_out = x + (g * delta).to(x.dtype)
        return x_out, g


def _propagate_additive_batch(
    stack,
    routers: Sequence[AdditiveLowRankPoERouter],
    base_h: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    h_donors: Sequence[torch.Tensor],  # each [M, K, D_donor] on dev
    layers: Sequence[int],
    *,
    return_gates: bool = False,
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None]:
    from blammoe.pilot import midprobe

    C = len(routers)
    min_l = layers[0]
    layer_set = set(layers)
    g_acc = {l: [] for l in layers} if return_gates else None

    def _apply(ell: int, h_cm: torch.Tensor) -> torch.Tensor:
        outs = []
        for ci, rtr in enumerate(routers):
            ho, g = rtr.step_layer_raw(ell, h_cm[ci], h_donors[ci])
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
def eval_additive_poe_routers(
    stack,
    routers: dict[str, AdditiveLowRankPoERouter],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    layers: Sequence[int],
    donor_tensors: dict[str, torch.Tensor],  # {k: [N, K, D_donor]} on CPU
    bproj_r: ByteBucketProjector,
    pack: dict[str, torch.Tensor],  # log_p_q, alpha, beta, w_lin, b_tgt
    pad: int,
    *,
    batch_windows: int = 16,
    cond_batch: int = 4,
    return_logp: bool = False,
) -> dict:
    from blammoe.pilot import midprobe

    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = list(routers.keys())
    for r in routers.values():
        r.eval()

    poe_out: dict[str, list[torch.Tensor]] = {"solo_gate": []} | {k: [] for k in cond_names}
    solo_out: dict[str, list[torch.Tensor]] = {"n_solo": []} | {k: [] for k in cond_names}
    logp_out: dict[str, list[torch.Tensor]] | None = ({k: [] for k in cond_names} if return_logp else None)
    g_out: dict[str, dict[int, list[torch.Tensor]]] = {k: {l: [] for l in layers} for k in cond_names}

    nonempty = [(r, ps_w) for r, ps_w in zip(rows, pos, strict=True) if ps_w]
    offset = 0
    for s in range(0, len(nonempty), batch_windows):
        chunk = nonempty[s:s + batch_windows]
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        M = sum(len(p) for p in pos_b)
        sl = slice(offset, offset + M)

        lq_b = pack["log_p_q"][sl].to(dev, torch.float32)
        al_b = pack["alpha"][sl].to(dev, torch.float32)
        be_b = pack["beta"][sl].to(dev, torch.float32)
        wl_b = pack["w_lin"][sl].to(dev, torch.float32)
        yb = pack["b_tgt"][sl].to(dev, torch.long)

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        ln_base = bproj_r.logits_to_byte_logprobs(stack.head(hb[0]))
        solo_out["n_solo"].append(F.nll_loss(ln_base.double(), yb, reduction="none").cpu())
        poe_out["solo_gate"].append(
            F.nll_loss(combine_byte_poe(ln_base, lq_b, al_b, be_b, wl_b).double(), yb, reduction="none").cpu()
        )
        del hb, ln_base

        for cs in range(0, len(cond_names), cond_batch):
            c_names = cond_names[cs:cs + cond_batch]
            r_list = [routers[k] for k in c_names]
            d_list = [donor_tensors[k][sl].to(dev, base_h.dtype) for k in c_names]
            h_cm, g_acc = _propagate_additive_batch(
                stack, r_list, base_h, past, win_idx, pos_idx, d_list, layers, return_gates=True,
            )
            for ci, k in enumerate(c_names):
                ln_k = bproj_r.logits_to_byte_logprobs(stack.head(h_cm[ci]))
                solo_out[k].append(F.nll_loss(ln_k.double(), yb, reduction="none").cpu())
                poe_out[k].append(
                    F.nll_loss(combine_byte_poe(ln_k, lq_b, al_b, be_b, wl_b).double(), yb, reduction="none").cpu()
                )
                if logp_out is not None:
                    logp_out[k].append(ln_k.to(torch.float16).cpu())
                for l in layers:
                    g_out[k][l].append(g_acc[l][ci])
            del h_cm, d_list, g_acc
        del past, x_clean, base_h
        offset += M

    res = {
        "poe_nats": {k: torch.cat(v) for k, v in poe_out.items()},
        "solo_byte_nats": {k: torch.cat(v) for k, v in solo_out.items()},
        "gates": {k: {l: torch.cat(g_out[k][l]) for l in layers} for k in cond_names},
    }
    if logp_out is not None:
        res["log_p_n"] = {k: torch.cat(v, dim=0) for k, v in logp_out.items()}
    return res


def train_additive_poe_routers(
    stack,
    routers: dict[str, AdditiveLowRankPoERouter],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_donors: dict[str, torch.Tensor],
    tr_pack: dict[str, torch.Tensor],
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_donors: dict[str, torch.Tensor],
    va_pack: dict[str, torch.Tensor],
    layers: Sequence[int],
    bproj_r: ByteBucketProjector,
    pad: int,
    *,
    steps: int = 400,
    batch_windows: int = 16,
    val_batch_windows: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.05,
    warmup: int = 30,
    val_every: int = 50,
    seed: int = 0,
    p_wrong: dict[str, float] | None = None,
    tr_domains: Sequence[str] | None = None,
    va_domains: Sequence[str] | None = None,
) -> dict:
    from blammoe.pilot import midprobe, midrouter

    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(routers.keys())
    pw_map = {k: float((p_wrong or {}).get(k, 0.0)) for k in names}
    opts = {}
    for k, r in routers.items():
        r.to(dev)
        dec, ndec = [], []
        for n, p in r.named_parameters():
            if p.requires_grad:
                (dec if p.ndim >= 2 else ndec).append(p)
        opts[k] = torch.optim.AdamW(
            [{"params": dec, "weight_decay": weight_decay}, {"params": ndec, "weight_decay": 0.0}], lr=lr
        )

    win_slices, win_doms = [], []
    off = 0
    for wi, (r, ps_w) in enumerate(zip(tr_rows, tr_pos, strict=True)):
        if ps_w:
            win_slices.append((r, ps_w, off, off + len(ps_w)))
            if tr_domains is not None:
                win_doms.append(tr_domains[wi])
            off += len(ps_w)
    n_wins = len(win_slices)
    va_valid = va_pack["valid_pos"].bool()

    def _val_score(nats_vec: torch.Tensor) -> float:
        nv = nats_vec[va_valid]
        if va_domains is None:
            return float(nv.mean())
        vd = [va_domains[i] for i in range(len(va_domains)) if va_valid[i]]
        ds = sorted(set(vd))
        return sum(float(nv[[i for i, x in enumerate(vd) if x == d]].mean()) for d in ds) / max(1, len(ds))

    ev0 = eval_additive_poe_routers(
        stack, routers, va_rows, va_pos, layers, va_donors, bproj_r, va_pack, pad,
        batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = _val_score(ev0["poe_nats"]["solo_gate"])
    hist = {
        "val_solo_gate_bpb": round(val_base / LN2, 5), "steps": [0],
        "val_poe_bpb": {k: [round(_val_score(ev0["poe_nats"][k]) / LN2, 5)] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: _val_score(ev0["poe_nats"][k]) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in r.state_dict().items()} for k, r in routers.items()}
    print(f"  step   0 | val(full={int(va_valid.sum())}) SoloGate={val_base / LN2:.5f} | " +
          " | ".join(f"{k}={(_val_score(ev0['poe_nats'][k]) - val_base) / LN2:+.5f}" for k in names), flush=True)

    gen = torch.Generator().manual_seed(seed)
    def _batch_iter():
        if not win_doms:
            while True:
                perm = torch.randperm(n_wins, generator=gen).tolist()
                for s in range(0, n_wins, batch_windows):
                    yield ([win_slices[i] for i in perm[s:s + batch_windows]], None)
        else:
            dom_list = sorted(set(win_doms))
            by_dom = {d: [i for i, wd in enumerate(win_doms) if wd == d] for d in dom_list}
            perms = {d: [] for d in dom_list}
            pos_d = {d: 0 for d in dom_list}
            def _next_from(d: str) -> int:
                if pos_d[d] >= len(perms[d]):
                    order = torch.randperm(len(by_dom[d]), generator=gen).tolist()
                    perms[d] = [by_dom[d][j] for j in order]
                    pos_d[d] = 0
                idx_w = perms[d][pos_d[d]]
                pos_d[d] += 1
                return idx_w
            cur = 0
            while True:
                chunk, c_doms = [], []
                for _ in range(batch_windows):
                    d = dom_list[cur % len(dom_list)]
                    cur += 1
                    chunk.append(win_slices[_next_from(d)])
                    c_doms.append(d)
                yield (chunk, c_doms)

    b_iter = _batch_iter()
    for step in range(1, steps + 1):
        chunk, c_doms = next(b_iter)
        rows_b = [c[0] for c in chunk]
        pos_b = [c[1] for c in chunk]
        samp_idx = torch.tensor([i for c in chunk for i in range(c[2], c[3])], dtype=torch.long)
        valid_b = tr_pack["valid_pos"][samp_idx].to(dev, torch.bool)
        if not valid_b.any():
            continue

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        M = len(samp_idx)
        wrong_idx = midrouter.cross_domain_wrong_indices([len(p) for p in pos_b], c_doms, gen).to(dev)
        d_list = []
        for k in names:
            hd = tr_donors[k][samp_idx].to(dev, base_h.dtype)
            pw = pw_map[k]
            if pw > 0.0 and M >= 2:
                mw = (torch.rand(M, generator=gen) < pw).to(dev)
                if mw.any():
                    hd = torch.where(mw[:, None, None], hd[wrong_idx], hd)
            d_list.append(hd)

        s0 = step - 1
        cur_lr = (lr * (s0 + 1) / max(1, warmup)) if s0 < warmup else (
            lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (s0 - warmup) / max(1, steps - warmup))))
        )
        for k in names:
            routers[k].train()
            opts[k].zero_grad(set_to_none=True)
            for pg in opts[k].param_groups:
                pg["lr"] = cur_lr

        h_cm, _ = _propagate_additive_batch(
            stack, [routers[k] for k in names], base_h, past, win_idx, pos_idx, d_list, layers,
            return_gates=False, use_checkpoint=True,
        )
        lq_b = tr_pack["log_p_q"][samp_idx].to(dev, torch.float32)[valid_b]
        al_b = tr_pack["alpha"][samp_idx].to(dev, torch.float32)[valid_b]
        be_b = tr_pack["beta"][samp_idx].to(dev, torch.float32)[valid_b]
        wl_b = tr_pack["w_lin"][samp_idx].to(dev, torch.float32)[valid_b]
        yb = tr_pack["b_tgt"][samp_idx].to(dev, torch.long)[valid_b]

        total_loss = 0.0
        for ci in range(len(names)):
            ln_ci = bproj_r.logits_to_byte_logprobs(stack.head(h_cm[ci][valid_b]))
            total_loss = total_loss + F.nll_loss(combine_byte_poe(ln_ci, lq_b, al_b, be_b, wl_b), yb)
        total_loss.backward()
        for k in names:
            torch.nn.utils.clip_grad_norm_(routers[k].parameters(), 1.0)
            opts[k].step()
        del h_cm, d_list, past, x_clean, base_h, total_loss

        if step % val_every == 0 or step == steps:
            ev = eval_additive_poe_routers(
                stack, routers, va_rows, va_pos, layers, va_donors, bproj_r, va_pack, pad,
                batch_windows=val_batch_windows, cond_batch=len(names),
            )
            hist["steps"].append(step)
            parts = []
            for k in names:
                m = _val_score(ev["poe_nats"][k])
                hist["val_poe_bpb"][k].append(round(m / LN2, 5))
                if m < hist["best_val_nats"][k]:
                    hist["best_val_nats"][k] = m
                    hist["best_step"][k] = step
                    best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in routers[k].state_dict().items()}
                gm = sum(float(ev["gates"][k][l].mean()) for l in layers) / len(layers)
                parts.append(f"{k}={(m - val_base) / LN2:+.5f}(g={gm:.2f})")
            print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    for k, r in routers.items():
        r.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        r.eval()
    return hist
