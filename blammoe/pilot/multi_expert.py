"""Multi-Domain Learned Per-Expert Selection in Hidden-State Space (Round-3 Leap B).

Directly implements Claude §2 Leap B + Codex #5–6 on the canonical 5-domain ``sealed_v2`` split
strictly obeying CLAUDE.md Rule 8 (100% routed-only active expert outputs):
- Reads Qwen3-30B's unweighted active routed expert outputs ``slots [M, D_L, k, D_donor]``,
  native normalized router weights ``top_w [M, D_L, k]``, and expert IDs ``idx [M, D_L, k]``
  across ``D_L = 6`` mid/late depths (``Q17, 23, 29, 35, 41, 47`` -> 48 active experts/token).
- Re-weights the ``k = 8`` active experts per donor layer BEFORE applying the linear balanced
  5-domain WP4 ridge ``W[l, d], b[l, d]`` into Nemotron's 5 hub hidden states
  (``L22, 29, 34, 36, 47``), then injects via our proven ``LayerSlotRouter`` hidden-state blend.
- Supports all 6 falsifiable arms with exact step-0 parity to ``C0_native``:
  - ``native`` (``C0``): exact native Qwen routing weights ``top_w``
  - ``uniform`` (``C1``): uniform ``1/k`` over Qwen's active routed experts
  - ``content_only`` (``C2``): learned content match ``c(x_l, e_{d,k})`` blind to expert ID
  - ``id_aware`` (``C3``): learned per-expert ID table ``a[l, d, eid]`` + content match
  - ``id_no_native`` (``C3b``): learned ID + content from scratch (zero ``log top_w`` prior)
  - ``cluster_ctrl`` (``C4``): k-means(5) routing-vector cluster embedding (domain detector, zero expert ID)
  - ``shuf_id_train`` (``C5``): identical to ``id_aware`` with random per-token expert IDs during training
- Includes fit-only k-means(5) routing clustering and frequency+norm-matched causal expert hiding
  for cross-domain double-dissociation tests (e.g. hiding ``zh``-top vs ``maths``-top experts).
"""
from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from blammoe.pilot import midprobe, midrouter


@torch.no_grad()
def fit_routing_kmeans(idx_fit: torch.Tensor, n_experts: int = 128, n_clusters: int = 5, seed: int = 0, iters: int = 25) -> torch.Tensor:
    """Fit unsupervised k-means(K) strictly on ``fit`` multi-layer expert-routing histograms
    ``idx_fit [N, D_L, k]`` (ZERO domain labels!). Returns L2-normalized centroids ``[K, D_L * E]``."""
    N, D_L, _ = idx_fit.shape
    feat = _routing_hist_features(idx_fit, n_experts)  # [N, D_L * E] normalized
    gen = torch.Generator().manual_seed(seed)
    init_i = torch.randperm(N, generator=gen)[:n_clusters]
    cent = feat[init_i].clone()
    for _ in range(iters):
        assign = (feat @ cent.T).argmax(dim=-1)
        new_c = torch.zeros_like(cent)
        for c in range(n_clusters):
            m = assign == c
            if m.any():
                new_c[c] = F.normalize(feat[m].mean(dim=0, keepdim=True), dim=-1).squeeze(0)
            else:
                new_c[c] = feat[int(torch.randint(0, N, (1,), generator=gen).item())]
        cent = new_c
    return cent


@torch.no_grad()
def _routing_hist_features(idx: torch.Tensor, n_experts: int = 128) -> torch.Tensor:
    N, D_L, k = idx.shape
    hist = torch.zeros((N, D_L, n_experts), dtype=torch.float32)
    ones = torch.ones((N, D_L, k), dtype=torch.float32)
    hist.scatter_add_(2, idx.long().clamp(0, n_experts - 1), ones)
    return F.normalize(hist.reshape(N, D_L * n_experts), dim=-1)


@torch.no_grad()
def assign_routing_clusters(idx: torch.Tensor, centroids: torch.Tensor, n_experts: int = 128) -> torch.Tensor:
    feat = _routing_hist_features(idx, n_experts)
    return (feat @ centroids.T).argmax(dim=-1).long()


class ExpertBatchProjector:
    """Memory-efficient on-the-fly batch loader for ``(slots, top_w, idx, cluster_id)`` + folded
    WP4 ridges ``W_eff[l]: [D_L, D_donor, D_reader]``, ``b_eff[l]: [D_L, D_reader]``."""

    def __init__(
        self,
        slots: torch.Tensor,     # [N, D_L, k, D_donor] bf16 on CPU
        top_w: torch.Tensor,     # [N, D_L, k] fp32 on CPU
        idx: torch.Tensor,       # [N, D_L, k] int16/long on CPU
        W_eff: dict[int, torch.Tensor],  # {l: [D_L, D_donor, D_reader]} on GPU
        b_eff: dict[int, torch.Tensor],  # {l: [D_L, D_reader]} on GPU
        *,
        cluster_id: torch.Tensor | None = None,  # [N] long on CPU
        index_map: torch.Tensor | None = None,
        is_constant_mean: bool = False,
    ):
        self.slots = slots
        self.top_w = top_w
        self.idx = idx
        self.W_eff = W_eff
        self.b_eff = b_eff
        self.cluster_id = cluster_id
        self.index_map = index_map
        self.is_constant_mean = is_constant_mean

    def fetch(self, sel: slice | torch.Tensor, dev: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        if self.is_constant_mean:
            # slots is [1, D_L, k, D_donor] constant fit-domain mean (native-weighted already in slot 0!)
            M = (sel.stop - sel.start) if isinstance(sel, slice) else len(sel)
            return {
                "slots": self.slots.to(dev, dtype).expand(M, -1, -1, -1),
                "top_w": self.top_w.to(dev, torch.float32).expand(M, -1, -1),
                "idx": self.idx.to(dev, torch.long).expand(M, -1, -1),
                "cluster": (
                    self.cluster_id.to(dev, torch.long).expand(M)
                    if self.cluster_id is not None
                    else torch.zeros(M, dtype=torch.long, device=dev)
                ),
            }
        idx_sel = self.index_map[sel] if self.index_map is not None else sel
        return {
            "slots": self.slots[idx_sel].to(dev, dtype),
            "top_w": self.top_w[idx_sel].to(dev, torch.float32),
            "idx": self.idx[idx_sel].to(dev, torch.long),
            "cluster": (
                self.cluster_id[idx_sel].to(dev, torch.long)
                if self.cluster_id is not None
                else torch.zeros(
                    (sel.stop - sel.start) if isinstance(sel, slice) else len(sel),
                    dtype=torch.long,
                    device=dev,
                )
            ),
        }


class MultiDomainExpertRouter(nn.Module):
    """Per-expert selection router feeding into ``MultiLayerMidRouter`` hidden-state blending."""

    VALID_MODES = ("native", "uniform", "content_only", "id_aware", "id_no_native", "cluster_ctrl", "shuf_id_train")

    def __init__(
        self,
        layers: Sequence[int],
        d_reader: int,
        d_donor: int,
        n_donor_layers: int,
        n_experts: int = 128,
        *,
        mode: str = "id_aware",
        d_exp_proj: int = 24,
        d_proj: int = 16,
        dropout: float = 0.15,
        null_bias_init: float = 3.2,
        n_clusters: int = 5,
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}, got {mode!r}")
        self.layers = sorted(set(layers))
        self._layer_set = set(self.layers)
        self._l2i = {l: i for i, l in enumerate(self.layers)}
        self.n_donor_layers = n_donor_layers
        self.n_experts = n_experts
        self.mode = mode
        self.n_clusters = n_clusters

        self.base = midrouter.MultiLayerMidRouter(
            self.layers, d_reader, n_slots=n_donor_layers,
            geom_only=False, d_proj=d_proj, dropout=dropout,
            null_bias_init=null_bias_init,
            extra_gate_dim=(n_clusters if mode == "cluster_ctrl" else 0),
        )
        self.use_content = mode in ("content_only", "id_aware", "id_no_native", "shuf_id_train")
        self.use_id = mode in ("id_aware", "id_no_native", "shuf_id_train")
        self.use_native_prior = mode in ("native", "content_only", "id_aware", "cluster_ctrl", "shuf_id_train")

        if self.use_id:
            # Zero-initialized per-(reader_layer, donor_layer, expert_id) preference table
            self.eid_bias = nn.Parameter(torch.zeros(len(self.layers), n_donor_layers, n_experts))
        if self.use_content:
            # Low-rank content scorer: q(x_l) · k(e_{d,k}) zero-initialized via content_scale=0
            self.exp_ln_x = nn.ModuleDict({str(l): nn.LayerNorm(d_reader) for l in self.layers})
            self.exp_q = nn.ModuleDict({str(l): nn.Linear(d_reader, d_exp_proj, bias=False) for l in self.layers})
            self.exp_k = nn.ModuleList([nn.Linear(d_donor, d_exp_proj, bias=False) for _ in range(n_donor_layers)])
            self.exp_content_scale = nn.Parameter(torch.zeros(len(self.layers), n_donor_layers))
            self.exp_drop = nn.Dropout(dropout)
        if self.use_native_prior and mode != "native" and mode != "cluster_ctrl":
            self.native_temp = nn.Parameter(torch.ones(len(self.layers), n_donor_layers))

    def is_layer_active(self, layer: int) -> bool:
        return layer in self._layer_set

    def set_x_rms(self, x_by_layer: dict[int, torch.Tensor]) -> None:
        self.base.set_x_rms(x_by_layer)

    def expert_weights(
        self,
        layer: int,
        x: torch.Tensor,          # [M, D_reader]
        slots: torch.Tensor,      # [M, D_L, k, D_donor]
        top_w: torch.Tensor,      # [M, D_L, k]
        idx: torch.Tensor,        # [M, D_L, k]
        *,
        shuffle_ids_gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Compute per-expert normalized weights ``[M, D_L, k]``."""
        M, D_L, k, _ = slots.shape
        if self.mode in ("native", "cluster_ctrl"):
            return top_w.float()
        if self.mode == "uniform":
            return torch.full((M, D_L, k), 1.0 / k, dtype=torch.float32, device=x.device)

        li = self._l2i[layer]
        if self.use_native_prior:
            logits = self.native_temp[li][None, :, None] * torch.log(top_w.float().clamp_min(1e-8))
        else:
            logits = torch.zeros((M, D_L, k), dtype=torch.float32, device=x.device)

        if self.use_id:
            if self.mode == "shuf_id_train" and self.training:
                use_idx = torch.randint(0, self.n_experts, idx.shape, generator=shuffle_ids_gen, device=idx.device)
            else:
                use_idx = idx
            # Gather eid_bias[li, d, use_idx[m, d, j]]
            table = self.eid_bias[li]  # [D_L, E]
            id_scores = table.unsqueeze(0).expand(M, -1, -1).gather(2, use_idx.clamp(0, self.n_experts - 1))
            logits = logits + id_scores

        if self.use_content:
            q = self.exp_drop(self.exp_q[str(layer)](self.exp_ln_x[str(layer)](x.float())))  # [M, d_p]
            scale = self.exp_content_scale[li]  # [D_L]
            c_scores = []
            for d in range(D_L):
                kd = self.exp_k[d](slots[:, d].float())  # [M, k, d_p]
                sc_d = (q.unsqueeze(1) * kd).sum(dim=-1) / math.sqrt(q.shape[-1])
                c_scores.append(scale[d] * sc_d)
            logits = logits + torch.stack(c_scores, dim=1)

        return F.softmax(logits, dim=-1)

    def step_layer_experts(
        self,
        layer: int,
        x: torch.Tensor,
        batch_data: dict[str, torch.Tensor],
        W_l: torch.Tensor,     # [D_L, D_donor, D_reader]
        b_l: torch.Tensor,     # [D_L, D_reader]
        *,
        hide_mask_by_d: dict[int, torch.Tensor] | None = None,
        shuffle_ids_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Re-weight active donor experts -> WP4 ridge project -> blend into ``x``."""
        slots = batch_data["slots"]
        top_w = batch_data["top_w"]
        idx = batch_data["idx"]
        w_exp = self.expert_weights(layer, x, slots, top_w, idx, shuffle_ids_gen=shuffle_ids_gen)  # [M, D_L, k]

        # Optional causal expert hiding: zero the output of targeted expert IDs WITHOUT inflating others!
        if hide_mask_by_d is not None:
            keep = torch.ones_like(w_exp)
            for d, ban_bool in hide_mask_by_d.items():
                # ban_bool: [n_experts] bool on device
                banned = ban_bool[idx[:, d].clamp(0, self.n_experts - 1)]
                keep[:, d] = (~banned).float()
            w_exp = w_exp * keep

        # Mix active expert outputs in donor space -> linear WP4 ridge into reader hidden space
        h_mixed = (w_exp.to(slots.dtype).unsqueeze(-1) * slots).sum(dim=2)  # [M, D_L, D_donor]
        preds = torch.einsum("mld,ldo->mlo", h_mixed, W_l.to(h_mixed.dtype)) + b_l.to(h_mixed.dtype)[None]
        eg = None
        if self.mode == "cluster_ctrl":
            eg = F.one_hot(batch_data["cluster"], num_classes=self.n_clusters).float()
        return self.base.step_layer(layer, x, preds, extra_gate=eg)


def _propagate_expert_routers(
    stack,
    routers: Sequence[MultiDomainExpertRouter],
    x_clean_min: torch.Tensor,
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    batch_list: Sequence[dict[str, torch.Tensor]],
    W_eff: dict[int, torch.Tensor],
    b_eff: dict[int, torch.Tensor],
    layers: Sequence[int],
    *,
    hide_masks: Sequence[dict[int, torch.Tensor] | None] | None = None,
    return_weights: bool = False,
    use_checkpoint: bool = False,
    shuffle_ids_gen: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[int, list[torch.Tensor]] | None]:
    C = len(routers)
    min_l = layers[0]
    layer_set = set(layers)
    weights_acc = {l: [] for l in layers} if return_weights else None

    def _apply_all(ell: int, h_cm: torch.Tensor) -> torch.Tensor:
        outs = []
        Wl, bl = W_eff[ell], b_eff[ell]
        for ci, rtr in enumerate(routers):
            hm = None if hide_masks is None else hide_masks[ci]
            ho, w = rtr.step_layer_experts(
                ell, h_cm[ci], batch_list[ci], Wl, bl,
                hide_mask_by_d=hm, shuffle_ids_gen=shuffle_ids_gen,
            )
            outs.append(ho)
            if return_weights:
                weights_acc[ell].append(w.detach().cpu())
        return torch.stack(outs, dim=0)

    h = x_clean_min.detach().unsqueeze(0).expand(C, -1, -1)
    h = _apply_all(min_l, h)
    for li in range(min_l + 1, stack.n_blocks):
        if use_checkpoint and torch.is_grad_enabled():
            def _blk(h_in, _li=li):
                return midprobe._step_block_1tok(stack, _li, h_in, past.get(_li), win_idx, pos_idx)
            h = torch.utils.checkpoint.checkpoint(_blk, h, use_reentrant=False)
        else:
            h = midprobe._step_block_1tok(stack, li, h, past.get(li), win_idx, pos_idx)
        if li in layer_set:
            h = _apply_all(li, h)
    return h, weights_acc


@torch.no_grad()
def eval_expert_routers(
    stack,
    routers: dict[str, MultiDomainExpertRouter],
    rows: Sequence[list[int]],
    pos: Sequence[Sequence[int]],
    targets: Sequence[Sequence[int]],
    layers: Sequence[int],
    projs: dict[str, ExpertBatchProjector],
    pad: int,
    *,
    hide_masks: dict[str, dict[int, torch.Tensor] | None] | None = None,
    batch_windows: int = 8,
    cond_batch: int = 6,
) -> tuple[dict[str, torch.Tensor], dict[str, dict[int, torch.Tensor]]]:
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    cond_names = list(routers.keys())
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
        hb = base_h.unsqueeze(0)
        for li in range(min_l + 1, stack.n_blocks):
            hb = midprobe._step_block_1tok(stack, li, hb, past.get(li), win_idx, pos_idx)
        out_nats["base"].append(F.cross_entropy(stack.head(hb[0]).double(), tgts_b, reduction="none").cpu())
        del hb

        sl = slice(offset, offset + M)
        for cs in range(0, len(cond_names), cond_batch):
            c_names = cond_names[cs:cs + cond_batch]
            r_list = [routers[k] for k in c_names]
            # Deduplicate projector fetches by id(proj)
            f_cache: dict[int, dict[str, torch.Tensor]] = {}
            b_list = []
            for k in c_names:
                pr = projs[k]
                pid = id(pr)
                if pid not in f_cache:
                    f_cache[pid] = pr.fetch(sl, dev, base_h.dtype)
                b_list.append(f_cache[pid])
            W_eff = projs[c_names[0]].W_eff
            b_eff = projs[c_names[0]].b_eff
            hm_list = None if hide_masks is None else [hide_masks.get(k) for k in c_names]
            h_cm, w_acc = _propagate_expert_routers(
                stack, r_list, base_h, past, win_idx, pos_idx, b_list, W_eff, b_eff, layers,
                hide_masks=hm_list, return_weights=True,
            )
            for ci, k in enumerate(c_names):
                out_nats[k].append(F.cross_entropy(stack.head(h_cm[ci]).double(), tgts_b, reduction="none").cpu())
                for l in layers:
                    out_w[k][l].append(w_acc[l][ci])
            del h_cm, b_list, f_cache, w_acc
        del past, x_clean, base_h
        offset += M

    nats = {k: torch.cat(v) for k, v in out_nats.items()}
    weights = {k: {l: torch.cat(out_w[k][l]) for l in layers} for k in cond_names}
    return nats, weights


def train_expert_routers(
    stack,
    routers: dict[str, MultiDomainExpertRouter],
    tr_rows: Sequence[list[int]],
    tr_pos: Sequence[Sequence[int]],
    tr_tgts: Sequence[Sequence[int]],
    tr_proj: ExpertBatchProjector,
    va_rows: Sequence[list[int]],
    va_pos: Sequence[Sequence[int]],
    va_tgts: Sequence[Sequence[int]],
    va_proj: ExpertBatchProjector,
    layers: Sequence[int],
    pad: int,
    *,
    steps: int = 400,
    batch_windows: int = 10,
    val_batch_windows: int = 10,
    lr: float = 2e-3,
    geom_lr_mult: float = 8.0,
    weight_decay: float = 0.08,
    warmup: int = 25,
    val_every: int = 50,
    seed: int = 0,
    p_wrong: float = 0.15,
    tr_domains: Sequence[str] | None = None,
    va_domains: Sequence[str] | None = None,
) -> dict:
    """Train all 6 multi-domain expert-selection arms simultaneously on balanced domain batches
    with 100% cross-domain ``p_wrong`` corruption and domain-macro val checkpointing."""
    dev = next(stack.lm.parameters()).device
    layers = sorted(set(layers))
    min_l = layers[0]
    names = list(routers.keys())
    for r in routers.values():
        r.to(dev)

    opts = {}
    for k, r in routers.items():
        fast_d, fast_nd, slow_d, slow_nd = [], [], [], []
        for n, p in r.named_parameters():
            if not p.requires_grad:
                continue
            is_fast = any(tok in n for tok in (
                "slot_bias", "gate_bias", "slot_geom", "gate_geom", "slot_lin", "gate_lin", "eid_bias",
                "exp_content_scale",
            ))
            no_decay = (p.ndim < 2) or any(tok in n for tok in ("exp_content_scale", "native_temp"))
            if is_fast:
                (fast_nd if no_decay else fast_d).append(p)
            else:
                (slow_nd if no_decay else slow_d).append(p)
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
    for wi, (r, ps, ts) in enumerate(zip(tr_rows, tr_pos, tr_tgts, strict=True)):
        if ps:
            win_slices.append((r, ps, ts, off, off + len(ps)))
            if tr_domains is not None:
                win_doms.append(tr_domains[wi])
            off += len(ps)
    n_wins = len(win_slices)

    def _val_score(nats_vec: torch.Tensor) -> float:
        if va_domains is None:
            return float(nats_vec.mean())
        ds = sorted(set(va_domains))
        return sum(float(nats_vec[[i for i, x in enumerate(va_domains) if x == d]].mean()) for d in ds) / len(ds)

    va_projs = {k: va_proj for k in names}
    val_nats0, _ = eval_expert_routers(
        stack, routers, va_rows, va_pos, va_tgts, layers, va_projs, pad,
        batch_windows=val_batch_windows, cond_batch=len(names),
    )
    val_base = _val_score(val_nats0["base"])
    hist = {
        "val_base_nats": val_base, "steps": [0],
        "val_nats": {k: [_val_score(val_nats0[k])] for k in names},
        "best_step": {k: 0 for k in names},
        "best_val_nats": {k: _val_score(val_nats0[k]) for k in names},
    }
    best_states = {k: {pn: pv.detach().cpu().clone() for pn, pv in r.state_dict().items()} for k, r in routers.items()}
    print(f"  step   0 | val base={val_base / math.log(2):.4f} b/t | " +
          " | ".join(f"{k}={(hist['val_nats'][k][0] - val_base) / math.log(2):+.4f}" for k in names), flush=True)

    gen = torch.Generator().manual_seed(seed)
    shuf_gen = torch.Generator(device=dev).manual_seed(seed + 10007)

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
        tgts_b = torch.tensor([t for c in chunk for t in c[2]], dtype=torch.long, device=dev)
        samp_idx = torch.tensor([i for c in chunk for i in range(c[3], c[4])], dtype=torch.long)

        x_clean, past, _, win_idx, pos_idx = midprobe._clean_pass_with_past(
            stack, rows_b, pos_b, [min_l], min_l + 1, pad
        )
        base_h = x_clean[min_l]
        M = len(samp_idx)
        raw_bd = tr_proj.fetch(samp_idx, dev, base_h.dtype)
        wrong_idx = midrouter.cross_domain_wrong_indices([len(p) for p in pos_b], c_doms, gen).to(dev)
        if p_wrong > 0.0 and M >= 2:
            mw = (torch.rand(M, generator=gen) < p_wrong).to(dev)
            if mw.any():
                raw_bd = {
                    "slots": torch.where(mw[:, None, None, None], raw_bd["slots"][wrong_idx], raw_bd["slots"]),
                    "top_w": torch.where(mw[:, None, None], raw_bd["top_w"][wrong_idx], raw_bd["top_w"]),
                    "idx": torch.where(mw[:, None, None], raw_bd["idx"][wrong_idx], raw_bd["idx"]),
                    "cluster": torch.where(mw, raw_bd["cluster"][wrong_idx], raw_bd["cluster"]),
                }
        b_list = [raw_bd] * len(names)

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

        h_cm, _ = _propagate_expert_routers(
            stack, [routers[k] for k in names], base_h, past, win_idx, pos_idx,
            b_list, tr_proj.W_eff, tr_proj.b_eff, layers,
            return_weights=False, use_checkpoint=True, shuffle_ids_gen=shuf_gen,
        )
        total_loss = 0.0
        for ci in range(len(names)):
            logits = stack.head(h_cm[ci])
            total_loss = total_loss + F.cross_entropy(logits.float(), tgts_b, reduction="mean")
        total_loss.backward()
        for k in names:
            torch.nn.utils.clip_grad_norm_(routers[k].parameters(), 1.0)
            opts[k].step()
        del h_cm, raw_bd, b_list, past, x_clean, base_h, total_loss

        if step % val_every == 0 or step == steps:
            vn, vw = eval_expert_routers(
                stack, routers, va_rows, va_pos, va_tgts, layers, va_projs, pad,
                batch_windows=val_batch_windows, cond_batch=len(names),
            )
            hist["steps"].append(step)
            parts = []
            for k in names:
                m = _val_score(vn[k])
                hist["val_nats"][k].append(m)
                if m < hist["best_val_nats"][k]:
                    hist["best_val_nats"][k] = m
                    hist["best_step"][k] = step
                    best_states[k] = {pn: pv.detach().cpu().clone() for pn, pv in routers[k].state_dict().items()}
                op = sum(1.0 - float(vw[k][l][:, 0].mean()) for l in layers)
                parts.append(f"{k}={(m - val_base) / math.log(2):+.4f}({op:.2f})")
            print(f"  step {step:3d} | " + " | ".join(parts), flush=True)

    for k, r in routers.items():
        r.load_state_dict({pn: pv.to(dev) for pn, pv in best_states[k].items()})
        r.eval()
    return hist


@torch.no_grad()
def matched_random_expert_subset(
    target_eids: list[int],
    idx_domain: torch.Tensor,    # [N_dom, k] long for one donor layer
    slots_domain: torch.Tensor,  # [N_dom, k, D] for one donor layer
    n_experts: int = 128,
    seed: int = 0,
) -> list[int]:
    """Select a disjoint random expert set of the same size matched on BOTH activation frequency
    and mean output L2 norm on ``idx_domain`` (Claude §2 Leap B matched hiding control)."""
    freq = torch.zeros(n_experts, dtype=torch.float64)
    norm_sum = torch.zeros(n_experts, dtype=torch.float64)
    flat_id = idx_domain.reshape(-1).long().clamp(0, n_experts - 1)
    flat_n = slots_domain.float().norm(dim=-1).reshape(-1).double()
    freq.scatter_add_(0, flat_id, torch.ones_like(flat_n))
    norm_sum.scatter_add_(0, flat_id, flat_n)
    mean_norm = norm_sum / freq.clamp_min(1.0)
    f_z = (freq - freq.mean()) / freq.std().clamp_min(1e-6)
    n_z = (mean_norm - mean_norm.mean()) / mean_norm.std().clamp_min(1e-6)

    banned = set(target_eids)
    used: set[int] = set(target_eids)
    matched: list[int] = []
    gen = torch.Generator().manual_seed(seed)
    for eid in target_eids:
        cands = [e for e in range(n_experts) if e not in used and freq[e] > 0]
        if not cands:
            cands = [e for e in range(n_experts) if e not in used]
        dists = [(float((f_z[e] - f_z[eid]) ** 2 + (n_z[e] - n_z[eid]) ** 2), e) for e in cands]
        dists.sort()
        # Sample uniformly from the 4 closest frequency+norm matches
        pool = [e for _, e in dists[: min(4, len(dists))]]
        pick = pool[int(torch.randint(0, len(pool), (1,), generator=gen).item())]
        matched.append(pick)
        used.add(pick)
    assert not (set(matched) & banned)
    return matched
