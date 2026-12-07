"""Meta-Arbiter Latent Attention Model (`ArbiterBiLaM30B`): Per-Layer / Per-Token Direction Switchboard.

Wraps two frozen full-depth bidirectional 30B bridges:
  - `Q -> N` (e.g., 23-layer `L_geom` `LatentDecisionTransformer` on Nemotron-3-Nano-30B)
  - `N -> Q` (e.g., 24-layer `vgru_vertical` / `M_geom` on Qwen3-30B)

At EVERY depth layer (or once per token in the `per_token` ablation), `ArbiterBiLaM30B` inspects
strictly domain-agnostic live activation statistics, relative confidence cues (`[entropy, max_prob,
margin]`), and per-layer bridge geometric proposals, and outputs a strictly mutually-exclusive
3-way directional switch:

    (p_qn, p_nq, p_off) = softmax(Arbiter(...))   with p_qn + p_nq + p_off = 1

modulating each frozen bridge layer as:
    x_N <- x_N + p_qn[d] * (x_N_bridge - x_N)
    x_Q <- x_Q + p_nq[d] * (x_Q_bridge - x_Q)

ZERO domain or language labels are ever seen during training or inference — any specialization
(e.g., routing `zh`/`maths` to `Q -> N` and `de`/`en` to `N -> Q`, or splitting early vs deep
layers on the same token, or shutting both off via `p_off` under wrong-partner perturbation)
emerges purely from end-to-end next-token cross-entropy `L_N + L_Q`.
"""
from __future__ import annotations

import contextlib
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.pilot import live_gen, midprobe


def _cuda_ctx(dev: torch.device):
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def align_depth_index(n_layers: int, n_depth: int) -> list[int]:
    """Map each receiver layer index ``0..n_layers-1`` monotonically onto paired depth ``0..n_depth-1``."""
    if n_layers <= 1:
        return [0] * n_layers
    return [int(round(i * (n_depth - 1) / (n_layers - 1))) for i in range(n_layers)]


def donor_slot_stats(h_donor: torch.Tensor) -> torch.Tensor:
    """Scale-free per-slot summary ``[M, K, 2]`` = ``[log_rms, mean_abs]`` (zero raw-dim overfitting)."""
    hf = h_donor.float()
    log_rms = hf.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-8).sqrt().log()
    mean_abs = hf.abs().mean(dim=-1, keepdim=True)
    return torch.cat([log_rms, mean_abs], dim=-1)


def compute_bridge_layer_cues(
    x_clean: dict[int, torch.Tensor],
    x_bridge: dict[int, torch.Tensor],
    gates: dict[int, torch.Tensor],
    layers: Sequence[int],
    n_depth: int,
) -> torch.Tensor:
    """Summarize one frozen bridge's per-layer proposals onto ``n_depth`` paired slots:
    ``[M, n_depth, 3]`` = ``[g_base, log_rel_delta, cos_out_in]``."""
    idx_map = align_depth_index(len(layers), n_depth)
    sample_t = next(iter(x_clean.values()))
    M = sample_t.shape[0]
    dev = sample_t.device
    acc = torch.zeros((M, n_depth, 3), dtype=torch.float32, device=dev)
    cnt = torch.zeros((1, n_depth, 1), dtype=torch.float32, device=dev)
    for j, li in enumerate(layers):
        k = idx_map[j]
        xc = x_clean[li].float()
        xb = x_bridge[li].float()
        g = gates[li].float().reshape(M)
        delta = xb - xc
        rel = (delta.norm(dim=-1) / xc.norm(dim=-1).clamp_min(1e-5)).clamp_min(1e-6).log()
        cos = F.cosine_similarity(xb, xc, dim=-1)
        acc[:, k, 0] += g
        acc[:, k, 1] += rel
        acc[:, k, 2] += cos
        cnt[0, k, 0] += 1.0
    # Forward/backward fill any empty slot (only happens if len(layers) < n_depth)
    for k in range(n_depth):
        if cnt[0, k, 0] > 0:
            acc[:, k] = acc[:, k] / cnt[0, k, 0]
        elif k > 0:
            acc[:, k] = acc[:, k - 1]
    return acc


def build_arbiter_features(
    h_q: torch.Tensor,         # [M, K_q, D_q]
    h_n: torch.Tensor,         # [M, K_n, D_n]
    c_q: torch.Tensor,         # [M, 3] standardized Qwen conf
    c_n: torch.Tensor,         # [M, 3] standardized Nemotron conf
    cues_qn: torch.Tensor,     # [M, n_depth, 3]
    cues_nq: torch.Tensor,     # [M, n_depth, 3]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Assemble strictly domain-agnostic global (`[M, D_glob]`) and per-depth (`[M, n_depth, 6]`)
    inputs for ``ArbiterBiLaM30B``."""
    sq = donor_slot_stats(h_q).reshape(len(h_q), -1)  # [M, 2*K_q]
    sn = donor_slot_stats(h_n).reshape(len(h_n), -1)  # [M, 2*K_n]
    cq = c_q.float()
    cn = c_n.float()
    g_feat = torch.cat([sq, sn, cq, cn, cq - cn], dim=-1)
    l_feat = torch.cat([cues_qn.float(), cues_nq.float()], dim=-1)  # [M, n_depth, 6]
    return g_feat, l_feat


class ArbiterBiLaM30B(nn.Module):
    """Lightweight 2-layer Transformer Meta-Arbiter deciding `{Q->N, N->Q, OFF}` at every depth
    layer (``mode="per_layer"``) or once per token (``mode="per_token"``), plus a learned speaker
    head ``speak_logit`` predicting ``P(Qwen better than Nemotron)``."""

    def __init__(
        self,
        n_q_slots: int,
        n_n_slots: int,
        n_n_layers: int,
        n_q_layers: int,
        *,
        n_depth: int = 24,
        d_lat: int = 64,
        n_heads: int = 4,
        n_core_layers: int = 2,
        mode: str = "per_layer",
        dropout: float = 0.15,
        init_off_bias: float = -1.5,
    ):
        super().__init__()
        if mode not in ("per_layer", "per_token"):
            raise ValueError(f"mode must be 'per_layer' or 'per_token', got {mode!r}")
        self.n_q_slots = int(n_q_slots)
        self.n_n_slots = int(n_n_slots)
        self.n_n_layers = int(n_n_layers)
        self.n_q_layers = int(n_q_layers)
        self.n_depth = int(n_depth)
        self.d_lat = int(d_lat)
        self.mode = mode
        self.n_to_depth = align_depth_index(n_n_layers, n_depth)
        self.q_to_depth = align_depth_index(n_q_layers, n_depth)

        d_glob = 2 * self.n_q_slots + 2 * self.n_n_slots + 9  # [sq, sn, c_q, c_n, c_q - c_n]
        self.glob_ln = nn.LayerNorm(d_glob)
        self.glob_in = nn.Linear(d_glob, d_lat)
        self.layer_ln = nn.LayerNorm(6)
        self.layer_in = nn.Linear(6, d_lat)
        self.depth_emb = nn.Parameter(torch.randn(n_depth, d_lat) * 0.02)

        enc = nn.TransformerEncoderLayer(
            d_model=d_lat, nhead=n_heads, dim_feedforward=2 * d_lat,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.core = nn.TransformerEncoder(enc, num_layers=n_core_layers, enable_nested_tensor=False)
        self.ln_out = nn.LayerNorm(d_lat)
        self.dir_head = nn.Linear(d_lat, 3)  # logits for [Q->N, N->Q, OFF]
        self.speak_head = nn.Linear(d_lat, 1)

        nn.init.normal_(self.dir_head.weight, std=0.01)
        with torch.no_grad():
            # Start near balanced 45% Q->N / 45% N->Q / 10% OFF so gradients flow symmetrically!
            self.dir_head.bias.copy_(torch.tensor([0.0, 0.0, float(init_off_bias)]))
        nn.init.normal_(self.speak_head.weight, std=0.01)
        nn.init.zeros_(self.speak_head.bias)

    def forward(
        self,
        g_feat: torch.Tensor,   # [M, d_glob]
        l_feat: torch.Tensor,   # [M, n_depth, 6]
        *,
        flip: bool = False,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Compute directional probabilities ``probs [M, n_depth, 3]`` = ``(p_qn, p_nq, p_off)``,
        per-layer bridge multipliers ``mult_qn [M, n_n_layers]``, ``mult_nq [M, n_q_layers]``,
        and ``speak_logit [M]``."""
        gt = self.glob_in(self.glob_ln(g_feat.float())).unsqueeze(1)  # [M, 1, d_lat]
        lt = self.layer_in(self.layer_ln(l_feat.float())) + self.depth_emb.unsqueeze(0)  # [M, D, d_lat]
        h = self.ln_out(self.core(lt + gt))
        if self.mode == "per_token":
            h_pool = h.mean(dim=1)
            logits = self.dir_head(h_pool).unsqueeze(1).expand(-1, self.n_depth, -1)
        else:
            logits = self.dir_head(h)
        probs = F.softmax(logits / max(1e-4, float(temperature)), dim=-1)
        if flip:
            probs = probs[..., [1, 0, 2]]  # airtight directionality control: swap Q->N <-> N->Q!

        mult_qn = probs[:, self.n_to_depth, 0]  # [M, n_n_layers]
        mult_nq = probs[:, self.q_to_depth, 1]  # [M, n_q_layers]
        speak_logit = self.speak_head(h.mean(dim=1)).squeeze(-1)
        return {
            "probs": probs,
            "mult_qn": mult_qn,
            "mult_nq": mult_nq,
            "speak_logit": speak_logit,
        }


def _bridge_step_one(
    bridge_side: Any,
    li: int,
    x: torch.Tensor,             # [M, D]
    h_donor: torch.Tensor,       # [M, K, D_d]
    h_donor_raw: torch.Tensor | None,
    conf: torch.Tensor | None,
    state: dict,
) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """Step one active layer of a frozen ``BridgeSide`` (either ``latent`` or ``router``) and
    return ``(x_bridge [M, D], gate [M], next_state)``."""
    mod = bridge_side.module
    if bridge_side.kind == "latent":
        if "lt_state" not in state:
            state = dict(state)
            state["lt_state"] = mod.begin_pass(
                h_donor.to(x.device),
                conf=conf.to(x.device) if (bridge_side.use_conf and conf is not None) else None,
                h_donor_raw=h_donor_raw.to(x.device) if (bridge_side.needs_raw and h_donor_raw is not None) else None,
            )
        xo, g_t = mod.step_layer(li, x, state["lt_state"])
        g = g_t.squeeze(-1).float()
        return xo, g, state

    # Router (`VerticalGRURouter` or `MultiLayerMidRouter`)
    W_l = bridge_side.W_eff[li].to(x.device, dtype=torch.float32)
    b_l = bridge_side.b_eff[li].to(x.device, dtype=torch.float32)
    preds = torch.einsum("mkd,kdo->mko", h_donor.to(x.device, dtype=torch.float32), W_l) + b_l.unsqueeze(0)
    ex = conf.to(x.device, dtype=torch.float32) if (bridge_side.use_conf and conf is not None) else None
    if hasattr(mod, "step_layer_stateful"):
        vs = state.get("vstate")
        if vs is None:
            vs = mod.init_vertical_state(x.shape[0], x.device)
        xo, w, next_v = mod.step_layer_stateful(li, x, preds, extra_gate=ex, vstate=vs)
        state = {**state, "vstate": next_v}
    else:
        xo, w = mod.step_layer(li, x, preds, extra_gate=ex)
    g = (1.0 - w[:, 0]).float()
    return xo, g, state


@torch.no_grad()
def collect_bridge_proposals_clean(
    bridge_side: Any,
    x_clean_by_layer: dict[int, torch.Tensor],
    h_donor: torch.Tensor,
    h_donor_raw: torch.Tensor | None,
    conf: torch.Tensor | None,
    n_depth: int,
) -> torch.Tensor:
    """Evaluate a frozen ``BridgeSide`` along the clean receiver trajectory to extract
    ``[M, n_depth, 3]`` live proposal cues for ``ArbiterBiLaM30B`` (no extra 30B pass!)."""
    layers = sorted(bridge_side.layers)
    x_br: dict[int, torch.Tensor] = {}
    g_br: dict[int, torch.Tensor] = {}
    st: dict = {}
    for li in layers:
        xc = x_clean_by_layer[li]
        xo, g, st = _bridge_step_one(bridge_side, li, xc, h_donor, h_donor_raw, conf, st)
        x_br[li] = xo.detach()
        g_br[li] = g.detach()
    return compute_bridge_layer_cues(x_clean_by_layer, x_br, g_br, layers, n_depth)


def run_modulated_receiver_1tok(
    stack: Any,
    bridge_side: Any,
    x_start: torch.Tensor,             # [M, D] clean residual right after layer `first_layer - 1` (or embed)
    past: dict[int, dict],
    win_idx: torch.Tensor,
    pos_idx: torch.Tensor,
    h_donor: torch.Tensor,
    h_donor_raw: torch.Tensor | None,
    conf: torch.Tensor | None,
    mult: torch.Tensor,                # [M, len(bridge_side.layers)] differentiable Arbiter switch in [0, 1]
    *,
    start_layer: int,
    use_checkpoint: bool = False,
) -> tuple[torch.Tensor, list[float]]:
    """Run frozen 30B receiver from ``start_layer .. n_blocks-1`` with frozen ``bridge_side``
    modulated at every active MoE layer ``li`` by ``mult[:, j]``:
        ``x <- x + mult[:, j:j+1] * (x_bridge - x)``.

    Exact solo parity when ``mult == 0``; exact full-bridge parity when ``mult == 1``; fully
    differentiable w.r.t. ``mult`` through the entire frozen 30B receiver stack."""
    dev = next(stack.lm.parameters()).device
    active_layers = sorted(bridge_side.layers)
    layer_to_j = {li: j for j, li in enumerate(active_layers)}
    h_3d = x_start.unsqueeze(0)  # [1, M, D]
    st: dict = {}
    eff_gates: list[float] = []

    with _cuda_ctx(dev):
        for li in range(start_layer, stack.n_blocks):
            if use_checkpoint and torch.is_grad_enabled():
                def _blk(h_in, _li=li, _dev=dev):
                    with _cuda_ctx(_dev):
                        return midprobe._step_block_1tok(stack, _li, h_in, past.get(_li), win_idx, pos_idx)
                h_3d = torch.utils.checkpoint.checkpoint(_blk, h_3d, use_reentrant=False)
            else:
                h_3d = midprobe._step_block_1tok(stack, li, h_3d, past.get(li), win_idx, pos_idx)

            j = layer_to_j.get(li)
            if j is not None:
                x_cur = h_3d[0]  # [M, D]
                xo, g_base, st = _bridge_step_one(bridge_side, li, x_cur, h_donor, h_donor_raw, conf, st)
                mj = mult[:, j : j + 1].to(dtype=x_cur.dtype, device=x_cur.device)
                x_mod = x_cur + mj * (xo - x_cur)
                h_3d = x_mod.unsqueeze(0)
                eff_gates.append(float((mj.float().squeeze(-1) * g_base.float()).mean().detach()))

    return h_3d[0], eff_gates


@torch.no_grad()
def arbiter_live_step_logits(
    stack_q: Any,
    stack_n: Any,
    q_ids: Sequence[int],
    n_ids: Sequence[int],
    bridge_nq: Any,
    bridge_qn: Any,
    arbiter: ArbiterBiLaM30B,
    *,
    inject: bool = True,
    flip: bool = False,
    pool: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Live single-token inference for ``direction="arbiter"`` in ``DualModelChatEngine``.

    Runs clean donor passes (in parallel across 2 GPUs when ``pool`` is provided) to obtain both
    models' routed-MoE slots + confidences + clean per-layer proposals, lets ``arbiter`` pick
    ``(p_qn, p_nq, p_off)`` at every paired depth layer, and runs the modulated 47-layer bridges.
    Returns ``(logits_q [V_q], logits_n [V_n], telemetry_dict)``."""
    dev_a = next(arbiter.parameters()).device

    def _clean_donor_and_x(stack, ids, d_layers, family, r_layers):
        dev = next(stack.lm.parameters()).device
        xs: dict[int, torch.Tensor] = {}
        hooks = []
        for li in r_layers:
            def _mk(layer_i):
                def _hk(_m, _inp, out):
                    t_out = out[0] if isinstance(out, tuple) else out
                    xs[layer_i] = t_out[:, -1, :].detach()
                return _hk
            hooks.append(stack.base.layers[li].register_forward_hook(_mk(li)))
        try:
            with _cuda_ctx(dev):
                H_raw, c_raw, lg = live_gen.donor_live_features(
                    stack, ids, d_layers, family=family, return_conf=True, return_logits=True
                )
        finally:
            for hk in hooks:
                hk.remove()
        return H_raw, c_raw, xs, lg

    if pool is not None:
        fq = pool.submit(_clean_donor_and_x, stack_q, q_ids, bridge_nq.donor_layers, bridge_nq.family, bridge_qn.layers)
        fn = pool.submit(_clean_donor_and_x, stack_n, n_ids, bridge_qn.donor_layers, bridge_qn.family, bridge_nq.layers)
        H_q_raw, c_q_raw, xs_q, lg_q_solo = fq.result()
        H_n_raw, c_n_raw, xs_n, lg_n_solo = fn.result()
    else:
        H_q_raw, c_q_raw, xs_q, lg_q_solo = _clean_donor_and_x(
            stack_q, q_ids, bridge_nq.donor_layers, bridge_nq.family, bridge_qn.layers
        )
        H_n_raw, c_n_raw, xs_n, lg_n_solo = _clean_donor_and_x(
            stack_n, n_ids, bridge_qn.donor_layers, bridge_qn.family, bridge_nq.layers
        )

    def _prep_bridge_in(H_raw, c_raw, B):
        st = B.stats
        C = ((c_raw.cpu() - st.conf_mu) / st.conf_sd) if (st is not None and st.conf_mu is not None) else c_raw.cpu()
        Hr = H_raw.cpu().to(torch.bfloat16)
        if B.kind == "router":
            H = H_raw.cpu()
        elif st is not None and st.h_mu is not None and st.h_rms is not None:
            H = (H_raw.cpu().float() - st.h_mu) / st.h_rms
        else:
            H = H_raw.cpu().float()
        return H, Hr, C

    H_q, Hr_q, C_q = _prep_bridge_in(H_q_raw, c_q_raw, bridge_nq)
    H_n, Hr_n, C_n = _prep_bridge_in(H_n_raw, c_n_raw, bridge_qn)

    cues_qn = collect_bridge_proposals_clean(bridge_nq, xs_n, H_q, Hr_q, C_q, arbiter.n_depth)
    cues_nq = collect_bridge_proposals_clean(bridge_qn, xs_q, H_n, Hr_n, C_n, arbiter.n_depth)

    g_feat, l_feat = build_arbiter_features(
        H_q.to(dev_a), H_n.to(dev_a), C_q.to(dev_a), C_n.to(dev_a),
        cues_qn.to(dev_a), cues_nq.to(dev_a),
    )
    arb_out = arbiter(g_feat, l_feat, flip=flip)
    probs = arb_out["probs"][0].detach().cpu()            # [n_depth, 3]
    mult_qn = arb_out["mult_qn"][0].detach().cpu()        # [len(n_layers)]
    mult_nq = arb_out["mult_nq"][0].detach().cpu()        # [len(q_layers)]
    p_speak_q = float(torch.sigmoid(arb_out["speak_logit"][0]).detach().cpu())

    if not inject:
        return lg_q_solo, lg_n_solo, {
            "probs": [[round(float(x), 4) for x in row] for row in probs.tolist()],
            "mult_qn": [0.0] * len(bridge_nq.layers),
            "mult_nq": [0.0] * len(bridge_qn.layers),
            "p_speak_q": round(p_speak_q, 4),
            "gates_nq": {str(li): 0.0 for li in bridge_nq.layers},
            "gates_qn": {str(li): 0.0 for li in bridge_qn.layers},
            "slots_nq": {},
            "slots_qn": {},
        }

    def _run_mod_full_exact(stack, ids, B, H, Hr, C, mult_vec):
        dev = next(stack.lm.parameters()).device
        with _cuda_ctx(dev):
            t = torch.tensor([list(ids)], dtype=torch.long, device=dev)
            v = torch.ones_like(t, dtype=torch.bool)
            h, ctx = stack.start(t, v)
            layers = sorted(B.layers)
            l2j = {li: j for j, li in enumerate(layers)}
            mod = B.module
            st_lt = (
                mod.begin_pass(
                    H.to(dev),
                    conf=C.to(dev) if (B.use_conf and C is not None) else None,
                    h_donor_raw=Hr.to(dev) if (B.needs_raw and Hr is not None) else None,
                )
                if B.kind == "latent" else None
            )
            vs = mod.init_vertical_state(1, dev) if (B.kind == "router" and hasattr(mod, "init_vertical_state")) else None
            g_by_l: dict[str, float] = {}
            s_by_l: dict[str, list[float]] = {}
            for li in range(stack.n_blocks):
                h = stack.block(li, h, ctx)
                j = l2j.get(li)
                if j is not None:
                    x_cur = h[:, -1, :]
                    if B.kind == "latent":
                        # Capture exact slot weights via forward hooks on BOTH slot_head and slot_geom
                        # (matching LatentDecisionTransformer.step_layer and BridgeTelemetryCollector!).
                        cap_sh: list[torch.Tensor] = []
                        cap_sg: list[torch.Tensor] = []
                        def _hk_sh(_m, _inp, out):
                            cap_sh.append(out.detach())
                        def _hk_sg(_m, _inp, out):
                            cap_sg.append(out.detach())
                        hks = []
                        if hasattr(mod, "slot_head"):
                            hks.append(mod.slot_head.register_forward_hook(_hk_sh))
                        if hasattr(mod, "slot_geom"):
                            hks.append(mod.slot_geom.register_forward_hook(_hk_sg))
                        try:
                            xo, g_t = mod.step_layer(li, x_cur, st_lt)
                        finally:
                            for hk in hks:
                                hk.remove()
                        mj = float(mult_vec[j])
                        h = h.clone()
                        h[:, -1, :] = x_cur + mj * (xo - x_cur)
                        g_eff = mj * float(g_t[0, 0])
                        g_by_l[str(li)] = round(g_eff, 5)
                        if cap_sh and cap_sg and hasattr(mod, "slot_bias"):
                            ri = mod._layer_idx[li]
                            s_tot = (
                                mod.slot_bias[ri].to(cap_sh[0].device).float()
                                + cap_sg[0][0].squeeze(-1).float()
                                + cap_sh[0][0].float()
                            )
                            sw = F.softmax(s_tot, dim=-1)
                            s_by_l[str(li)] = [round(float(z), 4) for z in sw.tolist()]
                        elif cap_sh:
                            if hasattr(mod, "slot_bias"):
                                ri = mod._layer_idx[li]
                                sw = F.softmax(mod.slot_bias[ri].to(cap_sh[0].device).float() + cap_sh[0][0].float(), dim=-1)
                            else:
                                sw = F.softmax(cap_sh[0][0].float(), dim=-1)
                            s_by_l[str(li)] = [round(float(z), 4) for z in sw.tolist()]
                        else:
                            s_by_l[str(li)] = [round(1.0 / len(B.donor_layers), 4)] * len(B.donor_layers)
                    else:
                        W_l = B.W_eff[li].to(dev, dtype=torch.float32)
                        b_l = B.b_eff[li].to(dev, dtype=torch.float32)
                        preds = torch.einsum("mkd,kdo->mko", H.to(dev, dtype=torch.float32), W_l) + b_l.unsqueeze(0)
                        ex = C.to(dev, dtype=torch.float32) if (B.use_conf and C is not None) else None
                        if vs is not None:
                            xo, w, vs = mod.step_layer_stateful(li, x_cur, preds, extra_gate=ex, vstate=vs)
                        else:
                            xo, w = mod.step_layer(li, x_cur, preds, extra_gate=ex)
                        mj = float(mult_vec[j])
                        h = h.clone()
                        h[:, -1, :] = x_cur + mj * (xo - x_cur)
                        w0 = float(w[0, 0])
                        g_eff = mj * (1.0 - w0)
                        g_by_l[str(li)] = round(g_eff, 5)
                        sw = w[0, 1:].float()
                        sw = sw / sw.sum().clamp_min(1e-8)
                        s_by_l[str(li)] = [round(float(z), 4) for z in sw.tolist()]
            return stack.head(h[:, -1, :]).float()[0], g_by_l, s_by_l

    if pool is not None:
        fn2 = pool.submit(_run_mod_full_exact, stack_n, n_ids, bridge_nq, H_q, Hr_q, C_q, mult_qn)
        fq2 = pool.submit(_run_mod_full_exact, stack_q, q_ids, bridge_qn, H_n, Hr_n, C_n, mult_nq)
        lg_n, g_nq, s_nq = fn2.result()
        lg_q, g_qn, s_qn = fq2.result()
    else:
        lg_n, g_nq, s_nq = _run_mod_full_exact(stack_n, n_ids, bridge_nq, H_q, Hr_q, C_q, mult_qn)
        lg_q, g_qn, s_qn = _run_mod_full_exact(stack_q, q_ids, bridge_qn, H_n, Hr_n, C_n, mult_nq)
    return lg_q, lg_n, {
        "probs": [[round(float(x), 4) for x in row] for row in probs.tolist()],
        "mult_qn": [round(float(x), 4) for x in mult_qn.tolist()],
        "mult_nq": [round(float(x), 4) for x in mult_nq.tolist()],
        "p_speak_q": round(p_speak_q, 4),
        "gates_nq": g_nq,
        "gates_qn": g_qn,
        "slots_nq": s_nq,
        "slots_qn": s_qn,
    }
