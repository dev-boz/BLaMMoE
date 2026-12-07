"""Full 23-Stage (47-Layer) Coupled + Freeform Conductor LaM (`Coupled23FreeformLaM30B`).

Unifies ALL 23 Nemotron MoE injection layers and ALL 24 odd Qwen MoE injection layers (`47` active
injection layers!) grouped into the exact 9 disjoint routed-MoE depth bands of `ridges_moe_band.pt`:
  - Qwen3-30B 9 disjoint bands:   `(1, 7, 11, 17, 23, 29, 35, 41, 47)` (`24` odd injection layers)
  - Nemotron-30B 9 disjoint bands: `(1, 6, 13, 20, 27, 34, 40, 45, 51)` (`23` MoE injection layers)

ONE shared pure-geometric LaM (`20,071` trainable params, ZERO domain labels!) runs BOTH frozen 30B
models simultaneously inside ONE pass under ANY valid block execution schedule:
  - ``lockstep``:     Full 23-stage / 47-layer coupled lockstep (`Q0, N0, Q1, N1, ..., Q8, N8`)
  - ``carryover``:    Hybrid B — 1-pass lockstep + prev-token (`t-1`) deep bands filling future slots
  - ``staggered_q``:  Hybrid A (Q-leads) — `Q0..7 -> N0..6 -> Q8 -> N7..8` (deep `Q36..41` -> early `N`!)
  - ``staggered_n``:  Hybrid A (N-leads) — `N0..6 -> Q0..7 -> N7..8 -> Q8` (deep `N28..40` -> early `Q`!)
  - ``loopback``:     Hybrid C/D — Pass 1 lockstep, then upper-half (`5..8`) refinement with ALL 9 bands!
  - ``freeform``:     LaM Conductor policy dynamically chooses `STEP_Q` vs `STEP_N` at each macro-tick!

Strictly follows CLAUDE.md Rules 7 (exact UTF-8 byte boundary; `t-1` carryover strictly in past)
and 8 (routed-only MoE bands, Nemotron shared expert explicitly subtracted).
"""
from __future__ import annotations

import contextlib
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.pilot import coupled_lam_30b as cl, midprobe


def _cuda_ctx(dev: torch.device):
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()

Q_BAND_ENDS = (1, 7, 11, 17, 23, 29, 35, 41, 47)
N_BAND_ENDS = (1, 6, 13, 20, 27, 34, 40, 45, 51)
Q_INJ_LAYERS = tuple(range(1, 48, 2))
N_INJ_LAYERS = (1, 3, 6, 8, 10, 13, 15, 17, 20, 22, 24, 27, 29, 31, 34, 36, 38, 40, 43, 45, 47, 49, 51)


def band_ranges(band_ends: Sequence[int]) -> list[tuple[int, int]]:
    """Convert inclusive ``band_ends`` to ``[(start_li, end_li), ...]``."""
    out, prev = [], -1
    for e in band_ends:
        out.append((prev + 1, int(e)))
        prev = int(e)
    return out


def make_schedule(name: str, n_blocks: int = 9, *, gen: torch.Generator | None = None) -> list[str]:
    """Return a valid macro-block execution schedule of length ``2 * n_blocks`` containing
    ``n_blocks`` ``"q"`` steps and ``n_blocks`` ``"n"`` steps."""
    if name == "lockstep":
        out = []
        for _ in range(n_blocks):
            out.extend(["q", "n"])
        return out
    if name == "staggered_q":
        # Q runs through peak pre-vocab band (0..n-2), N runs through deep band (0..n-3), Q finishes, N finishes
        q_lead = max(1, n_blocks - 1)
        n_mid = max(1, n_blocks - 2)
        return ["q"] * q_lead + ["n"] * n_mid + ["q"] * (n_blocks - q_lead) + ["n"] * (n_blocks - n_mid)
    if name == "staggered_n":
        n_lead = max(1, n_blocks - 2)
        q_mid = max(1, n_blocks - 1)
        return ["n"] * n_lead + ["q"] * q_mid + ["n"] * (n_blocks - n_lead) + ["q"] * (n_blocks - q_mid)
    if name == "random":
        seq = ["q"] * n_blocks + ["n"] * n_blocks
        perm = torch.randperm(len(seq), generator=gen).tolist()
        return [seq[i] for i in perm]
    raise ValueError(f"Unknown schedule {name!r}")


class Coupled23FreeformLaM30B(nn.Module):
    """Unified 47-layer pure-geometric Coupled + Freeform Conductor LaM."""

    def __init__(
        self,
        d_q: int,
        d_n: int,
        q_band_ends: Sequence[int] = Q_BAND_ENDS,
        n_band_ends: Sequence[int] = N_BAND_ENDS,
        q_inj_layers: Sequence[int] = Q_INJ_LAYERS,
        n_inj_layers: Sequence[int] = N_INJ_LAYERS,
        *,
        d_lat: int = 64,
        dropout: float = 0.15,
        gate_bias_init: float = -3.0,
    ):
        super().__init__()
        self.d_q = int(d_q)
        self.d_n = int(d_n)
        self.q_band_ends = tuple(int(x) for x in q_band_ends)
        self.n_band_ends = tuple(int(x) for x in n_band_ends)
        assert len(self.q_band_ends) == len(self.n_band_ends)
        self.n_blocks = len(self.q_band_ends)
        self.q_ranges = band_ranges(self.q_band_ends)
        self.n_ranges = band_ranges(self.n_band_ends)
        self.q_inj_layers = tuple(sorted(int(x) for x in q_inj_layers))
        self.n_inj_layers = tuple(sorted(int(x) for x in n_inj_layers))
        self._q_idx = {li: i for i, li in enumerate(self.q_inj_layers)}
        self._n_idx = {li: i for i, li in enumerate(self.n_inj_layers)}
        self.d_lat = int(d_lat)

        # Frozen all-pairs WP4 disjoint-band ridge buffers (`ridges_moe_band.pt`)!
        K = self.n_blocks
        for li in self.n_inj_layers:
            self.register_buffer(f"W_qn_{li}", torch.zeros(K, d_q, d_n, dtype=torch.bfloat16))
            self.register_buffer(f"b_qn_{li}", torch.zeros(K, d_n, dtype=torch.float32))
            self.register_buffer(f"xrms_n_{li}", torch.tensor(1.0))
        for li in self.q_inj_layers:
            self.register_buffer(f"W_nq_{li}", torch.zeros(K, d_n, d_q, dtype=torch.bfloat16))
            self.register_buffer(f"b_nq_{li}", torch.zeros(K, d_q, dtype=torch.float32))
            self.register_buffer(f"xrms_q_{li}", torch.tensor(1.0))

        # Shared vertical latent controller (`z_lam`) updated at EVERY active MoE layer across BOTH models!
        self.z_init = nn.Parameter(torch.zeros(d_lat))
        self.gru = nn.GRUCell(5 + 1 + 2, d_lat)  # [gf_mix(5), g(1), side_onehot(2)]

        # Pure-geometric slot & gate MLPs (shared across both directions, ZERO 2048-dim overfitting!)
        self.slot_geom = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.gate_geom = nn.Sequential(nn.Linear(5, 32), nn.GELU(), nn.Dropout(dropout), nn.Linear(32, 1))
        self.slot_head_n = nn.Linear(d_lat, K, bias=False)
        self.slot_head_q = nn.Linear(d_lat, K, bias=False)
        self.gate_head_n = nn.Linear(d_lat, 1, bias=False)
        self.gate_head_q = nn.Linear(d_lat, 1, bias=False)

        self.slot_bias_n = nn.Parameter(torch.zeros(len(self.n_inj_layers), K))
        self.slot_bias_q = nn.Parameter(torch.zeros(len(self.q_inj_layers), K))
        self.gate_bias_n = nn.Parameter(torch.full((len(self.n_inj_layers),), float(gate_bias_init)))
        self.gate_bias_q = nn.Parameter(torch.full((len(self.q_inj_layers),), float(gate_bias_init)))
        self.prev_slot_bias = nn.Parameter(torch.tensor([-0.5, -0.5]))  # [n_side, q_side]

        # LaM Conductor Policy: chooses STEP_Q vs STEP_N at each macro-tick from live state!
        self.conductor_head = nn.Sequential(
            nn.LayerNorm(d_lat + 6),
            nn.Linear(d_lat + 6, 48),
            nn.GELU(),
            nn.Linear(48, 1),  # logit for STEP_Q (vs STEP_N)
        )

        for m in (self.slot_geom[-1], self.gate_geom[-1], self.conductor_head[-1]):
            nn.init.normal_(m.weight, std=0.01)
            nn.init.zeros_(m.bias)
        for m in (self.slot_head_n, self.slot_head_q, self.gate_head_n, self.gate_head_q):
            nn.init.normal_(m.weight, std=0.01)

    @torch.no_grad()
    def load_band_ridges(
        self,
        W_qn: dict[int, torch.Tensor],
        b_qn: dict[int, torch.Tensor],
        W_nq: dict[int, torch.Tensor],
        b_nq: dict[int, torch.Tensor],
        xrms_n: dict[int, float] | None = None,
        xrms_q: dict[int, float] | None = None,
        *,
        dev_n: torch.device | None = None,
        dev_q: torch.device | None = None,
    ) -> None:
        for li in self.n_inj_layers:
            wn = getattr(self, f"W_qn_{li}")
            bn = getattr(self, f"b_qn_{li}")
            wn.copy_(W_qn[li].to(torch.bfloat16))
            bn.copy_(b_qn[li].float())
            if dev_n is not None:
                self._buffers[f"W_qn_{li}"] = wn.to(dev_n)
                self._buffers[f"b_qn_{li}"] = bn.to(dev_n)
            if xrms_n and li in xrms_n:
                getattr(self, f"xrms_n_{li}").fill_(max(1e-5, float(xrms_n[li])))
        for li in self.q_inj_layers:
            wq = getattr(self, f"W_nq_{li}")
            bq = getattr(self, f"b_nq_{li}")
            wq.copy_(W_nq[li].to(torch.bfloat16))
            bq.copy_(b_nq[li].float())
            if dev_q is not None:
                self._buffers[f"W_nq_{li}"] = wq.to(dev_q)
                self._buffers[f"b_nq_{li}"] = bq.to(dev_q)
            if xrms_q and li in xrms_q:
                getattr(self, f"xrms_q_{li}").fill_(max(1e-5, float(xrms_q[li])))

    def _inject_layer(
        self,
        side: str,               # "n" (Nemotron receiving Q) or "q" (Qwen receiving N)
        li: int,
        x: torch.Tensor,         # [M, D_r]
        partner_live: list[torch.Tensor | None],
        partner_prev: list[torch.Tensor | None] | None,
        z_lam: torch.Tensor,     # [M, d_lat]
    ) -> tuple[torch.Tensor, torch.Tensor, float, list[float]]:
        """Inject available partner bands into ``x`` at layer ``li`` and update ``z_lam``."""
        dev_r = x.device
        dev_m = z_lam.device
        M = x.shape[0]
        K = self.n_blocks

        # Collect available partner bands: live slots take priority; prev-token slots fill future slots if enabled!
        avail_idx: list[int] = []
        avail_tensors: list[torch.Tensor] = []
        avail_is_prev: list[float] = []
        for s in range(K):
            if partner_live[s] is not None:
                avail_idx.append(s)
                avail_tensors.append(partner_live[s])
                avail_is_prev.append(0.0)
            elif partner_prev is not None and partner_prev[s] is not None:
                avail_idx.append(s)
                avail_tensors.append(partner_prev[s])
                avail_is_prev.append(1.0)

        if not avail_idx:
            return x, z_lam, 0.0, [0.0] * K

        if side == "n":
            ri = self._n_idx[li]
            Wl = getattr(self, f"W_qn_{li}")[avail_idx].to(dev_r)       # [A, D_d, D_r]
            bl = getattr(self, f"b_qn_{li}")[avail_idx].to(dev_r)       # [A, D_r]
            xrms = float(getattr(self, f"xrms_n_{li}"))
            s_bias = self.slot_bias_n[ri, avail_idx]
            s_head = self.slot_head_n(z_lam)[:, avail_idx]
            g_bias = self.gate_bias_n[ri]
            g_head = self.gate_head_n(z_lam)
            p_bias = self.prev_slot_bias[0]
            side_vec = torch.tensor([1.0, 0.0], device=dev_m).expand(M, 2)
        else:
            ri = self._q_idx[li]
            Wl = getattr(self, f"W_nq_{li}")[avail_idx].to(dev_r)
            bl = getattr(self, f"b_nq_{li}")[avail_idx].to(dev_r)
            xrms = float(getattr(self, f"xrms_q_{li}"))
            s_bias = self.slot_bias_q[ri, avail_idx]
            s_head = self.slot_head_q(z_lam)[:, avail_idx]
            g_bias = self.gate_bias_q[ri]
            g_head = self.gate_head_q(z_lam)
            p_bias = self.prev_slot_bias[1]
            side_vec = torch.tensor([0.0, 1.0], device=dev_m).expand(M, 2)

        h_avail = torch.stack([t.to(dev_r, Wl.dtype) for t in avail_tensors], dim=1)  # [M, A, D_d]
        preds = (torch.einsum("mad,ado->mao", h_avail, Wl).float() + bl.unsqueeze(0).float())  # [M, A, D_r]

        xf = x.float()
        x_norm = xf.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        p_norm = preds.norm(dim=-1).clamp_min(1e-6)
        cos = F.cosine_similarity(xf.unsqueeze(1), preds, dim=-1)
        log_nr = torch.log(p_norm / x_norm)
        rel_d = (preds - xf.unsqueeze(1)).norm(dim=-1) / x_norm
        log_x = torch.log(x_norm / max(1e-6, xrms)).expand_as(cos)
        is_p = torch.tensor(avail_is_prev, dtype=torch.float32, device=dev_r).unsqueeze(0).expand(M, -1)
        gf = torch.stack([cos, log_nr, rel_d, log_x, is_p], dim=-1).to(dev_m)  # [M, A, 5]

        scores = s_bias.unsqueeze(0) + self.slot_geom(gf).squeeze(-1) + s_head + p_bias * is_p.to(dev_m)
        a = F.softmax(scores, dim=-1)  # [M, A]
        p_mix = (a.to(dev_r).unsqueeze(-1) * preds).sum(dim=1)  # [M, D_r]
        gf_mix = (a.unsqueeze(-1) * gf).sum(dim=1)             # [M, 5]
        g = torch.sigmoid(g_bias + self.gate_geom(gf_mix) + g_head)  # [M, 1]

        x_out = x + (g.to(dev_r) * (p_mix - xf)).to(x.dtype)
        gru_in = torch.cat([gf_mix, g, side_vec], dim=-1)
        z_next = self.gru(gru_in, z_lam)

        full_sw = [0.0] * K
        a_mean = a.mean(dim=0).detach().cpu().tolist()
        for idx_s, val in zip(avail_idx, a_mean):
            full_sw[idx_s] = round(float(val), 4)
        return x_out, z_next, float(g.mean().detach()), full_sw

    def conductor_step(
        self,
        z_lam: torch.Tensor,
        ptr_q: int,
        ptr_n: int,
        bands_q: list[torch.Tensor | None],
        bands_n: list[torch.Tensor | None],
        *,
        sample: bool = False,
        gen: torch.Generator | None = None,
    ) -> tuple[str, torch.Tensor]:
        """Decide next macro-block (`"q"` or `"n"`) from live batch-averaged latent state ``z_lam``
        and return ``(choice, log_prob_scalar)`` (zero log_prob when one side is already finished)."""
        dev_m = z_lam.device
        if ptr_q >= self.n_blocks:
            return "n", torch.zeros((), device=dev_m)
        if ptr_n >= self.n_blocks:
            return "q", torch.zeros((), device=dev_m)

        q_last_rms = (
            float(bands_q[ptr_q - 1].detach().float().pow(2).mean().clamp_min(1e-8).sqrt().log()) if ptr_q > 0 else 0.0
        )
        n_last_rms = (
            float(bands_n[ptr_n - 1].detach().float().pow(2).mean().clamp_min(1e-8).sqrt().log()) if ptr_n > 0 else 0.0
        )
        ctx = torch.tensor(
            [ptr_q / self.n_blocks, ptr_n / self.n_blocks, (ptr_q - ptr_n) / self.n_blocks,
             q_last_rms, n_last_rms, 1.0 if (ptr_q > 0 and ptr_n > 0) else 0.0],
            dtype=torch.float32, device=dev_m,
        )
        feat = torch.cat([z_lam.mean(dim=0), ctx], dim=-1)  # [d_lat + 6]
        logit_q = self.conductor_head(feat).squeeze(-1)
        p_q = torch.sigmoid(logit_q).clamp(1e-4, 1.0 - 1e-4)
        if sample:
            u = float(torch.rand((), generator=gen))
            choose_q = u < float(p_q.detach())
        else:
            choose_q = float(p_q.detach()) >= 0.5
        lp = torch.log(p_q) if choose_q else torch.log(1.0 - p_q)
        return ("q" if choose_q else "n"), lp

    def _run_macro_block(
        self,
        side: str,
        block_idx: int,
        stack: Any,
        h_cur: torch.Tensor,       # [M, D]
        past: dict[int, dict],
        wi: torch.Tensor,
        pi: torch.Tensor,
        partner_live: list[torch.Tensor | None],
        partner_prev: list[torch.Tensor | None] | None,
        z_lam: torch.Tensor,
        *,
        use_checkpoint: bool = False,
        inject: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[int, float], dict[int, list[float]]]:
        """Run one disjoint macro-block (e.g. `Q2..7` or `N7..13`), capturing its routed-only
        MoE band sum AND injecting available partner bands at every active MoE layer inside!"""
        dev = next(stack.lm.parameters()).device
        s_li, e_li = self.q_ranges[block_idx] if side == "q" else self.n_ranges[block_idx]
        inj_set = self._q_idx if side == "q" else self._n_idx
        h_3d = h_cur.unsqueeze(0)
        band_sum = torch.zeros_like(h_cur, dtype=torch.float32)
        g_map: dict[int, float] = {}
        sw_map: dict[int, list[float]] = {}
        need_block_grad = torch.is_grad_enabled() and self.gate_bias_n.requires_grad

        with _cuda_ctx(dev), (contextlib.nullcontext() if need_block_grad else torch.no_grad()):
            for li in range(s_li, e_li + 1):
                if use_checkpoint and need_block_grad:
                    def _fn(h_in, _li=li, _dev=dev):
                        with _cuda_ctx(_dev):
                            hn, ro = cl.step_block_1tok_with_routed(stack, _li, h_in, past.get(_li), wi, pi)
                            if ro is None:
                                return hn, hn.new_zeros(hn.shape[1], hn.shape[2])
                            return hn, ro
                    h_3d, ro_out = torch.utils.checkpoint.checkpoint(_fn, h_3d, use_reentrant=False)
                    band_sum = band_sum + ro_out.float()
                else:
                    h_3d, ro_out = cl.step_block_1tok_with_routed(stack, li, h_3d, past.get(li), wi, pi)
                    if ro_out is not None:
                        band_sum = band_sum + ro_out.float()

                if inject and li in inj_set:
                    x_new, z_lam, g_val, sw_val = self._inject_layer(
                        side, li, h_3d[0], partner_live, partner_prev, z_lam
                    )
                    h_3d = x_new.unsqueeze(0)
                    g_map[li] = g_val
                    sw_map[li] = sw_val

        return h_3d[0], band_sum, z_lam, g_map, sw_map

    def forward_coupled23(
        self,
        stack_q: Any,
        stack_n: Any,
        h_q_embed: torch.Tensor,      # [M, D_q] embedding outputs before block 0
        past_q: dict[int, dict],
        wi_q: torch.Tensor,
        pi_q: torch.Tensor,
        h_n_embed: torch.Tensor,      # [M, D_n] embedding outputs before block 0
        past_n: dict[int, dict],
        wi_n: torch.Tensor,
        pi_n: torch.Tensor,
        *,
        schedule: Sequence[str] | str = "lockstep",
        prev_bands_q: list[torch.Tensor | None] | None = None,
        prev_bands_n: list[torch.Tensor | None] | None = None,
        perm: torch.Tensor | None = None,
        loopback_from: int | None = None,
        adaptive_ent_thresh: float | None = None,
        conductor_sample: bool = False,
        gen: torch.Generator | None = None,
        use_checkpoint: bool = False,
        inject: bool = True,
    ) -> dict[str, Any]:
        """Run BOTH frozen 30B models simultaneously under ANY schedule (`lockstep`, `staggered_q`,
        `staggered_n`, `random`, `freeform`, or explicit list), with optional prev-token deep
        carryover (Hybrid B) and optional upper-half Pass-2 loopback (Hybrids C/D)!"""
        M = h_n_embed.shape[0]
        dev_m = self.z_init.device
        z_lam = self.z_init.unsqueeze(0).expand(M, -1).contiguous()

        h_q = h_q_embed
        h_n = h_n_embed
        bands_q: list[torch.Tensor | None] = [None] * self.n_blocks
        bands_n: list[torch.Tensor | None] = [None] * self.n_blocks
        saved_hq_mid: torch.Tensor | None = None
        saved_hn_mid: torch.Tensor | None = None
        g_q_all: dict[int, float] = {}
        g_n_all: dict[int, float] = {}
        sw_q_all: dict[int, list[float]] = {}
        sw_n_all: dict[int, list[float]] = {}

        ptr_q = ptr_n = 0
        sched_trace: list[str] = []
        log_probs: list[torch.Tensor] = []

        fixed_seq = None
        if isinstance(schedule, str):
            if schedule != "freeform":
                fixed_seq = make_schedule(schedule, self.n_blocks, gen=gen)
        else:
            fixed_seq = list(schedule)

        for tick in range(2 * self.n_blocks):
            if fixed_seq is not None:
                step_side = fixed_seq[tick]
            else:
                step_side, lp = self.conductor_step(
                    z_lam, ptr_q, ptr_n, bands_q, bands_n, sample=conductor_sample, gen=gen
                )
                log_probs.append(lp)
            sched_trace.append(step_side)

            if step_side == "q":
                if loopback_from is not None and ptr_q == loopback_from:
                    saved_hq_mid = h_q.detach()
                partner_live = [
                    (b[perm] if (b is not None and perm is not None) else b) for b in bands_n
                ]
                partner_prev = (
                    [(b[perm] if (b is not None and perm is not None) else b) for b in prev_bands_n]
                    if prev_bands_n is not None else None
                )
                h_q, b_out, z_lam, gm, swm = self._run_macro_block(
                    "q", ptr_q, stack_q, h_q, past_q, wi_q, pi_q,
                    partner_live, partner_prev, z_lam, use_checkpoint=use_checkpoint, inject=inject,
                )
                bands_q[ptr_q] = b_out
                g_q_all.update(gm)
                sw_q_all.update(swm)
                ptr_q += 1
            else:
                if loopback_from is not None and ptr_n == loopback_from:
                    saved_hn_mid = h_n.detach()
                partner_live = [
                    (b[perm] if (b is not None and perm is not None) else b) for b in bands_q
                ]
                partner_prev = (
                    [(b[perm] if (b is not None and perm is not None) else b) for b in prev_bands_q]
                    if prev_bands_q is not None else None
                )
                h_n, b_out, z_lam, gm, swm = self._run_macro_block(
                    "n", ptr_n, stack_n, h_n, past_n, wi_n, pi_n,
                    partner_live, partner_prev, z_lam, use_checkpoint=use_checkpoint, inject=inject,
                )
                bands_n[ptr_n] = b_out
                g_n_all.update(gm)
                sw_n_all.update(swm)
                ptr_n += 1

        # Optional Hybrid C / Hybrid D upper-half Pass-2 Loopback refinement with ALL 9 Pass-1 bands unlocked!
        did_loopback = False
        if loopback_from is not None and saved_hq_mid is not None and saved_hn_mid is not None:
            trigger = True
            if adaptive_ent_thresh is not None:
                with torch.no_grad():
                    with _cuda_ctx(next(stack_q.lm.parameters()).device):
                        lq1 = stack_q.head(h_q).float()
                    with _cuda_ctx(next(stack_n.lm.parameters()).device):
                        ln1 = stack_n.head(h_n).float()
                    hq_ent = -(F.softmax(lq1, -1) * F.log_softmax(lq1, -1)).sum(-1).mean().item() / 0.69314718
                    hn_ent = -(F.softmax(ln1, -1) * F.log_softmax(ln1, -1)).sum(-1).mean().item() / 0.69314718
                    trigger = max(hq_ent, hn_ent) >= adaptive_ent_thresh
            if trigger:
                did_loopback = True
                h_q2, h_n2 = saved_hq_mid, saved_hn_mid
                full_q = [(b[perm] if (b is not None and perm is not None) else b) for b in bands_q]
                full_n = [(b[perm] if (b is not None and perm is not None) else b) for b in bands_n]
                for bi in range(loopback_from, self.n_blocks):
                    h_q2, bq2, z_lam, gq2, swq2 = self._run_macro_block(
                        "q", bi, stack_q, h_q2, past_q, wi_q, pi_q,
                        full_n, None, z_lam, use_checkpoint=use_checkpoint, inject=inject,
                    )
                    h_n2, bn2, z_lam, gn2, swn2 = self._run_macro_block(
                        "n", bi, stack_n, h_n2, past_n, wi_n, pi_n,
                        full_q, None, z_lam, use_checkpoint=use_checkpoint, inject=inject,
                    )
                    full_q[bi] = bq2[perm] if perm is not None else bq2
                    full_n[bi] = bn2[perm] if perm is not None else bn2
                    g_q_all.update(gq2); sw_q_all.update(swq2)
                    g_n_all.update(gn2); sw_n_all.update(swn2)
                h_q, h_n = h_q2, h_n2

        return {
            "hf_q": h_q,
            "hf_n": h_n,
            "bands_q": bands_q,
            "bands_n": bands_n,
            "gates_qn": g_n_all,
            "gates_nq": g_q_all,
            "slots_qn": sw_n_all,
            "slots_nq": sw_q_all,
            "schedule": sched_trace,
            "conductor_log_prob": torch.stack(log_probs).sum() if log_probs else torch.zeros((), device=dev_m),
            "did_loopback": did_loopback,
        }


@torch.no_grad()
def coupled23_live_step_logits(
    stack_q: Any,
    stack_n: Any,
    q_ids: Sequence[int],
    n_ids: Sequence[int],
    lam: Coupled23FreeformLaM30B,
    *,
    schedule: str = "lockstep",
    prev_bands_q: list[torch.Tensor | None] | None = None,
    prev_bands_n: list[torch.Tensor | None] | None = None,
    loopback_from: int | None = None,
    adaptive_ent_thresh: float | None = None,
    inject: bool = True,
    pool: Any = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Live single-token 47-layer coupled / freeform inference for ``DualModelChatEngine``.
    Exact float64 solo parity when ``inject=False``!"""
    dev_q = next(stack_q.lm.parameters()).device
    dev_n = next(stack_n.lm.parameters()).device

    def _prep_past_and_embed(stack, ids, dev):
        with _cuda_ctx(dev):
            _, past, _, wi, pi = midprobe._clean_pass_with_past(stack, [list(ids)], [[len(ids) - 1]], [], 0, 0)
            t_last = torch.tensor([[ids[-1]]], dtype=torch.long, device=dev)
            h_emb = stack.base.embed_tokens(t_last)[0] if hasattr(stack.base, "embed_tokens") else stack.base.embeddings(t_last)[0]
        return h_emb, past, wi, pi

    if pool is not None:
        fq = pool.submit(_prep_past_and_embed, stack_q, q_ids, dev_q)
        fn = pool.submit(_prep_past_and_embed, stack_n, n_ids, dev_n)
        hq0, pq, wiq, piq = fq.result()
        hn0, pn, win, pin = fn.result()
    else:
        hq0, pq, wiq, piq = _prep_past_and_embed(stack_q, q_ids, dev_q)
        hn0, pn, win, pin = _prep_past_and_embed(stack_n, n_ids, dev_n)

    res = lam.forward_coupled23(
        stack_q, stack_n, hq0, pq, wiq, piq, hn0, pn, win, pin,
        schedule=schedule, prev_bands_q=prev_bands_q, prev_bands_n=prev_bands_n,
        loopback_from=loopback_from, adaptive_ent_thresh=adaptive_ent_thresh,
        use_checkpoint=False, inject=inject,
    )
    with _cuda_ctx(dev_q):
        lg_q = stack_q.head(res["hf_q"]).float()[0]
    with _cuda_ctx(dev_n):
        lg_n = stack_n.head(res["hf_n"]).float()[0]
    # Naming convention adapter: `forward_coupled23` names `gates_qn` by transfer direction (Q->N into
    # Nemotron's 23 layers) and `gates_nq` (N->Q into Qwen's 24 layers), whereas chat telemetry (`engine.py`)
    # uses receiver-first checkpoint keys (`gates_nq` = Q->N bridge into Nemotron, `gates_qn` = N->Q into Qwen).
    return lg_q, lg_n, {
        "gates_nq": {str(k): round(v, 5) for k, v in res["gates_qn"].items()},
        "gates_qn": {str(k): round(v, 5) for k, v in res["gates_nq"].items()},
        "slots_nq": {str(k): v for k, v in res["slots_qn"].items()},
        "slots_qn": {str(k): v for k, v in res["slots_nq"].items()},
        "schedule": res["schedule"],
        "did_loopback": res["did_loopback"],
        "bands_q": [b.detach().cpu() if b is not None else None for b in res["bands_q"]],
        "bands_n": [b.detach().cpu() if b is not None else None for b in res["bands_n"]],
    }
