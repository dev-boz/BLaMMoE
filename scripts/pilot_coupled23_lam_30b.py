"""Train & Evaluate Full 23-Stage (47-Layer) Coupled + Hybrids A/B/C/D + Freeform Conductor LaM.

Uses the exact precomputed 9-band disjoint WP4 ridges (`ridges_moe_band.pt`) for ALL 23 Nemotron
MoE layers and ALL 24 odd Qwen MoE layers (47 active injection layers!), training ONE unified
pure-geometric `Coupled23FreeformLaM30B` (`20,071` trainable params, ZERO domain labels!):
  - Phase 1: Trains the 47-layer continuous LaM across random valid interleavings (lockstep,
             Q-leads, N-leads, random zig-zags) + optional `t-1` carryover + wrong-partner safety.
  - Phase 2: Trains `conductor_head` (LaM-in-charge ping-pong scheduler) via exact group-baseline
             REINFORCE on dense continuous NLL reward `-(L_N + L_Q)`.

Evaluates ALL 10 arms apples-to-apples on untouched 5-domain `sealed_v2` (750 docs, 4,500 N / 4,203 Q):
  - `Solo`, `Coupled23_Lockstep`, `Coupled23_Carryover_B`, `Coupled23_Staggered_Q`,
    `Coupled23_Staggered_N`, `Coupled23_Loopback_C`, `Coupled23_Adaptive_D`,
    `Coupled23_Freeform_Conductor`, `Coupled23_RandomSchedule`, `Coupled23_WrongPartner`.

Usage (dual CMP 170HX GPUs: Qwen on GPU 0, Nemotron on GPU 1):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_coupled23_lam_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 1 --out-dir results/coupled23_lam_30b
"""
from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import coupled23_lam_30b as c23, midprobe, multidomain as md, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_coupled_lam_30b import _build_aligned_window_records
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)


@torch.no_grad()
def _clean_c23_one_side(
    stack: HFStack,
    rows: list[list[int]],
    pos_lists: list[list[int]],
    pad: int,
    band_ends: tuple[int, ...],
    inj_layers: tuple[int, ...],
) -> dict:
    """Single clean pass capturing:
      - `h_embed`: `[M, D]` input embeddings at selected positions (for `start_layer=0`!)
      - `past`: KV/Mamba2 past for ALL blocks `0..n_blocks-1`
      - `prev_bands`: `list[Tensor [M, D]]` of length `len(band_ends)` strictly at `pos - 1` (Rule-7 causal!)
      - `solo_lg`: `[M, V]` solo logits
      - `x_norms`: `{li: float}` mean residual norm at each `inj_layers` (for `xrms` calibration)
    """
    dev = next(stack.lm.parameters()).device
    with c23._cuda_ctx(dev):
        wi_l, pi_l = [], []
        for b, ps in enumerate(pos_lists):
            for p in ps:
                wi_l.append(b)
                pi_l.append(int(p))
        wi_t = torch.tensor(wi_l, dtype=torch.long, device=dev)
        pi_t = torch.tensor(pi_l, dtype=torch.long, device=dev)
        has_prev = pi_t > 0
        pi_prev = (pi_t - 1).clamp_min(0)

        # Capture strictly causal prev-token (`t - 1`) routed-only MoE bands DURING `_clean_pass_with_past`
        # (ONE single 30B pass instead of two!)
        last_moe: dict[int, torch.Tensor] = {}
        hooks = []
        for li, moe in stack.moe.items():
            def _mk(layer_i, moe_mod):
                def _hk(_m, inp, out):
                    ro = out[wi_t, pi_prev]
                    if moe_mod.shared is not None:
                        ro = ro - moe_mod.shared(inp[0][wi_t, pi_prev])
                    last_moe[layer_i] = ro.detach().float() * has_prev.float().unsqueeze(-1)
                return _hk
            hooks.append(moe.register_forward_hook(_mk(li, moe)))

        try:
            xc, past, bf, wi, pi = midprobe._clean_pass_with_past(
                stack, rows, pos_lists, sorted(inj_layers), 0, pad
            )
        finally:
            for hk in hooks:
                hk.remove()

        M = len(wi)
        band = torch.zeros((M, stack.d_model), dtype=torch.float32, device=dev)
        b_set = set(band_ends)
        prev_caps: dict[int, torch.Tensor] = {}
        for li in range(stack.n_blocks):
            if li in last_moe:
                band = band + last_moe.pop(li)
            if li in b_set:
                prev_caps[li] = band.clone()
                band = torch.zeros_like(band)

        last_ids = torch.tensor([rows[b][p] for b, p in zip(wi_l, pi_l)], dtype=torch.long, device=dev)
        emb_mod = stack.base.embed_tokens if hasattr(stack.base, "embed_tokens") else stack.base.embeddings
        h_embed = emb_mod(last_ids).detach()
        x_norms = {li: float(xc[li].float().norm(dim=-1).mean().clamp_min(1e-5)) for li in inj_layers}
        prev_bands = [prev_caps[e].detach() for e in band_ends]
        solo_lg = stack.head(bf).float().detach()
    return {
        "h_embed": h_embed,
        "past": past,
        "wi": wi,
        "pi": pi,
        "prev_bands": prev_bands,
        "solo_lg": solo_lg,
        "x_norms": x_norms,
    }


@torch.no_grad()
def _clean_c23_batch(
    stack_q: HFStack,
    stack_n: HFStack,
    recs: list[dict],
    pad_q: int,
    pad_n: int,
    pool: ThreadPoolExecutor | None = None,
) -> dict:
    dev_q = next(stack_q.lm.parameters()).device
    dev_n = next(stack_n.lm.parameters()).device
    n_rows = [r["n_ids"] for r in recs]
    n_pos = [r["n_pos"] for r in recs]
    q_rows, q_pos = [], []
    n_tgts, q_tgts, doms, srcs = [], [], [], []
    for r in recs:
        for t in r["n_tgts"]:
            n_tgts.append(t)
            doms.append(r["domain"])
            srcs.append(r["source"])
        for qp, qt in zip(r["q_prefs"], r["q_tgts"]):
            q_rows.append(qp)
            q_pos.append([len(qp) - 1])
            q_tgts.append(qt)

    if pool is not None:
        fq = pool.submit(_clean_c23_one_side, stack_q, q_rows, q_pos, pad_q, c23.Q_BAND_ENDS, c23.Q_INJ_LAYERS)
        fn = pool.submit(_clean_c23_one_side, stack_n, n_rows, n_pos, pad_n, c23.N_BAND_ENDS, c23.N_INJ_LAYERS)
        pq, pn = fq.result(), fn.result()
    else:
        pq = _clean_c23_one_side(stack_q, q_rows, q_pos, pad_q, c23.Q_BAND_ENDS, c23.Q_INJ_LAYERS)
        pn = _clean_c23_one_side(stack_n, n_rows, n_pos, pad_n, c23.N_BAND_ENDS, c23.N_INJ_LAYERS)

    return {
        "pq": pq,
        "pn": pn,
        "n_tgts": torch.tensor(n_tgts, dtype=torch.long, device=dev_n),
        "q_tgts": torch.tensor(q_tgts, dtype=torch.long, device=dev_q),
        "domains": doms,
        "source_ids": srcs,
    }


@torch.no_grad()
def _eval_c23_all_arms(
    stack_q: HFStack,
    stack_n: HFStack,
    lam: c23.Coupled23FreeformLaM30B,
    recs: list[dict],
    pad_q: int,
    pad_n: int,
    *,
    batch_windows: int = 8,
    pool: ThreadPoolExecutor | None = None,
    seed: int = 123,
) -> dict:
    lam.eval()
    arm_names = [
        "Solo",
        "Coupled23_Lockstep",
        "Coupled23_Carryover_B",
        "Coupled23_Staggered_Q",
        "Coupled23_Staggered_N",
        "Coupled23_Loopback_C",
        "Coupled23_Adaptive_D",
        "Coupled23_Freeform_Conductor",
        "Coupled23_RandomSchedule",
        "Coupled23_WrongPartner",
    ]
    nats_n = {k: [] for k in arm_names}
    nats_q = {k: [] for k in arm_names}
    q_valid_l, doms_all, srcs_all = [], [], []
    adaptive_triggers = 0
    adaptive_total = 0
    conductor_traces_by_dom: dict[str, list[str]] = {d: [] for d in md.DOMAINS_5}
    gate_acc_qn: dict[int, float] = {}
    gate_acc_nq: dict[int, float] = {}
    n_b = 0
    gen = torch.Generator().manual_seed(seed)

    for i0 in range(0, len(recs), batch_windows):
        sub = recs[i0 : i0 + batch_windows]
        pack = _clean_c23_batch(stack_q, stack_n, sub, pad_q, pad_n, pool=pool)
        pq, pn = pack["pq"], pack["pn"]
        n_tgts, q_tgts = pack["n_tgts"], pack["q_tgts"]
        M = len(n_tgts)
        qv = (q_tgts.cpu() != -100)
        q_valid_l.append(qv)
        doms_all.extend(pack["domains"])
        srcs_all.extend(pack["source_ids"])

        nats_n["Solo"].append(F.cross_entropy(pn["solo_lg"], n_tgts, reduction="none").cpu())
        nats_q["Solo"].append(F.cross_entropy(pq["solo_lg"], q_tgts, ignore_index=-100, reduction="none").cpu())

        perm = torch.roll(torch.arange(M), shifts=max(1, M // 2))
        arm_specs = [
            ("Coupled23_Lockstep", dict(schedule="lockstep")),
            ("Coupled23_Carryover_B", dict(schedule="lockstep", prev_bands_q=pq["prev_bands"], prev_bands_n=pn["prev_bands"])),
            ("Coupled23_Staggered_Q", dict(schedule="staggered_q")),
            ("Coupled23_Staggered_N", dict(schedule="staggered_n")),
            ("Coupled23_Loopback_C", dict(schedule="lockstep", loopback_from=5)),
            ("Coupled23_Adaptive_D", dict(schedule="lockstep", loopback_from=5, adaptive_ent_thresh=2.0)),
            ("Coupled23_Freeform_Conductor", dict(schedule="freeform", prev_bands_q=pq["prev_bands"], prev_bands_n=pn["prev_bands"])),
            ("Coupled23_RandomSchedule", dict(schedule="random", gen=gen)),
            ("Coupled23_WrongPartner", dict(schedule="lockstep", perm=perm)),
        ]
        for aname, kw in arm_specs:
            res = lam.forward_coupled23(
                stack_q, stack_n, pq["h_embed"], pq["past"], pq["wi"], pq["pi"],
                pn["h_embed"], pn["past"], pn["wi"], pn["pi"],
                use_checkpoint=False, **kw,
            )
            lg_q = stack_q.head(res["hf_q"]).float()
            lg_n = stack_n.head(res["hf_n"]).float()
            nats_n[aname].append(F.cross_entropy(lg_n, n_tgts, reduction="none").cpu())
            nats_q[aname].append(F.cross_entropy(lg_q, q_tgts, ignore_index=-100, reduction="none").cpu())
            if aname == "Coupled23_Adaptive_D":
                adaptive_total += 1
                adaptive_triggers += int(res["did_loopback"])
            elif aname == "Coupled23_Lockstep":
                for li, gv in res["gates_qn"].items():
                    gate_acc_qn[li] = gate_acc_qn.get(li, 0.0) + gv
                for li, gv in res["gates_nq"].items():
                    gate_acc_nq[li] = gate_acc_nq.get(li, 0.0) + gv
            elif aname == "Coupled23_Freeform_Conductor":
                tr_str = "".join(s.upper() for s in res["schedule"])
                dom0 = sub[0]["domain"]
                if len(conductor_traces_by_dom[dom0]) < 5:
                    conductor_traces_by_dom[dom0].append(tr_str)
        n_b += 1

    return {
        "nats_n": {k: torch.cat(v, 0) for k, v in nats_n.items()},
        "nats_q": {k: torch.cat(v, 0) for k, v in nats_q.items()},
        "q_valid": torch.cat(q_valid_l, 0),
        "domains": doms_all,
        "source_ids": srcs_all,
        "adaptive_trigger_rate": round(adaptive_triggers / max(1, adaptive_total), 4),
        "conductor_traces": conductor_traces_by_dom,
        "lockstep_mean_gates_qn": {str(k): round(v / max(1, n_b), 4) for k, v in sorted(gate_acc_qn.items())},
        "lockstep_mean_gates_nq": {str(k): round(v / max(1, n_b), 4) for k, v in sorted(gate_acc_nq.items())},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & Eval Coupled23FreeformLaM30B (23-Stage + Hybrids A/B/C/D + Conductor)")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/coupled23_lam_30b")
    ap.add_argument("--gpu-q", type=int, default=0)
    ap.add_argument("--gpu-n", type=int, default=1)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--conductor-steps", type=int, default=60)
    ap.add_argument("--conductor-group", type=int, default=4)
    ap.add_argument("--batch-windows", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-every", type=int, default=60)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--d-lat", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev_q = torch.device(f"cuda:{args.gpu_q}" if torch.cuda.is_available() else "cpu")
    dev_n = torch.device(f"cuda:{args.gpu_n}" if torch.cuda.is_available() else "cpu")

    md_nq = Path(cfg.out_dir) / "multidomain_v2_nq"
    md_qn = Path(cfg.out_dir) / "multidomain_v2_qn"
    plan = json.loads((md_nq / "plan.json").read_text())
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_q, pad_n = pad_id(tok_q), pad_id(tok_n)
    train_jl = Path(cfg.train_dir) / "train.jsonl"
    train_texts = [json.loads(line)["text"] for line in train_jl.open()]
    vr_n = load_views(views_path(train_jl, "n"))

    fit_recs = _build_aligned_window_records(plan["splits"]["fit"], vr_n, train_texts, tok_q)
    val_recs = _build_aligned_window_records(plan["splits"]["val"], vr_n, train_texts, tok_q)
    seal_recs = _build_aligned_window_records(plan["splits"]["sealed_test"], vr_n, train_texts, tok_q)

    print(f"[coupled23] Loading BOTH frozen 30B models (Qwen3 -> {dev_q}, Nemotron -> {dev_n})...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev_q).eval()
    stack_q = HFStack(lm_q)
    lm_n = load_quantized(cfg.models["n"], dev_n).eval()
    stack_n = HFStack(lm_n)
    pool = ThreadPoolExecutor(2) if (dev_q != dev_n and dev_q.type == "cuda") else None

    print("[coupled23] Loading precomputed 9-band disjoint WP4 ridges (`ridges_moe_band.pt`)...", flush=True)
    r_nq = torch.load(md_nq / "ridges_moe_band.pt", map_location="cpu", weights_only=False)
    r_qn = torch.load(md_qn / "ridges_moe_band.pt", map_location="cpu", weights_only=False)

    # Calibrate xrms strictly on 20 domain-balanced fit windows
    cal_sub = []
    for d in md.DOMAINS_5:
        cal_sub.extend([r for r in fit_recs if r["domain"] == d][:4])
    cal_pack = _clean_c23_batch(stack_q, stack_n, cal_sub, pad_q, pad_n, pool=pool)

    torch.manual_seed(args.seed)
    lam = c23.Coupled23FreeformLaM30B(stack_q.d_model, stack_n.d_model, d_lat=args.d_lat).to(dev_n)
    lam.load_band_ridges(
        r_nq["W_eff"], r_nq["b_eff"], r_qn["W_eff"], r_qn["b_eff"],
        xrms_n=cal_pack["pn"]["x_norms"], xrms_q=cal_pack["pq"]["x_norms"],
        dev_n=dev_n, dev_q=dev_q,
    )
    del r_nq, r_qn, cal_pack
    n_par = sum(p.numel() for p in lam.parameters() if p.requires_grad)
    print(f"[coupled23] Coupled23FreeformLaM30B trainable params = {n_par:,} (47 active MoE layers, ZERO domain labels!)", flush=True)

    # =========================================================================
    # PHASE 1: Train 47-layer continuous LaM across ALL valid interleavings!
    # =========================================================================
    val_sub = []
    for d in md.DOMAINS_5:
        val_sub.extend([r for r in val_recs if r["domain"] == d][:16])
    cont_params = [p for n, p in lam.named_parameters() if p.requires_grad and not n.startswith("conductor_head")]
    opt = torch.optim.AdamW(cont_params, lr=args.lr, weight_decay=0.05)
    best_val = 1e9
    best_step = 0

    def _light_sd(mod):
        return {k: v.detach().cpu().clone() for k, v in mod.state_dict().items() if not (k.startswith("W_") or k.startswith("b_"))}

    best_sd = _light_sd(lam)

    win_by_dom = {d: [i for i, r in enumerate(fit_recs) if r["domain"] == d] for d in md.DOMAINS_5}
    gen = torch.Generator().manual_seed(args.seed + 3030)
    sched_cycle = ("lockstep", "staggered_q", "staggered_n", "random")

    for step in range(1, args.steps + 1):
        b_recs = []
        for j in range(args.batch_windows):
            d = md.DOMAINS_5[(step * args.batch_windows + j) % len(md.DOMAINS_5)]
            pl = win_by_dom[d]
            b_recs.append(fit_recs[pl[int(torch.randint(0, len(pl), (1,), generator=gen))]])
        pack = _clean_c23_batch(stack_q, stack_n, b_recs, pad_q, pad_n, pool=pool)
        pq, pn = pack["pq"], pack["pn"]
        M = len(pack["n_tgts"])
        use_wr = float(torch.rand(1, generator=gen)) < args.p_wrong
        perm = torch.roll(torch.arange(M), shifts=max(1, M // 2)) if use_wr else None
        use_carry = (step % 2 == 0)
        sched = sched_cycle[step % len(sched_cycle)]

        prog = (step - 1) / max(1, args.steps)
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr
        lam.train()
        opt.zero_grad(set_to_none=True)
        res = lam.forward_coupled23(
            stack_q, stack_n, pq["h_embed"], pq["past"], pq["wi"], pq["pi"],
            pn["h_embed"], pn["past"], pn["wi"], pn["pi"],
            schedule=sched,
            prev_bands_q=pq["prev_bands"] if use_carry else None,
            prev_bands_n=pn["prev_bands"] if use_carry else None,
            perm=perm, gen=gen, use_checkpoint=True,
        )
        lg_q = stack_q.head(res["hf_q"]).float()
        lg_n = stack_n.head(res["hf_n"]).float()
        loss_n = F.cross_entropy(lg_n, pack["n_tgts"])
        qv = pack["q_tgts"] != -100
        loss_q = F.cross_entropy(lg_q[qv], pack["q_tgts"][qv]) if bool(qv.any()) else lg_q.sum() * 0.0
        (loss_n + loss_q.to(dev_n)).backward()
        torch.nn.utils.clip_grad_norm_(cont_params, 1.0)
        opt.step()

        if step % args.val_every == 0 or step == args.steps:
            lam.eval()
            with torch.no_grad():
                vn_s, vq_s, vn_l, vq_l, vn_sq, vq_sq = [], [], [], [], [], []
                for i0 in range(0, len(val_sub), 8):
                    vp = _clean_c23_batch(stack_q, stack_n, val_sub[i0 : i0 + 8], pad_q, pad_n, pool=pool)
                    vpq, vpn = vp["pq"], vp["pn"]
                    vqv = vp["q_tgts"] != -100
                    vn_s.append(F.cross_entropy(vpn["solo_lg"], vp["n_tgts"], reduction="none").cpu())
                    vq_s.append(F.cross_entropy(vpq["solo_lg"][vqv], vp["q_tgts"][vqv], reduction="none").cpu())
                    rl = lam.forward_coupled23(
                        stack_q, stack_n, vpq["h_embed"], vpq["past"], vpq["wi"], vpq["pi"],
                        vpn["h_embed"], vpn["past"], vpn["wi"], vpn["pi"],
                        schedule="lockstep", prev_bands_q=vpq["prev_bands"], prev_bands_n=vpn["prev_bands"],
                    )
                    rsq = lam.forward_coupled23(
                        stack_q, stack_n, vpq["h_embed"], vpq["past"], vpq["wi"], vpq["pi"],
                        vpn["h_embed"], vpn["past"], vpn["wi"], vpn["pi"],
                        schedule="staggered_q",
                    )
                    vn_l.append(F.cross_entropy(stack_n.head(rl["hf_n"]).float(), vp["n_tgts"], reduction="none").cpu())
                    vq_l.append(F.cross_entropy(stack_q.head(rl["hf_q"]).float()[vqv], vp["q_tgts"][vqv], reduction="none").cpu())
                    vn_sq.append(F.cross_entropy(stack_n.head(rsq["hf_n"]).float(), vp["n_tgts"], reduction="none").cpu())
                    vq_sq.append(F.cross_entropy(stack_q.head(rsq["hf_q"]).float()[vqv], vp["q_tgts"][vqv], reduction="none").cpu())
                bs_n, bs_q = float(torch.cat(vn_s).mean()), float(torch.cat(vq_s).mean())
                ml_n, ml_q = float(torch.cat(vn_l).mean()), float(torch.cat(vq_l).mean())
                mq_n, mq_q = float(torch.cat(vn_sq).mean()), float(torch.cat(vq_sq).mean())
                score = 0.5 * ((ml_n + ml_q) + (mq_n + mq_q))
                if score < best_val:
                    best_val = score
                    best_step = step
                    best_sd = _light_sd(lam)
                print(
                    f"  [Phase 1] step {step:3d}/{args.steps} ({time.time()-t0:.0f}s) | "
                    f"lockstep+carry: dN={ml_n-bs_n:+.5f} dQ={ml_q-bs_q:+.5f} | "
                    f"stag_Q: dN={mq_n-bs_n:+.5f} dQ={mq_q-bs_q:+.5f}",
                    flush=True,
                )

    lam.load_state_dict({k: v.to(dev_n) for k, v in best_sd.items()}, strict=False)

    # =========================================================================
    # PHASE 2: Train ConductorHead (LaM-in-Charge Ping-Pong) via dense NLL REINFORCE!
    # =========================================================================
    print(f"\n[coupled23] --- Phase 2: Training LaM ConductorHead ({args.conductor_steps} steps, K={args.conductor_group}, dense -(L_N+L_Q) reward) ---", flush=True)
    for n, p in lam.named_parameters():
        p.requires_grad_(n.startswith("conductor_head"))
    opt_c = torch.optim.AdamW(lam.conductor_head.parameters(), lr=3e-3, weight_decay=0.01)

    @torch.no_grad()
    def _eval_conductor_val() -> tuple[float, str]:
        lam.eval()
        vn, vq = [], []
        sample_tr = ""
        for i0 in range(0, len(val_sub), 8):
            vp = _clean_c23_batch(stack_q, stack_n, val_sub[i0 : i0 + 8], pad_q, pad_n, pool=pool)
            vpq, vpn = vp["pq"], vp["pn"]
            vqv = vp["q_tgts"] != -100
            rf = lam.forward_coupled23(
                stack_q, stack_n, vpq["h_embed"], vpq["past"], vpq["wi"], vpq["pi"],
                vpn["h_embed"], vpn["past"], vpn["wi"], vpn["pi"],
                schedule="freeform", prev_bands_q=vpq["prev_bands"], prev_bands_n=vpn["prev_bands"],
            )
            vn.append(F.cross_entropy(stack_n.head(rf["hf_n"]).float(), vp["n_tgts"], reduction="none").cpu())
            vq.append(F.cross_entropy(stack_q.head(rf["hf_q"]).float()[vqv], vp["q_tgts"][vqv], reduction="none").cpu())
            if not sample_tr:
                sample_tr = "".join(s.upper() for s in rf["schedule"])
        return float(torch.cat(vn).mean() + torch.cat(vq).mean()), sample_tr

    best_c_val, tr0 = _eval_conductor_val()
    best_c_sd = {k: v.detach().cpu().clone() for k, v in lam.conductor_head.state_dict().items()}
    print(f"  [Phase 2 Conductor] step   0/{args.conductor_steps} ({time.time()-t0:.0f}s) | val_sum={best_c_val:.5f} trace={tr0}", flush=True)

    for cstep in range(1, args.conductor_steps + 1):
        # Sample single-domain batch so the Conductor can observe coherent domain-specific optimal order
        # (NOTE: ZERO domain label is ever fed into ConductorHead — it sees ONLY live `z_lam` & norms!)
        d = md.DOMAINS_5[cstep % len(md.DOMAINS_5)]
        pl = win_by_dom[d]
        b_recs = [fit_recs[pl[int(torch.randint(0, len(pl), (1,), generator=gen))]] for _ in range(max(2, args.batch_windows // 2))]
        pack = _clean_c23_batch(stack_q, stack_n, b_recs, pad_q, pad_n, pool=pool)
        pq, pn = pack["pq"], pack["pn"]
        qv = pack["q_tgts"] != -100

        rewards, lps = [], []
        lam.eval()
        lam.conductor_head.train()
        opt_c.zero_grad(set_to_none=True)
        for _ in range(args.conductor_group):
            res = lam.forward_coupled23(
                stack_q, stack_n, pq["h_embed"], pq["past"], pq["wi"], pq["pi"],
                pn["h_embed"], pn["past"], pn["wi"], pn["pi"],
                schedule="freeform", prev_bands_q=pq["prev_bands"], prev_bands_n=pn["prev_bands"],
                conductor_sample=True, gen=gen, use_checkpoint=False,
            )
            with torch.no_grad():
                ln = float(F.cross_entropy(stack_n.head(res["hf_n"]).float(), pack["n_tgts"]))
                lq = float(F.cross_entropy(stack_q.head(res["hf_q"]).float()[qv], pack["q_tgts"][qv])) if bool(qv.any()) else 0.0
                rewards.append(-(ln + lq))
            lps.append(res["conductor_log_prob"])

        rt = torch.tensor(rewards, dtype=torch.float32, device=dev_n)
        adv = (rt - rt.mean()) / (rt.std().clamp_min(1e-5))
        pg_loss = -(adv * torch.stack(lps)).mean()
        if pg_loss.requires_grad:
            pg_loss.backward()
            torch.nn.utils.clip_grad_norm_(lam.conductor_head.parameters(), 1.0)
            opt_c.step()

        if cstep % 20 == 0 or cstep == args.conductor_steps:
            cv, trc = _eval_conductor_val()
            if cv < best_c_val:
                best_c_val = cv
                best_c_sd = {k: v.detach().cpu().clone() for k, v in lam.conductor_head.state_dict().items()}
            print(f"  [Phase 2 Conductor] step {cstep:3d}/{args.conductor_steps} ({time.time()-t0:.0f}s) | mean_R={float(rt.mean()):+.4f} std_R={float(rt.std()):.5f} val_sum={cv:.5f} trace={trc}", flush=True)

    lam.conductor_head.load_state_dict({k: v.to(dev_n) for k, v in best_c_sd.items()})
    lam.eval()

    # Save lightweight checkpoint IMMEDIATELY before untouched sealed_v2!
    light_sd = _light_sd(lam)
    torch.save({
        "d_q": stack_q.d_model,
        "d_n": stack_n.d_model,
        "d_lat": args.d_lat,
        "q_band_ends": c23.Q_BAND_ENDS,
        "n_band_ends": c23.N_BAND_ENDS,
        "q_inj_layers": c23.Q_INJ_LAYERS,
        "n_inj_layers": c23.N_INJ_LAYERS,
        "best_phase1_step": best_step,
        "light_sd": light_sd,
    }, out_dir / "coupled23_lam_30b_ckpt.pt")
    print(f"\n[coupled23] Saved checkpoint {out_dir / 'coupled23_lam_30b_ckpt.pt'} (best_phase1_step={best_step})", flush=True)

    print("\n[coupled23] === EVALUATING ALL 10 ARMS ON UNTOUCHED 5-DOMAIN `sealed_v2` (750 docs, 4,500 tokens) ===", flush=True)
    ev = _eval_c23_all_arms(stack_q, stack_n, lam, seal_recs, pad_q, pad_n, batch_windows=8, pool=pool)
    if pool is not None:
        pool.shutdown(wait=True)

    qv = ev["q_valid"]
    doms_n, srcs_n = ev["domains"], ev["source_ids"]
    doms_q = [d for d, ok in zip(doms_n, qv.tolist()) if ok]
    srcs_q = [s for s, ok in zip(srcs_n, qv.tolist()) if ok]

    def _boot_all(a: torch.Tensor, b: torch.Tensor, doms: list[str], srcs: list[str]) -> dict:
        out = {"pooled": probe.seed_doc_bootstrap(a.unsqueeze(0), b.unsqueeze(0), srcs)}
        for d in md.DOMAINS_5:
            ix = [i for i, dm in enumerate(doms) if dm == d]
            out[d] = probe.seed_doc_bootstrap(a[ix].unsqueeze(0), b[ix].unsqueeze(0), [srcs[i] for i in ix])
        return out

    joint = {k: 0.5 * (ev["nats_n"][k][qv] + ev["nats_q"][k][qv]) for k in ev["nats_n"]}
    contrasts = {}
    for arm in (
        "Coupled23_Lockstep",
        "Coupled23_Carryover_B",
        "Coupled23_Staggered_Q",
        "Coupled23_Staggered_N",
        "Coupled23_Loopback_C",
        "Coupled23_Adaptive_D",
        "Coupled23_Freeform_Conductor",
        "Coupled23_RandomSchedule",
    ):
        contrasts[f"Joint_{arm}_vs_Solo"] = _boot_all(joint[arm], joint["Solo"], doms_q, srcs_q)
        contrasts[f"N_{arm}_vs_Solo"] = _boot_all(ev["nats_n"][arm], ev["nats_n"]["Solo"], doms_n, srcs_n)
        contrasts[f"Q_{arm}_vs_Solo"] = _boot_all(ev["nats_q"][arm][qv], ev["nats_q"]["Solo"][qv], doms_q, srcs_q)
    contrasts["Joint_Lockstep_vs_WrongPartner"] = _boot_all(joint["Coupled23_Lockstep"], joint["Coupled23_WrongPartner"], doms_q, srcs_q)
    contrasts["N_Lockstep_vs_WrongPartner"] = _boot_all(ev["nats_n"]["Coupled23_Lockstep"], ev["nats_n"]["Coupled23_WrongPartner"], doms_n, srcs_n)
    contrasts["Q_Lockstep_vs_WrongPartner"] = _boot_all(ev["nats_q"]["Coupled23_Lockstep"][qv], ev["nats_q"]["Coupled23_WrongPartner"][qv], doms_q, srcs_q)
    contrasts["Joint_WrongPartner_vs_Solo"] = _boot_all(joint["Coupled23_WrongPartner"], joint["Solo"], doms_q, srcs_q)
    contrasts["Joint_Freeform_vs_Lockstep"] = _boot_all(joint["Coupled23_Freeform_Conductor"], joint["Coupled23_Lockstep"], doms_q, srcs_q)
    contrasts["Joint_Freeform_vs_Random"] = _boot_all(joint["Coupled23_Freeform_Conductor"], joint["Coupled23_RandomSchedule"], doms_q, srcs_q)

    for cname, cd in contrasts.items():
        if cname.startswith("Joint_") or cname.startswith("N_Coupled23_Staggered_Q") or cname.startswith("N_Coupled23_Lockstep") or cname.startswith("Q_Coupled23_Staggered_N"):
            p = cd["pooled"]
            tag = "*" if p["hi"] < 0 else (" (worse*)" if p["lo"] > 0 else "")
            ds = " ".join(f"{d}={cd[d]['diff']:+.5f}" for d in ("zh", "maths", "code", "de", "en"))
            print(f"  {cname:38s} | pooled={p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]{tag} | {ds}", flush=True)
    print(f"  Adaptive_D loopback trigger rate = {ev['adaptive_trigger_rate']*100:.1f}%", flush=True)
    print(f"  Freeform Conductor sample traces = {ev['conductor_traces']}", flush=True)

    summary = {
        "args": vars(args),
        "trainable_params": n_par,
        "best_phase1_step": best_step,
        "elapsed_s": round(time.time() - t0, 1),
        "adaptive_trigger_rate": ev["adaptive_trigger_rate"],
        "conductor_traces": ev["conductor_traces"],
        "lockstep_mean_gates_qn": ev["lockstep_mean_gates_qn"],
        "lockstep_mean_gates_nq": ev["lockstep_mean_gates_nq"],
        "contrasts": contrasts,
    }
    (out_dir / "coupled23_lam_30b_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[coupled23] Saved {out_dir / 'coupled23_lam_30b_summary.json'} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
