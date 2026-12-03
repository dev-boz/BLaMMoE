"""Train & Evaluate `ArbiterBiLaM30B` on 30B↔30B 5-Domain Natural Text (`sealed_v2`).

Wraps two frozen full-depth 47-layer bidirectional bridges (`Q -> N` 23L `L_geom` + `N -> Q` 24L
`vgru_vertical` / `M_geom`) with a learned Meta-Arbiter LaM (`~69k` params, ZERO domain labels!)
that decides at every depth layer (or once per token) whether flow goes `Q -> N`, `N -> Q`, or `OFF`.

Evaluates 7 arms on full untouched 5-domain `sealed_v2` (750 docs, 4,500 N / 4,203 Q tokens):
  - `Solo`, `AlwaysOn_Bi` (1.0/1.0), `Uniform_50_50` (0.5/0.5)
  - `Arbiter_PerLayer`, `Arbiter_PerToken`
  - `Arbiter_PerLayer_Flipped` (`p_qn <-> p_nq` directionality proof!)
  - `Arbiter_PerLayer_WrongPartner` (wrong-donor safety check!)

Usage (dual CMP 170HX GPUs: Qwen on GPU 0, Nemotron on GPU 1):
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_arbiter_lam_30b.py configs/pilot_qn.yaml --gpu-q 0 --gpu-n 1 --out-dir results/arbiter_lam_30b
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

from blammoe.chat.engine import load_bridge_side
from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import arbiter_lam_30b as arb, midprobe, multidomain as md, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_coupled_lam_30b import _build_aligned_window_records
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)


def _prep_bridge_inputs(H_raw: torch.Tensor, c_raw: torch.Tensor, B) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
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


def _conf_from_logits(lg: torch.Tensor) -> torch.Tensor:
    """Exact 3-dim causal confidence ``[M, 3]`` = ``[entropy_bits, max_prob, top1_minus_top2]``."""
    p = F.softmax(lg.float(), dim=-1)
    log_p = F.log_softmax(lg.float(), dim=-1)
    ent = -(p * log_p).sum(dim=-1) / LN2
    top2 = p.topk(2, dim=-1).values
    return torch.stack([ent, top2[:, 0], top2[:, 0] - top2[:, 1]], dim=-1)


@torch.no_grad()
def _clean_pass_one_side(
    stack: HFStack,
    rows: list[list[int]],
    pos_lists: list[list[int]],
    pad: int,
    donor_layers: list[int],
    donor_family: str,
    recv_layers: list[int],
) -> dict:
    """Single clean pass capturing:
      - `x_start`: clean residual right after layer `min(recv_layers) - 1` (shape `[M, D]`)
      - `past`: KV/Mamba2 past for `min(recv_layers) .. n_blocks - 1`
      - `x_clean`: `{li: [M, D]}` at all `recv_layers`
      - `H_raw`: `[M, K, D]` routed-only donor stack (`moe_cum` / `moe_band`)
      - `c_raw`: `[M, 3]` causal confidence
      - `solo_hf`: `[M, D]` final residual before LM head
    """
    dev = next(stack.lm.parameters()).device
    start_l = min(recv_layers)
    capture_set = set(recv_layers) | ({start_l - 1} if start_l > 0 else set())
    d_layers = list(donor_layers)
    d_set = set(d_layers)

    with arb._cuda_ctx(dev):
        wi_l, pi_l = [], []
        for b, ps in enumerate(pos_lists):
            for p in ps:
                wi_l.append(b)
                pi_l.append(int(p))
        wi_t = torch.tensor(wi_l, dtype=torch.long, device=dev)
        pi_t = torch.tensor(pi_l, dtype=torch.long, device=dev)

        # Capture routed-only donor features (`H_raw`) DURING `_clean_pass_with_past` (ONE single 30B pass!)
        last_moe: dict[int, torch.Tensor] = {}
        hooks = []
        for li, moe in stack.moe.items():
            def _mk(layer_i, moe_mod):
                def _hk(_m, inp, out):
                    ro = out[wi_t, pi_t]
                    if moe_mod.shared is not None:
                        ro = ro - moe_mod.shared(inp[0][wi_t, pi_t])
                    last_moe[layer_i] = ro.detach().float()
                return _hk
            hooks.append(moe.register_forward_hook(_mk(li, moe)))

        try:
            xc, past, bf, wi, pi = midprobe._clean_pass_with_past(
                stack, rows, pos_lists, sorted(capture_set), start_l, pad
            )
        finally:
            for hk in hooks:
                hk.remove()

        M = len(wi)
        cum = torch.zeros((M, stack.d_model), dtype=torch.float32, device=dev)
        band = torch.zeros((M, stack.d_model), dtype=torch.float32, device=dev)
        h_caps: dict[int, torch.Tensor] = {}
        for li in range(stack.n_blocks):
            if li in last_moe:
                ro = last_moe.pop(li)
                cum = cum + ro
                band = band + ro
            if li in d_set:
                if donor_family == "moe_cum":
                    h_caps[li] = cum.clone()
                elif donor_family == "moe_band":
                    h_caps[li] = band.clone()
                    band = torch.zeros_like(band)
                else:
                    raise ValueError(f"Unsupported donor_family {donor_family!r}")

        H_raw = torch.stack([h_caps[li] for li in d_layers], dim=1)  # [M, K, D]
        solo_lg = stack.head(bf).float()
        c_raw = _conf_from_logits(solo_lg)
        if start_l > 0:
            x_start = xc[start_l - 1]
        else:
            last_ids = torch.tensor([rows[b][p] for b, p in zip(wi_l, pi_l)], dtype=torch.long, device=dev)
            emb_mod = stack.base.embed_tokens if hasattr(stack.base, "embed_tokens") else stack.base.embeddings
            x_start = emb_mod(last_ids)
    return {
        "start_l": start_l,
        "x_start": x_start.detach(),
        "past": past,
        "wi": wi,
        "pi": pi,
        "x_clean": {li: xc[li].detach() for li in recv_layers},
        "H_raw": H_raw.detach(),
        "c_raw": c_raw.detach(),
        "solo_lg": solo_lg.detach(),
    }


@torch.no_grad()
def _clean_arbiter_batch(
    stack_q: HFStack,
    stack_n: HFStack,
    bridge_nq,
    bridge_qn,
    recs: list[dict],
    pad_q: int,
    pad_n: int,
    n_depth: int,
    pool: ThreadPoolExecutor | None = None,
) -> dict:
    """Clean parallel pass on Qwen (GPU 0) and Nemotron (GPU 1) for a batch of aligned windows."""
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
        fq = pool.submit(
            _clean_pass_one_side, stack_q, q_rows, q_pos, pad_q,
            bridge_nq.donor_layers, bridge_nq.family, bridge_qn.layers,
        )
        fn = pool.submit(
            _clean_pass_one_side, stack_n, n_rows, n_pos, pad_n,
            bridge_qn.donor_layers, bridge_qn.family, bridge_nq.layers,
        )
        pq = fq.result()
        pn = fn.result()
    else:
        pq = _clean_pass_one_side(
            stack_q, q_rows, q_pos, pad_q,
            bridge_nq.donor_layers, bridge_nq.family, bridge_qn.layers,
        )
        pn = _clean_pass_one_side(
            stack_n, n_rows, n_pos, pad_n,
            bridge_qn.donor_layers, bridge_qn.family, bridge_nq.layers,
        )

    H_q, Hr_q, C_q = _prep_bridge_inputs(pq["H_raw"], pq["c_raw"], bridge_nq)
    H_n, Hr_n, C_n = _prep_bridge_inputs(pn["H_raw"], pn["c_raw"], bridge_qn)

    cues_qn = arb.collect_bridge_proposals_clean(bridge_nq, pn["x_clean"], H_q, Hr_q, C_q, n_depth)
    cues_nq = arb.collect_bridge_proposals_clean(bridge_qn, pq["x_clean"], H_n, Hr_n, C_n, n_depth)

    return {
        "pq": pq,
        "pn": pn,
        "H_q": H_q, "Hr_q": Hr_q, "C_q": C_q,
        "H_n": H_n, "Hr_n": Hr_n, "C_n": C_n,
        "cues_qn": cues_qn, "cues_nq": cues_nq,
        "n_tgts": torch.tensor(n_tgts, dtype=torch.long, device=dev_n),
        "q_tgts": torch.tensor(q_tgts, dtype=torch.long, device=dev_q),
        "domains": doms,
        "source_ids": srcs,
    }


def _apply_wrong_partner(pack: dict, bridge_nq, bridge_qn, n_depth: int, perm: torch.Tensor) -> dict:
    """Rebuild donor features and bridge proposals with permuted partner positions (wrong-partner control)."""
    H_q_w, Hr_q_w, C_q_w = pack["H_q"][perm], pack["Hr_q"][perm], pack["C_q"][perm]
    H_n_w, Hr_n_w, C_n_w = pack["H_n"][perm], pack["Hr_n"][perm], pack["C_n"][perm]
    with torch.no_grad():
        cues_qn_w = arb.collect_bridge_proposals_clean(bridge_nq, pack["pn"]["x_clean"], H_q_w, Hr_q_w, C_q_w, n_depth)
        cues_nq_w = arb.collect_bridge_proposals_clean(bridge_qn, pack["pq"]["x_clean"], H_n_w, Hr_n_w, C_n_w, n_depth)
    return {
        **pack,
        "H_q": H_q_w, "Hr_q": Hr_q_w, "C_q": C_q_w,
        "H_n": H_n_w, "Hr_n": Hr_n_w, "C_n": C_n_w,
        "cues_qn": cues_qn_w, "cues_nq": cues_nq_w,
    }


def _forward_both_with_mults(
    stack_q: HFStack,
    stack_n: HFStack,
    bridge_nq,
    bridge_qn,
    pack: dict,
    mult_qn: torch.Tensor,
    mult_nq: torch.Tensor,
    *,
    use_checkpoint: bool = False,
    pool: ThreadPoolExecutor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run modulated Nemotron (`mult_qn`) and modulated Qwen (`mult_nq`) and return `(lg_q, lg_n)`."""
    pq, pn = pack["pq"], pack["pn"]
    dev_q = next(stack_q.lm.parameters()).device
    dev_n = next(stack_n.lm.parameters()).device

    def _run_n():
        with arb._cuda_ctx(dev_n):
            hf_n, _ = arb.run_modulated_receiver_1tok(
                stack_n, bridge_nq, pn["x_start"], pn["past"], pn["wi"], pn["pi"],
                pack["H_q"], pack["Hr_q"], pack["C_q"], mult_qn,
                start_layer=pn["start_l"], use_checkpoint=use_checkpoint,
            )
            return stack_n.head(hf_n).float()

    def _run_q():
        with arb._cuda_ctx(dev_q):
            hf_q, _ = arb.run_modulated_receiver_1tok(
                stack_q, bridge_qn, pq["x_start"], pq["past"], pq["wi"], pq["pi"],
                pack["H_n"], pack["Hr_n"], pack["C_n"], mult_nq,
                start_layer=pq["start_l"], use_checkpoint=use_checkpoint,
            )
            return stack_q.head(hf_q).float()

    if pool is not None and not use_checkpoint and not torch.is_grad_enabled():
        fn = pool.submit(_run_n)
        fq = pool.submit(_run_q)
        return fq.result(), fn.result()
    lg_n = _run_n()
    lg_q = _run_q()
    return lg_q, lg_n


@torch.no_grad()
def _eval_all_arms(
    stack_q: HFStack,
    stack_n: HFStack,
    bridge_nq,
    bridge_qn,
    arb_layer: arb.ArbiterBiLaM30B,
    arb_token: arb.ArbiterBiLaM30B,
    recs: list[dict],
    pad_q: int,
    pad_n: int,
    n_depth: int,
    *,
    batch_windows: int = 8,
    pool: ThreadPoolExecutor | None = None,
) -> dict:
    """Evaluate ALL 7 arms sharing ONE clean pass per batch (zero redundant clean passes!)."""
    arb_layer.eval()
    arb_token.eval()
    dev_a = next(arb_layer.parameters()).device
    n_nl = len(bridge_nq.layers)
    n_ql = len(bridge_qn.layers)

    arm_names = [
        "Solo",
        "AlwaysOn_Bi",
        "Uniform_50_50",
        "Arbiter_PerLayer",
        "Arbiter_PerToken",
        "Arbiter_PerLayer_Flipped",
        "Arbiter_PerLayer_WrongPartner",
    ]
    nats_n = {k: [] for k in arm_names}
    nats_q = {k: [] for k in arm_names}
    q_valid_l, doms_all, srcs_all = [], [], []
    probs_layer_all, probs_token_all, probs_wr_all = [], [], []
    speak_acc_num, speak_acc_den = 0, 0
    speak_nats_arb, speak_nats_ent = [], []

    for i0 in range(0, len(recs), batch_windows):
        sub = recs[i0 : i0 + batch_windows]
        pack = _clean_arbiter_batch(stack_q, stack_n, bridge_nq, bridge_qn, sub, pad_q, pad_n, n_depth, pool=pool)
        M = len(pack["n_tgts"])
        q_tgts = pack["q_tgts"]
        n_tgts = pack["n_tgts"]
        qv = (q_tgts.cpu() != -100)
        q_valid_l.append(qv)
        doms_all.extend(pack["domains"])
        srcs_all.extend(pack["source_ids"])

        # Solo
        nn_solo = F.cross_entropy(pack["pn"]["solo_lg"], n_tgts, reduction="none").cpu()
        nq_solo = F.cross_entropy(pack["pq"]["solo_lg"], q_tgts, ignore_index=-100, reduction="none").cpu()
        nats_n["Solo"].append(nn_solo)
        nats_q["Solo"].append(nq_solo)

        # Arbiter features (clean + wrong-partner)
        gf, lf = arb.build_arbiter_features(
            pack["H_q"].to(dev_a), pack["H_n"].to(dev_a), pack["C_q"].to(dev_a), pack["C_n"].to(dev_a),
            pack["cues_qn"].to(dev_a), pack["cues_nq"].to(dev_a),
        )
        out_l = arb_layer(gf, lf, flip=False)
        out_t = arb_token(gf, lf, flip=False)
        out_f = arb_layer(gf, lf, flip=True)
        probs_layer_all.append(out_l["probs"].cpu())
        probs_token_all.append(out_t["probs"].cpu())

        perm = torch.roll(torch.arange(M), shifts=max(1, M // 2))
        pack_wr = _apply_wrong_partner(pack, bridge_nq, bridge_qn, n_depth, perm)
        gf_w, lf_w = arb.build_arbiter_features(
            pack_wr["H_q"].to(dev_a), pack_wr["H_n"].to(dev_a), pack_wr["C_q"].to(dev_a), pack_wr["C_n"].to(dev_a),
            pack_wr["cues_qn"].to(dev_a), pack_wr["cues_nq"].to(dev_a),
        )
        out_w = arb_layer(gf_w, lf_w, flip=False)
        probs_wr_all.append(out_w["probs"].cpu())

        ones_n = torch.ones((M, n_nl), device=dev_a)
        ones_q = torch.ones((M, n_ql), device=dev_a)
        configs = [
            ("AlwaysOn_Bi", pack, ones_n, ones_q),
            ("Uniform_50_50", pack, 0.5 * ones_n, 0.5 * ones_q),
            ("Arbiter_PerLayer", pack, out_l["mult_qn"], out_l["mult_nq"]),
            ("Arbiter_PerToken", pack, out_t["mult_qn"], out_t["mult_nq"]),
            ("Arbiter_PerLayer_Flipped", pack, out_f["mult_qn"], out_f["mult_nq"]),
            ("Arbiter_PerLayer_WrongPartner", pack_wr, out_w["mult_qn"], out_w["mult_nq"]),
        ]
        for name, pk, mqn, mnq in configs:
            lg_q, lg_n = _forward_both_with_mults(
                stack_q, stack_n, bridge_nq, bridge_qn, pk, mqn, mnq, use_checkpoint=False, pool=pool
            )
            nn_a = F.cross_entropy(lg_n, n_tgts, reduction="none").cpu()
            nq_a = F.cross_entropy(lg_q, q_tgts, ignore_index=-100, reduction="none").cpu()
            nats_n[name].append(nn_a)
            nats_q[name].append(nq_a)
            if name == "Arbiter_PerLayer":
                # Compare learned speaker head vs raw entropy heuristic on exact-boundary tokens!
                choose_q_arb = (out_l["speak_logit"].cpu() > 0.0)
                ent_q = pack["pq"]["c_raw"][:, 0].cpu()
                ent_n = pack["pn"]["c_raw"][:, 0].cpu()
                choose_q_ent = ent_q < ent_n
                true_q_better = nq_a < nn_a
                speak_acc_num += int((choose_q_arb[qv] == true_q_better[qv]).sum())
                speak_acc_den += int(qv.sum())
                speak_nats_arb.append(torch.where(choose_q_arb, nq_a, nn_a)[qv])
                speak_nats_ent.append(torch.where(choose_q_ent, nq_a, nn_a)[qv])

    return {
        "nats_n": {k: torch.cat(v, 0) for k, v in nats_n.items()},
        "nats_q": {k: torch.cat(v, 0) for k, v in nats_q.items()},
        "q_valid": torch.cat(q_valid_l, 0),
        "domains": doms_all,
        "source_ids": srcs_all,
        "probs_layer": torch.cat(probs_layer_all, 0),
        "probs_token": torch.cat(probs_token_all, 0),
        "probs_wr": torch.cat(probs_wr_all, 0),
        "speaker_acc": round(speak_acc_num / max(1, speak_acc_den), 4),
        "speaker_arb_bpt": round(float(torch.cat(speak_nats_arb, 0).mean()) / LN2, 5),
        "speaker_ent_bpt": round(float(torch.cat(speak_nats_ent, 0).mean()) / LN2, 5),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Train & Eval ArbiterBiLaM30B (Per-Layer / Per-Token Direction Switchboard)")
    ap.add_argument("config")
    ap.add_argument("--out-dir", default="results/arbiter_lam_30b")
    ap.add_argument("--gpu-q", type=int, default=0)
    ap.add_argument("--gpu-n", type=int, default=1)
    ap.add_argument("--arm-nq", default="L_geom")
    ap.add_argument("--ckpt-file-nq", default="latent_dt_scale_geom3s_ckpt.pt")
    ap.add_argument("--arm-qn", default="M_geom")
    ap.add_argument("--ckpt-file-qn", default="latent_dt_scale_geom_qn_ckpt.pt")
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch-windows", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--val-every", type=int, default=60)
    ap.add_argument("--p-wrong", type=float, default=0.15)
    ap.add_argument("--n-depth", type=int, default=24)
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

    print(f"[arbiter30b] Loading frozen 47-layer bridges: nq={args.arm_nq} -> {dev_n}, qn={args.arm_qn} -> {dev_q}...", flush=True)
    bridge_nq = load_bridge_side("nq", md_nq, args.arm_nq, 0, ckpt_file=args.ckpt_file_nq, device=dev_n)
    bridge_qn = load_bridge_side("qn", md_qn, args.arm_qn, 0, ckpt_file=args.ckpt_file_qn, device=dev_q)
    for B in (bridge_nq, bridge_qn):
        B.module.eval()
        for p in B.module.parameters():
            p.requires_grad_(False)

    print(f"[arbiter30b] Loading BOTH frozen 30B models (Qwen3 -> {dev_q}, Nemotron -> {dev_n})...", flush=True)
    lm_q = load_quantized(cfg.models["q"], dev_q).eval()
    stack_q = HFStack(lm_q)
    lm_n = load_quantized(cfg.models["n"], dev_n).eval()
    stack_n = HFStack(lm_n)

    pool = ThreadPoolExecutor(2) if (dev_q != dev_n and dev_q.type == "cuda") else None

    torch.manual_seed(args.seed)
    arb_layer = arb.ArbiterBiLaM30B(
        len(bridge_nq.donor_layers), len(bridge_qn.donor_layers),
        len(bridge_nq.layers), len(bridge_qn.layers),
        n_depth=args.n_depth, d_lat=args.d_lat, mode="per_layer",
    ).to(dev_n)
    torch.manual_seed(args.seed)
    arb_token = arb.ArbiterBiLaM30B(
        len(bridge_nq.donor_layers), len(bridge_qn.donor_layers),
        len(bridge_nq.layers), len(bridge_qn.layers),
        n_depth=args.n_depth, d_lat=args.d_lat, mode="per_token",
    ).to(dev_n)
    n_par = sum(p.numel() for p in arb_layer.parameters() if p.requires_grad)
    print(f"[arbiter30b] ArbiterBiLaM30B trainable params = {n_par:,} (identical for per_layer & per_token; ZERO domain labels!)", flush=True)

    val_sub = []
    for d in md.DOMAINS_5:
        val_sub.extend([r for r in val_recs if r["domain"] == d][:20])

    models = {"per_layer": arb_layer, "per_token": arb_token}
    opts = {k: torch.optim.AdamW(m.parameters(), lr=args.lr, weight_decay=0.05) for k, m in models.items()}
    best_val = {k: 1e9 for k in models}
    best_step = {k: 0 for k in models}
    best_sd = {k: {pk: pv.detach().cpu().clone() for pk, pv in m.state_dict().items()} for k, m in models.items()}

    win_by_dom = {d: [i for i, r in enumerate(fit_recs) if r["domain"] == d] for d in md.DOMAINS_5}
    gen = torch.Generator().manual_seed(args.seed + 2026)

    for step in range(1, args.steps + 1):
        b_recs = []
        for j in range(args.batch_windows):
            d = md.DOMAINS_5[(step * args.batch_windows + j) % len(md.DOMAINS_5)]
            pl = win_by_dom[d]
            b_recs.append(fit_recs[pl[int(torch.randint(0, len(pl), (1,), generator=gen))]])
        pack = _clean_arbiter_batch(stack_q, stack_n, bridge_nq, bridge_qn, b_recs, pad_q, pad_n, args.n_depth, pool=pool)
        M = len(pack["n_tgts"])
        if float(torch.rand(1, generator=gen)) < args.p_wrong:
            perm = torch.roll(torch.arange(M), shifts=max(1, M // 2))
            pack = _apply_wrong_partner(pack, bridge_nq, bridge_qn, args.n_depth, perm)

        gf, lf = arb.build_arbiter_features(
            pack["H_q"].to(dev_n), pack["H_n"].to(dev_n), pack["C_q"].to(dev_n), pack["C_n"].to(dev_n),
            pack["cues_qn"].to(dev_n), pack["cues_nq"].to(dev_n),
        )
        prog = (step - 1) / max(1, args.steps)
        lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

        for k, m in models.items():
            for pg in opts[k].param_groups:
                pg["lr"] = lr
            m.train()
            opts[k].zero_grad(set_to_none=True)
            out = m(gf, lf)
            lg_q, lg_n = _forward_both_with_mults(
                stack_q, stack_n, bridge_nq, bridge_qn, pack, out["mult_qn"], out["mult_nq"], use_checkpoint=True
            )
            nn_tok = F.cross_entropy(lg_n, pack["n_tgts"], reduction="none")
            nq_tok = F.cross_entropy(lg_q, pack["q_tgts"], ignore_index=-100, reduction="none")
            qv = pack["q_tgts"] != -100
            loss_n = nn_tok.mean()
            loss_q = nq_tok[qv].mean() if bool(qv.any()) else lg_q.sum() * 0.0
            if bool(qv.any()):
                y_spk = (nq_tok[qv].detach().to(dev_n) < nn_tok[qv.to(dev_n)].detach()).float()
                loss_spk = 0.05 * F.binary_cross_entropy_with_logits(out["speak_logit"][qv.to(dev_n)], y_spk)
            else:
                loss_spk = out["speak_logit"].sum() * 0.0
            (loss_n + loss_q.to(dev_n) + loss_spk).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opts[k].step()

        if step % args.val_every == 0 or step == args.steps:
            ev_va = _eval_all_arms(
                stack_q, stack_n, bridge_nq, bridge_qn, arb_layer, arb_token,
                val_sub, pad_q, pad_n, args.n_depth, batch_windows=8, pool=pool,
            )
            qv_v = ev_va["q_valid"]
            b_n = float(ev_va["nats_n"]["Solo"].mean())
            b_q = float(ev_va["nats_q"]["Solo"][qv_v].mean())
            msg = []
            for k, aname in (("per_layer", "Arbiter_PerLayer"), ("per_token", "Arbiter_PerToken")):
                vn = float(ev_va["nats_n"][aname].mean())
                vq = float(ev_va["nats_q"][aname][qv_v].mean())
                if (vn + vq) < best_val[k]:
                    best_val[k] = vn + vq
                    best_step[k] = step
                    best_sd[k] = {pk: pv.detach().cpu().clone() for pk, pv in models[k].state_dict().items()}
                pr = ev_va["probs_layer" if k == "per_layer" else "probs_token"].mean(dim=(0, 1))
                msg.append(f"{k}: dN={vn-b_n:+.5f} dQ={vq-b_q:+.5f} p=({pr[0]:.2f}/{pr[1]:.2f}/{pr[2]:.2f})")
            print(f"  step {step:3d}/{args.steps} ({time.time()-t0:.0f}s) | " + " | ".join(msg), flush=True)

    # Restore best validation checkpoints & save checkpoint IMMEDIATELY before untouched sealed_v2!
    for k, m in models.items():
        m.load_state_dict({pk: pv.to(dev_n) for pk, pv in best_sd[k].items()})
        m.eval()

    torch.save({
        "n_q_slots": len(bridge_nq.donor_layers),
        "n_n_slots": len(bridge_qn.donor_layers),
        "n_n_layers": len(bridge_nq.layers),
        "n_q_layers": len(bridge_qn.layers),
        "n_depth": args.n_depth,
        "d_lat": args.d_lat,
        "arm_nq": args.arm_nq,
        "ckpt_file_nq": args.ckpt_file_nq,
        "arm_qn": args.arm_qn,
        "ckpt_file_qn": args.ckpt_file_qn,
        "best_val_step": best_step,
        "per_layer_sd": best_sd["per_layer"],
        "per_token_sd": best_sd["per_token"],
    }, out_dir / "arbiter_lam_30b_ckpt.pt")
    print(f"\n[arbiter30b] Saved checkpoint {out_dir / 'arbiter_lam_30b_ckpt.pt'} (best_step={best_step})", flush=True)

    print("\n[arbiter30b] === EVALUATING ALL 7 ARMS ON UNTOUCHED 5-DOMAIN `sealed_v2` (750 docs, 4,500 tokens) ===", flush=True)
    ev = _eval_all_arms(
        stack_q, stack_n, bridge_nq, bridge_qn, arb_layer, arb_token,
        seal_recs, pad_q, pad_n, args.n_depth, batch_windows=8, pool=pool,
    )
    if pool is not None:
        pool.shutdown(wait=True)

    qv = ev["q_valid"]
    doms_n = ev["domains"]
    srcs_n = ev["source_ids"]
    doms_q = [d for d, ok in zip(doms_n, qv.tolist()) if ok]
    srcs_q = [s for s, ok in zip(srcs_n, qv.tolist()) if ok]

    def _boot_all(a: torch.Tensor, b: torch.Tensor, doms: list[str], srcs: list[str]) -> dict:
        out = {"pooled": probe.seed_doc_bootstrap(a.unsqueeze(0), b.unsqueeze(0), srcs)}
        for d in md.DOMAINS_5:
            ix = [i for i, dm in enumerate(doms) if dm == d]
            out[d] = probe.seed_doc_bootstrap(a[ix].unsqueeze(0), b[ix].unsqueeze(0), [srcs[i] for i in ix])
        return out

    # Joint exact-boundary loss: 0.5*(nats_N + nats_Q) on tokens where BOTH models predict the same next boundary!
    joint_bpt = {k: 0.5 * (ev["nats_n"][k][qv] + ev["nats_q"][k][qv]) for k in ev["nats_n"]}

    contrasts = {
        "Joint_PerLayer_vs_Solo": _boot_all(joint_bpt["Arbiter_PerLayer"], joint_bpt["Solo"], doms_q, srcs_q),
        "Joint_PerLayer_vs_Uniform50": _boot_all(joint_bpt["Arbiter_PerLayer"], joint_bpt["Uniform_50_50"], doms_q, srcs_q),
        "Joint_PerLayer_vs_Flipped": _boot_all(joint_bpt["Arbiter_PerLayer"], joint_bpt["Arbiter_PerLayer_Flipped"], doms_q, srcs_q),
        "Joint_PerLayer_vs_AlwaysOnBi": _boot_all(joint_bpt["Arbiter_PerLayer"], joint_bpt["AlwaysOn_Bi"], doms_q, srcs_q),
        "Joint_PerLayer_vs_PerToken": _boot_all(joint_bpt["Arbiter_PerLayer"], joint_bpt["Arbiter_PerToken"], doms_q, srcs_q),
        "Joint_PerLayer_vs_WrongPartner": _boot_all(joint_bpt["Arbiter_PerLayer"], joint_bpt["Arbiter_PerLayer_WrongPartner"], doms_q, srcs_q),
        "Joint_WrongPartner_vs_Solo": _boot_all(joint_bpt["Arbiter_PerLayer_WrongPartner"], joint_bpt["Solo"], doms_q, srcs_q),
        "Joint_PerToken_vs_Solo": _boot_all(joint_bpt["Arbiter_PerToken"], joint_bpt["Solo"], doms_q, srcs_q),
        "Joint_PerToken_vs_Uniform50": _boot_all(joint_bpt["Arbiter_PerToken"], joint_bpt["Uniform_50_50"], doms_q, srcs_q),
        "Joint_AlwaysOnBi_vs_Solo": _boot_all(joint_bpt["AlwaysOn_Bi"], joint_bpt["Solo"], doms_q, srcs_q),
        "N_PerLayer_vs_Solo": _boot_all(ev["nats_n"]["Arbiter_PerLayer"], ev["nats_n"]["Solo"], doms_n, srcs_n),
        "N_PerToken_vs_Solo": _boot_all(ev["nats_n"]["Arbiter_PerToken"], ev["nats_n"]["Solo"], doms_n, srcs_n),
        "N_PerLayer_vs_Uniform50": _boot_all(ev["nats_n"]["Arbiter_PerLayer"], ev["nats_n"]["Uniform_50_50"], doms_n, srcs_n),
        "N_PerLayer_vs_Flipped": _boot_all(ev["nats_n"]["Arbiter_PerLayer"], ev["nats_n"]["Arbiter_PerLayer_Flipped"], doms_n, srcs_n),
        "N_PerLayer_vs_WrongPartner": _boot_all(ev["nats_n"]["Arbiter_PerLayer"], ev["nats_n"]["Arbiter_PerLayer_WrongPartner"], doms_n, srcs_n),
        "N_WrongPartner_vs_Solo": _boot_all(ev["nats_n"]["Arbiter_PerLayer_WrongPartner"], ev["nats_n"]["Solo"], doms_n, srcs_n),
        "N_AlwaysOnBi_vs_Solo": _boot_all(ev["nats_n"]["AlwaysOn_Bi"], ev["nats_n"]["Solo"], doms_n, srcs_n),
        "Q_PerLayer_vs_Solo": _boot_all(ev["nats_q"]["Arbiter_PerLayer"][qv], ev["nats_q"]["Solo"][qv], doms_q, srcs_q),
        "Q_PerToken_vs_Solo": _boot_all(ev["nats_q"]["Arbiter_PerToken"][qv], ev["nats_q"]["Solo"][qv], doms_q, srcs_q),
        "Q_PerLayer_vs_Uniform50": _boot_all(ev["nats_q"]["Arbiter_PerLayer"][qv], ev["nats_q"]["Uniform_50_50"][qv], doms_q, srcs_q),
        "Q_PerLayer_vs_Flipped": _boot_all(ev["nats_q"]["Arbiter_PerLayer"][qv], ev["nats_q"]["Arbiter_PerLayer_Flipped"][qv], doms_q, srcs_q),
        "Q_PerLayer_vs_WrongPartner": _boot_all(ev["nats_q"]["Arbiter_PerLayer"][qv], ev["nats_q"]["Arbiter_PerLayer_WrongPartner"][qv], doms_q, srcs_q),
        "Q_WrongPartner_vs_Solo": _boot_all(ev["nats_q"]["Arbiter_PerLayer_WrongPartner"][qv], ev["nats_q"]["Solo"][qv], doms_q, srcs_q),
        "Q_AlwaysOnBi_vs_Solo": _boot_all(ev["nats_q"]["AlwaysOn_Bi"][qv], ev["nats_q"]["Solo"][qv], doms_q, srcs_q),
    }

    for cname, cd in contrasts.items():
        p = cd["pooled"]
        tag = "*" if p["hi"] < 0 else (" (worse*)" if p["lo"] > 0 else "")
        ds = " ".join(f"{d}={cd[d]['diff']:+.5f}" for d in ("zh", "maths", "code", "de", "en"))
        print(f"  {cname:32s} | pooled={p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]{tag} | {ds}", flush=True)

    # Organic learned direction probabilities by domain (ZERO domain labels during training!) & by depth!
    def _routing_breakdown(probs: torch.Tensor) -> dict:
        out = {
            "pooled": [round(float(x), 4) for x in probs.mean(dim=(0, 1)).tolist()],
            "by_depth": [[round(float(x), 4) for x in row] for row in probs.mean(dim=0).tolist()],
            "by_domain": {},
        }
        for d in md.DOMAINS_5:
            ix = [i for i, dm in enumerate(doms_n) if dm == d]
            out["by_domain"][d] = [round(float(x), 4) for x in probs[ix].mean(dim=(0, 1)).tolist()]
        return out

    routing = {
        "per_layer_clean": _routing_breakdown(ev["probs_layer"]),
        "per_token_clean": _routing_breakdown(ev["probs_token"]),
        "per_layer_wrong_partner": _routing_breakdown(ev["probs_wr"]),
    }
    print("\n[arbiter30b] Organic Learned Direction Routing (p_Q->N, p_N->Q, p_OFF) — ZERO domain labels:", flush=True)
    for d in ("zh", "maths", "code", "de", "en"):
        pl = routing["per_layer_clean"]["by_domain"][d]
        pt = routing["per_token_clean"]["by_domain"][d]
        print(f"  {d:5s} | PerLayer=({pl[0]:.3f}, {pl[1]:.3f}, {pl[2]:.3f}) | PerToken=({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f})", flush=True)
    print(f"  WrongPartner PerLayer pooled = {routing['per_layer_wrong_partner']['pooled']}", flush=True)
    print(f"  Speaker Arbiter acc={ev['speaker_acc']*100:.1f}% | arb_bpt={ev['speaker_arb_bpt']:.5f} vs ent_bpt={ev['speaker_ent_bpt']:.5f}", flush=True)

    summary = {
        "args": vars(args),
        "trainable_params": n_par,
        "best_val_step": best_step,
        "elapsed_s": round(time.time() - t0, 1),
        "routing": routing,
        "speaker_eval": {
            "acc": ev["speaker_acc"],
            "arb_bpt": ev["speaker_arb_bpt"],
            "ent_bpt": ev["speaker_ent_bpt"],
        },
        "contrasts": contrasts,
    }
    (out_dir / "arbiter_lam_30b_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[arbiter30b] Saved {out_dir / 'arbiter_lam_30b_summary.json'} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
