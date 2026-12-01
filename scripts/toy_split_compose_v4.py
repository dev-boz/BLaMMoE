"""Toy Split-Composition v4: Overdetermined 12x12 Factored Bridge Super-Additivity + True Latent Transformer.

Upgrades v3 (`results/toy_compose_v3`, 8x8 -> 8.36% unseen acc, uncalibrated CE) to:
1. Overdetermined 12x12 factored bridge grid (144 bridges, 576 entities; 108 train bridges > d_model=96;
   12 val unseen bridges; 24 test unseen bridges = 768 queries where G_B(b_test, op) is an i.i.d. uniform
   random table frozen ONLY inside Receiver B's upper layers -> ALL output ensembles are provably at 3.125%).
2. Leak-free val-calibrated temperature scaling (1 scalar T fitted strictly on `val_unseen_b` for EVERY arm)
   so we test simultaneous super-additivity on BOTH Accuracy AND Calibrated CE!
3. Head-to-head comparison of a **True 4-Layer Vertically-Causal Latent Transformer** (`LatentTransformer_Pure`
   and `LatentTransformer_Hybrid`) against `Bus_L2_CumMoE_Linear`, `Bus_MultiDepth_CumMoE_Linear`,
   `Bus_MSE_Ridge_RoutedMoE`, `Bus_L2_CumAttn_Linear`, `Bus_L2_Resid_Linear`, `WrongDonor`,
   `MatchedLoRA_B`, `LateFusion_MLP`, `SoloPoE_gate`, and `SoloPoE_50` across 5 seeds.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u \\
        scripts/toy_split_compose_v4.py --out-dir results/toy_compose_v4 --seeds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from blammoe.toy.compose import (
    HubLinearLowRankTranslator,
    LateFusionToyHead,
    LeapCLiveExpertInvoker,
    MultiDepthLinearLowRankTranslator,
    RoutedMoEBusTranslator,
    ScaledComposeWorld,
    SoloPoEGateToy,
    ToyLatentTransformerTranslator,
    ToyMoELM,
    extract_donor_routed_moe,
    fast_toy_forward,
    fit_toy_mse_ridge,
    fit_val_temperature,
    forward_receiver_with_injector,
    pretrain_scaled_model,
    train_zero_shot_bridge_probe_scaled,
)
from blammoe.toy.moe import ToyMoEConfig

LN2 = math.log(2.0)


def _ans_slice(logits: torch.Tensor, world: ScaledComposeWorld) -> torch.Tensor:
    return logits[:, world.ans_base : world.ans_base + world.n_ans]


def _paired_t(a: list[float], b: list[float]) -> dict:
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mu = sum(d) / max(1, n)
    if n < 2:
        return {"diff": round(mu, 5), "t": 0.0, "wins": sum(x > y for x, y in zip(a, b)), "n": n}
    sd = math.sqrt(sum((v - mu) ** 2 for v in d) / (n - 1))
    t = mu / (sd / math.sqrt(n)) if sd > 1e-12 else (99.0 if mu > 0 else (-99.0 if mu < 0 else 0.0))
    return {
        "diff": round(mu, 5),
        "std": round(sd, 5),
        "t": round(t, 2),
        "wins_gt": sum(x > y for x, y in zip(a, b)),
        "wins_lt": sum(x < y for x, y in zip(a, b)),
        "n": n,
    }


def _extract_full_donor(model_a: ToyMoELM, ids: torch.Tensor) -> dict:
    """Extract per-layer routed-only MoE, cumulative routed-only MoE, cumulative attention,
    residual, final hidden, and logits from frozen Donor A."""
    n_l = len(model_a.layers)
    moe, attn, h_fin, logits = extract_donor_routed_moe(model_a, ids, list(range(n_l)), return_attn=True)
    cum_moe: dict[int, torch.Tensor] = {}
    cum_attn: dict[int, torch.Tensor] = {}
    cm = torch.zeros_like(moe[0])
    ca = torch.zeros_like(attn[0])
    for li in range(n_l):
        cm = cm + moe[li]
        ca = ca + attn[li]
        cum_moe[li] = cm.clone()
        cum_attn[li] = ca.clone()
    # Also capture layer-2 residual strictly for residual-vs-MoE attribution control
    _, resid_l2 = fast_toy_forward(model_a, ids, capture_layer=2)
    return {
        "moe": moe,
        "cum_moe": cum_moe,
        "cum_attn": cum_attn,
        "resid_l2": resid_l2.detach(),
        "h_fin": h_fin,
        "logits": logits,
    }


def _score_ans(logits_ans: torch.Tensor, y_ans: torch.Tensor, temp: float = 1.0) -> tuple[float, float, float]:
    acc = float((logits_ans.argmax(-1) == y_ans).float().mean())
    ce_raw = float(F.cross_entropy(logits_ans, y_ans) / LN2)
    ce_cal = float(F.cross_entropy(logits_ans / temp, y_ans) / LN2)
    return acc, ce_raw, ce_cal


def _probe_acc(h_eq: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, p1: nn.Module, p2: nn.Module) -> dict:
    ok1 = p1(h_eq).argmax(-1) == b1
    ok2 = p2(h_eq).argmax(-1) == b2
    return {
        "b1": round(float(ok1.float().mean()), 4),
        "b2": round(float(ok2.float().mean()), 4),
        "joint": round(float((ok1 & ok2).float().mean()), 4),
    }


def _eval_split(
    model_b: ToyMoELM,
    world: ScaledComposeWorld,
    x: torch.Tensor,
    y_ans: torch.Tensor,
    b1: torch.Tensor,
    b2: torch.Tensor,
    make_inj,
    p1: nn.Module,
    p2: nn.Module,
    *,
    capture_layer: int = 2,
) -> tuple[torch.Tensor, dict]:
    with torch.no_grad():
        logits_full, h_cap = forward_receiver_with_injector(model_b, x, make_inj(), capture_layer=capture_layer)
        la = _ans_slice(logits_full[:, -1, :], world)
        pr = _probe_acc(h_cap[:, -1, :], b1, b2, p1, p2)
    return la, pr


def _train_bus_arm(
    name: str,
    module: nn.Module,
    make_inj_train,
    make_inj_val,
    make_inj_eval_fn,
    model_b: ToyMoELM,
    world: ScaledComposeWorld,
    splits: dict,
    p1: nn.Module,
    p2: nn.Module,
    *,
    steps: int = 1600,
    bs: int = 256,
    lr: float = 3e-3,
    wd: float = 0.08,
    label_smoothing: float = 0.05,
    seed: int = 0,
    dev: torch.device,
) -> dict:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(module.parameters(), lr=lr, weight_decay=wd)
    gen = torch.Generator(device=dev).manual_seed(seed + 111)
    x_tr = splits["train"]["x"]
    y_tr = splits["train"]["y_ans"]
    x_val = splits["val"]["x"]
    y_val = splits["val"]["y_ans"]
    N = len(x_tr)

    best_val_loss = 1e9
    best_state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}
    best_step = 0
    for step in range(1, steps + 1):
        ix = torch.randint(0, N, (bs,), generator=gen, device=dev)
        prog = (step - 1) / max(1, steps)
        cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        module.train()
        opt.zero_grad(set_to_none=True)
        logits, _ = forward_receiver_with_injector(model_b, x_tr[ix], make_inj_train(ix))
        la = _ans_slice(logits[:, -1, :], world)
        loss = F.cross_entropy(la, y_tr[ix], label_smoothing=label_smoothing)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
        opt.step()

        if step % 100 == 0 or step == steps:
            module.eval()
            with torch.no_grad():
                lv_full, _ = forward_receiver_with_injector(model_b, x_val, make_inj_val())
                lv = _ans_slice(lv_full[:, -1, :], world)
            # Early-stop strictly on val-calibrated CE (avoids falsely stopping at step 0 due to overconfidence!)
            t_cur = fit_val_temperature(lv, y_val, steps=60)
            with torch.no_grad():
                vl = float(F.cross_entropy(lv / t_cur, y_val))
            if vl < best_val_loss:
                best_val_loss = vl
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}

    module.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    module.eval()

    la_val, pr_val = _eval_split(
        model_b, world, x_val, y_val, splits["val"]["b1"], splits["val"]["b2"],
        lambda: make_inj_eval_fn("val"), p1, p2,
    )
    temp = fit_val_temperature(la_val, y_val)

    out = {"best_step": best_step, "val_temp": round(temp, 4), "n_params": sum(p.numel() for p in module.parameters() if p.requires_grad)}
    for sp in ("val", "seen_b", "unseen_b"):
        la, pr = _eval_split(
            model_b, world, splits[sp]["x"], splits[sp]["y_ans"], splits[sp]["b1"], splits[sp]["b2"],
            lambda s=sp: make_inj_eval_fn(s), p1, p2,
        )
        acc, ce_raw, ce_cal = _score_ans(la, splits[sp]["y_ans"], temp=temp)
        out[sp] = {"acc": round(acc, 5), "ce_raw": round(ce_raw, 5), "ce_cal": round(ce_cal, 5), "probe": pr}
    return out


def _linear_probe_donor(H_tr: torch.Tensor, b1_tr: torch.Tensor, b2_tr: torch.Tensor, H_te: torch.Tensor, b1_te: torch.Tensor, b2_te: torch.Tensor, n_b1: int, n_b2: int, dev: torch.device) -> dict:
    torch.manual_seed(0)
    mu = H_tr.mean(0, keepdim=True)
    sd = H_tr.std(0, keepdim=True).clamp(min=1e-5)
    Xtr = (H_tr - mu) / sd
    Xte = (H_te - mu) / sd
    w1 = nn.Linear(Xtr.shape[-1], n_b1, device=dev)
    w2 = nn.Linear(Xtr.shape[-1], n_b2, device=dev)
    opt = torch.optim.AdamW(list(w1.parameters()) + list(w2.parameters()), lr=1e-2, weight_decay=0.1)
    for _ in range(300):
        opt.zero_grad()
        (F.cross_entropy(w1(Xtr), b1_tr) + F.cross_entropy(w2(Xtr), b2_tr)).backward()
        opt.step()
    with torch.no_grad():
        ok1 = w1(Xte).argmax(-1) == b1_te
        ok2 = w2(Xte).argmax(-1) == b2_te
        return {
            "b1": round(float(ok1.float().mean()), 4),
            "b2": round(float(ok2.float().mean()), 4),
            "joint": round(float((ok1 & ok2).float().mean()), 4),
        }


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy Split-Composition v4 (12x12 + Calibrated CE + Latent Transformer)")
    ap.add_argument("--out-dir", default="results/toy_compose_v4")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--pretrain-steps", type=int, default=36000)
    ap.add_argument("--train-steps", type=int, default=1600)
    ap.add_argument("--d-model", type=int, default=96)
    ap.add_argument("--d-expert", type=int, default=384)
    ap.add_argument("--world-seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = ScaledComposeWorld.build(seed=args.world_seed, n_b1=12, n_b2=12, n_t1=24, n_t2=24, n_op=8, n_ans=32)
    cfg = ToyMoEConfig(
        vocab_size=world.vocab_size, d_model=args.d_model, n_layers=6, n_heads=4,
        n_experts=8, top_k=2, d_expert=args.d_expert, max_len=16, aux_loss_coef=0.01,
    )
    print(f"[v4] World: {world.n_b1}x{world.n_b2}={world.n_bridge} bridges (train={len(world.b_train)}, val={len(world.b_val)}, test={len(world.b_test)}), "
          f"n_ent={world.n_ent}, vocab={world.vocab_size}, d_model={cfg.d_model}, d_expert={cfg.d_expert}, dev={dev}", flush=True)

    # 1. Pretrain (or load cached) independent Donor A and Receiver B
    a_ckpt = out_dir / "donor_a.pt"
    b_ckpt = out_dir / "receiver_b.pt"
    if a_ckpt.exists():
        ca = torch.load(a_ckpt, map_location=dev, weights_only=False)
        donor_a = ToyMoELM(cfg).to(dev)
        donor_a.load_state_dict(ca["state"])
        donor_a.eval()
        for p in donor_a.parameters():
            p.requires_grad_(False)
        diag_a = ca["diag"]
        print(f"[v4] Loaded cached Donor A: {diag_a}", flush=True)
    else:
        donor_a, diag_a = pretrain_scaled_model(world, cfg, dev, is_donor_a=True, steps=args.pretrain_steps, seed=303, stop_acc=0.96)
        torch.save({"state": donor_a.state_dict(), "diag": diag_a, "world_seed": args.world_seed}, a_ckpt)
        print(f"[v4] Pretrained Donor A: {diag_a}", flush=True)

    if b_ckpt.exists():
        cb = torch.load(b_ckpt, map_location=dev, weights_only=False)
        recv_b = ToyMoELM(cfg).to(dev)
        recv_b.load_state_dict(cb["state"])
        recv_b.eval()
        for p in recv_b.parameters():
            p.requires_grad_(False)
        diag_b = cb["diag"]
        print(f"[v4] Loaded cached Receiver B: {diag_b}", flush=True)
    else:
        recv_b, diag_b = pretrain_scaled_model(world, cfg, dev, is_donor_a=False, steps=args.pretrain_steps, seed=202, stop_acc=0.96)
        torch.save({"state": recv_b.state_dict(), "diag": diag_b, "world_seed": args.world_seed}, b_ckpt)
        print(f"[v4] Pretrained Receiver B: {diag_b}", flush=True)

    # 2. Build datasets & extract frozen Donor A + Receiver B features
    raw_splits = {
        "train": world.comp_dataset(world.e_train, is_a_entity=True, use_g_b=True),
        "val": world.comp_dataset(world.e_val, is_a_entity=True, use_g_b=True),
        "seen_b": world.comp_dataset(world.e_test_seen_b, is_a_entity=True, use_g_b=True),
        "unseen_b": world.comp_dataset(world.e_test_unseen_b, is_a_entity=True, use_g_b=True),
    }
    splits: dict[str, dict] = {}
    donor_f: dict[str, dict] = {}
    recv_solo: dict[str, dict] = {}
    for sp, ds in raw_splits.items():
        x = ds["x"].to(dev)
        y_ans = (ds["y"] - world.ans_base).to(dev)
        b1 = ds["b1"].to(dev)
        b2 = ds["b2"].to(dev)
        splits[sp] = {"x": x, "y_ans": y_ans, "b1": b1, "b2": b2}
        donor_f[sp] = _extract_full_donor(donor_a, x)
        with torch.no_grad():
            lb_full, hb_l2 = fast_toy_forward(recv_b, x, capture_layer=2)
            # Also capture final hidden state before head
            T = x.shape[1]
            causal = torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
            hb = recv_b.tok(x) + recv_b.pos(torch.arange(T, device=dev))
            for blk in recv_b.layers:
                hb = blk(hb, causal)
            hb_fin = recv_b.ln_f(hb)[:, -1, :].detach()
        recv_solo[sp] = {
            "logits_ans": _ans_slice(lb_full[:, -1, :], world).detach(),
            "h_fin": hb_fin,
            "h_l2": hb_l2[:, -1, :].detach(),
        }

    # Zero-shot B-only bridge probe (strictly trained on ENT_B b_train — NEVER sees b_test!)
    p1, p2, probe_b_diag = train_zero_shot_bridge_probe_scaled(recv_b, world, probe_layer=2, dev=dev, train_b_only=True)
    # Donor A linear bridge probe on UNSEEN_B COMP (cum_moe vs cum_attn vs resid_l2)
    donor_probe_diag = {
        "cum_moe_l2": _linear_probe_donor(donor_f["train"]["cum_moe"][2][:, -1], splits["train"]["b1"], splits["train"]["b2"], donor_f["unseen_b"]["cum_moe"][2][:, -1], splits["unseen_b"]["b1"], splits["unseen_b"]["b2"], world.n_b1, world.n_b2, dev),
        "cum_moe_l3": _linear_probe_donor(donor_f["train"]["cum_moe"][3][:, -1], splits["train"]["b1"], splits["train"]["b2"], donor_f["unseen_b"]["cum_moe"][3][:, -1], splits["unseen_b"]["b1"], splits["unseen_b"]["b2"], world.n_b1, world.n_b2, dev),
        "cum_attn_l2": _linear_probe_donor(donor_f["train"]["cum_attn"][2][:, -1], splits["train"]["b1"], splits["train"]["b2"], donor_f["unseen_b"]["cum_attn"][2][:, -1], splits["unseen_b"]["b1"], splits["unseen_b"]["b2"], world.n_b1, world.n_b2, dev),
        "resid_l2": _linear_probe_donor(donor_f["train"]["resid_l2"][:, -1], splits["train"]["b1"], splits["train"]["b2"], donor_f["unseen_b"]["resid_l2"][:, -1], splits["unseen_b"]["b1"], splits["unseen_b"]["b2"], world.n_b1, world.n_b2, dev),
    }
    print(f"[v4] Receiver B zero-shot probe (b_train -> b_test): {probe_b_diag}", flush=True)
    print(f"[v4] Donor A linear probe on UNSEEN_B: {donor_probe_diag}", flush=True)

    # Fit frozen MSE ridge control on train split (Donor A routed MoE L0..L3 -> Receiver B L1..L2)
    W_ridge, b_ridge = fit_toy_mse_ridge(donor_a, recv_b, splits["train"]["x"], [1, 2], [0, 1, 2, 3], lam=10.0)

    # Wrong-donor deterministic permutations (derangement by shifting half the batch across different bridges)
    wrong_idx: dict[str, torch.Tensor] = {}
    for sp in ("train", "val", "seen_b", "unseen_b"):
        n_sp = len(splits[sp]["x"])
        wrong_idx[sp] = torch.roll(torch.arange(n_sp, device=dev), shifts=max(1, n_sp // 2))

    def _roll_dict(d: dict[int, torch.Tensor], perm: torch.Tensor) -> dict[int, torch.Tensor]:
        return {k: v[perm] for k, v in d.items()}

    # 3. Deterministic Solo & SoloPoE_50 baselines (val-temperature calibrated!)
    solo_arms: dict[str, dict] = {}
    for sname, get_la in [
        ("A_solo", lambda sp: _ans_slice(donor_f[sp]["logits"][:, -1, :], world)),
        ("B_solo", lambda sp: recv_solo[sp]["logits_ans"]),
        ("SoloPoE_50", lambda sp: 0.5 * F.log_softmax(_ans_slice(donor_f[sp]["logits"][:, -1, :], world), -1) + 0.5 * F.log_softmax(recv_solo[sp]["logits_ans"], -1)),
    ]:
        t_val = fit_val_temperature(get_la("val"), splits["val"]["y_ans"])
        solo_arms[sname] = {"val_temp": round(t_val, 4)}
        for sp in ("val", "seen_b", "unseen_b"):
            acc, cr, cc = _score_ans(get_la(sp), splits[sp]["y_ans"], temp=t_val)
            pr = _probe_acc(recv_solo[sp]["h_l2"], splits[sp]["b1"], splits[sp]["b2"], p1, p2) if sname == "B_solo" else None
            solo_arms[sname][sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5), **({"probe": pr} if pr else {})}

    # 4. Run ALL learned arms across 5 seeds!
    arm_names = [
        "SoloPoE_gate",
        "LateFusion_MLP",
        "MatchedLoRA_B",
        "Bus_MSE_Ridge_RoutedMoE",
        "Bus_L2_CumMoE_WrongDonor",
        "Bus_L2_CumAttn_Linear",
        "Bus_L2_Resid_Linear",
        "Bus_L2_CumMoE_Linear",
        "Bus_MultiDepth_CumMoE_Linear",
        "LatentTransformer_Pure",
        "LatentTransformer_Hybrid",
        "LatentTransformer_WrongDonor",
    ]
    per_seed: dict[str, list[dict]] = {k: [] for k in arm_names}

    for sd in seeds:
        ts = time.time()
        # (a) SoloPoE_gate
        torch.manual_seed(sd)
        sg = SoloPoEGateToy(n_ans=world.n_ans).to(dev)
        opt = torch.optim.AdamW(sg.parameters(), lr=3e-3, weight_decay=0.05)
        lpa_tr = F.log_softmax(_ans_slice(donor_f["train"]["logits"][:, -1, :], world), -1)
        lpb_tr = F.log_softmax(recv_solo["train"]["logits_ans"], -1)
        lpa_va = F.log_softmax(_ans_slice(donor_f["val"]["logits"][:, -1, :], world), -1)
        lpb_va = F.log_softmax(recv_solo["val"]["logits_ans"], -1)
        best_vl, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in sg.state_dict().items()}
        for stp in range(1, 601):
            sg.train(); opt.zero_grad()
            loss = F.nll_loss(sg(lpa_tr, lpb_tr), splits["train"]["y_ans"])
            loss.backward(); opt.step()
            if stp % 50 == 0:
                sg.eval()
                with torch.no_grad():
                    vl = float(F.nll_loss(sg(lpa_va, lpb_va), splits["val"]["y_ans"]))
                if vl < best_vl:
                    best_vl = vl; best_st = {k: v.detach().cpu().clone() for k, v in sg.state_dict().items()}
        sg.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); sg.eval()
        with torch.no_grad():
            t_sg = fit_val_temperature(sg(lpa_va, lpb_va), splits["val"]["y_ans"])
            res_sg = {"val_temp": round(t_sg, 4)}
            for sp in ("val", "seen_b", "unseen_b"):
                la = sg(F.log_softmax(_ans_slice(donor_f[sp]["logits"][:, -1, :], world), -1), F.log_softmax(recv_solo[sp]["logits_ans"], -1))
                acc, cr, cc = _score_ans(la, splits[sp]["y_ans"], temp=t_sg)
                res_sg[sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5)}
        per_seed["SoloPoE_gate"].append(res_sg)

        # (b) LateFusion_MLP
        torch.manual_seed(sd)
        lf = LateFusionToyHead(cfg.d_model, n_ans=world.n_ans, hidden=128).to(dev)
        opt = torch.optim.AdamW(lf.parameters(), lr=3e-3, weight_decay=0.1)
        best_vl, best_st = 1e9, {k: v.detach().cpu().clone() for k, v in lf.state_dict().items()}
        ha_tr, hb_tr = donor_f["train"]["h_fin"][:, -1], recv_solo["train"]["h_fin"]
        ha_va, hb_va = donor_f["val"]["h_fin"][:, -1], recv_solo["val"]["h_fin"]
        for stp in range(1, 801):
            lf.train(); opt.zero_grad()
            loss = F.cross_entropy(lf(ha_tr, hb_tr, lpa_tr, lpb_tr), splits["train"]["y_ans"], label_smoothing=0.05)
            loss.backward(); opt.step()
            if stp % 50 == 0:
                lf.eval()
                with torch.no_grad():
                    lv_lf = lf(ha_va, hb_va, lpa_va, lpb_va)
                t_lf_c = fit_val_temperature(lv_lf, splits["val"]["y_ans"], steps=60)
                with torch.no_grad():
                    vl = float(F.cross_entropy(lv_lf / t_lf_c, splits["val"]["y_ans"]))
                if vl < best_vl:
                    best_vl = vl; best_st = {k: v.detach().cpu().clone() for k, v in lf.state_dict().items()}
        lf.load_state_dict({k: v.to(dev) for k, v in best_st.items()}); lf.eval()
        with torch.no_grad():
            t_lf = fit_val_temperature(lf(ha_va, hb_va, lpa_va, lpb_va), splits["val"]["y_ans"])
            res_lf = {"val_temp": round(t_lf, 4)}
            for sp in ("val", "seen_b", "unseen_b"):
                la = lf(donor_f[sp]["h_fin"][:, -1], recv_solo[sp]["h_fin"], F.log_softmax(_ans_slice(donor_f[sp]["logits"][:, -1, :], world), -1), F.log_softmax(recv_solo[sp]["logits_ans"], -1))
                acc, cr, cc = _score_ans(la, splits[sp]["y_ans"], temp=t_lf)
                res_lf[sp] = {"acc": round(acc, 5), "ce_raw": round(cr, 5), "ce_cal": round(cc, 5)}
        per_seed["LateFusion_MLP"].append(res_lf)

        # (c) MatchedLoRA_B (receiver-only capacity control)
        mlora = LeapCLiveExpertInvoker(donor_a, [1, 2], cfg.d_model, mode="matched_lora", seed=sd).to(dev)
        per_seed["MatchedLoRA_B"].append(_train_bus_arm(
            "MatchedLoRA_B", mlora,
            lambda ix: (lambda li, x: mlora.inject(li, x)),
            lambda: (lambda li, x: mlora.inject(li, x)),
            lambda sp: (lambda li, x: mlora.inject(li, x)),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # (d) Bus_MSE_Ridge_RoutedMoE (frozen MSE ridge control)
        bmse = RoutedMoEBusTranslator([1, 2], [0, 1, 2, 3], cfg.d_model, use_mse_ridge=True, W_ridge=W_ridge, b_ridge=b_ridge).to(dev)
        per_seed["Bus_MSE_Ridge_RoutedMoE"].append(_train_bus_arm(
            "Bus_MSE_Ridge_RoutedMoE", bmse,
            lambda ix: (lambda li, x: bmse.inject(li, x, {dl: donor_f["train"]["moe"][dl][ix] for dl in [0, 1, 2, 3]})),
            lambda: (lambda li, x: bmse.inject(li, x, donor_f["val"]["moe"])),
            lambda sp: (lambda li, x: bmse.inject(li, x, donor_f[sp]["moe"])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # Helper for single-hub low-rank linear translators with dropout=0.2
        class _DropHubLin(HubLinearLowRankTranslator):
            def __init__(self, inject_layer, d_in, d_out, rank=24, dropout=0.2):
                super().__init__(inject_layer, d_in, d_out, rank=rank)
                self.drop = nn.Dropout(dropout)
            def inject(self, layer, x, h_donor):
                if layer != self.inject_layer:
                    return x
                return x + self.u(self.drop(self.v(self.drop(h_donor))))

        # (e) Bus_L2_CumMoE_WrongDonor
        m_wr = _DropHubLin(2, cfg.d_model, cfg.d_model, rank=24, dropout=0.2).to(dev)
        per_seed["Bus_L2_CumMoE_WrongDonor"].append(_train_bus_arm(
            "Bus_L2_CumMoE_WrongDonor", m_wr,
            lambda ix: (lambda li, x: m_wr.inject(li, x, donor_f["train"]["cum_moe"][2][wrong_idx["train"][ix]])),
            lambda: (lambda li, x: m_wr.inject(li, x, donor_f["val"]["cum_moe"][2][wrong_idx["val"]])),
            lambda sp: (lambda li, x: m_wr.inject(li, x, donor_f[sp]["cum_moe"][2][wrong_idx[sp]])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # (f) Bus_L2_CumAttn_Linear (100% attention-only control)
        m_at = _DropHubLin(2, cfg.d_model, cfg.d_model, rank=24, dropout=0.2).to(dev)
        per_seed["Bus_L2_CumAttn_Linear"].append(_train_bus_arm(
            "Bus_L2_CumAttn_Linear", m_at,
            lambda ix: (lambda li, x: m_at.inject(li, x, donor_f["train"]["cum_attn"][2][ix])),
            lambda: (lambda li, x: m_at.inject(li, x, donor_f["val"]["cum_attn"][2])),
            lambda sp: (lambda li, x: m_at.inject(li, x, donor_f[sp]["cum_attn"][2])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # (g) Bus_L2_Resid_Linear
        m_re = _DropHubLin(2, cfg.d_model, cfg.d_model, rank=24, dropout=0.2).to(dev)
        per_seed["Bus_L2_Resid_Linear"].append(_train_bus_arm(
            "Bus_L2_Resid_Linear", m_re,
            lambda ix: (lambda li, x: m_re.inject(li, x, donor_f["train"]["resid_l2"][ix])),
            lambda: (lambda li, x: m_re.inject(li, x, donor_f["val"]["resid_l2"])),
            lambda sp: (lambda li, x: m_re.inject(li, x, donor_f[sp]["resid_l2"])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # (h) Bus_L2_CumMoE_Linear (100% routed-only MoE L0..L2 -> L2)
        m_cm = _DropHubLin(2, cfg.d_model, cfg.d_model, rank=24, dropout=0.2).to(dev)
        per_seed["Bus_L2_CumMoE_Linear"].append(_train_bus_arm(
            "Bus_L2_CumMoE_Linear", m_cm,
            lambda ix: (lambda li, x: m_cm.inject(li, x, donor_f["train"]["cum_moe"][2][ix])),
            lambda: (lambda li, x: m_cm.inject(li, x, donor_f["val"]["cum_moe"][2])),
            lambda sp: (lambda li, x: m_cm.inject(li, x, donor_f[sp]["cum_moe"][2])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # (i) Bus_MultiDepth_CumMoE_Linear (100% routed-only MoE across L0..L5 -> L2)
        m_md = MultiDepthLinearLowRankTranslator(2, [0, 1, 2, 3, 4, 5], cfg.d_model, cfg.d_model, rank=24, dropout=0.2).to(dev)
        per_seed["Bus_MultiDepth_CumMoE_Linear"].append(_train_bus_arm(
            "Bus_MultiDepth_CumMoE_Linear", m_md,
            lambda ix: (lambda li, x: m_md.inject(li, x, {dl: donor_f["train"]["cum_moe"][dl][ix] for dl in range(6)})),
            lambda: (lambda li, x: m_md.inject(li, x, donor_f["val"]["cum_moe"])),
            lambda sp: (lambda li, x: m_md.inject(li, x, donor_f[sp]["cum_moe"])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, seed=sd, dev=dev,
        ))

        # (j) LatentTransformer_Pure (4-layer vertically-causal Latent Transformer, NO linear bypass!)
        lt_pure = ToyLatentTransformerTranslator([1, 2], [0, 1, 2, 3, 4, 5], cfg.d_model, d_lat=64, n_heads=4, n_enc=2, n_dec=2, dropout=0.2, linear_bypass=False).to(dev)
        per_seed["LatentTransformer_Pure"].append(_train_bus_arm(
            "LatentTransformer_Pure", lt_pure,
            lambda ix: lt_pure.make_injector({dl: donor_f["train"]["cum_moe"][dl][ix] for dl in range(6)}),
            lambda: lt_pure.make_injector(donor_f["val"]["cum_moe"]),
            lambda sp: lt_pure.make_injector(donor_f[sp]["cum_moe"]),
            recv_b, world, splits, p1, p2, steps=args.train_steps, lr=2e-3, wd=0.08, seed=sd, dev=dev,
        ))

        # (k) LatentTransformer_Hybrid (4-layer vertically-causal Latent Transformer + factored linear bypass!)
        lt_hyb = ToyLatentTransformerTranslator([1, 2], [0, 1, 2, 3, 4, 5], cfg.d_model, d_lat=64, n_heads=4, n_enc=2, n_dec=2, rank=24, dropout=0.2, linear_bypass=True).to(dev)
        per_seed["LatentTransformer_Hybrid"].append(_train_bus_arm(
            "LatentTransformer_Hybrid", lt_hyb,
            lambda ix: lt_hyb.make_injector({dl: donor_f["train"]["cum_moe"][dl][ix] for dl in range(6)}),
            lambda: lt_hyb.make_injector(donor_f["val"]["cum_moe"]),
            lambda sp: lt_hyb.make_injector(donor_f[sp]["cum_moe"]),
            recv_b, world, splits, p1, p2, steps=args.train_steps, lr=2e-3, wd=0.08, seed=sd, dev=dev,
        ))

        # (l) LatentTransformer_WrongDonor (wrong-donor control on exact same LatentTransformer_Hybrid!)
        lt_wr = ToyLatentTransformerTranslator([1, 2], [0, 1, 2, 3, 4, 5], cfg.d_model, d_lat=64, n_heads=4, n_enc=2, n_dec=2, rank=24, dropout=0.2, linear_bypass=True).to(dev)
        per_seed["LatentTransformer_WrongDonor"].append(_train_bus_arm(
            "LatentTransformer_WrongDonor", lt_wr,
            lambda ix: lt_wr.make_injector(_roll_dict(donor_f["train"]["cum_moe"], wrong_idx["train"][ix])),
            lambda: lt_wr.make_injector(_roll_dict(donor_f["val"]["cum_moe"], wrong_idx["val"])),
            lambda sp: lt_wr.make_injector(_roll_dict(donor_f[sp]["cum_moe"], wrong_idx[sp])),
            recv_b, world, splits, p1, p2, steps=args.train_steps, lr=2e-3, wd=0.08, seed=sd, dev=dev,
        ))

        print(
            f"[seed {sd} | {time.time() - ts:.1f}s] UNSEEN_B acc/cal_CE(step): "
            f"SoloGate={per_seed['SoloPoE_gate'][-1]['unseen_b']['acc']*100:4.1f}%/{per_seed['SoloPoE_gate'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"LateFus={per_seed['LateFusion_MLP'][-1]['unseen_b']['acc']*100:4.1f}%/{per_seed['LateFusion_MLP'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"CumMoE_Lin={per_seed['Bus_L2_CumMoE_Linear'][-1]['unseen_b']['acc']*100:5.1f}%/{per_seed['Bus_L2_CumMoE_Linear'][-1]['unseen_b']['ce_cal']:.3f}({per_seed['Bus_L2_CumMoE_Linear'][-1]['best_step']}) | "
            f"MultiDepth={per_seed['Bus_MultiDepth_CumMoE_Linear'][-1]['unseen_b']['acc']*100:5.1f}%/{per_seed['Bus_MultiDepth_CumMoE_Linear'][-1]['unseen_b']['ce_cal']:.3f}({per_seed['Bus_MultiDepth_CumMoE_Linear'][-1]['best_step']}) | "
            f"LatTF_Pure={per_seed['LatentTransformer_Pure'][-1]['unseen_b']['acc']*100:5.1f}%/{per_seed['LatentTransformer_Pure'][-1]['unseen_b']['ce_cal']:.3f}({per_seed['LatentTransformer_Pure'][-1]['best_step']}) | "
            f"LatTF_Hyb={per_seed['LatentTransformer_Hybrid'][-1]['unseen_b']['acc']*100:5.1f}%/{per_seed['LatentTransformer_Hybrid'][-1]['unseen_b']['ce_cal']:.3f}({per_seed['LatentTransformer_Hybrid'][-1]['best_step']})",
            flush=True,
        )

    # 5. Aggregate 5-seed summary & paired t-tests
    agg: dict[str, dict] = {}
    for k in arm_names:
        agg[k] = {}
        for sp in ("val", "seen_b", "unseen_b"):
            accs = [r[sp]["acc"] for r in per_seed[k]]
            cers = [r[sp]["ce_raw"] for r in per_seed[k]]
            cecs = [r[sp]["ce_cal"] for r in per_seed[k]]
            m_a = sum(accs) / len(accs)
            s_a = math.sqrt(sum((v - m_a) ** 2 for v in accs) / max(1, len(accs) - 1))
            m_cr = sum(cers) / len(cers)
            m_cc = sum(cecs) / len(cecs)
            s_cc = math.sqrt(sum((v - m_cc) ** 2 for v in cecs) / max(1, len(cecs) - 1))
            entry = {
                "acc_mean": round(m_a, 5), "acc_std": round(s_a, 5),
                "ce_raw_mean": round(m_cr, 5),
                "ce_cal_mean": round(m_cc, 5), "ce_cal_std": round(s_cc, 5),
            }
            if "probe" in per_seed[k][0][sp]:
                pj = [r[sp]["probe"]["joint"] for r in per_seed[k]]
                p1a = [r[sp]["probe"]["b1"] for r in per_seed[k]]
                p2a = [r[sp]["probe"]["b2"] for r in per_seed[k]]
                entry["probe_joint_mean"] = round(sum(pj) / len(pj), 4)
                entry["probe_b1_mean"] = round(sum(p1a) / len(p1a), 4)
                entry["probe_b2_mean"] = round(sum(p2a) / len(p2a), 4)
            agg[k][sp] = entry

    paired = {}
    for hero in ("Bus_L2_CumMoE_Linear", "Bus_MultiDepth_CumMoE_Linear", "LatentTransformer_Pure", "LatentTransformer_Hybrid"):
        paired[hero] = {}
        for ctrl in ("SoloPoE_gate", "LateFusion_MLP", "MatchedLoRA_B", "Bus_MSE_Ridge_RoutedMoE", "Bus_L2_CumMoE_WrongDonor", "Bus_L2_CumAttn_Linear", "Bus_L2_Resid_Linear", "LatentTransformer_WrongDonor"):
            paired[hero][f"vs_{ctrl}"] = {
                "unseen_acc": _paired_t([r["unseen_b"]["acc"] for r in per_seed[hero]], [r["unseen_b"]["acc"] for r in per_seed[ctrl]]),
                "unseen_ce_cal": _paired_t([r["unseen_b"]["ce_cal"] for r in per_seed[hero]], [r["unseen_b"]["ce_cal"] for r in per_seed[ctrl]]),
            }

    summary = {
        "world": {
            "seed": args.world_seed, "n_b1": world.n_b1, "n_b2": world.n_b2, "n_bridge": world.n_bridge,
            "n_ent": world.n_ent, "n_ans": world.n_ans, "chance_acc": round(1.0 / world.n_ans, 5),
            "uniform_ce_bits": round(math.log2(world.n_ans), 5),
            "n_b_train": len(world.b_train), "n_b_val": len(world.b_val), "n_b_test": len(world.b_test),
            "n_unseen_test_queries": len(splits["unseen_b"]["x"]),
        },
        "cfg": {"d_model": cfg.d_model, "n_layers": cfg.n_layers, "n_experts": cfg.n_experts, "top_k": cfg.top_k, "d_expert": cfg.d_expert},
        "donor_a_diag": diag_a,
        "receiver_b_diag": diag_b,
        "probe_b_diag": probe_b_diag,
        "donor_probe_diag": donor_probe_diag,
        "solo_arms": solo_arms,
        "agg": agg,
        "paired_unseen_b": paired,
        "per_seed": per_seed,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / "split_compose_v4_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== TOY SPLIT-COMPOSITION v4 SUMMARY (5 seeds, UNSEEN_B: 24 held-out bridges, 768 queries, chance=3.125%, uniform=5.000 bits) ===", flush=True)
    for k in ("A_solo", "B_solo", "SoloPoE_50"):
        u = solo_arms[k]["unseen_b"]; s = solo_arms[k]["seen_b"]
        print(f"  {k:30s} | unseen_acc={u['acc']*100:5.2f}%  cal_CE={u['ce_cal']:.3f}  raw_CE={u['ce_raw']:.3f} | seen_acc={s['acc']*100:5.2f}%", flush=True)
    for k in arm_names:
        u = agg[k]["unseen_b"]; s = agg[k]["seen_b"]
        pr_s = f"  probe={u['probe_joint_mean']*100:5.2f}% (b1={u['probe_b1_mean']*100:4.1f}/b2={u['probe_b2_mean']*100:4.1f})" if "probe_joint_mean" in u else ""
        print(f"  {k:30s} | unseen_acc={u['acc_mean']*100:5.2f}%±{u['acc_std']*100:4.2f}%  cal_CE={u['ce_cal_mean']:.3f}±{u['ce_cal_std']:.3f}  raw_CE={u['ce_raw_mean']:.3f} | seen_acc={s['acc_mean']*100:5.2f}%{pr_s}", flush=True)
    print(f"Saved {out_dir / 'split_compose_v4_summary.json'} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
