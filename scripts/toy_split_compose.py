"""Toy-Scale Split Compositional Two-Hop Super-Additivity Benchmark (Round-4 Leap E + C + D).

Trains BOTH standalone 6-layer MoEs (`Donor A` and `Receiver B`, independent random seeds) until
BOTH grok their own held-out-op two-hop composition circuits (`>92-96%`), verifies Donor A's
routed MoE stores factored `(b1, b2)` linearly on COMP, then runs ALL arms across 5 seeds on:
- ``test_seen_b``: 40 unseen Donor-A entities mapping to seen bridge pairs (320 queries)
- ``test_unseen_b`` (**PRIMARY ZERO-LOOPHOLE TEST**): 64 unseen Donor-A entities mapping to 16
  HELD-OUT bridge pairs ``b_test`` whose i.i.d. random answers ``G_B(b_test, op)`` exist ONLY
  inside frozen Receiver B's upper layers (512 queries; chance = 1/32 = 3.125%).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python -u \\
      scripts/toy_split_compose.py --out-dir results/toy_compose_v3 --seeds 0,1,2,3,4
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

from blammoe.toy import compose as tc
from blammoe.toy.moe import load as load_toy, save as save_toy

LN2 = math.log(2.0)


def _acc_and_ce(logits_ans: torch.Tensor, y_tok: torch.Tensor) -> tuple[float, float]:
    y_idx = y_tok - tc.ANS_BASE
    acc = float((logits_ans.argmax(-1) == y_idx).float().mean())
    ce = float(F.cross_entropy(logits_ans.float(), y_idx) / LN2)
    return acc, ce


def _mean_ci(vals: list[float]) -> dict:
    n = len(vals)
    m = sum(vals) / max(1, n)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / max(1, n - 1)) if n > 1 else 0.0
    return {"mean": round(m, 4), "sd": round(sd, 4), "min": round(min(vals), 4), "max": round(max(vals), 4), "per_seed": [round(v, 4) for v in vals]}


def _train_module(
    mod: nn.Module,
    n_train: int,
    forward_loss_fn,
    eval_val_acc_fn,
    *,
    steps: int = 1000,
    batch_size: int = 256,
    lr: float = 4e-3,
    weight_decay: float = 0.15,
    val_every: int = 50,
    seed: int = 0,
) -> dict:
    torch.manual_seed(seed)
    params = [p for p in mod.parameters() if p.requires_grad]
    dev = params[0].device if params else torch.device("cpu")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    gen = torch.Generator(device=dev).manual_seed(seed + 13)
    best_val = -1.0
    best_step = 0
    best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps)
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        ix = torch.randint(0, n_train, (min(batch_size, n_train),), generator=gen, device=dev)
        mod.train()
        opt.zero_grad(set_to_none=True)
        loss = forward_loss_fn(ix)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % val_every == 0 or step == steps:
            mod.eval()
            with torch.no_grad():
                va = eval_val_acc_fn()
            if va > best_val:
                best_val = va
                best_step = step
                best_state = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    mod.eval()
    return {"best_step": best_step, "best_val_acc": round(best_val, 4)}


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy Split Compositional Super-Additivity Benchmark (Both Models Grokked)")
    ap.add_argument("--out-dir", default="results/toy_compose_v3")
    ap.add_argument("--world-seed", type=int, default=42)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--pretrain-steps-a", type=int, default=28000)
    ap.add_argument("--pretrain-steps-b", type=int, default=20000)
    ap.add_argument("--trans-steps", type=int, default=1000)
    ap.add_argument("--rank", type=int, default=32)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = tc.SplitComposeWorld.build(seed=args.world_seed)
    cfg = tc.make_toy_cfg(n_layers=6, d_model=128, n_experts=8, top_k=2, d_expert=256)
    inject_layers = [0, 1, 2]
    donor_layers = [0, 1, 2]
    hub_layer = 2
    probe_layer = 2

    pa, pb = out_dir / "donor_a.pt", out_dir / "receiver_b.pt"
    if pa.exists():
        print(f"[compose] Loading cached Donor A from {pa}...", flush=True)
        model_a, ma_extra = load_toy(pa, dev)
        diag_a = ma_extra["diag"]
    else:
        print(f"[compose] Pretraining Donor A ({args.pretrain_steps_a} steps, seed=303) to grok >=96% on {dev}...", flush=True)
        model_a, diag_a = tc.pretrain_donor_a(world, cfg, dev, steps=args.pretrain_steps_a, seed=303)
        save_toy(model_a, pa, diag=diag_a, world_seed=args.world_seed)

    if pb.exists():
        print(f"[compose] Loading cached Receiver B from {pb}...", flush=True)
        model_b, mb_extra = load_toy(pb, dev)
        diag_b = mb_extra["diag"]
    else:
        print(f"[compose] Pretraining Receiver B ({args.pretrain_steps_b} steps, seed=202) to grok >=96% on {dev}...", flush=True)
        model_b, diag_b = tc.pretrain_receiver_b(world, cfg, dev, steps=args.pretrain_steps_b, seed=202)
        save_toy(model_b, pb, diag=diag_b, world_seed=args.world_seed)

    for p in list(model_a.parameters()) + list(model_b.parameters()):
        p.requires_grad_(False)
    print(f"  Donor A diag   : {diag_a}", flush=True)
    print(f"  Receiver B diag: {diag_b}", flush=True)

    p_b1, p_b2, probe_diag = tc.train_zero_shot_bridge_probe(model_b, world, probe_layer, dev)
    print(f"  Zero-shot B-only bridge probe (L{probe_layer} on ENT_B): {probe_diag}", flush=True)

    ds_tr = world.comp_dataset(world.e_train, is_a_entity=True, use_g_b=True)
    ds_va = world.comp_dataset(world.e_val, is_a_entity=True, use_g_b=True)
    ds_seen_b = world.comp_dataset(world.e_test_seen_b, is_a_entity=True, use_g_b=True)
    ds_unseen_b = world.comp_dataset(world.e_test_unseen_b, is_a_entity=True, use_g_b=True)
    splits = {
        "train": {k: v.to(dev) for k, v in ds_tr.items()},
        "val": {k: v.to(dev) for k, v in ds_va.items()},
        "test_seen_b": {k: v.to(dev) for k, v in ds_seen_b.items()},
        "test_unseen_b": {k: v.to(dev) for k, v in ds_unseen_b.items()},
    }

    donor_cache, b_solo_cache = {}, {}
    with torch.no_grad():
        for sp_name, ds in splits.items():
            moe_a, attn_a, ha_fin, la_full = tc.extract_donor_routed_moe(model_a, ds["x"], donor_layers, return_attn=True)
            _, ha_l2 = tc.fast_toy_forward(model_a, ds["x"], capture_layer=hub_layer)
            lb_full, hb_l2 = tc.forward_receiver_with_injector(model_b, ds["x"], lambda li, h: h, capture_layer=probe_layer)
            T = ds["x"].shape[1]
            causal = torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
            xb = model_b.tok(ds["x"]) + model_b.pos(torch.arange(T, device=dev))
            for blk in model_b.layers:
                xb = blk(xb, causal)
            hb_fin = model_b.ln_f(xb)

            cum_moe = sum(moe_a[dl] for dl in donor_layers)    # [B, T, D] 100% routed-only MoE!
            cum_attn = sum(attn_a[dl] for dl in donor_layers)  # [B, T, D] attention-only control!
            n_sp = len(ds["x"])
            perm_w = torch.roll(torch.arange(n_sp, device=dev), shifts=max(1, n_sp // 3))
            donor_cache[sp_name] = {
                "moe": moe_a,
                "cum_moe": cum_moe,
                "cum_moe_wr": cum_moe[perm_w],
                "cum_attn": cum_attn,
                "resid_l2": ha_l2.detach(),
                "h_fin": ha_fin[:, -1, :],
                "logp_ans": F.log_softmax(la_full[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], dim=-1),
            }
            b_solo_cache[sp_name] = {
                "h_fin": hb_fin[:, -1, :], "h_probe": hb_l2[:, -1, :],
                "logp_ans": F.log_softmax(lb_full[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], dim=-1),
            }

    # Diagnostic: Donor A linear (b1, b2) probe on UNSEEN_B COMP (cum_moe vs cum_attn vs resid_l2)
    donor_probes = {}
    for feat_name in ("cum_moe", "cum_attn", "resid_l2"):
        H_tr = donor_cache["train"][feat_name][:, -1, :]
        H_un = donor_cache["test_unseen_b"][feat_name][:, -1, :]
        pa1, pa2 = nn.Linear(cfg.d_model, tc.N_B1).to(dev), nn.Linear(cfg.d_model, tc.N_B2).to(dev)
        opt_pa = torch.optim.AdamW(list(pa1.parameters()) + list(pa2.parameters()), lr=2e-2, weight_decay=0.1)
        for _ in range(400):
            opt_pa.zero_grad()
            (F.cross_entropy(pa1(H_tr), splits["train"]["b1"]) + F.cross_entropy(pa2(H_tr), splits["train"]["b2"])).backward()
            opt_pa.step()
        with torch.no_grad():
            ok1 = pa1(H_un).argmax(-1) == splits["test_unseen_b"]["b1"]
            ok2 = pa2(H_un).argmax(-1) == splits["test_unseen_b"]["b2"]
            donor_probes[feat_name] = {"b1": round(float(ok1.float().mean()), 4), "b2": round(float(ok2.float().mean()), 4), "joint_b": round(float((ok1 & ok2).float().mean()), 4)}
    print(f"  Donor A linear (b1, b2) probes on UNSEEN_B COMP: {donor_probes}", flush=True)

    W_ridge, b_ridge = tc.fit_toy_mse_ridge(model_a, model_b, splits["train"]["x"], inject_layers, donor_layers, lam=10.0)

    def _probe_b_acc(h_l2_eq: torch.Tensor, ds: dict[str, torch.Tensor]) -> dict:
        with torch.no_grad():
            ok1 = p_b1(h_l2_eq).argmax(-1) == ds["b1"]
            ok2 = p_b2(h_l2_eq).argmax(-1) == ds["b2"]
            return {"b1": round(float(ok1.float().mean()), 4), "b2": round(float(ok2.float().mean()), 4), "joint_b": round(float((ok1 & ok2).float().mean()), 4)}

    fixed_res = {}
    for sp_name in ("test_seen_b", "test_unseen_b"):
        ds = splits[sp_name]
        la, lb = donor_cache[sp_name]["logp_ans"], b_solo_cache[sp_name]["logp_ans"]
        fixed_res[sp_name] = {
            "A_solo": _acc_and_ce(la, ds["y"])[0],
            "B_solo": _acc_and_ce(lb, ds["y"])[0],
            "SoloPoE_50": _acc_and_ce(F.log_softmax(0.5 * la + 0.5 * lb, dim=-1), ds["y"])[0],
            "B_solo_probe_joint_b": _probe_b_acc(b_solo_cache[sp_name]["h_probe"], ds)["joint_b"],
        }

    arm_names = [
        "SoloPoE_gate",
        "LateFusion_MLP",
        "Bus_L2_CumMoE_Linear",
        "Bus_L2_CumMoE_WrongDonor",
        "Bus_L2_CumAttn_Linear",
        "Bus_L2_Resid_Linear",
        "Bus_EndToEnd_Nonlinear",
        "Bus_MSE_Ridge_RoutedMoE",
        "LeapC_LiveExpertInvoke",
        "LeapC_RandomExperts",
        "LeapC_ShuffledExpertIDs",
        "LeapC_MatchedLoRA_B",
    ]
    acc_by_sp = {sp: {a: [] for a in arm_names} for sp in ("test_seen_b", "test_unseen_b")}
    ce_by_sp = {sp: {a: [] for a in arm_names} for sp in ("test_seen_b", "test_unseen_b")}
    probe_unseen_b = {a: [] for a in arm_names if a not in ("SoloPoE_gate", "LateFusion_MLP")}

    n_tr = len(splits["train"]["x"])
    y_tr_idx = splits["train"]["y"] - tc.ANS_BASE

    def _slice_moe(moe_d: dict[int, torch.Tensor], ix: torch.Tensor) -> dict[int, torch.Tensor]:
        return {dl: t[ix] for dl, t in moe_d.items()}

    for sd in seeds:
        print(f"\n--- Seed {sd} ({args.trans_steps} steps, rank={args.rank}) ---", flush=True)
        # 1) SoloPoE_gate
        sg = tc.SoloPoEGateToy().to(dev)
        _train_module(
            sg, n_tr,
            lambda ix: F.nll_loss(sg(donor_cache["train"]["logp_ans"][ix], b_solo_cache["train"]["logp_ans"][ix]), y_tr_idx[ix]),
            lambda: _acc_and_ce(sg(donor_cache["val"]["logp_ans"], b_solo_cache["val"]["logp_ans"]), splits["val"]["y"])[0],
            steps=400, lr=5e-3, weight_decay=0.05, seed=sd,
        )
        for sp in ("test_seen_b", "test_unseen_b"):
            with torch.no_grad():
                a, c = _acc_and_ce(sg(donor_cache[sp]["logp_ans"], b_solo_cache[sp]["logp_ans"]), splits[sp]["y"])
            acc_by_sp[sp]["SoloPoE_gate"].append(a); ce_by_sp[sp]["SoloPoE_gate"].append(c)

        # 2) LateFusion_MLP (oracle final hidden states + logits!)
        lf = tc.LateFusionToyHead(cfg.d_model).to(dev)
        _train_module(
            lf, n_tr,
            lambda ix: F.cross_entropy(lf(donor_cache["train"]["h_fin"][ix], b_solo_cache["train"]["h_fin"][ix], donor_cache["train"]["logp_ans"][ix], b_solo_cache["train"]["logp_ans"][ix]), y_tr_idx[ix]),
            lambda: _acc_and_ce(lf(donor_cache["val"]["h_fin"], b_solo_cache["val"]["h_fin"], donor_cache["val"]["logp_ans"], b_solo_cache["val"]["logp_ans"]), splits["val"]["y"])[0],
            steps=600, lr=3e-3, weight_decay=0.05, seed=sd,
        )
        for sp in ("test_seen_b", "test_unseen_b"):
            with torch.no_grad():
                a, c = _acc_and_ce(lf(donor_cache[sp]["h_fin"], b_solo_cache[sp]["h_fin"], donor_cache[sp]["logp_ans"], b_solo_cache[sp]["logp_ans"]), splits[sp]["y"])
            acc_by_sp[sp]["LateFusion_MLP"].append(a); ce_by_sp[sp]["LateFusion_MLP"].append(c)

        # 3) Single-Hub L2 Low-Rank Linear arms: CumMoE (Rule 8!) vs CumAttn vs Resid_L2!
        for aname, feat_k in (
            ("Bus_L2_CumMoE_Linear", "cum_moe"),
            ("Bus_L2_CumAttn_Linear", "cum_attn"),
            ("Bus_L2_Resid_Linear", "resid_l2"),
        ):
            mod = tc.HubLinearLowRankTranslator(hub_layer, cfg.d_model, cfg.d_model, rank=args.rank).to(dev)
            _train_module(
                mod, n_tr,
                lambda ix, _m=mod, _fk=feat_k: F.cross_entropy(
                    tc.forward_receiver_with_injector(model_b, splits["train"]["x"][ix], lambda li, h: _m.inject(li, h, donor_cache["train"][_fk][ix]))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                    y_tr_idx[ix],
                ),
                lambda _m=mod, _fk=feat_k: _acc_and_ce(
                    tc.forward_receiver_with_injector(model_b, splits["val"]["x"], lambda li, h: _m.inject(li, h, donor_cache["val"][_fk]))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                    splits["val"]["y"],
                )[0],
                steps=args.trans_steps, lr=5e-3, weight_decay=0.15, seed=sd,
            )
            for sp in ("test_seen_b", "test_unseen_b"):
                with torch.no_grad():
                    lo, hc = tc.forward_receiver_with_injector(model_b, splits[sp]["x"], lambda li, h: mod.inject(li, h, donor_cache[sp][feat_k]), capture_layer=probe_layer)
                    a, c = _acc_and_ce(lo[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits[sp]["y"])
                    acc_by_sp[sp][aname].append(a); ce_by_sp[sp][aname].append(c)
                    if sp == "test_unseen_b":
                        probe_unseen_b[aname].append(_probe_b_acc(hc[:, -1, :], splits[sp])["joint_b"])
                    if aname == "Bus_L2_CumMoE_Linear":
                        lo_w, hc_w = tc.forward_receiver_with_injector(model_b, splits[sp]["x"], lambda li, h: mod.inject(li, h, donor_cache[sp]["cum_moe_wr"]), capture_layer=probe_layer)
                        aw, cw = _acc_and_ce(lo_w[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits[sp]["y"])
                        acc_by_sp[sp]["Bus_L2_CumMoE_WrongDonor"].append(aw); ce_by_sp[sp]["Bus_L2_CumMoE_WrongDonor"].append(cw)
                        if sp == "test_unseen_b":
                            probe_unseen_b["Bus_L2_CumMoE_WrongDonor"].append(_probe_b_acc(hc_w[:, -1, :], splits[sp])["joint_b"])

        # 4) Bus_EndToEnd_Nonlinear
        bus_e2e = tc.RoutedMoEBusTranslator(inject_layers, donor_layers, cfg.d_model, rank=args.rank, linear_only=False).to(dev)
        _train_module(
            bus_e2e, n_tr,
            lambda ix: F.cross_entropy(
                tc.forward_receiver_with_injector(model_b, splits["train"]["x"][ix], lambda li, h: bus_e2e.inject(li, h, _slice_moe(donor_cache["train"]["moe"], ix)))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                y_tr_idx[ix],
            ),
            lambda: _acc_and_ce(
                tc.forward_receiver_with_injector(model_b, splits["val"]["x"], lambda li, h: bus_e2e.inject(li, h, donor_cache["val"]["moe"]))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                splits["val"]["y"],
            )[0],
            steps=args.trans_steps, lr=3e-3, weight_decay=0.10, seed=sd,
        )
        for sp in ("test_seen_b", "test_unseen_b"):
            with torch.no_grad():
                lo, hc = tc.forward_receiver_with_injector(model_b, splits[sp]["x"], lambda li, h: bus_e2e.inject(li, h, donor_cache[sp]["moe"]), capture_layer=probe_layer)
                a, c = _acc_and_ce(lo[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits[sp]["y"])
                acc_by_sp[sp]["Bus_EndToEnd_Nonlinear"].append(a); ce_by_sp[sp]["Bus_EndToEnd_Nonlinear"].append(c)
                if sp == "test_unseen_b":
                    probe_unseen_b["Bus_EndToEnd_Nonlinear"].append(_probe_b_acc(hc[:, -1, :], splits[sp])["joint_b"])

        # 5) Bus_MSE_Ridge_RoutedMoE
        bus_mse = tc.RoutedMoEBusTranslator(inject_layers, donor_layers, cfg.d_model, use_mse_ridge=True, W_ridge=W_ridge, b_ridge=b_ridge).to(dev)
        _train_module(
            bus_mse, n_tr,
            lambda ix: F.cross_entropy(
                tc.forward_receiver_with_injector(model_b, splits["train"]["x"][ix], lambda li, h: bus_mse.inject(li, h, _slice_moe(donor_cache["train"]["moe"], ix)))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                y_tr_idx[ix],
            ),
            lambda: _acc_and_ce(
                tc.forward_receiver_with_injector(model_b, splits["val"]["x"], lambda li, h: bus_mse.inject(li, h, donor_cache["val"]["moe"]))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                splits["val"]["y"],
            )[0],
            steps=args.trans_steps, lr=5e-3, weight_decay=0.05, seed=sd,
        )
        for sp in ("test_seen_b", "test_unseen_b"):
            with torch.no_grad():
                lo, hc = tc.forward_receiver_with_injector(model_b, splits[sp]["x"], lambda li, h: bus_mse.inject(li, h, donor_cache[sp]["moe"]), capture_layer=probe_layer)
                a, c = _acc_and_ce(lo[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits[sp]["y"])
                acc_by_sp[sp]["Bus_MSE_Ridge_RoutedMoE"].append(a); ce_by_sp[sp]["Bus_MSE_Ridge_RoutedMoE"].append(c)
                if sp == "test_unseen_b":
                    probe_unseen_b["Bus_MSE_Ridge_RoutedMoE"].append(_probe_b_acc(hc[:, -1, :], splits[sp])["joint_b"])

        # 6) Leap C arms
        for aname, mode in (
            ("LeapC_LiveExpertInvoke", "real"),
            ("LeapC_RandomExperts", "random_experts"),
            ("LeapC_ShuffledExpertIDs", "shuffled_ids"),
            ("LeapC_MatchedLoRA_B", "matched_lora"),
        ):
            lc_mod = tc.LeapCLiveExpertInvoker(model_a, inject_layers, cfg.d_model, top_k=cfg.top_k, mode=mode, seed=sd).to(dev)
            _train_module(
                lc_mod, n_tr,
                lambda ix, _m=lc_mod: F.cross_entropy(
                    tc.forward_receiver_with_injector(model_b, splits["train"]["x"][ix], lambda li, h: _m.inject(li, h))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                    y_tr_idx[ix],
                ),
                lambda _m=lc_mod: _acc_and_ce(
                    tc.forward_receiver_with_injector(model_b, splits["val"]["x"], lambda li, h: _m.inject(li, h))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                    splits["val"]["y"],
                )[0],
                steps=args.trans_steps, lr=3e-3, weight_decay=0.10, seed=sd,
            )
            for sp in ("test_seen_b", "test_unseen_b"):
                with torch.no_grad():
                    lo, hc = tc.forward_receiver_with_injector(model_b, splits[sp]["x"], lambda li, h: lc_mod.inject(li, h), capture_layer=probe_layer)
                    a, c = _acc_and_ce(lo[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits[sp]["y"])
                    acc_by_sp[sp][aname].append(a); ce_by_sp[sp][aname].append(c)
                    if sp == "test_unseen_b":
                        probe_unseen_b[aname].append(_probe_b_acc(hc[:, -1, :], splits[sp])["joint_b"])

        print(
            f"  [unseen_b s{sd}] CumMoE={acc_by_sp['test_unseen_b']['Bus_L2_CumMoE_Linear'][-1]:.3f} "
            f"(probe={probe_unseen_b['Bus_L2_CumMoE_Linear'][-1]:.3f}) | "
            f"CumAttn={acc_by_sp['test_unseen_b']['Bus_L2_CumAttn_Linear'][-1]:.3f} | "
            f"Resid={acc_by_sp['test_unseen_b']['Bus_L2_Resid_Linear'][-1]:.3f} | "
            f"Wrong={acc_by_sp['test_unseen_b']['Bus_L2_CumMoE_WrongDonor'][-1]:.3f} | "
            f"MSE={acc_by_sp['test_unseen_b']['Bus_MSE_Ridge_RoutedMoE'][-1]:.3f} | "
            f"LateFus={acc_by_sp['test_unseen_b']['LateFusion_MLP'][-1]:.3f} | "
            f"LeapC={acc_by_sp['test_unseen_b']['LeapC_LiveExpertInvoke'][-1]:.3f}",
            flush=True,
        )

    summary = {
        "world_seed": args.world_seed, "seeds": seeds,
        "chance_acc": round(1.0 / tc.N_ANS, 4), "chance_joint_b": round(1.0 / tc.N_BRIDGE, 4),
        "donor_a_diag": diag_a, "receiver_b_diag": diag_b,
        "donor_probes_unseen_b": donor_probes,
        "bridge_probe_diag": probe_diag,
        "fixed_baselines": fixed_res,
        "test_seen_b": {a: {"acc": _mean_ci(acc_by_sp["test_seen_b"][a]), "ce_bits": _mean_ci(ce_by_sp["test_seen_b"][a])} for a in arm_names},
        "test_unseen_b": {a: {"acc": _mean_ci(acc_by_sp["test_unseen_b"][a]), "ce_bits": _mean_ci(ce_by_sp["test_unseen_b"][a])} for a in arm_names},
        "zero_shot_bridge_probe_unseen_b": {k: _mean_ci(v) for k, v in probe_unseen_b.items()},
        "elapsed_s": round(time.time() - t0, 1),
    }

    print(f"\n================ TOY SPLIT-COMPOSITION V3 (BOTH GROKKED + HUB L2 LINEAR, {len(seeds)} seeds, chance={1/tc.N_ANS:.3%}) ================", flush=True)
    print(f"  FIXED (unseen_b): A_solo={fixed_res['test_unseen_b']['A_solo']:.3%} | B_solo={fixed_res['test_unseen_b']['B_solo']:.3%} | SoloPoE_50={fixed_res['test_unseen_b']['SoloPoE_50']:.3%} | B_solo_probe_b={fixed_res['test_unseen_b']['B_solo_probe_joint_b']:.3%}", flush=True)
    for a in arm_names:
        u = summary["test_unseen_b"][a]["acc"]
        s = summary["test_seen_b"][a]["acc"]
        pr = f" | zero-shot probe_b={summary['zero_shot_bridge_probe_unseen_b'][a]['mean']:.3%}" if a in probe_unseen_b else ""
        print(f"  {a:26s}: unseen_b={u['mean']:.3%} (±{u['sd']:.3%}) | seen_b={s['mean']:.3%}{pr}", flush=True)

    out_p = out_dir / "split_compose_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved -> {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
