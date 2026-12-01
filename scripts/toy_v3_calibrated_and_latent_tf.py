"""Toy v3 Calibrated-CE + 4-Layer Vertically-Causal Latent Transformer Follow-Up.

Loads the ALREADY-CACHED grokked Toy v3 checkpoints (`results/toy_compose_v3/{donor_a.pt, receiver_b.pt}`,
`d_model=128`, `8x8=64` bridges, chance=3.125%, uniform CE=5.000 bits) and adds:
  1. Validation-temperature calibrated CE (`ce_cal`) alongside accuracy on ALL key arms so we test
     whether our 8.36% (5/5-seed) toy super-additivity ALSO strictly beats `SoloPoE_gate` and
     `LateFusion_MLP` on calibrated cross-entropy (`< 5.000` bits)!
  2. True 4-Layer Vertically-Causal `ToyLatentTransformerTranslator` (pure & hybrid) evaluated
     head-to-head against `Bus_L2_CumMoE_Linear`, `Bus_L2_CumAttn_Linear`, `Bus_L2_WrongDonor`,
     `SoloPoE_gate`, and `LateFusion_MLP` across all 5 seeds with paired t-tests.

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 PYTHONPATH=. .venv/bin/python -u \\
      scripts/toy_v3_calibrated_and_latent_tf.py --out-dir results/toy_compose_v3 --seeds 0,1,2,3,4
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
from blammoe.toy.moe import load as load_toy

LN2 = math.log(2.0)


def _paired_t(a: list[float], b: list[float]) -> dict:
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mu = sum(d) / max(1, n)
    sd = math.sqrt(sum((v - mu) ** 2 for v in d) / max(1, n - 1)) if n > 1 else 0.0
    t = mu / (sd / math.sqrt(n)) if sd > 1e-12 else (99.0 if mu > 0 else (-99.0 if mu < 0 else 0.0))
    return {
        "diff": round(mu, 5), "sd": round(sd, 5), "t": round(t, 2),
        "wins_gt": sum(x > y for x, y in zip(a, b)),
        "wins_lt": sum(x < y for x, y in zip(a, b)),
        "n": n,
    }


def _score(logits: torch.Tensor, y_tok: torch.Tensor, temp: float = 1.0) -> dict:
    y = y_tok - tc.ANS_BASE
    return {
        "acc": round(float((logits.argmax(-1) == y).float().mean()), 5),
        "ce_raw": round(float(F.cross_entropy(logits.float(), y) / LN2), 5),
        "ce_cal": round(float(F.cross_entropy(logits.float() / temp, y) / LN2), 5),
    }


def _train_val_acc(
    mod: nn.Module,
    n_train: int,
    loss_fn,
    val_logits_fn,
    y_val_idx: torch.Tensor,
    *,
    steps: int = 1000,
    bs: int = 256,
    lr: float = 4e-3,
    wd: float = 0.15,
    val_every: int = 50,
    seed: int = 0,
) -> float:
    torch.manual_seed(seed)
    params = [p for p in mod.parameters() if p.requires_grad]
    dev = params[0].device
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    gen = torch.Generator(device=dev).manual_seed(seed + 13)
    best_sc = -1e9
    best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps)
        cur_lr = lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        ix = torch.randint(0, n_train, (min(bs, n_train),), generator=gen, device=dev)
        mod.train()
        opt.zero_grad(set_to_none=True)
        loss = loss_fn(ix)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if step % val_every == 0 or step == steps:
            mod.eval()
            with torch.no_grad():
                lv = val_logits_fn()
                va = float((lv.argmax(-1) == y_val_idx).float().mean())
            tv = tc.fit_val_temperature(lv, y_val_idx, steps=60)
            with torch.no_grad():
                vc = float(F.cross_entropy(lv / tv, y_val_idx))
            sc = va - 1e-3 * vc
            if sc > best_sc:
                best_sc = sc
                best_st = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    mod.load_state_dict({k: v.to(dev) for k, v in best_st.items()})
    mod.eval()
    with torch.no_grad():
        lv = val_logits_fn()
    return tc.fit_val_temperature(lv, y_val_idx)


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy v3 Calibrated-CE + 4-Layer Vertically-Causal Latent Transformer")
    ap.add_argument("--out-dir", default="results/toy_compose_v3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--trans-steps", type=int, default=1000)
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    world = tc.SplitComposeWorld.build(seed=42)
    model_a, _ = load_toy(out_dir / "donor_a.pt", dev)
    model_b, _ = load_toy(out_dir / "receiver_b.pt", dev)
    for p in list(model_a.parameters()) + list(model_b.parameters()):
        p.requires_grad_(False)
    d_model = model_a.cfg.d_model
    inject_layers = [0, 1, 2]
    donor_layers = [0, 1, 2]
    hub_layer = 2

    p_b1, p_b2, probe_diag = tc.train_zero_shot_bridge_probe(model_b, world, hub_layer, dev)
    splits = {
        sp: {k: v.to(dev) for k, v in world.comp_dataset(ents, is_a_entity=True, use_g_b=True).items()}
        for sp, ents in [
            ("train", world.e_train), ("val", world.e_val),
            ("test_seen_b", world.e_test_seen_b), ("test_unseen_b", world.e_test_unseen_b),
        ]
    }
    n_tr = len(splits["train"]["x"])
    y_tr = splits["train"]["y"] - tc.ANS_BASE
    y_va = splits["val"]["y"] - tc.ANS_BASE

    donor_cache, b_cache = {}, {}
    with torch.no_grad():
        for sp, ds in splits.items():
            moe_a, attn_a, ha_fin, la_full = tc.extract_donor_routed_moe(model_a, ds["x"], donor_layers, return_attn=True)
            lb_full, _ = tc.forward_receiver_with_injector(model_b, ds["x"], lambda li, h: h)
            T = ds["x"].shape[1]
            causal = torch.ones(T, T, dtype=torch.bool, device=dev).triu(1)
            xb = model_b.tok(ds["x"]) + model_b.pos(torch.arange(T, device=dev))
            for blk in model_b.layers:
                xb = blk(xb, causal)
            hb_fin = model_b.ln_f(xb)
            cum_moe = sum(moe_a[dl] for dl in donor_layers)
            cum_attn = sum(attn_a[dl] for dl in donor_layers)
            moe_stack = torch.stack([moe_a[dl] for dl in donor_layers], dim=2)  # [B, T, K, D]
            perm = torch.roll(torch.arange(len(ds["x"]), device=dev), shifts=max(1, len(ds["x"]) // 3))
            donor_cache[sp] = {
                "moe": moe_a,
                "cum_moe": cum_moe, "cum_moe_wr": cum_moe[perm], "cum_attn": cum_attn,
                "h_fin": ha_fin[:, -1, :],
                "logp": F.log_softmax(la_full[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], -1),
            }
            b_cache[sp] = {
                "h_fin": hb_fin[:, -1, :],
                "logp": F.log_softmax(lb_full[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], -1),
            }

    def _probe_joint(h_l2: torch.Tensor, ds: dict[str, torch.Tensor]) -> float:
        with torch.no_grad():
            return round(float(((p_b1(h_l2).argmax(-1) == ds["b1"]) & (p_b2(h_l2).argmax(-1) == ds["b2"])).float().mean()), 4)

    arms = [
        "SoloPoE_gate",
        "LateFusion_MLP",
        "Bus_L2_CumMoE_WrongDonor",
        "Bus_L2_CumAttn_Linear",
        "Bus_L2_CumMoE_Linear",
        "LatentTransformer_4L_Pure",
        "LatentTransformer_4L_Hybrid",
    ]
    res = {a: [] for a in arms}

    for sd in seeds:
        # (1) SoloPoE_gate
        sg = tc.SoloPoEGateToy().to(dev)
        tv = _train_val_acc(
            sg, n_tr,
            lambda ix: F.nll_loss(sg(donor_cache["train"]["logp"][ix], b_cache["train"]["logp"][ix]), y_tr[ix]),
            lambda: sg(donor_cache["val"]["logp"], b_cache["val"]["logp"]),
            y_va, steps=400, lr=5e-3, wd=0.05, seed=sd,
        )
        with torch.no_grad():
            res["SoloPoE_gate"].append({
                "val_temp": round(tv, 4),
                "seen_b": _score(sg(donor_cache["test_seen_b"]["logp"], b_cache["test_seen_b"]["logp"]), splits["test_seen_b"]["y"], tv),
                "unseen_b": _score(sg(donor_cache["test_unseen_b"]["logp"], b_cache["test_unseen_b"]["logp"]), splits["test_unseen_b"]["y"], tv),
            })

        # (2) LateFusion_MLP
        lf = tc.LateFusionToyHead(d_model).to(dev)
        tv = _train_val_acc(
            lf, n_tr,
            lambda ix: F.cross_entropy(lf(donor_cache["train"]["h_fin"][ix], b_cache["train"]["h_fin"][ix], donor_cache["train"]["logp"][ix], b_cache["train"]["logp"][ix]), y_tr[ix]),
            lambda: lf(donor_cache["val"]["h_fin"], b_cache["val"]["h_fin"], donor_cache["val"]["logp"], b_cache["val"]["logp"]),
            y_va, steps=600, lr=3e-3, wd=0.05, seed=sd,
        )
        with torch.no_grad():
            res["LateFusion_MLP"].append({
                "val_temp": round(tv, 4),
                "seen_b": _score(lf(donor_cache["test_seen_b"]["h_fin"], b_cache["test_seen_b"]["h_fin"], donor_cache["test_seen_b"]["logp"], b_cache["test_seen_b"]["logp"]), splits["test_seen_b"]["y"], tv),
                "unseen_b": _score(lf(donor_cache["test_unseen_b"]["h_fin"], b_cache["test_unseen_b"]["h_fin"], donor_cache["test_unseen_b"]["logp"], b_cache["test_unseen_b"]["logp"]), splits["test_unseen_b"]["y"], tv),
            })

        # (3) Bus_L2_CumMoE_Linear + WrongDonor + CumAttn
        for aname, fk in [("Bus_L2_CumAttn_Linear", "cum_attn"), ("Bus_L2_CumMoE_Linear", "cum_moe")]:
            mod = tc.HubLinearLowRankTranslator(hub_layer, d_model, d_model, rank=32).to(dev)
            tv = _train_val_acc(
                mod, n_tr,
                lambda ix, _m=mod, _f=fk: F.cross_entropy(
                    tc.forward_receiver_with_injector(model_b, splits["train"]["x"][ix], lambda li, h: _m.inject(li, h, donor_cache["train"][_f][ix]))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                    y_tr[ix],
                ),
                lambda _m=mod, _f=fk: tc.forward_receiver_with_injector(model_b, splits["val"]["x"], lambda li, h: _m.inject(li, h, donor_cache["val"][_f]))[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                y_va, steps=args.trans_steps, lr=5e-3, wd=0.15, seed=sd,
            )
            with torch.no_grad():
                lo_s, _ = tc.forward_receiver_with_injector(model_b, splits["test_seen_b"]["x"], lambda li, h: mod.inject(li, h, donor_cache["test_seen_b"][fk]))
                lo_u, hc_u = tc.forward_receiver_with_injector(model_b, splits["test_unseen_b"]["x"], lambda li, h: mod.inject(li, h, donor_cache["test_unseen_b"][fk]), capture_layer=hub_layer)
                res[aname].append({
                    "val_temp": round(tv, 4),
                    "seen_b": _score(lo_s[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits["test_seen_b"]["y"], tv),
                    "unseen_b": {**_score(lo_u[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits["test_unseen_b"]["y"], tv), "probe": _probe_joint(hc_u[:, -1, :], splits["test_unseen_b"])},
                })
                if aname == "Bus_L2_CumMoE_Linear":
                    lo_ws, _ = tc.forward_receiver_with_injector(model_b, splits["test_seen_b"]["x"], lambda li, h: mod.inject(li, h, donor_cache["test_seen_b"]["cum_moe_wr"]))
                    lo_wu, hc_wu = tc.forward_receiver_with_injector(model_b, splits["test_unseen_b"]["x"], lambda li, h: mod.inject(li, h, donor_cache["test_unseen_b"]["cum_moe_wr"]), capture_layer=hub_layer)
                    res["Bus_L2_CumMoE_WrongDonor"].append({
                        "val_temp": round(tv, 4),
                        "seen_b": _score(lo_ws[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits["test_seen_b"]["y"], tv),
                        "unseen_b": {**_score(lo_wu[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits["test_unseen_b"]["y"], tv), "probe": _probe_joint(hc_wu[:, -1, :], splits["test_unseen_b"])},
                    })

        # (4) 4-Layer Vertically-Causal ToyLatentTransformerTranslator (Pure & Hybrid!)
        for aname, use_bp in [("LatentTransformer_4L_Pure", False), ("LatentTransformer_4L_Hybrid", True)]:
            ltm = tc.ToyLatentTransformerTranslator(
                inject_layers, donor_layers, d_model,
                d_lat=64, n_heads=4, n_enc=2, n_dec=2, rank=32, dropout=0.15,
                linear_bypass=use_bp,
            ).to(dev)

            def _fwd_lt(mod_l, sp_k, ix=None, capture=None):
                x_in = splits[sp_k]["x"] if ix is None else splits[sp_k]["x"][ix]
                hd = donor_cache[sp_k]["moe"] if ix is None else {dl: t[ix] for dl, t in donor_cache[sp_k]["moe"].items()}
                return tc.forward_receiver_with_injector(model_b, x_in, mod_l.make_injector(hd), capture_layer=capture)

            tv = _train_val_acc(
                ltm, n_tr,
                lambda ix, _m=ltm: F.cross_entropy(_fwd_lt(_m, "train", ix)[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], y_tr[ix]),
                lambda _m=ltm: _fwd_lt(_m, "val")[0][:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS],
                y_va, steps=args.trans_steps, lr=2.5e-3, wd=0.15, seed=sd,
            )
            with torch.no_grad():
                lo_s, _ = _fwd_lt(ltm, "test_seen_b")
                lo_u, hc_u = _fwd_lt(ltm, "test_unseen_b", capture=hub_layer)
                res[aname].append({
                    "val_temp": round(tv, 4),
                    "seen_b": _score(lo_s[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits["test_seen_b"]["y"], tv),
                    "unseen_b": {**_score(lo_u[:, -1, tc.ANS_BASE:tc.ANS_BASE + tc.N_ANS], splits["test_unseen_b"]["y"], tv), "probe": _probe_joint(hc_u[:, -1, :], splits["test_unseen_b"])},
                })
        print(
            f"  [toy_v3 cal+LT s{sd}] UNSEEN_B acc/cal_CE: "
            f"SoloGate={res['SoloPoE_gate'][-1]['unseen_b']['acc']*100:4.1f}%/{res['SoloPoE_gate'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"LateFus={res['LateFusion_MLP'][-1]['unseen_b']['acc']*100:4.1f}%/{res['LateFusion_MLP'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"CumMoE_Lin={res['Bus_L2_CumMoE_Linear'][-1]['unseen_b']['acc']*100:4.1f}%/{res['Bus_L2_CumMoE_Linear'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"LT_Pure={res['LatentTransformer_4L_Pure'][-1]['unseen_b']['acc']*100:4.1f}%/{res['LatentTransformer_4L_Pure'][-1]['unseen_b']['ce_cal']:.3f} | "
            f"LT_Hyb={res['LatentTransformer_4L_Hybrid'][-1]['unseen_b']['acc']*100:4.1f}%/{res['LatentTransformer_4L_Hybrid'][-1]['unseen_b']['ce_cal']:.3f}",
            flush=True,
        )

    agg = {}
    for a in arms:
        agg[a] = {}
        for sp in ("seen_b", "unseen_b"):
            accs = [r[sp]["acc"] for r in res[a]]
            cecs = [r[sp]["ce_cal"] for r in res[a]]
            cers = [r[sp]["ce_raw"] for r in res[a]]
            ma = sum(accs) / len(accs)
            sa = math.sqrt(sum((v - ma) ** 2 for v in accs) / max(1, len(accs) - 1))
            mc = sum(cecs) / len(cecs)
            sc = math.sqrt(sum((v - mc) ** 2 for v in cecs) / max(1, len(cecs) - 1))
            d = {"acc_mean": round(ma, 5), "acc_sd": round(sa, 5), "ce_cal_mean": round(mc, 5), "ce_cal_sd": round(sc, 5), "ce_raw_mean": round(sum(cers) / len(cers), 5)}
            if "probe" in res[a][0][sp]:
                d["probe_mean"] = round(sum(r[sp]["probe"] for r in res[a]) / len(res[a]), 4)
            agg[a][sp] = d

    paired = {}
    for hero in ("Bus_L2_CumMoE_Linear", "LatentTransformer_4L_Pure", "LatentTransformer_4L_Hybrid"):
        paired[hero] = {}
        for ctrl in ("SoloPoE_gate", "LateFusion_MLP", "Bus_L2_CumMoE_WrongDonor", "Bus_L2_CumAttn_Linear"):
            paired[hero][f"vs_{ctrl}"] = {
                "unseen_acc": _paired_t([r["unseen_b"]["acc"] for r in res[hero]], [r["unseen_b"]["acc"] for r in res[ctrl]]),
                "unseen_ce_cal": _paired_t([r["unseen_b"]["ce_cal"] for r in res[hero]], [r["unseen_b"]["ce_cal"] for r in res[ctrl]]),
            }

    out = {"seeds": seeds, "chance_acc": 1 / 32, "uniform_ce_bits": 5.0, "probe_diag": probe_diag, "agg": agg, "paired_unseen_b": paired, "per_seed": res, "elapsed_s": round(time.time() - t0, 1)}
    out_p = out_dir / "toy_v3_calibrated_and_latent_tf.json"
    out_p.write_text(json.dumps(out, indent=2))
    print("\n=== TOY V3 CALIBRATED-CE & 4-LAYER LATENT TRANSFORMER (5 seeds, UNSEEN_B, chance=3.125%, uniform=5.000 bits) ===", flush=True)
    for a in arms:
        u = agg[a]["unseen_b"]; s = agg[a]["seen_b"]
        pr = f" | probe={u['probe_mean']*100:4.1f}%" if "probe_mean" in u else ""
        print(f"  {a:28s} | unseen_acc={u['acc_mean']*100:5.2f}%±{u['acc_sd']*100:4.2f}%  cal_CE={u['ce_cal_mean']:.3f}±{u['ce_cal_sd']:.3f} | seen_acc={s['acc_mean']*100:5.2f}%{pr}", flush=True)
    print(f"Saved {out_p} in {out['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
