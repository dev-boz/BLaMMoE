"""3-Seed Dual/Combined Translator Evaluation (`XXS` 28.8k + `L_geom` 1.20M, Q -> N `sealed_v2`).

Evaluates `base`, `XXS`, `L_geom`, `Dual50` (50/50 in-backbone convex residual blend), `DualAdd`
(additive residual sum), and `DualValOpt` (val-selected convex alpha) ALL inside the EXACT SAME
`lt.eval_translators` single-position clean-past path (zero cross-path bf16 drift and zero
multi-sample persistence confound; fixes Round-7 Opus I5).

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/pilot_dual_translator.py configs/pilot_qn.yaml
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot import latent_translator as lt, multidomain as md, probe
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id
from scripts.pilot_all_layers import _stack_family_raw
from scripts.pilot_latent_dt_scale import TIER_SPECS
from scripts.pilot_probe import hf_id_of

LN2 = math.log(2.0)


class DualTranslatorWrapper(nn.Module):
    """Combines two frozen `LatentDecisionTransformer` modules in residual space inside a single
    `lt.eval_translators` pass (`mode='convex'`: `(1-alpha)*h_a + alpha*h_b`; `mode='add'`:
    `h + (h_a - h) + (h_b - h)`)."""

    accepts_raw = True

    def __init__(
        self,
        tr_a: lt.LatentDecisionTransformer,
        tr_b: lt.LatentDecisionTransformer,
        *,
        alpha: float = 0.5,
        mode: str = "convex",
    ):
        super().__init__()
        if mode not in ("convex", "add"):
            raise ValueError(f"mode must be 'convex' or 'add', got {mode!r}")
        self.tr_a = tr_a
        self.tr_b = tr_b
        self.layers = list(tr_a.layers)
        self.alpha = float(alpha)
        self.mode = mode

    def begin_pass(self, h_donor, conf=None, h_donor_raw=None):
        return (
            self.tr_a.begin_pass(h_donor, conf, h_donor_raw=h_donor_raw),
            self.tr_b.begin_pass(h_donor, conf, h_donor_raw=h_donor_raw),
        )

    def step_layer(self, ell: int, h_in: torch.Tensor, state):
        st_a, st_b = state
        ha, ga = self.tr_a.step_layer(ell, h_in, st_a)
        hb, gb = self.tr_b.step_layer(ell, h_in, st_b)
        if self.mode == "convex":
            ho = (1.0 - self.alpha) * ha + self.alpha * hb
            go = (1.0 - self.alpha) * ga + self.alpha * gb
        else:
            ho = h_in.float() + (ha.float() - h_in.float()) + (hb.float() - h_in.float())
            go = (ga + gb).clamp(0.0, 1.0)
        return ho.to(h_in.dtype), go


def _wins_to_eval_inputs(wins: list[dict], vr) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    rows, pos, tgts = [], [], []
    for w in wins:
        ids = vr[int(w["window"])].ids
        rows.append(ids)
        ps = [int(s[0]) for s in w["samples"]]
        pos.append(ps)
        tgts.append([ids[p + 1] for p in ps])
    return rows, pos, tgts


def main() -> int:
    ap = argparse.ArgumentParser(description="3-seed Dual Translator (XXS + L_geom) on Q -> N sealed_v2 (same-path)")
    ap.add_argument("config")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch-windows", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = PilotConfig.from_yaml(args.config)
    out_dir = Path(cfg.out_dir) / "multidomain_v2_nq"
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    plan = json.loads((out_dir / "plan.json").read_text())
    base_ckpt = torch.load(out_dir / "latent_dt_all_seeds_ckpt.pt", map_location="cpu", weights_only=False)
    geom_ckpt = torch.load(out_dir / "latent_dt_scale_geom3s_ckpt.pt", map_location="cpu", weights_only=False)
    rg = torch.load(out_dir / "ridges_moe_cum.pt", map_location="cpu", weights_only=False)

    r_layers = list(base_ckpt["reader_layers"])
    d_layers = list(base_ckpt["donor_layers"])
    d_reader, d_donor, K = int(base_ckpt["d_reader"]), int(base_ckpt["d_donor"]), int(base_ckpt["n_slots"])
    W_eff = {l: rg["W_eff"][l].to(torch.bfloat16) for l in r_layers}
    b_eff = {l: rg["b_eff"][l].to(torch.bfloat16) for l in r_layers}
    del rg

    h_mu, h_rms = base_ckpt["h_mu"], base_ckpt["h_rms"]
    conf_mu, conf_sd = base_ckpt["conf_mu"], base_ckpt["conf_sd"]
    MD = torch.load(out_dir / "donor_all.pt", map_location="cpu", weights_only=False)
    sl = MD["split_lens"]
    n_fit, n_val, n_seal = sl["fit"], sl["val"], sl["sealed_test"]
    val_sl = slice(n_fit, n_fit + n_val)
    seal_sl = slice(n_fit + n_val, n_fit + n_val + n_seal)
    H_raw_all = _stack_family_raw(MD["all"], d_layers, "moe_cum")
    conf_raw_all = MD["all"]["conf"].float()
    del MD
    H_norm_all = ((H_raw_all.float() - h_mu) / h_rms).to(torch.bfloat16).contiguous()
    C_norm_all = ((conf_raw_all - conf_mu) / conf_sd).to(torch.float32).contiguous()
    del conf_raw_all

    Hn_val, Hr_val, Cn_val = H_norm_all[val_sl], H_raw_all[val_sl].to(torch.bfloat16), C_norm_all[val_sl]
    Hn_seal, Hr_seal, Cn_seal = H_norm_all[seal_sl], H_raw_all[seal_sl].to(torch.bfloat16), C_norm_all[seal_sl]
    del H_norm_all, H_raw_all, C_norm_all

    seal_wins = plan["splits"]["sealed_test"]
    val_wins = plan["splits"]["val"]
    seal_srcs = [w["source"] for w in seal_wins for _ in w["samples"]]
    seal_doms = [w["domain"] for w in seal_wins for _ in w["samples"]]
    seal_w = [w["window"] for w in seal_wins for _ in w["samples"]]
    seal_src_map = {w["window"]: w["source"] for w in seal_wins}
    wr_idx, wr_cl = probe.pair_partner(seal_w, seal_src_map, seed=7)
    wt = torch.tensor(wr_idx, dtype=torch.long)
    Hn_wr, Hr_wr, Cn_wr = Hn_seal[wt].contiguous(), Hr_seal[wt].contiguous(), Cn_seal[wt].contiguous()

    train_jl = Path(cfg.train_dir) / "train.jsonl"
    vr = load_views(views_path(train_jl, "n"))
    val_rows, val_pos, val_tgts = _wins_to_eval_inputs(val_wins, vr)
    seal_rows, seal_pos, seal_tgts = _wins_to_eval_inputs(seal_wins, vr)
    del vr
    tok_r = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    pad_r = pad_id(tok_r)

    print(f"[dual_3s] Loading frozen Nemotron-30B on {dev} (exact same-path lt.eval_translators)...", flush=True)
    stack_r = HFStack(load_quantized(cfg.models["n"], dev).eval())

    def _load_tier(tier: str, sd: int) -> lt.LatentDecisionTransformer:
        sp = TIER_SPECS[tier]
        m = lt.LatentDecisionTransformer(
            r_layers, d_reader, d_donor, K, W_eff, b_eff,
            d_lat=sp["d_lat"], n_heads=sp["n_heads"], n_enc=sp["n_enc"], n_dec=sp["n_dec"],
            d_ff=sp["d_ff"], d_recv_proj=sp["d_recv_proj"], conf_dim=3,
            dropout=0.0, null_bias_init=2.2, reset_vertical=sp["reset_vertical"], geom_only=sp["geom_only"],
        )
        m.load_state_dict(geom_ckpt["ckpts_by_seed"][str(sd)][tier], strict=False)
        return m.to(dev).eval()

    arms = [
        "base",
        "XXS_real", "XXS_wr",
        "L_geom_real", "L_geom_wr",
        "Dual_Resid_50_real", "Dual_Resid_50_wr",
        "Dual_Resid_Add_real", "Dual_Resid_Add_wr",
        "Dual_ValOpt_real", "Dual_ValOpt_wr",
    ]
    res_nats: dict[str, list[torch.Tensor]] = {a: [] for a in arms}
    val_alphas = {}

    for sd in seeds:
        ts = time.time()
        tr_x = _load_tier("XXS", sd)
        tr_l = _load_tier("L_geom", sd)

        # Val alpha sweep (all 5 alphas in one matched lt.eval_translators pass!)
        val_trs = {
            "a0.0": tr_x,
            "a0.25": DualTranslatorWrapper(tr_x, tr_l, alpha=0.25, mode="convex").eval(),
            "a0.5": DualTranslatorWrapper(tr_x, tr_l, alpha=0.50, mode="convex").eval(),
            "a0.75": DualTranslatorWrapper(tr_x, tr_l, alpha=0.75, mode="convex").eval(),
            "a1.0": tr_l,
        }
        val_out = lt.eval_translators(
            stack_r, val_trs, val_rows, val_pos, val_tgts, r_layers,
            {k: Hn_val for k in val_trs}, {k: Cn_val for k in val_trs}, pad_r,
            donor_raw_tensors={k: Hr_val for k in val_trs},
            batch_windows=args.batch_windows, cond_batch=5,
        )
        v_grid = {}
        best_a, best_v = 0.5, 1e9
        for a, key in ((0.0, "a0.0"), (0.25, "a0.25"), (0.5, "a0.5"), (0.75, "a0.75"), (1.0, "a1.0")):
            vb = float(val_out["nats"][key].mean() / LN2)
            v_grid[str(a)] = round(vb, 5)
            if vb < best_v:
                best_v, best_a = vb, a
        val_alphas[str(sd)] = {"best_alpha": best_a, "val_grid_bpt": v_grid}

        # Sealed eval: base + XXS + L_geom + Dual50 + DualAdd + DualValOpt (real & wr) ALL in ONE pass!
        d50 = DualTranslatorWrapper(tr_x, tr_l, alpha=0.50, mode="convex").eval()
        dadd = DualTranslatorWrapper(tr_x, tr_l, alpha=0.50, mode="add").eval()
        dvo = DualTranslatorWrapper(tr_x, tr_l, alpha=best_a, mode="convex").eval()
        seal_trs = {
            "XXS_real": tr_x, "XXS_wr": tr_x,
            "L_geom_real": tr_l, "L_geom_wr": tr_l,
            "Dual_Resid_50_real": d50, "Dual_Resid_50_wr": d50,
            "Dual_Resid_Add_real": dadd, "Dual_Resid_Add_wr": dadd,
            "Dual_ValOpt_real": dvo, "Dual_ValOpt_wr": dvo,
        }
        seal_H = {k: (Hn_wr if k.endswith("_wr") else Hn_seal) for k in seal_trs}
        seal_Hr = {k: (Hr_wr if k.endswith("_wr") else Hr_seal) for k in seal_trs}
        seal_C = {k: (Cn_wr if k.endswith("_wr") else Cn_seal) for k in seal_trs}
        seal_out = lt.eval_translators(
            stack_r, seal_trs, seal_rows, seal_pos, seal_tgts, r_layers,
            seal_H, seal_C, pad_r, donor_raw_tensors=seal_Hr,
            batch_windows=args.batch_windows, cond_batch=5,
        )
        for a in arms:
            res_nats[a].append(seal_out["nats"][a])

        base_s = float(seal_out["nats"]["base"].mean() / LN2)
        def _db(k: str) -> float:
            return float(seal_out["nats"][k].mean() / LN2) - base_s
        print(f"[dual_3s s{sd} | {time.time()-ts:.1f}s] base={base_s:.5f} | best_alpha={best_a} | "
              f"XXS={_db('XXS_real'):+.5f} | L_geom={_db('L_geom_real'):+.5f} | "
              f"Dual50={_db('Dual_Resid_50_real'):+.5f}(wr={_db('Dual_Resid_50_wr'):+.5f}) | "
              f"DualAdd={_db('Dual_Resid_Add_real'):+.5f}(wr={_db('Dual_Resid_Add_wr'):+.5f}) | "
              f"DualValOpt={_db('Dual_ValOpt_real'):+.5f}", flush=True)
        del tr_x, tr_l, d50, dadd, dvo
        torch.cuda.empty_cache()

    nt = {k: torch.stack(v, dim=0) for k, v in res_nats.items()}

    def _ci_dom(a: str, b: str, cl: list[str]) -> dict:
        out = {"pooled": probe.seed_doc_bootstrap(nt[a], nt[b], cl)}
        for dom in md.DOMAINS_5:
            ix = [i for i, dm in enumerate(seal_doms) if dm == dom]
            out[dom] = probe.seed_doc_bootstrap(nt[a][:, ix], nt[b][:, ix], [cl[i] for i in ix])
        return out

    contrasts = {
        "XXS_vs_base": _ci_dom("XXS_real", "base", seal_srcs),
        "L_geom_vs_base": _ci_dom("L_geom_real", "base", seal_srcs),
        "Dual50_vs_base": _ci_dom("Dual_Resid_50_real", "base", seal_srcs),
        "Dual50_wr_vs_base": _ci_dom("Dual_Resid_50_wr", "base", wr_cl),
        "Dual50_vs_XXS": _ci_dom("Dual_Resid_50_real", "XXS_real", seal_srcs),
        "Dual50_vs_L_geom": _ci_dom("Dual_Resid_50_real", "L_geom_real", seal_srcs),
        "Dual50_wr_vs_XXS_wr": _ci_dom("Dual_Resid_50_wr", "XXS_wr", wr_cl),
        "DualAdd_vs_base": _ci_dom("Dual_Resid_Add_real", "base", seal_srcs),
        "DualAdd_wr_vs_base": _ci_dom("Dual_Resid_Add_wr", "base", wr_cl),
        "DualAdd_vs_XXS": _ci_dom("Dual_Resid_Add_real", "XXS_real", seal_srcs),
        "DualAdd_vs_L_geom": _ci_dom("Dual_Resid_Add_real", "L_geom_real", seal_srcs),
        "DualValOpt_vs_base": _ci_dom("Dual_ValOpt_real", "base", seal_srcs),
        "DualValOpt_wr_vs_base": _ci_dom("Dual_ValOpt_wr", "base", wr_cl),
        "DualValOpt_vs_XXS": _ci_dom("Dual_ValOpt_real", "XXS_real", seal_srcs),
        "DualValOpt_vs_L_geom": _ci_dom("Dual_ValOpt_real", "L_geom_real", seal_srcs),
    }

    summary = {
        "protocol": "same_path_lt_eval_translators",
        "seeds": seeds,
        "base_bpt_mean": round(float(nt["base"].mean() / LN2), 5),
        "val_alphas": val_alphas,
        "contrasts_bpt": contrasts,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = out_dir / "dual_translator_3s_summary.json"
    out_p.write_text(json.dumps(summary, indent=2))
    torch.save(nt, out_dir / "dual_translator_3s_nats.pt")
    print("\n=== 3-SEED DUAL TRANSLATOR (SAME-PATH lt.eval_translators, Q -> N sealed_v2) ===", flush=True)
    for k, v in contrasts.items():
        p = v["pooled"]
        print(f"  {k:24s}: {p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}]", flush=True)
    print(f"Saved {out_p} in {summary['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
