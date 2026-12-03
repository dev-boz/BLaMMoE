"""Attack 2 (Stage 1 — Size Ladder): End-to-End Cross-Model Expert Decoupling on Toy MoEs.

Tests whether a nonlinear decoupling latent translator (`DecoupledExpertLaM`) can call frozen
foreign MoE experts directly inside Receiver A — with ZERO Donor B backbone running at inference —
and genuinely extract Donor B's private prose knowledge!

Runs BOTH complementary toy regimes already trained on disk (3 independent seeds each):
  1. Same-tokenizer complementary (`results/toy_char_pair`: `e0..e2` prose partner vs `f0..f2`
     code-only control partner, char d=128, 4L, 8 experts).
     - Protocol 1 (`ZeroShot_CodeOnly`): trains translator STRICTLY on CODE ONLY (coordinate
       decoupling alignment to B on code + end-to-end code CE; ZERO prose seen!) -> evaluates
       ZERO-SHOT on held-out PROSE!
     - Protocol 2 (`Mixed_EndToEnd`): trains translator end-to-end on 50/50 code+prose (ZERO
       Donor B backbone even at train time!) -> evaluates on held-out PROSE and CODE.
  2. Cross-tokenizer + cross-width + cross-granularity (`results/toy_complement`: `s0..s2` prose
     partner BPE-1024 d=96 16 experts vs `c0..c2` code control partner, called directly inside
     char d=128 8-expert Receiver A!).
     - Protocol 2 (`Mixed_EndToEnd`, ZERO Donor B backbone or BPE tokenizer at train or eval!)

Controls (same backbone-free adapter architecture & training steps; `Live`/`Code`/`Random` have exact param parity, while `Bypass_MLP` uses `learned_router=False` so it omits `meta_router`):
  - `Solo_A`: frozen Receiver A alone
  - `Live_ProseExperts`: calling real prose-heavy Donor B's frozen experts
  - `SameDomain_CodeExperts`: calling real code-heavy control partner's frozen experts (no prose!)
  - `Random_Experts`: calling random-init frozen experts of identical shape & weight std
  - `Permuted_Experts`: eval-time expert-ID derangement on trained `Live_ProseExperts`
  - `Bypass_MLP`: routerless MLP bottleneck control (`learned_router=False`) with zero foreign experts

Usage:
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/toy_decouple.py --steps 1200 --d-mid 64
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from blammoe.toy import decouple, moe, setup
from blammoe.toy.config import ToyPOCConfig

LN2 = math.log(2.0)


def sample_windows(text: str, length: int, n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    hi = max(1, len(text) - length - 1)
    return [text[i : i + length] for i in (rng.randrange(hi) for _ in range(n))]


def encode_char_batch(tok, texts: list[str], dev: torch.device) -> torch.Tensor:
    rows = [tok.encode(t)[0] for t in texts]
    T = min(len(r) for r in rows)
    return torch.tensor([r[:T] for r in rows], dtype=torch.long, device=dev)


@torch.no_grad()
def eval_bpc(
    model, tok, windows: list[str], dev: torch.device,
    *, batch_size: int = 32, perm: list[int] | None = None, mix_alpha: float | None = None,
) -> torch.Tensor:
    """Return exact per-window bits-per-char `[N]` on held-out windows."""
    model.eval()
    bpcs = []
    for i0 in range(0, len(windows), batch_size):
        sub = windows[i0 : i0 + batch_size]
        ids = encode_char_batch(tok, sub, dev)
        x, y = ids[:, :-1], ids[:, 1:]
        logits = model(x, perm=perm, mix_alpha=mix_alpha) if isinstance(model, decouple.DecoupledExpertLaM) else model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").reshape(y.shape)
        # Char tokenizer: 1 token == 1 char
        bpcs.append((loss.mean(dim=-1) / LN2).cpu())
    return torch.cat(bpcs, dim=0)


def paired_boot(a: torch.Tensor, b: torch.Tensor, n_boot: int = 2000, seed: int = 0) -> dict:
    """Window-level paired 95% bootstrap CI for mean(a - b) in bits/char (a, b: [S, N] or [N])."""
    if a.ndim == 2:
        diff = (a - b).mean(dim=0)  # average across seeds per window
    else:
        diff = a - b
    n = diff.shape[0]
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, n, (n_boot, n), generator=g)
    bs = diff[idx].mean(dim=1).sort().values
    return {
        "diff": round(float(diff.mean().item()), 5),
        "lo": round(float(bs[int(0.025 * n_boot)].item()), 5),
        "hi": round(float(bs[int(0.975 * n_boot)].item()), 5),
    }


def train_decouple_arm(
    rec: moe.ToyMoELM,
    donor: moe.ToyMoELM | None,
    fmoes,
    tok_a,
    code_train: str,
    prose_train: str,
    code_val: list[str],
    prose_val: list[str],
    dev: torch.device,
    *,
    protocol: str,  # "zeroshot_code" | "mixed_e2e"
    mode: str,      # "real" | "bypass"
    d_foreign: int,
    n_foreign_experts: int,
    d_mid: int,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    seq_chars: int = 256,
) -> decouple.DecoupledExpertLaM:
    torch.manual_seed(seed)
    # Note: Bypass uses learned_router=False (routerless MLP bottleneck control; fewer trainable
    # params than Live/Random, which include the meta_router needed to select foreign experts).
    mod = decouple.DecoupledExpertLaM(
        rec, fmoes, d_foreign=d_foreign, n_foreign_experts=n_foreign_experts,
        d_mid=d_mid, mode=mode, learned_router=(mode == "real"), gate_init=0.15,
    ).to(dev)
    opt = torch.optim.AdamW([p for p in mod.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    rng = random.Random(seed + 1000)

    best_val = 1e9
    best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
    val_wins = code_val if protocol == "zeroshot_align" else (code_val[:40] + prose_val[:40])

    if protocol == "zeroshot_align" and donor is not None and donor.cfg.vocab_size != rec.cfg.vocab_size:
        raise ValueError(
            "zeroshot_align uses donor-backbone teacher targets on identical token IDs "
            "and is only valid on same-tokenizer suites (same_tok_char_pair)"
        )

    for step in range(1, steps + 1):
        mod.train()
        if protocol == "zeroshot_align":
            batch_txt = [code_train[rng.randrange(len(code_train) - seq_chars - 1) :][:seq_chars] for _ in range(batch_size)]
        else:
            batch_txt = []
            for bi in range(batch_size):
                src = prose_train if (bi % 2 == 0) else code_train
                i = rng.randrange(len(src) - seq_chars - 1)
                batch_txt.append(src[i : i + seq_chars])
        ids = encode_char_batch(tok_a, batch_txt, dev)
        x, y = ids[:, :-1], ids[:, 1:]

        lr_cur = moe.lr_at(step - 1, steps, lr, warmup=min(100, steps // 10))
        for pg in opt.param_groups:
            pg["lr"] = lr_cur

        opt.zero_grad(set_to_none=True)
        if protocol == "zeroshot_align":
            # Donor-backbone-assisted coordinate alignment on CODE ONLY (backbone-free at inference!)
            _, lats = mod(x, mix_alpha=0.5, return_latents=True)
            dt_a = decouple.capture_donor_targets(rec, x)
            dt_b = decouple.capture_donor_targets(donor, x) if (donor is not None and mode == "real") else None
            loss = torch.tensor(0.0, device=dev)
            for li, ldict in lats.items():
                loss = loss + F.mse_loss(ldict["delta_a"], dt_a[li]["y"])
                if dt_b is not None:
                    u_t, p_t, y_b_t = dt_b[li]["u"], dt_b[li]["probs"], dt_b[li]["y"]
                    loss = loss + F.mse_loss(ldict["u_foreign"], u_t)
                    loss = loss + 0.5 * F.mse_loss(ldict["y_foreign"], y_b_t)
                    if ldict["probs"] is not None:
                        log_p = ldict["probs"].clamp_min(1e-8).log()
                        loss = loss + 0.25 * F.kl_div(log_p, p_t, reduction="batchmean")
            loss = loss / len(lats)
        else:
            logits = mod(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
        opt.step()

        if step % max(1, steps // 4) == 0 or step == steps:
            ma = 0.5 if protocol == "zeroshot_align" else None
            v_bpc = float(eval_bpc(mod, tok_a, val_wins, dev, mix_alpha=ma).mean().item())
            if v_bpc < best_val:
                best_val = v_bpc
                best_sd = {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}

    mod.load_state_dict(best_sd)
    mod.eval()
    return mod


def run_suite(
    suite_name: str,
    treat_dirs: list[Path],
    ctrl_dirs: list[Path],
    protocols: list[str],
    dev: torch.device,
    *,
    steps: int,
    d_mid: int,
    batch_size: int,
    lr: float,
) -> dict:
    cfg = ToyPOCConfig.from_yaml(treat_dirs[0] / "config.yaml")
    tok_a = setup.tokenizer(cfg.model_a, cfg)
    prose_tr, code_tr = setup.texts(cfg, "train")
    prose_va, code_va = setup.texts(cfg, "val")
    prose_te, code_te = setup.texts(cfg, "test")

    code_val_w = sample_windows(code_va, cfg.seq_chars, 64, seed=11)
    prose_val_w = sample_windows(prose_va, cfg.seq_chars, 64, seed=12)
    code_test_w = sample_windows(code_te, cfg.seq_chars, 160, seed=21)
    prose_test_w = sample_windows(prose_te, cfg.seq_chars, 160, seed=22)

    out_suite: dict = {}
    for proto in protocols:
        arms = ["Solo_A", "Live_ProseExperts", "SameDomain_CodeExperts", "Random_Experts", "Permuted_Experts", "Bypass_MLP"]
        res_prose = {a: [] for a in arms}
        res_code = {a: [] for a in arms}
        print(f"\n=== [{suite_name}] protocol={proto} (d_mid={d_mid}, steps={steps}) ===", flush=True)
        for sd, (td, cd) in enumerate(zip(treat_dirs, ctrl_dirs)):
            ts = time.time()
            rec, _ = moe.load(td / "model_a.pt", dev)
            don_prose, _ = moe.load(td / "model_b.pt", dev)
            don_code, _ = moe.load(cd / "model_b.pt", dev)
            d_f, n_e = don_prose.cfg.d_model, don_prose.cfg.n_experts
            perm = [(i + 1) % n_e for i in range(n_e)]  # strict derangement

            solo_p = eval_bpc(rec, tok_a, prose_test_w, dev)
            solo_c = eval_bpc(rec, tok_a, code_test_w, dev)
            res_prose["Solo_A"].append(solo_p)
            res_code["Solo_A"].append(solo_c)

            f_prose = decouple.extract_frozen_moes(don_prose).to(dev)
            f_code = decouple.extract_frozen_moes(don_code).to(dev)
            f_rand = decouple.make_random_frozen_moes(don_prose, seed=700 + sd).to(dev)

            m_prose = train_decouple_arm(
                rec, don_prose if proto == "zeroshot_align" else None, f_prose, tok_a,
                code_tr, prose_tr, code_val_w, prose_val_w, dev,
                protocol=proto, mode="real", d_foreign=d_f, n_foreign_experts=n_e,
                d_mid=d_mid, steps=steps, batch_size=batch_size, lr=lr, seed=100 + sd, seq_chars=cfg.seq_chars,
            )
            m_code = train_decouple_arm(
                rec, don_code if proto == "zeroshot_align" else None, f_code, tok_a,
                code_tr, prose_tr, code_val_w, prose_val_w, dev,
                protocol=proto, mode="real", d_foreign=d_f, n_foreign_experts=n_e,
                d_mid=d_mid, steps=steps, batch_size=batch_size, lr=lr, seed=100 + sd, seq_chars=cfg.seq_chars,
            )
            m_rand = train_decouple_arm(
                rec, None, f_rand, tok_a,
                code_tr, prose_tr, code_val_w, prose_val_w, dev,
                protocol=proto, mode="real", d_foreign=d_f, n_foreign_experts=n_e,
                d_mid=d_mid, steps=steps, batch_size=batch_size, lr=lr, seed=100 + sd, seq_chars=cfg.seq_chars,
            )
            m_byp = train_decouple_arm(
                rec, None, None, tok_a,
                code_tr, prose_tr, code_val_w, prose_val_w, dev,
                protocol=proto, mode="bypass", d_foreign=d_f, n_foreign_experts=n_e,
                d_mid=d_mid, steps=steps, batch_size=batch_size, lr=lr, seed=100 + sd, seq_chars=cfg.seq_chars,
            )

            eval_map = {
                "Live_ProseExperts": (m_prose, None),
                "SameDomain_CodeExperts": (m_code, None),
                "Random_Experts": (m_rand, None),
                "Permuted_Experts": (m_prose, perm),
                "Bypass_MLP": (m_byp, None),
            }
            ma_eval = 0.5 if proto == "zeroshot_align" else None
            for aname, (mod, pm) in eval_map.items():
                res_prose[aname].append(eval_bpc(mod, tok_a, prose_test_w, dev, perm=pm, mix_alpha=ma_eval))
                res_code[aname].append(eval_bpc(mod, tok_a, code_test_w, dev, perm=pm, mix_alpha=ma_eval))

            sp0 = float(solo_p.mean().item())
            print(
                f"  seed {sd} ({time.time()-ts:.1f}s) | prose solo={sp0:.4f} | "
                f"ProseExp={float(res_prose['Live_ProseExperts'][-1].mean())-sp0:+.4f} | "
                f"CodeExp={float(res_prose['SameDomain_CodeExperts'][-1].mean())-sp0:+.4f} | "
                f"RandExp={float(res_prose['Random_Experts'][-1].mean())-sp0:+.4f} | "
                f"Perm={float(res_prose['Permuted_Experts'][-1].mean())-sp0:+.4f} | "
                f"Bypass={float(res_prose['Bypass_MLP'][-1].mean())-sp0:+.4f}",
                flush=True,
            )

        tp = {a: torch.stack(v, dim=0) for a, v in res_prose.items()}
        tc = {a: torch.stack(v, dim=0) for a, v in res_code.items()}
        summary_p = {
            "mean_bpc_prose": {a: round(float(tp[a].mean().item()), 5) for a in arms},
            "mean_bpc_code": {a: round(float(tc[a].mean().item()), 5) for a in arms},
            "prose_contrasts": {
                "ProseExp_vs_Solo": paired_boot(tp["Live_ProseExperts"], tp["Solo_A"]),
                "ProseExp_vs_CodeExp": paired_boot(tp["Live_ProseExperts"], tp["SameDomain_CodeExperts"]),
                "ProseExp_vs_RandExp": paired_boot(tp["Live_ProseExperts"], tp["Random_Experts"]),
                "ProseExp_vs_Permuted": paired_boot(tp["Live_ProseExperts"], tp["Permuted_Experts"]),
                "ProseExp_vs_Bypass": paired_boot(tp["Live_ProseExperts"], tp["Bypass_MLP"]),
                "CodeExp_vs_Solo": paired_boot(tp["SameDomain_CodeExperts"], tp["Solo_A"]),
                "Bypass_vs_Solo": paired_boot(tp["Bypass_MLP"], tp["Solo_A"]),
            },
            "code_contrasts": {
                "ProseExp_vs_Solo": paired_boot(tc["Live_ProseExperts"], tc["Solo_A"]),
                "ProseExp_vs_CodeExp": paired_boot(tc["Live_ProseExperts"], tc["SameDomain_CodeExperts"]),
            },
        }
        out_suite[proto] = summary_p
        print(f"  >>> [{suite_name}/{proto}] 3-seed PROSE contrasts (negative = better):", flush=True)
        for ck, cv in summary_p["prose_contrasts"].items():
            sig = "*" if cv["hi"] < 0 else (" (worse*)" if cv["lo"] > 0 else "")
            print(f"      {ck:24s}: {cv['diff']:+.5f} [{cv['lo']:+.5f}, {cv['hi']:+.5f}]{sig}", flush=True)
    return out_suite


def main() -> int:
    ap = argparse.ArgumentParser(description="Toy Cross-Model Expert Decoupling Benchmark (Attack 2 Stage 1)")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--d-mid", type=int, default=64)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-3)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[toy_decouple] Running Attack 2 Stage 1 on {dev} (steps={args.steps}, d_mid={args.d_mid})...", flush=True)

    results = {}
    results["same_tok_char_pair"] = run_suite(
        "same_tok_char_pair",
        [Path(f"results/toy_char_pair/e{i}") for i in (0, 1, 2)],
        [Path(f"results/toy_char_pair/f{i}") for i in (0, 1, 2)],
        ["mixed_e2e", "zeroshot_align"],
        dev, steps=args.steps, d_mid=args.d_mid, batch_size=args.batch_size, lr=args.lr,
    )
    results["cross_tok_char_to_bpe"] = run_suite(
        "cross_tok_char_to_bpe",
        [Path(f"results/toy_complement/s{i}") for i in (0, 1, 2)],
        [Path(f"results/toy_complement/c{i}") for i in (0, 1, 2)],
        ["mixed_e2e"],
        dev, steps=args.steps, d_mid=args.d_mid, batch_size=args.batch_size, lr=args.lr,
    )

    out_dir = Path("results/toy_decouple")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / f"toy_decouple_dmid{args.d_mid}_summary.json"
    out_p.write_text(json.dumps({"args": vars(args), "results": results, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"\n[toy_decouple] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
