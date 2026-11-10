"""Known-answer check of the freshness probe (docs/HANDOFF.md, 2026-11-10 night).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2> PYTHONPATH=. .venv/bin/python \
      scripts/pilot_probe_known.py configs/pilot_qn.yaml <probe>

Round 2 found nothing from any donor state. Can this probe find anything? On the probe's own reader
cache (reader.pt, head.pt; same train / validation / eval samples and fit settings as ``pilot_probe.py``
fit), the donor state is replaced by ``probe.planted_carrier``: noise plus the true next token's head
row through a fixed random projection, at each signal-to-noise ratio in ``known_alphas`` and each
donor-path rank in ``known_d``. Reports eval bits per token minus base with the correct carrier and with
another sample's carrier (rolled by one eval window's worth) -> known.json. alpha 0 is the null.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

from blammoe.pilot import probe
from blammoe.pilot.config import PilotConfig

LN2 = 0.6931471805599453


def main() -> int:
    cfg = PilotConfig.from_yaml(sys.argv[1])
    spec = cfg.probe(sys.argv[2])
    out = Path(cfg.out_dir) / spec.name
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = json.loads((out / "plan.json").read_text())
    R, H, D = (torch.load(out / f, weights_only=False) for f in ("reader.pt", "head.pt", "donor.pt"))
    if R["stamp"]["plan_hash"] != P["hash"] or H["stamp"] != R["stamp"]:
        raise SystemExit("reader.pt / head.pt do not match plan.json")
    w = H["w"].float().to(dev)
    b = None if H["b"] is None else H["b"].float().to(dev)
    d_donor, n_experts = D["d"], D["n_experts"]
    scale = float(D["train"]["fresh"]["resid"].float().norm(dim=-1).mean())  # a real donor state's size
    del D
    xt, tt = R["train"]["x"].float().to(dev), R["train"]["target"].to(dev)
    xe, te = R["eval"]["x"].float().to(dev), R["eval"]["target"].to(dev)
    # the fit's own train / validation split (by source, spec.seed)
    tr_src = [r["source"] for r in P["train"] if r["samples"] for _ in r["samples"]]
    srcs = list(dict.fromkeys(tr_src))
    g = torch.Generator().manual_seed(spec.seed)
    val_src = {srcs[i] for i in torch.randperm(len(srcs), generator=g)[:max(1, round(spec.val_frac * len(srcs)))].tolist()}
    tr_i = torch.tensor([i for i, s in enumerate(tr_src) if s not in val_src], device=dev)
    va_i = torch.tensor([i for i, s in enumerate(tr_src) if s in val_src], device=dev)
    none = lambda n: torch.full((n, 1), -1, device=dev)  # noqa: E731
    base = probe.adapter_nats(None, xe, None, None, te, w, b)
    res = {"probe": spec.name, "scale": scale, "base_bits": float(base.mean()) / LN2, "n_train": len(tr_i), "runs": []}
    print(f"{spec.name}: base {res['base_bits']:.4f} bits/token, donor scale {scale:.1f}, {len(tr_i)} train samples", flush=True)
    t0 = time.time()
    for d in spec.known_d:
        for alpha in spec.known_alphas:
            ct = probe.planted_carrier(w, tt, d_donor, alpha, scale, seed=1).to(dev)
            ce = probe.planted_carrier(w, te, d_donor, alpha, scale, seed=2).to(dev)
            for sd in spec.fit_seeds:
                torch.manual_seed(sd)
                ad = probe.ProbeAdapter(xe.shape[-1], d_donor, n_experts, d, spec.heads, spec.d_mlp, spec.dropout).to(dev)
                h = probe.fit_adapter(ad, (xt[tr_i], ct[tr_i], none(len(tr_i)), tt[tr_i]), w, b, steps=spec.steps, lr=spec.lr,
                                      batch=spec.batch, seed=sd, val=(xt[va_i], ct[va_i], none(len(va_i)), tt[va_i]),
                                      weight_decay=spec.weight_decay, val_every=spec.val_every, patience=spec.patience,
                                      warmup=spec.warmup)
                ok = probe.adapter_nats(ad, xe, ce, none(len(xe)), te, w, b)
                wrong = probe.adapter_nats(ad, xe, ce.roll(spec.eval_per_window, 0), none(len(xe)), te, w, b)
                r = {"d": d, "alpha": alpha, "seed": sd, "best_step": h["best_step"], "stopped": h["stopped"],
                     "val": [h["val"][0], min(h["val"])], "bits_minus_base": float((ok - base).mean()) / LN2,
                     "wrong_minus_base": float((wrong - base).mean()) / LN2}
                res["runs"].append(r)
                print(f"d {d:4d} alpha {alpha:4.2f} seed {sd}: val {r['val'][0]:.4f} -> {r['val'][1]:.4f} (best step {r['best_step']}, "
                      f"stopped {r['stopped']}), eval - base {r['bits_minus_base']:+.4f}, wrong carrier {r['wrong_minus_base']:+.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
                (out / "known.json").write_text(json.dumps(res))
    print(f"KNOWN-DONE {spec.name} {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
