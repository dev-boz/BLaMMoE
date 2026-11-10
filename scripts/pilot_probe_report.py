"""Second look at a fitted freshness probe (``scripts/pilot_probe.py`` fit; Astra review 8).

    PYTHONPATH=. .venv/bin/python scripts/pilot_probe_report.py configs/pilot_qn.yaml <probe>

Reads <out_dir>/<probe>/probe_nats.pt and plan.json (CPU, seconds) and writes probe_report.json:
- every key difference with an interval over fit seeds AND documents (``probe.seed_doc_bootstrap``; the
  fit's own CIs resample documents only), next to its per-seed values;
- each adapter against ``base`` (the reader alone): a transfer claim needs fresh to beat the base, not
  just a receiver control that is itself a little harmful;
- splits: all, stale (age > 0), age0, and by prefix length: ``matched`` = the reader has read no more
  chars than the longest train position (eval windows are longer than train windows), ``longer`` = the rest.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from blammoe.pilot import probe
from blammoe.pilot.config import PilotConfig


def main() -> int:
    cfg = PilotConfig.from_yaml(sys.argv[1])
    spec = cfg.probe(sys.argv[2])
    out = Path(cfg.out_dir) / spec.name
    P = json.loads((out / "plan.json").read_text())
    N = torch.load(out / "probe_nats.pt", weights_only=False)
    seeds = sorted(N["seed_nats"])
    ev = [r for r in P["eval"] if r["samples"]]
    p = [s[1] for r in ev for s in r["samples"]]
    ages, sources = N["ages"], N["sources"]
    if len(p) != len(ages) or [s[3] for r in ev for s in r["samples"]] != list(ages):
        raise SystemExit("probe_nats.pt does not match plan.json")
    _, clusters = probe.pair_partner(N["windows"], {r["window"]: r["source"] for r in ev}, spec.pair_seeds[0])
    max_train = max(s[1] for r in P["train"] for s in r["samples"])
    n = len(p)
    splits = {"all": list(range(n)), "stale": [i for i in range(n) if ages[i] > 0], "age0": [i for i in range(n) if ages[i] == 0],
              "matched": [i for i in range(n) if p[i] <= max_train], "longer": [i for i in range(n) if p[i] > max_train],
              "matched_stale": [i for i in range(n) if p[i] <= max_train and ages[i] > 0]}
    stack = lambda k: (N["nats"]["base"].expand(len(seeds), -1) if k == "base"  # noqa: E731
                       else torch.stack([N["seed_nats"][sd][k] for sd in seeds]))
    pairs = [("receiver", "base")]
    for car in ("slots", "resid"):
        pairs += [(f"fresh_{car}", "base"), (f"stale_{car}", "base"), (f"fresh_{car}", "receiver"), (f"stale_{car}", "receiver"),
                  (f"fresh_{car}", f"stale_{car}"), (f"fresh_{car}", f"fresh_{car}_wrong"), (f"stale_{car}", f"stale_{car}_wrong")]
    res = {"probe": spec.name, "fit_seeds": seeds, "max_train_prefix_chars": max_train, "splits": {}}
    for name, keep in splits.items():
        if not keep:
            continue
        res["splits"][name] = {f"{x}-{y}": probe.seed_doc_bootstrap(stack(x), stack(y), clusters if "_wrong" in y else sources, keep)
                               for x, y in pairs}
        print(f"{name} (n={len(keep)})", flush=True)
        for k, r in res["splits"][name].items():
            print(f"  {k:36s} {r['diff']:+.4f} [{r['lo']:+.4f},{r['hi']:+.4f}]  per seed " + " ".join(f"{v:+.4f}" for v in r["per_seed"]),
                  flush=True)
    (out / "probe_report.json").write_text(json.dumps(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
