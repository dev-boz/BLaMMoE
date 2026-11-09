"""Output-level mixture headroom for a pilot pair (docs/pilot-plan.md, P5 reference point).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2> HF_HOME=/media/boz/Data/blammoe/hf_cache \
      PYTHONPATH=. .venv/bin/python scripts/pilot_headroom.py configs/pilot_qn.yaml <unit> [n_per_domain]

How much could either model gain just by mixing in its partner's *predictions*? No translator: each
model runs alone on every eval window (all of them by default, in ``data.source_order``). Each window
is cut where both tokenizations have a clean boundary (``evaluate.shared_segments``), and each
segment's log-prob under each model is the sum over that model's own tokens. Over the same chars:

  solo_a, solo_b   each model alone
  mix<w>           per segment, w * P_a + (1 - w) * P_b, w = 0.1 .. 0.9 (a valid predictor)
  bma              0.5 * P_a(window) + 0.5 * P_b(window): Bayesian averaging, ~ the better model
  oracle           per segment max(P_a, P_b): NOT a valid predictor, an upper limit only

The fused pair is meant to put information into a model's own computation, so this mixture is a
reference point, not a competitor (docs/HANDOFF.md). Writes <out_dir>/<unit>/headroom.json with
per-window [bits, chars] rows and per-domain differences with bootstrap CIs over source documents.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import torch

from blammoe.models.loader import load_quantized
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, source_order
from blammoe.pilot.evaluate import by_source, shared_segments
from blammoe.stats import paired_bootstrap_diff

WS = [round(0.1 * i, 1) for i in range(1, 10)]
LN2 = math.log(2)


@torch.no_grad()
def token_logprobs(lm, ids: list[int], dev) -> torch.Tensor:
    """[T] float64 on CPU: entry t = log p(ids[t] | ids[:t]) (entry 0 unused)."""
    x = torch.tensor(ids, device=dev)
    logits = lm(x[None]).logits[0]
    out = torch.zeros(len(ids), dtype=torch.float64)
    for s in range(1, len(ids), 256):  # float64 log-softmax in chunks (GPU memory)
        e = min(len(ids), s + 256)
        lp = logits[s - 1:e - 1].double().log_softmax(-1)
        out[s:e] = lp.gather(1, x[s:e, None]).squeeze(1).cpu()
    return out


def window_rows(la: torch.Tensor, lb: torch.Tensor, chars: int) -> dict:
    """Segment log-probs (nats) of one window -> {method: [bits, chars]}."""
    rows = {"solo_a": -la.sum(), "solo_b": -lb.sum(),
            "bma": -(torch.logaddexp(la.sum(), lb.sum()) - math.log(2)),
            "oracle": -torch.maximum(la, lb).sum()}
    for w in WS:
        rows[f"mix{w}"] = -torch.logaddexp(la + math.log(w), lb + math.log(1 - w)).sum()
    return {k: [float(v) / LN2, chars] for k, v in rows.items()}


def main() -> int:
    cfg = PilotConfig.from_yaml(sys.argv[1])
    u = cfg.unit(sys.argv[2])
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    lm_a, lm_b = load_quantized(cfg.models[u.a], dev), load_quantized(cfg.models[u.b], dev)
    print(f"{u.a}+{u.b} loaded in {time.time() - t0:.0f}s", flush=True)
    res = {"unit": vars(u), "skip_chars": cfg.skip_chars, "weights": WS, "domains": {}}
    for d in cfg.eval_domains:
        jl = Path(cfg.eval_dir) / f"{d}.jsonl"
        srcs = [json.loads(line)["source"] for line in open(jl)]
        order = source_order(srcs)[:n or None]
        va_all, vb_all = load_views(views_path(jl, u.a)), load_views(views_path(jl, u.b))
        rows: dict[str, list] = {}
        covered = total = 0
        for i in order:
            va, vb = va_all[i], vb_all[i]
            segs = shared_segments(va, vb, cfg.skip_chars)
            lpa, lpb = token_logprobs(lm_a, va.ids, dev), token_logprobs(lm_b, vb.ids, dev)
            la = torch.stack([lpa[ix].sum() for ix, _, _ in segs])
            lb = torch.stack([lpb[ix].sum() for _, ix, _ in segs])
            chars = sum(c for _, _, c in segs)
            covered, total = covered + chars, total + va.text_len - cfg.skip_chars
            for k, r in window_rows(la, lb, chars).items():
                rows.setdefault(k, []).append(r)
        src = [srcs[i] for i in order]
        bpc = {k: sum(b for b, _ in r) / sum(c for _, c in r) for k, r in rows.items()}
        best = min(WS, key=lambda w: bpc[f"mix{w}"])
        docs = {k: by_source(r, src) for k, r in rows.items()}
        diffs = {f"{m}-{s}": paired_bootstrap_diff(docs[m], docs[s])
                 for m in ("mix0.5", f"mix{best}", "bma", "oracle") for s in ("solo_a", "solo_b")}
        res["domains"][d] = {"bpc": bpc, "best_w": best, "diffs": diffs, "coverage": covered / max(1, total),
                             "n_windows": len(order), "n_docs": len(set(src)), "rows": rows, "sources": src}
        f = lambda k: f"{diffs[k]['diff']:+.4f} [{diffs[k]['lo']:+.4f},{diffs[k]['hi']:+.4f}]"  # noqa: E731
        print(f"{d:11s} solo a {bpc['solo_a']:.4f} b {bpc['solo_b']:.4f} | mix0.5-a {f('mix0.5-solo_a')} "
              f"mix0.5-b {f('mix0.5-solo_b')} | best w={best} -a {f(f'mix{best}-solo_a')} -b {f(f'mix{best}-solo_b')} "
              f"| oracle-a {diffs['oracle-solo_a']['diff']:+.4f} -b {diffs['oracle-solo_b']['diff']:+.4f} "
              f"| cover {covered / max(1, total):.3f} ({len(order)} windows, {len(set(src))} docs) "
              f"{time.time() - t0:.0f}s", flush=True)
    if dev.type == "cuda":
        res["peak_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
    out = Path(cfg.out_dir) / u.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "headroom.json").write_text(json.dumps(res))
    print(f"HEADROOM-DONE {u.name} {time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
