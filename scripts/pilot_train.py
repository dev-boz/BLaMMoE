"""Train and evaluate one pilot unit (docs/pilot-plan.md, P5).

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2> HF_HOME=/media/boz/Data/blammoe/hf_cache \
      PYTHONPATH=. .venv/bin/python scripts/pilot_train.py configs/pilot_qn.yaml <unit> [--steps N] [--eval-n N]

Loads both 4-bit models on one device (two copies for a same-model control), builds the
``HFFusedPair`` with links at the unit's depths, trains the links, saves them to
<out_dir>/<unit>/translator.pt, then evaluates every eval domain (fused / solo / wrong partner /
each link dropped, attraction) into <out_dir>/<unit>/eval.json. ``--steps`` / ``--eval-n``
override the config and ``--suffix`` changes the output dir (<unit><suffix>), for smoke runs. Prints PILOT-DONE at the end.

Every trained translator must also pass the float64 leak audit (scripts/pilot_audit.py) before
its numbers count (CLAUDE.md rule 7).
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFFusedPair, HFStack, links_at_depths
from blammoe.models.loader import load_quantized
from blammoe.pilot import evaluate
from blammoe.pilot.config import PilotConfig, views_path
from blammoe.pilot.data import load_views, pad_id, source_order
from blammoe.pilot.train import train


def hf_id_of(qdir: str) -> str:
    return json.loads((Path(qdir) / "blammoe-quant.json").read_text())["name_or_path"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("unit")
    ap.add_argument("--steps", type=int)
    ap.add_argument("--eval-n", type=int)
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--suffix", default="", help="output dir <out_dir>/<unit><suffix>, e.g. _smoke")
    args = ap.parse_args()
    cfg = PilotConfig.from_yaml(args.config)
    u = cfg.unit(args.unit)
    steps = cfg.steps if args.steps is None else args.steps
    eval_n = cfg.eval_n if args.eval_n is None else args.eval_n
    out = Path(cfg.out_dir) / f"{u.name}{args.suffix}"
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "train.log", "a")

    def log(s: str) -> None:
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    lm_a = load_quantized(cfg.models[u.a], dev)
    lm_b = load_quantized(cfg.models[u.b], dev)  # a separate copy even when u.b == u.a
    tok_a, tok_b = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[u.a])), AutoTokenizer.from_pretrained(hf_id_of(cfg.models[u.b]))
    A, B = HFStack(lm_a), HFStack(lm_b)
    links = links_at_depths(A, B, u.depths)
    d_bus = u.d_bus or cfg.d_bus
    torch.manual_seed(u.seed)
    pair = HFFusedPair(A, B, links, d_bus=d_bus, n_heads=cfg.n_heads, checkpoint_blocks=cfg.checkpoint_blocks, q_chunk=cfg.q_chunk,
                        rel_ends=u.rel_ends, ffn_mult=u.ffn_mult).to(dev)
    pair.start_gates(cfg.gate_start_a, cfg.gate_start_b)
    if u.recency_prior:
        pair.init_recency_prior()
    log(f"unit {u.name}: {u.a}+{u.b} links {links} (depths {u.depths}) seed {u.seed}; "
        f"translator {sum(p.numel() for p in pair.parameters()) / 1e6:.1f}M params; loaded in {time.time() - t0:.0f}s")
    if dev.type == "cuda":
        log(f"after load: {torch.cuda.memory_allocated(dev) / 1e9:.1f} GB")
    pad_a, pad_b = pad_id(tok_a), pad_id(tok_b)

    train_jsonl = Path(cfg.train_dir) / "train.jsonl"
    va, vb = load_views(views_path(train_jsonl, u.a)), load_views(views_path(train_jsonl, u.b))
    if cfg.train_windows:
        va, vb = va[:cfg.train_windows], vb[:cfg.train_windows]
    history = train(pair, va, vb, pad_a, pad_b, steps=steps, batch_size=cfg.batch_size, lr=cfg.lr,
                    warmup=min(cfg.warmup, max(1, steps // 10)), seed=u.seed, link_drop=cfg.link_drop,
                    grad_clip=cfg.grad_clip, log=log, log_every=cfg.log_every, ce_chunk=cfg.ce_chunk,
                    freeze_gates=u.freeze_gates)
    torch.save({"state_dict": pair.state_dict(), "links": links, "unit": vars(u), "steps": steps,
                "rel_ends": u.rel_ends, "d_bus": d_bus, "ffn_mult": u.ffn_mult}, out / "translator.pt")
    (out / "history.json").write_text(json.dumps(history))
    log(f"trained {steps} steps in {time.time() - t0:.0f}s")

    if not args.no_eval:
        fcs, n_cols = evaluate.first_char_columns(
            [tok_a, tok_b], [lm_a.lm_head.out_features, lm_b.lm_head.out_features])
        res = {"unit": vars(u), "links": links, "steps": steps, "eval_n": eval_n, "domains": {}}
        for d in cfg.eval_domains:
            jl = Path(cfg.eval_dir) / f"{d}.jsonl"
            srcs = [json.loads(line)["source"] for line in open(jl)]
            order = source_order(srcs)[:eval_n]  # balanced over documents; wrong partner = another document
            va_all, vb_all = load_views(views_path(jl, u.a)), load_views(views_path(jl, u.b))
            ea, eb = [va_all[i] for i in order], [vb_all[i] for i in order]
            r = evaluate.evaluate_domain(pair, ea, eb, pad_a, pad_b, batch_size=cfg.eval_batch,
                                         skip_chars=cfg.skip_chars, fcs=fcs, n_cols=n_cols,
                                         sources=[srcs[i] for i in order])
            s = evaluate.summarize(r)
            res["domains"][d] = {"raw": r, "summary": s}
            fw = lambda x: f"{x['diff']:+.4f} [{x['lo']:+.4f},{x['hi']:+.4f}]"  # noqa: E731
            log(" | ".join(
                f"{d:11s} {side}: fused-solo {s[side]['minus_solo']['fused']['diff']:+.4f} fused-wrong "
                f"{fw(s[side]['fused_minus_wrong'])} age0 ({s[side]['by_age']['0']['char_share']:.0%}) contrib fused-wrong "
                f"{fw(s[side]['by_age']['0']['contrib_fused_minus_wrong'])} attr {s[side]['attraction']['attraction']:+.4f}"
                for side in ("a", "b")))
        if dev.type == "cuda":
            res["peak_gb"] = torch.cuda.max_memory_allocated(dev) / 1e9
        (out / "eval.json").write_text(json.dumps(res))
    log(f"PILOT-DONE {u.name} {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
