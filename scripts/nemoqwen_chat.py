"""Live NemoQwen / Qwenotron chat with a real-time dual-model expert visualizer.

Serves the web UI (``blammoe/chat``) for one of three engines:

- ``--mock``: deterministic synthetic engine with full-size telemetry (48 x 128 Qwen, 23 x 128
  Nemotron, 9 donor slots). No models, CPU, starts instantly; for UI work.
- ``--tiny``: the real ``DualModelChatEngine`` on tiny random HF MoEs + an untrained
  ``LatentDecisionTransformer`` (CPU, float64); the whole telemetry path on real stacks.
- default (live): frozen 4-bit ``Qwen3-30B-A3B-Base`` (donor) on ``--gpu-q`` and
  ``Nemotron-3-Nano-30B-A3B-Base`` (receiver) on ``--gpu-n``, bridged by a trained 30B
  ``LatentDecisionTransformer`` arm (default ``XXS``, the 28.8k-param geometric tier) loaded from
  ``--ckpt-dir`` with its folded WP4 ridges. Both devices must be CMP 170HX (checked by name; the
  desktop RTX 3060 Ti is refused).

Usage:
    # CPU mock (no GPU)
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python scripts/nemoqwen_chat.py --mock
    # live, both CMP 170HX
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --arm XXS --gpu-q 0 --gpu-n 1
Then open http://127.0.0.1:8765 (add ``?demo=Hello&mode=compare`` to auto-send a first message).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import torch

from blammoe.chat.engine import (
    ARM_FILES,
    ChatEngineBase,
    DualModelChatEngine,
    MockChatEngine,
    build_tiny_engine,
    build_translator,
    eos_ids_for,
    load_ridges,
    load_translator_bundle,
)
from blammoe.chat.server import ChatServer

DEFAULT_CKPT_DIR = "/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_nq"
REQUIRED_GPU = "CMP 170HX"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Live NemoQwen / Qwenotron chat with dual-model expert visualizer")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--mock", action="store_true", help="synthetic engine, no models (CPU)")
    src.add_argument("--tiny", action="store_true", help="real engine on tiny random models (CPU)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default="configs/pilot_qn.yaml")
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR)
    ap.add_argument("--arm", default="XXS", help=f"translator arm; known: {', '.join(sorted(ARM_FILES))}")
    ap.add_argument("--ckpt-file", default=None, help="checkpoint file in --ckpt-dir holding --arm (default: by arm)")
    ap.add_argument("--seed", default="0", help="translator training seed in the checkpoint")
    ap.add_argument("--gpu-q", type=int, default=0, help="CUDA index for Qwen3 (donor)")
    ap.add_argument("--gpu-n", type=int, default=1, help="CUDA index for Nemotron (receiver) + translator")
    ap.add_argument("--allow-same-gpu", action="store_true", help="allow placing both 30B models on one CMP 170HX")
    ap.add_argument("--no-shadow-donor", action="store_true", help="do not run the donor in solo/mean modes")
    ap.add_argument("--max-prompt-tokens", type=int, default=1536)
    ap.add_argument("--max-tokens-cap", type=int, default=1024)
    ap.add_argument("--mock-delay", type=float, default=0.06, help="seconds per mock token")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def check_gpus(names: dict[int, str], gpu_q: int, gpu_n: int, required: str = REQUIRED_GPU,
               *, allow_same_gpu: bool = False) -> None:
    """Refuse to run unless both chosen devices are ``required`` (by name) and distinct (unless
    ``allow_same_gpu`` is explicitly set)."""
    if not allow_same_gpu and gpu_q == gpu_n:
        raise SystemExit(f"--gpu-q and --gpu-n are both {gpu_q}; pass distinct CMP 170HX devices "
                         f"(or --allow-same-gpu to co-locate both 4-bit models on one card)")
    for role, i in (("--gpu-q", gpu_q), ("--gpu-n", gpu_n)):
        name = names.get(i)
        if name is None:
            raise SystemExit(f"{role} {i}: no such CUDA device (visible: {names})")
        if required not in name:
            raise SystemExit(f"{role} {i} is {name!r}, not a {required}; refusing (set CUDA_DEVICE_ORDER=PCI_BUS_ID "
                             f"and CUDA_VISIBLE_DEVICES to the two {required} cards)")


def build_live_engine(args: argparse.Namespace) -> DualModelChatEngine:
    from transformers import AutoTokenizer

    from blammoe.models.hf_pair import HFStack
    from blammoe.models.loader import load_quantized
    from blammoe.pilot import vocab_bridge as vb
    from blammoe.pilot.config import PilotConfig
    from scripts.pilot_probe import hf_id_of

    if not torch.cuda.is_available():
        raise SystemExit("live mode needs the two CMP 170HX GPUs; use --mock or --tiny on CPU")
    ids = sorted({args.gpu_q, args.gpu_n})
    n_vis = torch.cuda.device_count()
    check_gpus({i: torch.cuda.get_device_name(i) for i in ids if i < n_vis}, args.gpu_q, args.gpu_n,
               allow_same_gpu=args.allow_same_gpu)
    dev_q, dev_n = torch.device(f"cuda:{args.gpu_q}"), torch.device(f"cuda:{args.gpu_n}")
    t0 = time.time()
    bundle = load_translator_bundle(args.ckpt_dir, args.arm, args.seed, ckpt_file=args.ckpt_file)
    print(f"[chat] arm={bundle.label} seed={bundle.seed} spec={bundle.spec} | Qwen={dev_q} Nemotron={dev_n}", flush=True)
    cfg = PilotConfig.from_yaml(args.config)
    tok_q = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["q"]))
    tok_n = AutoTokenizer.from_pretrained(hf_id_of(cfg.models["n"]))
    n_head_n = json.loads((Path(cfg.models["n"]) / "config.json").read_text())["vocab_size"]
    spell_n = vb.vocab_bytes(tok_n, n_head_n)
    stack_q = HFStack(load_quantized(cfg.models["q"], dev_q).eval())
    stack_n = HFStack(load_quantized(cfg.models["n"], dev_n).eval())
    if sorted(stack_n.moe) != bundle.reader_layers or stack_n.d_model != bundle.d_reader:
        raise SystemExit(f"receiver MoE layers {sorted(stack_n.moe)} / d={stack_n.d_model} do not match the "
                         f"checkpoint {bundle.reader_layers} / d={bundle.d_reader}")
    if not set(bundle.donor_layers) <= set(stack_q.moe) or stack_q.d_model != bundle.d_donor:
        raise SystemExit(f"donor layers {bundle.donor_layers} / d={bundle.d_donor} do not fit Qwen "
                         f"({len(stack_q.moe)} MoE layers, d={stack_q.d_model})")
    W, b = load_ridges(args.ckpt_dir, bundle.reader_layers)
    tr, missing = build_translator(bundle, W, b, device=dev_n)
    del W, b
    eos = eos_ids_for(tok_n)
    print(f"[chat] translator {sum(p.numel() for p in tr.parameters()):,} params, ridge buffers {len(missing)} | "
          f"eos ids {sorted(eos)} | loaded in {time.time() - t0:.0f}s", flush=True)
    return DualModelChatEngine(stack_n, stack_q, tok_n, tok_q, spell_n, tr, bundle.donor_layers, bundle.stats,
                               arm=bundle.label, eos_ids=eos, shadow_donor=not args.no_shadow_donor,
                               max_prompt_tokens=args.max_prompt_tokens)


def build_engine(args: argparse.Namespace) -> ChatEngineBase:
    if args.mock:
        return MockChatEngine(delay_s=args.mock_delay, max_prompt_tokens=args.max_prompt_tokens)
    if args.tiny:
        return build_tiny_engine(shadow_donor=not args.no_shadow_donor, max_prompt_tokens=args.max_prompt_tokens)
    return build_live_engine(args)


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # before any CUDA call: indices = PCI order
    args = parse_args(argv)
    torch.set_grad_enabled(False)
    engine = build_engine(args)
    srv = ChatServer(engine, args.host, args.port, verbose=args.verbose, max_tokens_cap=args.max_tokens_cap)
    info = engine.info()
    print(f"[chat] {info['donor']['model']} -> {info['receiver']['model']} | bridge {info['bridge']['arm']} | "
          f"serving {srv.url}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[chat] shutting down", flush=True)
    finally:
        srv.engine.stop()
        srv.httpd.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
