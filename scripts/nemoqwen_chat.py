"""Live NemoQwen / Qwenotron chat with a real-time dual-model expert visualizer.

Serves the web UI (``blammoe/chat``) for one of three engines, in ``--direction`` ``nq``
(NemoQwen: Nemotron speaks, reading Qwen3), ``qn`` (Qwenotron: Qwen3 speaks, reading Nemotron) or
``bi`` (both bridges loaded; the UI can switch between ``nq``, ``qn`` and simultaneous ``bi``):

- ``--mock``: deterministic synthetic engine with full-size telemetry (48 x 128 Qwen, 23 x 128
  Nemotron, 9 donor slots per direction). No models, CPU, starts instantly; for UI work.
- ``--tiny``: the real ``DualModelChatEngine`` on tiny random HF MoEs + untrained bridges (CPU,
  float64); the whole telemetry path on real stacks.
- default (live): frozen 4-bit ``Qwen3-30B-A3B-Base`` on ``--gpu-q`` and
  ``Nemotron-3-Nano-30B-A3B-Base`` on ``--gpu-n``. The ``nq`` bridge is ``--arm`` (default ``XXS``,
  the 28.8k-param geometric tier) from ``--ckpt-dir``, the ``qn`` bridge ``--arm-qn`` (default
  ``M_geom``) from ``--ckpt-dir-qn``, each with its folded WP4 ridges on its receiver's GPU. An arm
  is a ``LatentDecisionTransformer`` tier or a multidomain router (``vgru_vertical``,
  ``vgru_reset``, ``indep_conf_fixed``, ``indep_noconf``); routers need the domain-balanced ridge
  cache they were trained with (``--ridges`` / ``--ridges-qn`` if it is not the directory's
  ``ridges_moe_cum.pt``). Both devices must be CMP 170HX (checked by name; the desktop RTX 3060 Ti
  is refused).

Usage:
    # CPU mock (no GPU), all three directions
    CUDA_VISIBLE_DEVICES="" PYTHONPATH=.:scripts .venv/bin/python scripts/nemoqwen_chat.py --mock --direction bi
    # live, both CMP 170HX, both bridges
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \\
      HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=.:scripts .venv/bin/python -u \\
      scripts/nemoqwen_chat.py --config configs/pilot_qn.yaml --direction bi --arm XXS --arm-qn M_geom \\
      --gpu-q 0 --gpu-n 1
Then open http://127.0.0.1:8765 (add ``?demo=Hello&mode=compare&direction=bi&policy=alternate`` to
auto-send a first message).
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
    ALL_DIRECTIONS,
    ARBITER_DIRECTION,
    ARM_FILES,
    COUPLED23_DIRECTION,
    COUPLED_DIRECTION,
    FREEFORM_DIRECTION,
    ROUTER_ARMS,
    VALID_DIRECTIONS,
    BridgeSide,
    ChatEngineBase,
    DualModelChatEngine,
    MockChatEngine,
    build_tiny_engine,
    eos_ids_for,
    load_bridge_side,
)
from blammoe.chat.server import ChatServer

DEFAULT_CKPT_DIR = "/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_nq"
DEFAULT_CKPT_DIR_QN = "/media/boz/Data/blammoe/results/pilot_qn/multidomain_v2_qn"
ARM_CHOICES = ", ".join(sorted(ARM_FILES) + list(ROUTER_ARMS))
REQUIRED_GPU = "CMP 170HX"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Live NemoQwen / Qwenotron chat with dual-model expert visualizer")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--mock", action="store_true", help="synthetic engine, no models (CPU)")
    src.add_argument("--tiny", action="store_true", help="real engine on tiny random models (CPU)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--config", default="configs/pilot_qn.yaml")
    ap.add_argument("--direction", choices=VALID_DIRECTIONS, default="nq",
                    help="nq / qn / bi / arbiter (47L Meta-Arbiter) / coupled (3-stage 1-pass) / coupled23 (47L 1-pass) / freeform (47L Conductor)")
    ap.add_argument("--arbiter-ckpt", default=None,
                    help="path to ArbiterBiLaM30B checkpoint (results/arbiter_lam_30b/arbiter_lam_30b_ckpt.pt)")
    ap.add_argument("--arbiter-mode", choices=("per_layer", "per_token"), default="per_layer",
                    help="which ArbiterBiLaM30B checkpoint weights to load from --arbiter-ckpt")
    ap.add_argument("--coupled-ckpt", default=None,
                    help="path to CoupledStageLaM30B checkpoint (results/coupled_lam_30b/coupled_lam_30b_ckpt.pt)")
    ap.add_argument("--coupled23-ckpt", default=None,
                    help="path to Coupled23FreeformLaM30B checkpoint (results/coupled23_lam_30b/coupled23_lam_30b_ckpt.pt)")
    ap.add_argument("--ridges-band", default=None,
                    help="Q->N disjoint band ridge file for --coupled23-ckpt (default: --ckpt-dir/ridges_moe_band.pt)")
    ap.add_argument("--ridges-band-qn", default=None,
                    help="N->Q disjoint band ridge file for --coupled23-ckpt (default: --ckpt-dir-qn/ridges_moe_band.pt)")
    ap.add_argument("--ckpt-dir", default=DEFAULT_CKPT_DIR, help="nq (Q->N) checkpoint directory")
    ap.add_argument("--arm", default="XXS", help=f"nq bridge arm; known: {ARM_CHOICES}")
    ap.add_argument("--ckpt-file", default=None, help="checkpoint file in --ckpt-dir holding --arm (default: by arm)")
    ap.add_argument("--seed", default="0", help="nq bridge training seed in the checkpoint")
    ap.add_argument("--ridges", default=None, help="nq ridge file (default: --ckpt-dir/ridges_<family>.pt)")
    ap.add_argument("--ckpt-dir-qn", default=DEFAULT_CKPT_DIR_QN, help="qn (N->Q) checkpoint directory")
    ap.add_argument("--arm-qn", default="M_geom",
                    help=f"qn bridge arm (router arms need the balanced ridges they were trained with); known: {ARM_CHOICES}")
    ap.add_argument("--ckpt-file-qn", default=None, help="checkpoint file in --ckpt-dir-qn holding --arm-qn")
    ap.add_argument("--seed-qn", default="0", help="qn bridge training seed in the checkpoint")
    ap.add_argument("--ridges-qn", default=None, help="qn ridge file (default: --ckpt-dir-qn/ridges_<family>.pt)")
    ap.add_argument("--gpu-q", type=int, default=0, help="CUDA index for Qwen3 (+ the qn bridge)")
    ap.add_argument("--gpu-n", type=int, default=1, help="CUDA index for Nemotron (+ the nq bridge)")
    ap.add_argument("--allow-same-gpu", action="store_true", help="allow placing both 30B models on one CMP 170HX")
    ap.add_argument("--sequential", action="store_true",
                    help="bi: run the two models' passes one after the other instead of in two threads")
    ap.add_argument("--no-shadow-donor", action="store_true", help="do not run the donor in solo/mean modes")
    ap.add_argument("--max-prompt-tokens", type=int, default=1536)
    ap.add_argument("--max-tokens-cap", type=int, default=1024)
    ap.add_argument("--mock-delay", type=float, default=0.06, help="seconds per mock token")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.tiny and args.direction not in ALL_DIRECTIONS:
        ap.error(
            f"--tiny supports --direction in {list(ALL_DIRECTIONS)}, not {args.direction!r} "
            "(use --mock or live checkpoints for arbiter/coupled/coupled23/freeform)"
        )
    return args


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


def check_bridge_fits(B: BridgeSide, receiver, donor) -> None:
    """Refuse a bridge whose layers / widths do not fit the loaded receiver and donor."""
    layers = B.layers
    d_in = next(iter(B.W_eff.values())).shape[1] if B.W_eff else getattr(B.module, "d_donor", None)
    d_out = getattr(B.module, "d_reader", None) or (next(iter(B.W_eff.values())).shape[2] if B.W_eff else None)
    if not layers or not set(layers) <= set(receiver.moe) or (d_out is not None and receiver.d_model != d_out):
        raise SystemExit(f"{B.direction} receiver MoE layers {sorted(receiver.moe)} / d={receiver.d_model} do not "
                         f"fit the checkpoint {layers} / d={d_out}")
    if not B.donor_layers or not set(B.donor_layers) <= set(donor.moe) or (d_in is not None and donor.d_model != d_in):
        raise SystemExit(f"{B.direction} donor layers {B.donor_layers} / d={d_in} do not fit the donor "
                         f"({len(donor.moe)} MoE layers, d={donor.d_model})")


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
    dev = {"q": torch.device(f"cuda:{args.gpu_q}"), "n": torch.device(f"cuda:{args.gpu_n}")}
    coupled_lam = None
    if args.coupled_ckpt:
        from blammoe.pilot import coupled_lam_30b as cl
        ckpt_c = torch.load(args.coupled_ckpt, map_location="cpu", weights_only=False)
        coupled_lam = cl.CoupledStageLaM30B(
            ckpt_c["d_q"], ckpt_c["d_n"], tuple(tuple(s) for s in ckpt_c["stages"]),
            d_lat=ckpt_c.get("d_lat", 64), n_heads=ckpt_c.get("n_heads", 4), d_proj=ckpt_c.get("d_proj", 0),
        ).to(dev["n"])
        coupled_lam.load_state_dict({k: v.to(dev["n"]) for k, v in ckpt_c["coupled_sd"].items()})
        coupled_lam.eval()
        print(f"[chat] coupled: CoupledStageLaM30B stages={coupled_lam.stages} "
              f"({sum(p.numel() for p in coupled_lam.parameters()):,} params) from {args.coupled_ckpt} -> {dev['n']}", flush=True)
    arbiter_lam = None
    if args.arbiter_ckpt:
        from blammoe.pilot import arbiter_lam_30b as arb
        ckpt_a = torch.load(args.arbiter_ckpt, map_location="cpu", weights_only=False)
        arbiter_lam = arb.ArbiterBiLaM30B(
            ckpt_a["n_q_slots"], ckpt_a["n_n_slots"], ckpt_a["n_n_layers"], ckpt_a["n_q_layers"],
            n_depth=ckpt_a.get("n_depth", 24), d_lat=ckpt_a.get("d_lat", 64), mode=args.arbiter_mode,
        ).to(dev["n"])
        sd_key = "per_layer_sd" if args.arbiter_mode == "per_layer" else "per_token_sd"
        arbiter_lam.load_state_dict({k: v.to(dev["n"]) for k, v in ckpt_a[sd_key].items()})
        arbiter_lam.eval()
        print(f"[chat] arbiter: ArbiterBiLaM30B mode={args.arbiter_mode} "
              f"({sum(p.numel() for p in arbiter_lam.parameters()):,} params) from {args.arbiter_ckpt} -> {dev['n']}", flush=True)
    coupled23_lam = None
    if args.coupled23_ckpt:
        from blammoe.pilot import coupled23_lam_30b as c23
        ckpt_23 = torch.load(args.coupled23_ckpt, map_location="cpu", weights_only=False)
        coupled23_lam = c23.Coupled23FreeformLaM30B(
            ckpt_23["d_q"], ckpt_23["d_n"],
            q_band_ends=ckpt_23.get("q_band_ends", c23.Q_BAND_ENDS),
            n_band_ends=ckpt_23.get("n_band_ends", c23.N_BAND_ENDS),
            q_inj_layers=ckpt_23.get("q_inj_layers", c23.Q_INJ_LAYERS),
            n_inj_layers=ckpt_23.get("n_inj_layers", c23.N_INJ_LAYERS),
            d_lat=ckpt_23.get("d_lat", 64),
        ).to(dev["n"])
        rb_nq = Path(args.ridges_band) if args.ridges_band else (Path(args.ckpt_dir) / "ridges_moe_band.pt")
        rb_qn = Path(args.ridges_band_qn) if args.ridges_band_qn else (Path(args.ckpt_dir_qn) / "ridges_moe_band.pt")
        r_nq = torch.load(rb_nq, map_location="cpu", weights_only=False)
        r_qn = torch.load(rb_qn, map_location="cpu", weights_only=False)
        coupled23_lam.load_band_ridges(
            r_nq["W_eff"], r_nq["b_eff"], r_qn["W_eff"], r_qn["b_eff"],
            dev_n=dev["n"], dev_q=dev["q"],
        )
        del r_nq, r_qn
        coupled23_lam.load_state_dict({k: v.to(dev["n"]) for k, v in ckpt_23["light_sd"].items()}, strict=False)
        coupled23_lam.eval()
        print(f"[chat] coupled23/freeform: Coupled23FreeformLaM30B 47 active layers "
              f"({sum(p.numel() for p in coupled23_lam.parameters()):,} params) from {args.coupled23_ckpt}", flush=True)
    if args.direction == COUPLED_DIRECTION and coupled_lam is None:
        raise SystemExit("--direction coupled requires --coupled-ckpt <path>")
    if args.direction == ARBITER_DIRECTION and arbiter_lam is None:
        raise SystemExit("--direction arbiter requires --arbiter-ckpt <path>")
    if args.direction in (COUPLED23_DIRECTION, FREEFORM_DIRECTION) and coupled23_lam is None:
        raise SystemExit(f"--direction {args.direction} requires --coupled23-ckpt <path>")
    if args.direction in ("bi", ARBITER_DIRECTION) or arbiter_lam is not None:
        want = ["nq", "qn"]
    elif args.direction in (COUPLED_DIRECTION, COUPLED23_DIRECTION, FREEFORM_DIRECTION):
        want = []
    else:
        want = [args.direction]
    t0 = time.time()
    bridges: dict[str, BridgeSide] = {}
    for d in want:  # receiver d[0] carries the bridge
        ckpt_dir, arm, seed, cfile, ridges = ((args.ckpt_dir, args.arm, args.seed, args.ckpt_file, args.ridges)
                                              if d == "nq" else
                                              (args.ckpt_dir_qn, args.arm_qn, args.seed_qn, args.ckpt_file_qn,
                                               args.ridges_qn))
        bridges[d] = load_bridge_side(d, ckpt_dir, arm, seed, ckpt_file=cfile, ridges_file=ridges, device=dev[d[0]])
        B = bridges[d]
        print(f"[chat] {d}: arm={B.arm} ({B.kind}, {B.family}, {sum(p.numel() for p in B.module.parameters()):,} params) "
              f"seed={seed} from {ckpt_dir} -> {dev[d[0]]}", flush=True)
    cfg = PilotConfig.from_yaml(args.config)
    toks = {k: AutoTokenizer.from_pretrained(hf_id_of(cfg.models[k])) for k in ("q", "n")}
    spells = {k: vb.vocab_bytes(toks[k], json.loads((Path(cfg.models[k]) / "config.json").read_text())["vocab_size"])
              for k in ("q", "n")}
    stacks = {k: HFStack(load_quantized(cfg.models[k], dev[k]).eval()) for k in ("q", "n")}
    for d, B in bridges.items():
        check_bridge_fits(B, stacks[d[0]], stacks[d[1]])
    eos = {k: eos_ids_for(toks[k]) for k in ("q", "n")}
    eng = DualModelChatEngine.from_bridges(
        stacks, toks, spells, bridges, default_direction=args.direction, eos=eos,
        shadow_donor=not args.no_shadow_donor, max_prompt_tokens=args.max_prompt_tokens,
        parallel=False if args.sequential else None, coupled_lam=coupled_lam,
        arbiter_lam=arbiter_lam, coupled23_lam=coupled23_lam)
    print(f"[chat] directions {eng.directions} (default {eng.default_direction}) | eos q={sorted(eos['q'])} "
          f"n={sorted(eos['n'])} | parallel bi passes: {eng.parallel} | loaded in {time.time() - t0:.0f}s", flush=True)
    return eng


def build_engine(args: argparse.Namespace) -> ChatEngineBase:
    if args.mock:
        return MockChatEngine(delay_s=args.mock_delay, max_prompt_tokens=args.max_prompt_tokens,
                              direction=args.direction)
    if args.tiny:
        return build_tiny_engine(direction=args.direction, shadow_donor=not args.no_shadow_donor,
                                 max_prompt_tokens=args.max_prompt_tokens)
    return build_live_engine(args)


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # before any CUDA call: indices = PCI order
    args = parse_args(argv)
    torch.set_grad_enabled(False)
    engine = build_engine(args)
    srv = ChatServer(engine, args.host, args.port, verbose=args.verbose, max_tokens_cap=args.max_tokens_cap)
    info = engine.info()
    arms = {d: (b["arm"] if b else None) for d, b in info["bridges"].items()}
    print(f"[chat] {info['qwen']['model']} | {info['nemotron']['model']} | directions {info['directions']} "
          f"(default {info['default_direction']}) | bridges {arms} | serving {srv.url}", flush=True)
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
