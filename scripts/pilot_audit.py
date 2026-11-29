"""Float64 prefix-honest leak audit of a trained pilot translator on the real weights (P6b; CLAUDE.md rule 7).

    CUDA_VISIBLE_DEVICES="" HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python \
      scripts/pilot_audit.py configs/pilot_qn.yaml <unit> [n_texts] [chars] [suffix]

CPU only. Both 4-bit models are loaded on the CPU and converted to float64 (dense weights; experts
are unpacked to float64 per call from the same 4-bit packs the GPU run used, and the Mamba ops use
the PyTorch reference; ``causality_gate`` runs it under ``float64_mode`` so the HF code's own
float32 casts become float64 too). The unit's translator.pt is loaded, and ``blammoe.pilot.audit.causality_gate``
compares full-text and prefix-honest log-probs at every position of ``n_texts`` short windows
(the first ``chars`` chars of eval windows, one per eval domain in turn). Writes
<out_dir>/<unit>/audit.json and exits nonzero on any mismatch.
"""
from __future__ import annotations

import json
import os
import sys
import time
import unicodedata
from pathlib import Path

import torch
from transformers import AutoTokenizer

from blammoe.models.hf_pair import HFFusedPair, HFStack
from blammoe.models.loader import load_quantized
from blammoe.pilot.audit import causality_gate
from blammoe.pilot.config import PilotConfig
from blammoe.pilot.data import pad_id


def hf_id_of(qdir: str) -> str:
    return json.loads((Path(qdir) / "blammoe-quant.json").read_text())["name_or_path"]


def main() -> int:
    cfg = PilotConfig.from_yaml(sys.argv[1])
    u = cfg.unit(sys.argv[2])
    n_texts = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    chars = int(sys.argv[4]) if len(sys.argv) > 4 else 160
    torch.set_num_threads(len(os.sched_getaffinity(0)))  # respects taskset
    out = Path(cfg.out_dir) / f"{u.name}{sys.argv[5] if len(sys.argv) > 5 else ''}"
    ck = torch.load(out / "translator.pt", map_location="cpu", weights_only=False)  # saved from the GPU
    t0 = time.time()
    lm_a, lm_b = load_quantized(cfg.models[u.a], "cpu").double(), load_quantized(cfg.models[u.b], "cpu").double()
    tok_a, tok_b = AutoTokenizer.from_pretrained(hf_id_of(cfg.models[u.a])), AutoTokenizer.from_pretrained(hf_id_of(cfg.models[u.b]))
    pair = HFFusedPair(HFStack(lm_a), HFStack(lm_b), [tuple(l) for l in ck["links"]],
                       d_bus=ck.get("d_bus", cfg.d_bus), n_heads=cfg.n_heads, q_chunk=cfg.q_chunk,
                       rel_ends=ck.get("rel_ends", "closed"),
                       ffn_mult=ck.get("ffn_mult", 0)).double()  # checkpoints before 2026-11-09: closed
    pair.load_state_dict(ck["state_dict"])
    print(f"loaded in {time.time() - t0:.0f}s", flush=True)
    texts = []
    for i in range(n_texts):
        d = cfg.eval_domains[i % len(cfg.eval_domains)]
        rows = [json.loads(l) for l in open(Path(cfg.eval_dir) / f"{d}.jsonl")]
        texts.append(unicodedata.normalize("NFC", rows[i // len(cfg.eval_domains)]["text"][:chars]))
    res = causality_gate(pair, texts, tok_a, tok_b, pad_id(tok_a), pad_id(tok_b), tol=1e-4, batch=16)
    res["texts"], res["seconds"] = texts, time.time() - t0
    (out / "audit.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ("a", "b", "ok")}), flush=True)
    print(f"AUDIT-{'PASS' if res['ok'] else 'FAIL'} {u.name} {time.time() - t0:.0f}s", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
