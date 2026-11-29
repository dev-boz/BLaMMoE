"""Solo bits/char per domain for one pilot model (docs/pilot-plan.md, steps 3-4).

    # 4-bit, saved by scripts/pilot_quantize.py
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<1|2> PYTHONPATH=. .venv/bin/python \
      scripts/pilot_solo_bpc.py <quant_dir> <eval_dir> <out.json> [n_per_domain] [device]
    # bf16 reference (same recording MoE code, unquantised experts), e.g. on CPU
    HF_HOME=/media/boz/Data/blammoe/hf_cache CUDA_VISIBLE_DEVICES="" PYTHONPATH=. .venv/bin/python \
      scripts/pilot_solo_bpc.py hf:<hf_id> <eval_dir> <out.json> 16 cpu

Scores the first n windows of every <eval_dir>/<domain>.jsonl one at a time (blammoe.models.bpc,
64-char warm-up) and writes per-domain bits/char plus per-window [bits, chars] rows.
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

from blammoe.models.bpc import doc_bits, encode
from blammoe.models.loader import load_frozen, load_quantized
from blammoe.models.moe_record import install_recording


def load(model: str, device: str):
    if model.startswith("hf:"):
        hf_id = model[3:]
        lm = load_frozen(hf_id, dtype=torch.bfloat16, device=device)
        install_recording(lm)
        return lm, hf_id, "bf16"
    meta = json.loads((Path(model) / "blammoe-quant.json").read_text())
    return load_quantized(model, device), meta["name_or_path"], f"4bit-g{meta['group']}"


def main() -> int:
    model, eval_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 64
    device = sys.argv[5] if len(sys.argv) > 5 else ("cuda" if torch.cuda.is_available() else "cpu")
    if device == "cpu":
        torch.set_num_threads(os.cpu_count())
    t0 = time.time()
    lm, hf_id, kind = load(model, device)
    tok = AutoTokenizer.from_pretrained(hf_id)
    print(f"loaded {hf_id} ({kind}) on {device} in {time.time() - t0:.0f}s", flush=True)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    res = {"model": hf_id, "kind": kind, "device": device, "n_per_domain": n, "domains": {}}
    for path in sorted(eval_dir.glob("*.jsonl")):
        rows = [json.loads(l) for l in open(path)][:n]
        per = []
        for r in rows:
            text = unicodedata.normalize("NFC", r["text"])
            ids, off = encode(tok, text)
            with torch.no_grad():
                logits = lm(ids[None].to(device)).logits[0]
            per.append(doc_bits(logits, ids, off, len(text)))
        bits, chars = sum(b for b, _ in per), sum(c for _, c in per)
        res["domains"][path.stem] = {"bpc": bits / chars, "rows": per}
        print(f"{path.stem:12s} {bits / chars:.4f} bits/char ({len(per)} windows) {time.time() - t0:.0f}s", flush=True)
    if device.startswith("cuda"):
        res["peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
        print(f"peak GPU memory {res['peak_gb']:.1f} GB", flush=True)
    res["seconds"] = time.time() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print(f"SOLO-DONE {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
