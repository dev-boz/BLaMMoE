"""Tokenize pilot windows for one model, with causal closed ends (docs/pilot-plan.md, P5-P6).

    HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python scripts/pilot_tokenize.py \
        <windows.jsonl> <model_key> <hf_id> [procs]

Writes <windows>.<model_key>.pt next to the jsonl: {"hf_id", "jsonl", "views": [{ids, offsets,
closed, text_len}]}, one per window in file order. Texts are NFC-normalized first (Qwen's normalizer
is NFC; the closed-end rule needs text the normalizer leaves alone). Closed ends cost ~100 short
pre-tokenizer calls per pre-token, so windows are spread over ``procs`` processes.
"""
from __future__ import annotations

import json
import os
import sys
import time
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import torch

_TOK = None


def _init(hf_id: str) -> None:
    global _TOK
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(hf_id)


def _one(text: str) -> dict:
    from blammoe.pilot.data import tokenize
    v = tokenize(_TOK, unicodedata.normalize("NFC", text))
    return {"ids": v.ids, "offsets": v.offsets, "closed": v.closed, "text_len": v.text_len}


def main() -> int:
    src, key, hf_id = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    procs = int(sys.argv[4]) if len(sys.argv) > 4 else max(1, (os.cpu_count() or 2) - 2)
    texts = [json.loads(l)["text"] for l in open(src)]
    t0 = time.time()
    with Pool(procs, initializer=_init, initargs=(hf_id,)) as pool:
        views = pool.map(_one, texts, chunksize=8)
    out = src.with_name(f"{src.stem}.{key}.pt")
    torch.save({"hf_id": hf_id, "jsonl": str(src), "views": views}, out)
    n_tok = sum(len(v["ids"]) for v in views)
    print(f"TOKENIZE-DONE {len(views)} windows, {n_tok} tokens, {time.time() - t0:.0f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
