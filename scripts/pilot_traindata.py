"""Build the pilot's translator training windows (docs/pilot-plan.md, P4-P5).

    HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python scripts/pilot_traindata.py \
        <out_dir> [n_windows] [window_chars]

Writes <out_dir>/train.jsonl, one {"domain", "source", "start", "text"} per window (NFC-normalized,
one window per document at a seeded offset). The mix covers every eval domain, so the translator
can learn to pass on what one model knows and the other lacks:
- en: HuggingFaceFW/fineweb-edu (sample-10BT)
- code: codeparrot/codeparrot-clean (Python; repos named like transformers or BLaMMoE skipped,
  since code_tf2026 / code_repo are eval sets)
- maths: HuggingFaceTB/finemath (finemath-4plus)
- de, zh: Wikipedia 20231101
The streamed eval sets (scripts/pilot_evalsets.py) used rows < 400 of the same maths / wiki
streams; training skips the first SKIP rows of every stream.
"""
from __future__ import annotations

import json
import os
import random
import sys
import unicodedata
from pathlib import Path

SEED = 20261105
SKIP = 10_000
MIX = {"en": 0.30, "code": 0.20, "maths": 0.20, "de": 0.15, "zh": 0.15}


def stream(domain: str):
    from datasets import load_dataset
    if domain == "en":
        return load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True), "text", "fineweb-edu"
    if domain == "code":
        return load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True), "content", "codeparrot"
    if domain == "maths":
        return load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True), "text", "finemath"
    return load_dataset("wikimedia/wikipedia", f"20231101.{domain}", split="train", streaming=True), "text", f"wiki-{domain}"


def excluded(domain: str, row: dict) -> bool:
    if domain != "code":
        return False
    repo = row.get("repo_name", "").lower()
    return "transformers" in repo or "blammoe" in repo


def windows(domain: str, n: int, chars: int, rng: random.Random) -> list[dict]:
    ds, key, name = stream(domain)
    out = []
    for i, row in enumerate(ds):
        if i < SKIP or excluded(domain, row):
            continue
        text = unicodedata.normalize("NFC", row[key])
        if len(text) < chars:
            continue
        start = rng.randrange(0, len(text) - chars + 1)
        out.append({"domain": domain, "source": f"{name}#{i}", "start": start, "text": text[start:start + chars]})
        if len(out) >= n:
            break
    return out


def main() -> int:
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 24_000
    chars = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for domain, share in MIX.items():
        got = windows(domain, round(n * share), chars, random.Random(f"{SEED}-{domain}"))
        print(f"{domain}: {len(got)} windows", flush=True)
        rows += got
    random.Random(SEED).shuffle(rows)
    with open(out / "train.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"TRAINDATA-DONE {len(rows)} windows -> {out / 'train.jsonl'}", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # skip interpreter teardown: datasets' streaming threads crash it
