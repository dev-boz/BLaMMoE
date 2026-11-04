"""Build the pilot's per-domain eval windows (docs/pilot-plan.md, P4 and step 3).

    HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python scripts/pilot_evalsets.py <out_dir> [n_per_domain]

Writes <out_dir>/<domain>.jsonl, one {"domain", "source", "start", "text"} per window of WINDOW chars,
drawn with a fixed seed. Domains:
- prose_2026: papers/ markdown from 2026 (arXiv 26xx), newer than both pilot models
- code_repo: this repo's Python (written Oct-Nov 2026), unseen by both
- code_tf2026: transformers' modeling code for 2026 models (templated from older files: caveat)
- maths: HuggingFaceTB/finemath (finemath-4plus), streamed
- de, zh: Wikipedia (wikimedia/wikipedia 20231101), streamed
The streamed sets are older text both models have likely seen; they are for comparing the two
models' solo strengths, not for measuring knowledge either lacks.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

WINDOW = 2000
SEED = 20261104
ROOT = Path(__file__).resolve().parents[1]
TF_2026 = ("gemma4", "qwen3_5", "qwen3_5_moe", "deepseek_v4", "mistral4")


def local_docs(domain: str) -> list[tuple[str, str]]:
    if domain == "prose_2026":
        paths = sorted((ROOT / "papers").glob("26*.md"))
    elif domain == "code_repo":
        out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True)
        paths = [ROOT / p for p in out.stdout.split()]
    elif domain == "code_tf2026":
        import transformers
        base = Path(transformers.__file__).parent / "models"
        paths = sorted(p for d in TF_2026 for p in (base / d).glob("*.py"))
    else:
        raise KeyError(domain)
    return [(str(p.relative_to(p.parents[2]) if domain == "code_tf2026" else p.relative_to(ROOT)), p.read_text())
            for p in paths]


def streamed_docs(domain: str, n_docs: int) -> list[tuple[str, str]]:
    from datasets import load_dataset
    if domain == "maths":
        ds, key, name = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True), "text", "finemath"
    else:
        ds, key, name = load_dataset("wikimedia/wikipedia", f"20231101.{domain}", split="train", streaming=True), "text", f"wiki-{domain}"
    docs = []
    for i, row in enumerate(ds):
        if len(row[key]) >= WINDOW:
            docs.append((f"{name}#{i}", row[key]))
        if len(docs) >= n_docs:
            break
    return docs


def windows(docs: list[tuple[str, str]], n: int, rng: random.Random) -> list[dict]:
    """Up to ``n`` windows, at most a few per doc, spread over docs in a seeded order."""
    pool = [(src, text) for src, text in docs if len(text) >= WINDOW]
    rng.shuffle(pool)
    per_doc = max(1, -(-n // max(1, len(pool))))
    out = []
    for src, text in pool:
        starts = sorted(rng.sample(range(0, len(text) - WINDOW + 1, WINDOW), k=min(per_doc, len(text) // WINDOW)))
        out += [{"source": src, "start": s, "text": text[s:s + WINDOW]} for s in starts]
        if len(out) >= n:
            break
    return out[:n]


def main() -> int:
    out = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 64
    out.mkdir(parents=True, exist_ok=True)
    for domain in ("prose_2026", "code_repo", "code_tf2026", "maths", "de", "zh"):
        rng = random.Random(f"{SEED}-{domain}")
        docs = local_docs(domain) if domain in ("prose_2026", "code_repo", "code_tf2026") else streamed_docs(domain, 4 * n)
        rows = windows(docs, n, rng)
        with open(out / f"{domain}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps({"domain": domain, **r}, ensure_ascii=False) + "\n")
        print(f"{domain}: {len(rows)} windows from {len({r['source'] for r in rows})} docs", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    sys.stdout.flush()
    os._exit(code)  # skip interpreter teardown: datasets' streaming threads crash it (files are already closed)
