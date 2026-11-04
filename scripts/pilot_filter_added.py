"""Drop pilot windows that contain a tokenizer's non-special added-token strings (pilot P6).

    HF_HOME=/media/boz/Data/blammoe/hf_cache PYTHONPATH=. .venv/bin/python scripts/pilot_filter_added.py \
        <hf_id>[,<hf_id>...] <windows.jsonl>...

Strings such as Qwen3's "<think>" are matched before the pre-tokenizer, so the causal closed-end
rule (blammoe/data/closed_ends.py) can't cover them. Each jsonl is rewritten without those windows
(the original kept as <name>.jsonl.unfiltered), so every model's tokenized views stay aligned.
Run it before scripts/pilot_tokenize.py.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

from transformers import AutoTokenizer

from blammoe.data.closed_ends import added_token_strings


def main() -> int:
    strings = set()
    for hf_id in sys.argv[1].split(","):
        strings |= set(added_token_strings(AutoTokenizer.from_pretrained(hf_id)))
    for path in map(Path, sys.argv[2:]):
        lines = [l for l in path.read_text().split("\n") if l]  # not splitlines(): U+2028 inside strings
        keep = [l for l in lines if not any(s in json.loads(l)["text"] for s in strings)]
        if len(keep) < len(lines):
            shutil.copy(path, path.with_name(path.name + ".unfiltered"))
            path.write_text("".join(l + "\n" for l in keep))
        print(f"{path.name}: kept {len(keep)} of {len(lines)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
