"""Bits per character for HF models on raw text (pilot P4/P5; same unit as the toys).

Models with different tokenizers are compared on the same characters: only tokens that start at
or after ``skip_chars`` are scored (everything before is context), and their bits are divided by
the characters from the first scored token's start to the end of the text. Special tokens (a BOS
the tokenizer adds; zero-width offsets) are context, never scored.
"""
from __future__ import annotations

import math
import unicodedata

import torch


def encode(tokenizer, text: str) -> tuple[torch.Tensor, list[tuple[int, int]]]:
    text = unicodedata.normalize("NFC", text)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=True, split_special_tokens=True)
    return torch.tensor(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def scored_positions(offsets: list[tuple[int, int]], skip_chars: int) -> tuple[list[int], int]:
    """Token indices t >= 1 to score (start >= skip_chars, not zero-width) and the char where scoring starts."""
    ts = [t for t in range(1, len(offsets)) if offsets[t][0] >= skip_chars and offsets[t][1] > offsets[t][0]]
    if not ts:
        raise ValueError(f"no token starts at or after char {skip_chars}")
    return ts, offsets[ts[0]][0]


def doc_bits(logits: torch.Tensor, ids: torch.Tensor, offsets: list[tuple[int, int]], text_len: int,
             skip_chars: int = 64) -> tuple[float, int]:
    """logits [T, V] from a forward on ``ids`` [T] -> (total bits, chars) over the scored span."""
    ts, start = scored_positions(offsets, skip_chars)
    t = torch.tensor(ts)
    rows = logits[(t - 1).to(logits.device)].cpu().double()  # scored rows only, float64 on CPU (GPU memory is tight)
    lp = torch.log_softmax(rows, dim=-1)
    nats = -lp[torch.arange(len(ts)), ids.cpu()[t]].sum().item()
    return nats / math.log(2), text_len - start
