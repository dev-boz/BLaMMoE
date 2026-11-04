"""Quantise a pilot model's routed experts to true 4-bit and save it (docs/pilot-plan.md, step 3).

    HF_HOME=/media/boz/Data/blammoe/hf_cache CUDA_VISIBLE_DEVICES="" PYTHONPATH=. \
      .venv/bin/python scripts/pilot_quantize.py <hf_id> <out_dir> [group]

Runs on CPU in bf16 (~61-63 GB RAM). After saving, every file is read back with O_DIRECT (no
page cache: this box has a stuck RAM bit, see memory notes) and compared tensor for tensor with
the quantised model still in memory; exits nonzero on any mismatch.
"""
from __future__ import annotations

import io
import os
import sys
import time

import torch

from blammoe.models.loader import _recording, load_frozen, quantize_and_save


def read_direct(path: str) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        size, chunks, block = os.fstat(fd).st_size, [], 8 << 20
        import mmap
        buf = mmap.mmap(-1, block)  # page-aligned buffer, as O_DIRECT needs
        while True:
            n = os.readv(fd, [buf])
            if n == 0:
                break
            chunks.append(bytes(buf[:n]))
        data = b"".join(chunks)
        assert len(data) == size, (len(data), size)
        return data
    finally:
        os.close(fd)


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main() -> int:
    hf_id, out = sys.argv[1], sys.argv[2]
    group = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    torch.set_num_threads(os.cpu_count())
    t0 = time.time()
    lm = load_frozen(hf_id, dtype=torch.bfloat16, device="cpu")
    print(f"loaded {hf_id} in {time.time() - t0:.0f}s", flush=True)
    quantize_and_save(lm, out, group)
    print(f"quantised + saved to {out} at {time.time() - t0:.0f}s", flush=True)
    live_dense = {**dict(lm.named_parameters()), **dict(lm.named_buffers())}
    live_packed = {i: {n: (p.codes, p.scale, p.minv, p.shape, p.group) for n, p in b.packed.items()}
                   for i, b in _recording(lm).items()}
    bad = 0
    for name, live in (("dense.pt", live_dense), ("experts4.pt", live_packed)):
        path = os.path.join(out, name)
        direct = torch.load(io.BytesIO(read_direct(path)), map_location="cpu", weights_only=True)
        if name == "dense.pt":
            live = {k: live[k] for k in direct}  # experts' emptied placeholders aren't saved
        ok = same(direct, live)
        bad += not ok
        print(f"{'OK ' if ok else 'BAD'} {name} {os.path.getsize(path) / 1e9:.2f} GB (O_DIRECT re-read vs memory)", flush=True)
        del direct
    print(f"QUANT-DONE {hf_id} bad={bad} {time.time() - t0:.0f}s", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
