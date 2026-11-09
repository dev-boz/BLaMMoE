"""Train the translator of an ``HFFusedPair`` on general text (docs/pilot-plan.md, P5).

The toy recipe (``blammoe/toy/fused_train.py``) on two frozen HF MoEs: both models predict the
same windows, each with its own tokenizer, and the loss is the sum of their mean next-token CE.
Only the links train (AdamW, linear warmup then cosine decay). ``link_drop`` switches each link
off per step with that probability, from its own RNG, as in the toys. ``freeze_gates`` keeps every
reader gate at its start value (they are left out of the optimizer), so a reader can only lower its
effect through its other weights. Batches are drawn from the window list with a seeded
``random.Random`` so a run is reproducible from (data, seed).
"""
from __future__ import annotations

import random
import time
from collections.abc import Callable

import torch

from blammoe.pilot.data import TokView, make_batch, run
from blammoe.toy.moe import lr_at


def device_of(pair) -> torch.device:
    return next(pair.parameters()).device


def gates(pair) -> list[list[float]]:
    return [[round(float(torch.tanh(lk.rx_a.gate.detach())), 4), round(float(torch.tanh(lk.rx_b.gate.detach())), 4)]
            for lk in pair.links]


def train(
    pair, views_a: list[TokView], views_b: list[TokView], pad_a: int, pad_b: int, *, steps: int, batch_size: int,
    lr: float, warmup: int = 100, seed: int = 0, link_drop: float = 0.0, grad_clip: float = 1.0,
    log: Callable[[str], None] = print, log_every: int = 25, ce_chunk: int = 1024, freeze_gates: bool = False,
) -> list[dict]:
    """``views_a[i]`` and ``views_b[i]`` must be the same window. Returns the logged records.
    The loss is computed from final hidden states in chunks of ``ce_chunk`` tokens
    (``HFStack.ce``), so full-vocab logits for the whole batch never exist at once."""
    if len(views_a) != len(views_b):
        raise ValueError("views_a and views_b must hold the same windows")
    for va, vb in zip(views_a, views_b):
        if va.text_len != vb.text_len:
            raise ValueError("a window has different lengths for the two tokenizers")
    dev = device_of(pair)
    for lk in pair.links:
        for rx in (lk.rx_a, lk.rx_b):
            rx.gate.requires_grad_(not freeze_gates)
    params = [p for p in pair.bridge_parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    rng, drop_rng = random.Random(seed), random.Random(seed + 1)
    n_links = len(pair.links)
    pair.train()
    history, t0 = [], time.time()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, lr, warmup)
        idx = rng.sample(range(len(views_a)), batch_size)
        ba = make_batch([views_a[i] for i in idx], pad_a, dev)
        bb = make_batch([views_b[i] for i in idx], pad_b, dev)
        dropped = frozenset(n for n in range(n_links) if drop_rng.random() < link_drop) if link_drop else frozenset()
        ha, hb = run(pair, ba, bb, disabled=dropped, hidden=True)
        loss_a, loss_b = pair.A.ce(ha, ba.targets, ce_chunk), pair.B.ce(hb, bb.targets, ce_chunk)
        loss = loss_a + loss_b
        del ha, hb
        opt.zero_grad(set_to_none=True)
        if loss.requires_grad:  # every link dropped: nothing to train this step
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(params, grad_clip)
            opt.step()
        if step % log_every == 0 or step == steps - 1:
            rec = {"step": step, "loss_a": round(float(loss_a.detach()), 4), "loss_b": round(float(loss_b.detach()), 4),
                   "lr": round(opt.param_groups[0]["lr"], 7), "gates": gates(pair), "sec": round(time.time() - t0, 1)}
            if link_drop:
                rec["dropped"] = sorted(dropped)
            if dev.type == "cuda":
                rec["peak_gb"] = round(torch.cuda.max_memory_allocated(dev) / 1e9, 2)
            history.append(rec)
            log(str(rec))
    pair.eval()
    return history
