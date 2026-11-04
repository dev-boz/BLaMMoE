"""Route Nemotron-H's Mamba ops by device and dtype (pilot P1/P6).

transformers picks the Mamba implementation once, at import: the ``causal_conv1d`` /
``mamba_ssm`` CUDA kernels if those packages are installed, otherwise its own PyTorch reference.
There is no device or dtype check, so with the kernels installed a CPU or float64 forward (the
tiny-model tests, the float64 leak audit) hits a kernel that refuses it. ``route_mamba_kernels``
replaces each op in ``modeling_nemotron_h`` with a router: CUDA tensors in fp16 / bf16 / fp32 go
to the installed kernel, anything on CPU or in float64 goes to the PyTorch reference.
"""
from __future__ import annotations

import functools

import torch

OPS = ("causal_conv1d_fn", "causal_conv1d_update", "mamba2_split_conv1d_scan_combined",
       "mamba2_selective_state_update", "mamba2_chunk_scan")
KERNEL_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _tensors(args, kwargs):
    for x in (*args, *kwargs.values()):
        if isinstance(x, torch.Tensor):
            yield x


def _reference(fn):
    while hasattr(fn, "__wrapped__"):
        fn = fn.__wrapped__
    return fn


def use_kernel(args, kwargs) -> bool:
    ts = [t for t in _tensors(args, kwargs) if t.is_floating_point()]
    return bool(ts) and all(t.is_cuda and t.dtype in KERNEL_DTYPES for t in ts)


def route_mamba_kernels() -> list[str]:
    """Install the routers (idempotent). Returns the ops that are routed."""
    from transformers.models.nemotron_h import modeling_nemotron_h as m
    done = []
    for name in OPS:
        fn = getattr(m, name, None)
        if fn is None:
            continue
        if not getattr(fn, "_blammoe_routed", False):
            kernel, ref = fn, _reference(fn)

            @functools.wraps(ref)
            def routed(*args, _k=kernel, _r=ref, **kwargs):
                return _k(*args, **kwargs) if use_kernel(args, kwargs) else _r(*args, **kwargs)

            routed._blammoe_routed = True
            routed._blammoe_kernel, routed._blammoe_reference = kernel, ref
            setattr(m, name, routed)
        done.append(name)
    return done
