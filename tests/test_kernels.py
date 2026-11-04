"""Pilot P1/P6: Nemotron's Mamba ops are routed (idempotently): CPU / float64 tensors go to the
PyTorch reference even when the CUDA kernel packages are installed."""
import torch

from blammoe.models.kernels import OPS, route_mamba_kernels, use_kernel


def test_routing_is_installed_and_idempotent():
    from transformers.models.nemotron_h import modeling_nemotron_h as m
    first = route_mamba_kernels()
    fns = {n: getattr(m, n) for n in first}
    assert route_mamba_kernels() == first and set(first) <= set(OPS)
    assert all(getattr(m, n) is fns[n] and fns[n]._blammoe_routed for n in first)


def test_dispatch_rule():
    assert not use_kernel((torch.zeros(2),), {})  # CPU
    assert not use_kernel((), {"x": torch.zeros(2, dtype=torch.float64)})
    assert not use_kernel((3, None), {})  # no tensors
    if torch.cuda.is_available():
        assert use_kernel((torch.zeros(2, device="cuda", dtype=torch.bfloat16),), {})
        assert not use_kernel((torch.zeros(2, device="cuda", dtype=torch.float64),), {})
