"""True 4-bit group-wise weight quantisation for fused MoE expert tensors (pilot P1).

transformers 5.x stores a layer's routed experts fused into 3-D parameters
(``gate_up_proj`` / ``up_proj`` / ``down_proj``: [E, out, in]). The stock bitsandbytes /
GPTQ integrations only quantise ``nn.Linear``, so they would leave ~95% of a 30B MoE's
weights in bf16. This module packs those tensors itself.

Format (asymmetric round-to-nearest, like llama.cpp's Q4_1): along the last (input) dim,
each group of ``group`` weights shares a scale and a minimum stored in ``meta_dtype``;
each weight is a 4-bit code in 0..15, two codes per uint8. At group 64 with fp16 meta
that is 4 + 32/64 = 4.5 bits per weight. No sub-4-bit codes anywhere (docs/pilot-plan.md).

Unpacking is deterministic, so a float64 audit can rebuild exactly the weights a GPU run
used (``unpack4(..., dtype=torch.float64)``) one expert or layer at a time. On CUDA (bf16 /
fp16 / fp32 out) the unpack is one fused Triton kernel, bit-for-bit equal to the torch ops
(``mul_rn`` then ``add_rn``: the same two roundings, no FMA): the torch version moves ~27 bytes
per weight through memory, the kernel 2.5, and unpacking was ~4 s of a ~12 s pilot training
step (GPU job 3c, 2026-11-04).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:  # CPU-only installs: the torch path below is used
    triton = None

LEVELS = 15  # 4-bit codes 0..15

if triton is not None:
    @triton.jit
    def _unpack4_kernel(codes, scale, minv, out, n, IN: tl.constexpr, GROUP: tl.constexpr, BLOCK: tl.constexpr):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        ok = offs < n
        row, col = offs // IN, offs % IN
        byte = tl.load(codes + row * (IN // 2) + col // 2, mask=ok, other=0).to(tl.int32)
        q = ((byte >> ((col % 2) * 4)) & 0xF).to(tl.float32)
        g = row * (IN // GROUP) + col // GROUP
        s = tl.load(scale + g, mask=ok, other=0).to(tl.float32)
        m = tl.load(minv + g, mask=ok, other=0).to(tl.float32)
        tl.store(out + offs, libdevice.add_rn(libdevice.mul_rn(q, s), m).to(out.dtype.element_ty), mask=ok)


def _unpack4_triton(p: "Packed4", dtype: torch.dtype) -> torch.Tensor:
    out = torch.empty(p.shape, dtype=dtype, device=p.codes.device)
    n = out.numel()
    if n >= 2**31:
        raise ValueError("unpack in smaller chunks (int32 offsets)")
    if n:
        BLOCK = 1024
        _unpack4_kernel[(triton.cdiv(n, BLOCK),)](p.codes.contiguous(), p.scale.contiguous(), p.minv.contiguous(),
                                                   out, n, IN=p.shape[-1], GROUP=p.group, BLOCK=BLOCK)
    return out


@dataclass(frozen=True)
class Packed4:
    """A 4-bit packed tensor. ``codes`` [..., in/2] uint8 (low nibble = even column);
    ``scale`` / ``minv`` [..., in/group]; ``shape`` = the original shape."""

    codes: torch.Tensor
    scale: torch.Tensor
    minv: torch.Tensor
    shape: tuple[int, ...]
    group: int

    def __getitem__(self, idx) -> "Packed4":
        """Index the leading dims (e.g. one expert ``p[e]`` or several ``p[idx]``) without
        unpacking anything; the last (input) dim must stay whole."""
        codes, scale, minv = self.codes[idx], self.scale[idx], self.minv[idx]
        return Packed4(codes, scale, minv, (*codes.shape[:-1], self.shape[-1]), self.group)

    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in (self.codes, self.scale, self.minv))

    def bits_per_weight(self) -> float:
        n = 1
        for s in self.shape:
            n *= s
        return 8 * self.nbytes() / n

    def to(self, device) -> "Packed4":
        return Packed4(self.codes.to(device), self.scale.to(device), self.minv.to(device), self.shape, self.group)


def pack4(w: torch.Tensor, group: int = 64, meta_dtype: torch.dtype = torch.float16) -> Packed4:
    """Quantise ``w`` [..., in] to 4 bits per weight in groups of ``group`` along ``in``.
    Round-to-nearest; per group, ``minv`` maps to code 0 and ``minv + 15*scale`` to code 15.
    The scale and minimum are rounded to ``meta_dtype`` first, and codes are computed against
    the rounded values, so the error bound (half a step) holds for what ``unpack4`` returns."""
    if w.shape[-1] % group or group % 2:
        raise ValueError(f"last dim {w.shape[-1]} must be a multiple of an even group ({group})")
    x = w.detach().to(torch.float32).reshape(*w.shape[:-1], w.shape[-1] // group, group)
    lo, hi = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    scale = ((hi - lo) / LEVELS).to(meta_dtype)
    minv = lo.to(meta_dtype)
    s32 = scale.to(torch.float32)
    safe = torch.where(s32 > 0, s32, torch.ones_like(s32))  # constant group -> every code 0
    q = ((x - minv.to(torch.float32)) / safe).round().clamp_(0, LEVELS).to(torch.uint8)
    q = q.reshape(*w.shape[:-1], w.shape[-1])
    codes = q[..., 0::2] | (q[..., 1::2] << 4)
    return Packed4(codes.contiguous(), scale.squeeze(-1), minv.squeeze(-1), tuple(w.shape), group)


def unpack4(p: Packed4, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Rebuild the weights: ``minv + code * scale``, computed in float32 (float64 if asked).
    On CUDA with Triton, for bf16 / fp16 / fp32, one fused kernel with the same result."""
    if triton is not None and p.codes.is_cuda and dtype in (torch.bfloat16, torch.float16, torch.float32):
        return _unpack4_triton(p, dtype)
    return unpack4_torch(p, dtype)


def unpack4_torch(p: Packed4, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """``unpack4`` in torch ops (any device and dtype; the reference for the Triton kernel)."""
    work = torch.float64 if dtype == torch.float64 else torch.float32
    q = torch.empty(*p.codes.shape[:-1], p.shape[-1], dtype=work, device=p.codes.device)
    q[..., 0::2] = p.codes & 0xF  # written straight into the float buffer: no stack, no extra copy
    q[..., 1::2] = p.codes >> 4
    q = q.view(*q.shape[:-1], p.shape[-1] // p.group, p.group)
    w = q.mul_(p.scale.to(work).unsqueeze(-1)).add_(p.minv.to(work).unsqueeze(-1))  # = minv + code * scale
    return w.view(p.shape).to(dtype)
