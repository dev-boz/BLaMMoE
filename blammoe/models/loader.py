"""Load frozen HF MoE checkpoints, and save / reload them with 4-bit experts (pilot P1).

A 30B MoE is 61 GB in bf16, too big to train next to a partner on a 64 GB card. So each model is
quantised once on CPU (``quantize_and_save``: experts -> 4-bit packs, everything else kept as
is) and saved to the Data drive (~20 GB). ``load_quantized`` rebuilds the model skeleton on the
meta device (no 61 GB allocation, no random init), installs the recording MoE blocks, and
attaches the saved tensors directly on the target device.

Every parameter and buffer (including non-persistent ones such as rotary ``inv_freq``) is
saved and restored by name, so the reloaded model computes exactly what the quantised model did.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from blammoe.models.kernels import route_mamba_kernels
from blammoe.models.moe_record import RecordingMoE, install_recording
from blammoe.models.quant import Packed4

FORMAT = 1
route_mamba_kernels()  # Nemotron Mamba ops: kernels on CUDA, PyTorch reference on CPU / float64


def load_frozen(hf_id: str, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu",
                revision: str | None = None) -> nn.Module:
    """``from_pretrained`` -> eval, frozen, eager experts (the recording blocks replace them anyway)."""
    lm = AutoModelForCausalLM.from_pretrained(hf_id, revision=revision, dtype=dtype,
                                              experts_implementation="eager").to(device).eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def _expert_names(lm: nn.Module, blocks: dict[int, RecordingMoE]) -> set[str]:
    by_id = {id(getattr(b.experts, n)): None for b in blocks.values() for n in b.weight_names}
    return {n for n, p in lm.named_parameters() if id(p) in by_id}


def quantize_and_save(lm: nn.Module, out_dir: str | Path, group: int = 64) -> Path:
    """Quantise ``lm``'s routed experts to 4-bit in place and save the whole model to ``out_dir``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    blocks = {i: m for i, m in _recording(lm).items()}
    expert_names = _expert_names(lm, blocks)
    for b in blocks.values():
        if not b.packed:
            b.quantize(group)
    dense = {n: t.detach().cpu() for n, t in lm.named_parameters() if n not in expert_names}
    dense.update({n: t.detach().cpu() for n, t in lm.named_buffers()})
    packed = {i: {n: (p.codes.cpu(), p.scale.cpu(), p.minv.cpu(), p.shape, p.group) for n, p in b.packed.items()}
              for i, b in blocks.items()}
    torch.save(dense, out / "dense.pt")
    torch.save(packed, out / "experts4.pt")
    lm.config.save_pretrained(out)
    (out / "blammoe-quant.json").write_text(json.dumps(
        {"format": FORMAT, "group": group, "model_type": lm.config.model_type,
         "name_or_path": getattr(lm.config, "_name_or_path", ""), "expert_params": sorted(expert_names)}, indent=1))
    return out


def load_quantized(qdir: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Rebuild a model saved by ``quantize_and_save`` directly on ``device``."""
    q = Path(qdir)
    meta = json.loads((q / "blammoe-quant.json").read_text())
    if meta["format"] != FORMAT:
        raise ValueError(f"unknown quant format {meta['format']}")
    cfg = AutoConfig.from_pretrained(q)
    cfg._experts_implementation = "eager"
    with torch.device("meta"):
        lm = AutoModelForCausalLM.from_config(cfg)
    blocks = install_recording(lm)
    dense = torch.load(q / "dense.pt", map_location=device, weights_only=True)
    for name, t in dense.items():
        _assign(lm, name, t)
    packed = torch.load(q / "experts4.pt", map_location=device, weights_only=True)
    for i, b in blocks.items():
        for n, (codes, scale, minv, shape, group) in packed[i].items():
            b.packed[n] = Packed4(codes, scale, minv, tuple(shape), group)
            setattr(b.experts, n, nn.Parameter(torch.empty(0, dtype=scale.dtype, device=device), requires_grad=False))
    left = [n for n, t in list(lm.named_parameters()) + list(lm.named_buffers()) if t.is_meta]
    if left:
        raise ValueError(f"tensors not restored: {left[:5]}{'...' if len(left) > 5 else ''}")
    lm.eval()
    for p in lm.parameters():
        p.requires_grad_(False)
    return lm


def _recording(lm: nn.Module) -> dict[int, RecordingMoE]:
    found = {int(n.split(".")[n.split(".").index("layers") + 1]): m
             for n, m in lm.named_modules() if isinstance(m, RecordingMoE)}
    return found or install_recording(lm)


def _assign(lm: nn.Module, name: str, t: torch.Tensor) -> None:
    """Put ``t`` at ``name`` (a parameter or buffer path), keeping its kind and persistence."""
    mod_name, _, attr = name.rpartition(".")
    mod = lm.get_submodule(mod_name)
    if attr in mod._parameters:
        mod._parameters[attr] = nn.Parameter(t, requires_grad=False)
    elif attr in mod._buffers:
        mod._buffers[attr] = t
    else:
        raise KeyError(name)
