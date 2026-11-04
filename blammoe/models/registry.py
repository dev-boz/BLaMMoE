"""Model registry — concrete checkpoint specs per rung.

Fields tagged VERIFY are best-effort values that MUST be confirmed against the
real checkpoint before any code relies on them:
  - `expert_module_template` — confirm against `model.named_modules()`.
  - dimension fields          — confirm against the HF `config.json`.
Do not trust them until WP1 has checked them on the actual download. They are
here so an agent starts from a candidate, not a blank page.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    revision: str | None = None  # HF branch/tag; None == default (main)
    family: str = ""
    # VERIFY against named_modules() on the real checkpoint. `{layer}` and
    # `{expert}` are .format() placeholders resolved by blammoe.hooks.
    expert_module_template: str | None = None
    hidden_size: int | None = None  # VERIFY from config.json
    num_layers: int | None = None  # VERIFY
    num_experts: int | None = None  # VERIFY (routed experts, excl. shared)
    num_active: int | None = None  # VERIFY (top-k)
    notes: str = ""


REGISTRY: dict[str, ModelSpec] = {}


def register(spec: ModelSpec) -> ModelSpec:
    REGISTRY[spec.key] = spec
    return spec


def get(key: str) -> ModelSpec:
    if key not in REGISTRY:
        raise KeyError(f"unknown model key {key!r}; known: {sorted(REGISTRY)}")
    return REGISTRY[key]


# --- OLMoE family (spec: fine-grained, domain-specialized; Part 2 §C) ----------
# Numbers below are the published OLMoE-1B-7B config; VERIFY on download.
register(ModelSpec(
    key="olmoe-base",
    hf_id="allenai/OLMoE-1B-7B-0924",
    family="olmoe",
    expert_module_template="model.layers.{layer}.mlp.experts.{expert}",  # VERIFY
    hidden_size=2048, num_layers=16, num_experts=64, num_active=8,  # VERIFY
    notes="Rung 2/3 model A. Base pretrained checkpoint.",
))
register(ModelSpec(
    key="olmoe-instruct",
    hf_id="allenai/OLMoE-1B-7B-0924-Instruct",
    family="olmoe",
    expert_module_template="model.layers.{layer}.mlp.experts.{expert}",  # VERIFY
    hidden_size=2048, num_layers=16, num_experts=64, num_active=8,  # VERIFY
    notes="Rung 2 model B. Same family/arch, different fine-tune from olmoe-base.",
))
register(ModelSpec(
    key="olmoe-base-ckpt-early",
    hf_id="allenai/OLMoE-1B-7B-0924",
    revision="VERIFY-pick-an-intermediate-branch",  # HF has intermediate steps
    family="olmoe",
    expert_module_template="model.layers.{layer}.mlp.experts.{expert}",  # VERIFY
    hidden_size=2048, num_layers=16, num_experts=64, num_active=8,  # VERIFY
    notes="Rung 1: SAME run as olmoe-base, EARLIER checkpoint. Pick a real "
          "revision from the model's 'Files and versions' branches.",
))

# --- Qwen-MoE family (Rung 3 cross-family target) ------------------------------
register(ModelSpec(
    key="qwen-moe",
    hf_id="Qwen/Qwen1.5-MoE-A2.7B",
    family="qwen_moe",
    expert_module_template="model.layers.{layer}.mlp.experts.{expert}",  # VERIFY
    hidden_size=2048, num_layers=24, num_experts=60, num_active=4,  # VERIFY
    notes="Rung 3 model B. Has shared experts too (excluded from count above); "
          "confirm whether dims match OLMoE — decides Procrustes vs lstsq.",
))

# --- Small-level pilot (docs/pilot-plan.md): two labs, same size class ----------------
# Verified 2026-11-04 against each repo's config.json (tests/test_registry_pilot.py re-checks
# whenever the config is in the local HF cache). transformers 5.x fuses experts into 3-D
# tensors, so there is no per-expert module path: use blammoe.models.moe_record instead.
register(ModelSpec(
    key="qwen3-30b-a3b-base",
    hf_id="Qwen/Qwen3-30B-A3B-Base",
    family="qwen3_moe",
    expert_module_template=None,  # fused experts (model.layers.{i}.mlp.experts.gate_up_proj [E, 2f, d])
    hidden_size=2048, num_layers=48, num_experts=128, num_active=8,
    notes="Pilot model Q (Alibaba). Every layer attention + MoE; gated experts (ffn 768), no shared "
          "expert. Byte-level BPE, 151,936 vocab. Apache-2.0.",
))
register(ModelSpec(
    key="nemotron3-nano-30b-a3b-base",
    hf_id="nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16",
    family="nemotron_h",
    expert_module_template=None,  # fused experts (model.layers.{i}.mixer.experts.up_proj [E, f, d])
    hidden_size=2688, num_layers=52, num_experts=128, num_active=6,
    notes="Pilot model N (NVIDIA). 52 blocks: 23 Mamba2, 23 MoE, 6 attention; num_layers counts all "
          "blocks. Ungated experts (ffn 1856), sigmoid router x2.5, 1 shared expert (never on the bus). "
          "Byte-level BPE, 131,072 vocab. NVIDIA Open Model License.",
))
