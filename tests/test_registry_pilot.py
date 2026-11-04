"""Pilot registry entries match the real config.json (skipped when it isn't in the local HF cache)."""
import os

import pytest

from blammoe.models.registry import get

HF_HOME = os.environ.get("HF_HOME", "/media/boz/Data/blammoe/hf_cache")
FIELDS = {  # registry field -> config.json keys (first one present wins)
    "hidden_size": ("hidden_size",),
    "num_experts": ("num_experts", "n_routed_experts"),
    "num_active": ("num_experts_per_tok",),
}


@pytest.mark.parametrize("key", ["qwen3-30b-a3b-base", "nemotron3-nano-30b-a3b-base"])
def test_pilot_registry_matches_config(key):
    from huggingface_hub import try_to_load_from_cache
    spec = get(key)
    path = try_to_load_from_cache(spec.hf_id, "config.json", cache_dir=os.path.join(HF_HOME, "hub"))
    if not isinstance(path, str):
        pytest.skip(f"{spec.hf_id} config.json not in the local HF cache")
    import json
    cfg = json.load(open(path))
    for field, keys in FIELDS.items():
        want = next(cfg[k] for k in keys if k in cfg)
        assert getattr(spec, field) == want, field
    n_layers = len(cfg["hybrid_override_pattern"]) if "hybrid_override_pattern" in cfg else cfg["num_hidden_layers"]
    assert spec.num_layers == n_layers
    if spec.family == "nemotron_h":
        assert cfg["hybrid_override_pattern"].count("E") == 23
