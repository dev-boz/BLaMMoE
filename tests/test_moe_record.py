"""Pilot P2: on tiny random Qwen3-MoE and Nemotron-H models (float64, CPU), the recording
wrapper leaves the logits bit-for-bit unchanged, its recorded slots are each routed expert's
own output (re-weighted they rebuild the routed sum; each equals that expert run on that
token alone), and the 4-bit path equals the HF model running on the unpacked weights."""
import copy

import pytest
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from blammoe.models.moe_record import RecordingMoE, install_recording
from blammoe.models.quant import pack4, unpack4


def tiny_qwen():
    cfg = Qwen3MoeConfig(vocab_size=97, hidden_size=32, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, max_position_embeddings=64, experts_implementation="eager")
    return Qwen3MoeForCausalLM(cfg)


def tiny_nemotron():
    cfg = NemotronHConfig(vocab_size=97, hidden_size=32, layers_block_type=["linear_attention", "moe", "full_attention", "moe"],
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
                          mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
                          n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
                          moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5, use_mamba_kernels=False,
                          max_position_embeddings=64, experts_implementation="eager")
    return NemotronHForCausalLM(cfg)


MAKERS = {"qwen3_moe": tiny_qwen, "nemotron_h": tiny_nemotron}


def build(kind):
    torch.manual_seed(0)
    m = MAKERS[kind]().double().eval()
    with torch.no_grad():  # random router + correction bias so routing isn't degenerate
        for mod in m.modules():
            if hasattr(mod, "e_score_correction_bias"):
                mod.e_score_correction_bias.normal_(0, 0.1)
    return m


IDS = torch.randint(0, 97, (2, 11), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_wrapper_is_exact_and_finds_every_moe_layer(kind):
    m = build(kind)
    with torch.no_grad():
        ref = m(IDS).logits
    blocks = install_recording(m)
    assert sorted(blocks) == ([0, 1] if kind == "qwen3_moe" else [1, 3])
    for b in blocks.values():
        b.record = True
    with torch.no_grad():
        out = m(IDS).logits
    assert torch.equal(out, ref)


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_slots_are_each_routed_experts_own_output(kind):
    m = build(kind)
    blocks = install_recording(m)
    inputs = {}
    for layer, b in blocks.items():
        b.record = True
        b.register_forward_hook(lambda mod, i, o, layer=layer: inputs.__setitem__(layer, (i[0].clone(), o.clone())))
    with torch.no_grad():
        m(IDS)
        for layer, b in blocks.items():
            x, out = inputs[layer]
            assert b.last_idx.shape == (2, 11, b.top_k)
            assert b.last_slots.shape == (2, 11, b.top_k, 32)
            flat = x.reshape(-1, 32)
            _, w, _ = b.gate(flat if kind == "qwen3_moe" else x)
            routed = (b.last_slots.reshape(-1, b.top_k, 32) * w[..., None]).sum(1).reshape(out.shape)
            shared = b.shared(x) if b.shared is not None else 0
            tol = 1e-12 if w.dtype == torch.float64 else 1e-8  # nemotron routes in float32 by design
            assert torch.allclose(routed + shared, out, atol=tol)
            t, s = 7, 1  # one token, one slot: same as running that expert on that token alone
            e = int(b.last_idx.reshape(-1, b.top_k)[t, s])
            assert torch.allclose(b.last_slots.reshape(-1, b.top_k, 32)[t, s], b.expert(flat[t:t + 1], e)[0], atol=1e-12)


@pytest.mark.parametrize("kind", sorted(MAKERS))
def test_quantized_path_equals_hf_on_unpacked_weights(kind):
    m = build(kind)
    ref_model = copy.deepcopy(m)
    with torch.no_grad():  # HF reference: experts replaced by exactly what the packs unpack to
        for mod in ref_model.modules():
            if type(mod).__name__ in ("Qwen3MoeExperts", "NemotronHExperts"):
                for n in ("gate_up_proj", "up_proj", "down_proj"):
                    if hasattr(mod, n):
                        p = getattr(mod, n)
                        p.copy_(unpack4(pack4(p.data, 16), torch.float64))
        ref = ref_model(IDS).logits
    blocks = install_recording(m)
    for b in blocks.values():
        b.quantize(16)
        assert all(getattr(b.experts, n).numel() == 0 for n in b.weight_names)  # originals freed
    with torch.no_grad():
        out = m(IDS).logits
    assert torch.equal(out, ref)


def test_rejects_unsupported_block():
    with pytest.raises(ValueError):
        RecordingMoE(torch.nn.Linear(2, 2))
