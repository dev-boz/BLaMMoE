"""Tiny random HF MoE models (float64, CPU, eager experts) shared by the pilot tests."""
import torch
from transformers import NemotronHConfig, NemotronHForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

from blammoe.models.kernels import route_mamba_kernels

VOCAB = 97


def tiny_qwen(hidden: int = 32, vocab: int = VOCAB):
    cfg = Qwen3MoeConfig(vocab_size=vocab, hidden_size=hidden, intermediate_size=64, moe_intermediate_size=16,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                         num_experts=8, num_experts_per_tok=2, norm_topk_prob=True, max_position_embeddings=64,
                         experts_implementation="eager")
    return Qwen3MoeForCausalLM(cfg)


def tiny_nemotron(hidden: int = 32, vocab: int = VOCAB):
    cfg = NemotronHConfig(vocab_size=vocab, hidden_size=hidden,
                          layers_block_type=["linear_attention", "moe", "full_attention", "moe"],
                          num_attention_heads=4, num_key_value_heads=2, head_dim=8, intermediate_size=64,
                          mamba_num_heads=4, mamba_head_dim=16, n_groups=2, ssm_state_size=8, chunk_size=8,
                          n_routed_experts=8, num_experts_per_tok=3, moe_intermediate_size=16,
                          moe_shared_expert_intermediate_size=24, routed_scaling_factor=2.5,
                          max_position_embeddings=64, experts_implementation="eager")
    return NemotronHForCausalLM(cfg)


MAKERS = {"qwen3_moe": tiny_qwen, "nemotron_h": tiny_nemotron}


def build(kind: str, hidden: int = 32, seed: int = 0, vocab: int = VOCAB):
    route_mamba_kernels()  # float64 CPU runs need the PyTorch Mamba reference
    torch.manual_seed(seed)
    m = MAKERS[kind](hidden, vocab).double().eval()
    with torch.no_grad():  # random correction bias so nemotron routing isn't degenerate
        for mod in m.modules():
            if hasattr(mod, "e_score_correction_bias"):
                mod.e_score_correction_bias.normal_(0, 0.1)
    return m
