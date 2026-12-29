"""Llama-style decoder-only model built from the run configuration."""

from transformers import LlamaConfig, LlamaForCausalLM

from mesh.config import Config


def llama_config(cfg: Config) -> LlamaConfig:
    return LlamaConfig(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_layers,
        num_attention_heads=cfg.num_heads,
        num_key_value_heads=cfg.num_heads,
        max_position_embeddings=cfg.context_length,
        tie_word_embeddings=cfg.tie_weights,
        attention_dropout=0.0,
        # ids fixed by the order of the special tokens in mesh.tokenizer
        eos_token_id=0,
        bos_token_id=1,
        pad_token_id=2,
    )


def build_model(cfg: Config) -> LlamaForCausalLM:
    return LlamaForCausalLM._from_config(llama_config(cfg), attn_implementation="sdpa")


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters())  # tied weights counted once
