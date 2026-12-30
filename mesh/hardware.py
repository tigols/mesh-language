"""Detect the accelerator and choose precision and micro-batch size.

Usage: python -m mesh.hardware
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from mesh.config import Config, load_config


@dataclass
class Hardware:
    device: str  # "cuda" or "cpu"
    name: str
    count: int
    vram_gb: float
    capability: tuple
    precision: str  # "bf16", "fp16" or "fp32"

    @property
    def label(self) -> str:
        return f"{self.name} x{self.count}"


def choose_precision(capability, bf16_supported: bool, name: str = "") -> str:
    # GTX 16 series can produce NaN with fp16: https://github.com/pytorch/pytorch/issues/58123
    if capability is None or "GTX 16" in name:
        return "fp32"
    if bf16_supported and tuple(capability) >= (8, 0):
        return "bf16"
    if capability[0] >= 7:  # Volta and Turing (T4 is 7.5)
        return "fp16"
    return "fp32"  # Pascal and older


def detect() -> Hardware:
    if not torch.cuda.is_available():
        return Hardware("cpu", "cpu", 1, 0.0, None, "fp32")
    props = torch.cuda.get_device_properties(0)
    capability = torch.cuda.get_device_capability(0)
    name = props.name
    for prefix in ("NVIDIA ", "Tesla ", "GeForce "):
        name = name.replace(prefix, "")
    return Hardware(
        device="cuda",
        name=name,
        count=torch.cuda.device_count(),
        vram_gb=props.total_memory / 1024**3,
        capability=capability,
        precision=choose_precision(capability, torch.cuda.is_bf16_supported(), name),
    )


def suggest_micro_batch(cfg: Config, hw: Hardware, world_size: int = 1) -> int:
    """Conservative estimate of sequences per forward pass on one device (power of 2)."""
    limit = max(1, cfg.batch_tokens // (cfg.context_length * world_size))
    if hw.device == "cpu":
        fit = 8
    else:
        params = cfg.vocab_size * cfg.hidden_size + cfg.num_layers * (
            4 * cfg.hidden_size**2 + 3 * cfg.hidden_size * cfg.intermediate_size
        )
        # weights, gradients and AdamW moments are kept in fp32
        free = (hw.vram_gb - 1.0) * 1024**3 - 16 * params
        activation_bytes = 4 if hw.precision == "fp32" else 2
        floats = cfg.num_layers * (12 * cfg.hidden_size + 3 * cfg.intermediate_size)
        per_token = floats * activation_bytes + 3 * cfg.vocab_size * 4  # logits are fp32
        fit = int(0.8 * free / (per_token * cfg.context_length))
    micro = 1
    while micro * 2 <= min(fit, limit):
        micro *= 2
    return micro


def main() -> None:
    hw = detect()
    if hw.device == "cpu":
        print("GPU: nenhuma (usando CPU)")
    else:
        print(f"GPU: {hw.label}")
        print(f"VRAM: {hw.vram_gb:.1f} GB")
        print(f"capability: {hw.capability[0]}.{hw.capability[1]}")
    print(f"precisão: {hw.precision}")
    configs = Path(__file__).resolve().parent.parent / "configs"
    if not configs.is_dir():
        configs = Path("configs")
    for path in sorted(configs.glob("*.yaml")):
        cfg = load_config(path)
        micro = suggest_micro_batch(cfg, hw, hw.count)
        print(f"micro-lote sugerido para {cfg.name}: {micro} sequências de {cfg.context_length} tokens")


if __name__ == "__main__":
    main()
