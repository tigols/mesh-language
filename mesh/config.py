"""Run configuration: a flat dataclass loaded from a YAML file."""

import argparse
import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    name: str
    out_dir: str
    seed: int = 42

    # model
    vocab_size: int = 32000
    hidden_size: int = 768
    num_layers: int = 12
    num_heads: int = 12
    intermediate_size: int = 2560
    context_length: int = 1024
    tie_weights: bool = True

    # data
    source: str = "Polygl0t/gigaverbo-v2"  # or "synthetic"
    hf_config: str = "edu_high"
    hf_split: str = "train"
    hf_revision: str = ""  # pin a dataset commit for reproducibility
    text_column: str = "text"
    shuffle_buffer: int = 10000
    train_tokens: int = 2_500_000_000
    val_tokens: int = 5_000_000
    tokenizer_sample_chars: int = 300_000_000

    # training
    batch_tokens: int = 524288  # global batch per optimizer step
    micro_batch: int = 0  # sequences per forward pass and GPU; 0 = automatic
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_every: int = 10
    checkpoint_every: int = 500
    keep_checkpoints: int = 2
    max_hours: float = 0.0  # 0 = no wall-clock limit
    hub_repo: str = ""  # e.g. "user/repo"; empty = no upload
    tracker: str = ""  # "trackio" or empty

    # evaluation
    eval_tokens: int = 0  # 0 = the whole validation file

    @property
    def total_steps(self) -> int:
        return max(1, -(-self.train_tokens // self.batch_tokens))

    @property
    def data_dir(self) -> Path:
        return Path(self.out_dir) / "data"

    @property
    def tokenizer_dir(self) -> Path:
        return Path(self.out_dir) / "tokenizer"

    @property
    def checkpoint_dir(self) -> Path:
        return Path(self.out_dir) / "checkpoints"

    @property
    def metrics_path(self) -> Path:
        return Path(self.out_dir) / "metrics.jsonl"


def load_config(path) -> Config:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    fields = {f.name: f for f in dataclasses.fields(Config)}
    unknown = sorted(set(raw) - set(fields))
    if unknown:
        raise ValueError(f"Chaves desconhecidas em {path}: {', '.join(unknown)}")
    for key, value in raw.items():
        # YAML reads values such as "6e-4" as strings
        if fields[key].type in (int, float):
            raw[key] = fields[key].type(float(value))
    cfg = Config(**raw)
    if cfg.hidden_size % cfg.num_heads:
        raise ValueError("hidden_size precisa ser múltiplo de num_heads")
    if cfg.vocab_size > 65536:
        raise ValueError("vocab_size precisa caber em uint16")
    return cfg


def config_parser(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="arquivo YAML da corrida")
    return parser
