"""Perplexity on the validation file, sample continuations and the reproduction report.

Usage: python -m mesh.evaluate --config CFG [--checkpoint PATH]
"""

import json
import math
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

from mesh.config import Config, config_parser, load_config
from mesh.hardware import detect, suggest_micro_batch
from mesh.tokenizer import tokenizer_hash
from mesh.train import latest_checkpoint

PROMPTS = ["O Brasil é um país", "A ciência ajuda a", "Era uma vez, em uma pequena cidade,"]


@torch.no_grad()
def perplexity(model, data, cfg: Config, batch_size: int, device, autocast) -> float:
    length = len(data) if not cfg.eval_tokens else min(len(data), cfg.eval_tokens + 1)
    ctx = cfg.context_length
    total, count = 0.0, 0

    def score(starts, size):
        nonlocal total, count
        rows = np.stack([data[s : s + size + 1] for s in starts]).astype(np.int64)
        rows = torch.from_numpy(rows).to(device)
        with autocast():
            logits = model(input_ids=rows[:, :-1], use_cache=False).logits
        total += F.cross_entropy(
            logits.float().flatten(0, 1), rows[:, 1:].flatten(), reduction="sum"
        ).item()
        count += rows[:, 1:].numel()

    full = (length - 1) // ctx
    for first in range(0, full, batch_size):
        score([i * ctx for i in range(first, min(full, first + batch_size))], ctx)
    rest = length - 1 - full * ctx
    if rest > 0:
        score([full * ctx], rest)
    if not count:
        raise SystemExit("val.bin é pequeno demais para avaliar.")
    return math.exp(total / count)


def training_record(cfg: Config, step: int):
    """Last metrics entry up to the evaluated step."""
    record = None
    if cfg.metrics_path.exists():
        for line in cfg.metrics_path.read_text().splitlines():
            try:
                entry = json.loads(line)
            except ValueError:
                continue
            if entry["step"] <= step:
                record = entry
    return record


def main() -> None:
    parser = config_parser("Avalia o modelo.")
    parser.add_argument("--checkpoint", help="padrão: o mais recente")
    args = parser.parse_args()
    cfg = load_config(args.config)
    path = Path(args.checkpoint) if args.checkpoint else latest_checkpoint(cfg)
    if not path or not path.exists():
        raise SystemExit("Nenhum checkpoint encontrado. Treine primeiro com mesh.train.")

    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=True)
    if state["tokenizer_sha256"] != tokenizer_hash(cfg):
        raise SystemExit("val.bin e checkpoint usam tokenizers diferentes.")

    torch.manual_seed(cfg.seed)
    hw = detect()
    device = torch.device(hw.device)
    model = LlamaForCausalLM.from_pretrained(path, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False)
    model.to(device).eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(path)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(hw.precision)
    autocast = lambda: torch.autocast("cuda", dtype=dtype) if dtype else nullcontext()

    data = np.memmap(cfg.data_dir / "val.bin", dtype=np.uint16, mode="r")
    batch_size = cfg.micro_batch or suggest_micro_batch(cfg, hw)
    value = perplexity(model, data, cfg, batch_size, device, autocast)

    print("Amostras:")
    for prompt in PROMPTS:
        ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
        room = max(1, min(60, cfg.context_length - ids.shape[1]))
        with torch.no_grad(), autocast():
            out = model.generate(
                ids, attention_mask=torch.ones_like(ids), max_new_tokens=room, do_sample=True,
                temperature=0.8, top_p=0.9, pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        print(f"- {tokenizer.decode(out[0], skip_special_tokens=True)}")

    record = training_record(cfg, state["step"]) or {}
    minutes = round(record.get("time", state["elapsed"]) / 60)
    gpu = f"{record.get('gpu', hw.name)} x{record.get('gpu_count', 1)}"
    print()
    print("MESH · relatório de reprodução")
    print(f"modelo: {cfg.name}")
    print(f"perplexidade: {value:.2f}")
    print(f"tempo: {minutes} min")
    print(f"gpu: {gpu}")


if __name__ == "__main__":
    main()
