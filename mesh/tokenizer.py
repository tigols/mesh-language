"""Byte-level BPE tokenizer trained on a sample of the corpus.

Usage: python -m mesh.tokenizer --config CFG [--force]

Reads <out_dir>/data/sample.jsonl (created first if missing, see mesh.data)
and writes <out_dir>/tokenizer/, loadable with PreTrainedTokenizerFast.
"""

import hashlib
import json

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import PreTrainedTokenizerFast

from mesh.config import Config, config_parser, load_config

SPECIAL_TOKENS = ["<|endoftext|>", "<|bos|>", "<|pad|>"]  # ids 0, 1, 2


def tokenizer_file(cfg: Config):
    return cfg.tokenizer_dir / "tokenizer.json"


def tokenizer_hash(cfg: Config) -> str:
    return hashlib.sha256(tokenizer_file(cfg).read_bytes()).hexdigest()


def train_tokenizer(cfg: Config, force: bool = False) -> None:
    if tokenizer_file(cfg).exists() and not force:
        print(f"Tokenizer já existe em {cfg.tokenizer_dir} (use --force para refazer).")
        return
    sample = cfg.data_dir / "sample.jsonl"
    if not sample.exists():
        from mesh.data import make_sample

        make_sample(cfg)

    def texts():
        with sample.open(encoding="utf-8") as handle:
            for line in handle:
                yield json.loads(line)["text"]

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=True)
    trainer = trainers.BpeTrainer(
        vocab_size=cfg.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts(), trainer=trainer)
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        eos_token=SPECIAL_TOKENS[0],
        bos_token=SPECIAL_TOKENS[1],
        pad_token=SPECIAL_TOKENS[2],
        model_max_length=cfg.context_length,
    ).save_pretrained(cfg.tokenizer_dir)
    size = tokenizer.get_vocab_size()
    print(f"Tokenizer salvo em {cfg.tokenizer_dir} ({size} tokens).")
    if size < cfg.vocab_size:
        print(f"Aviso: a amostra só permitiu {size} dos {cfg.vocab_size} tokens pedidos.")


def main() -> None:
    parser = config_parser("Treina o tokenizer BPE.")
    parser.add_argument("--force", action="store_true", help="refaz mesmo se já existir")
    args = parser.parse_args()
    train_tokenizer(load_config(args.config), args.force)


if __name__ == "__main__":
    import os
    import sys

    main()
    # streaming download threads can hang the interpreter at shutdown
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
