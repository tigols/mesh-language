"""Download, clean, deduplicate and tokenize the training text.

Usage: python -m mesh.data --config CFG [--stage all|sample|tokenize] [--force]

The tokenizer is trained on a sample of the corpus, so preparation has an order:

    python -m mesh.data --config CFG --stage sample    # data/sample.jsonl
    python -m mesh.tokenizer --config CFG              # tokenizer/
    python -m mesh.data --config CFG --stage tokenize  # data/train.bin, data/val.bin

The default stage "all" runs the three steps. Steps whose output already
matches the config are skipped, so a resumed run does not redo them.

Outputs are uint16 token ids, each document followed by the end-of-text token.
data/manifest.json records documents and tokens per value of the "source"
column (provenance). A document goes to validation or training according to a
hash of its text, so the two files never share a document.
"""

import hashlib
import json
import random
import re
from collections import defaultdict

import numpy as np
from tokenizers import Tokenizer

from mesh.config import Config, config_parser, load_config
from mesh.tokenizer import tokenizer_file, tokenizer_hash, train_tokenizer

# ---------------------------------------------------------------- personal data

EMAIL_RE = re.compile(r"(?<![\w.+-])[\w.+-]{1,64}@[\w-]+(?:\.[\w-]+)+")
CPF_RE = re.compile(r"(?<![\d.])(?:\d{3}\.\d{3}\.\d{3}[-–]\d{2}|\d{9}-\d{2})(?!\d)")
BARE_CPF_RE = re.compile(r"(?<![\d.,/-])\d{11}(?![\d/-]|[.,]\d)")
PHONE_RE = re.compile(
    r"(?<![\d/.,-])(?!(?:19|20)\d{2}-(?:19|20)\d{2}(?!\d))(?:"
    r"(?:\+55[\s.-]?)?\(0?[1-9]{2}\)[\s.-]?(?:9[\s.]?)?\d{4}[\s.-]?\d{4}"  # (11) 91234-5678
    r"|\+55[\s.-]?[1-9]{2}[\s.-]?(?:9[\s.]?)?\d{4}[\s.-]?\d{4}"  # +55 11 91234 5678
    r"|[1-9]{2}[\s-](?:9[\s.]?)?[2-9]\d{3}-\d{4}"  # 11 91234-5678
    r"|9\d{4}-\d{4}"  # 91234-5678
    r")(?!\d)"
)


def _valid_cpf(digits: str) -> bool:
    if len(set(digits)) == 1:
        return False
    for size in (9, 10):
        total = sum(int(d) * (size + 1 - i) for i, d in enumerate(digits[:size]))
        if (total * 10) % 11 % 10 != int(digits[size]):
            return False
    return True


def scrub(text: str) -> tuple[str, int]:
    """Replace e-mails, CPF numbers and Brazilian phone numbers with markers."""
    text, emails = EMAIL_RE.subn("<EMAIL>", text)
    text, cpfs = CPF_RE.subn("<CPF>", text)
    bare = 0

    def replace_bare(match):
        nonlocal bare
        if _valid_cpf(match.group()):
            bare += 1
            return "<CPF>"
        return match.group()

    text = BARE_CPF_RE.sub(replace_bare, text)
    text, phones = PHONE_RE.subn("<TELEFONE>", text)
    return text, emails + cpfs + bare + phones


# ---------------------------------------------------------------- sources

_SUBJECTS = ["A professora", "O estudante", "Minha vizinha", "O agricultor", "A engenheira",
             "Um pescador", "A médica", "O padeiro", "A pesquisadora", "Meu avô"]
_VERBS = ["observa", "desenha", "explica", "organiza", "visita", "estuda", "fotografa",
          "descreve", "prepara", "conserta"]
_OBJECTS = ["o mapa antigo", "a horta", "o relatório", "a ponte", "o mercado", "a biblioteca",
            "o rio", "a escola", "o relógio", "a receita"]
_PLACES = ["em Recife", "no interior de Minas", "perto da praia", "na praça central",
           "em Porto Alegre", "na floresta", "em São Paulo", "no sertão"]
_TIMES = ["Pela manhã", "No fim da tarde", "Durante o inverno", "Todos os sábados",
          "Depois do almoço", "Há muitos anos"]
_ENDINGS = ["com muita calma", "antes da chuva", "para os colegas", "sem pressa",
            "junto com a família", "e anota tudo no caderno"]


def synthetic_documents(seed: int):
    """Endless stream of small Portuguese documents, for offline tests."""
    rng = random.Random(seed)
    while True:
        sentences = [
            f"{rng.choice(_TIMES)}, {rng.choice(_SUBJECTS).lower()} {rng.choice(_VERBS)} "
            f"{rng.choice(_OBJECTS)} {rng.choice(_PLACES)} {rng.choice(_ENDINGS)}."
            for _ in range(rng.randint(2, 5))
        ]
        yield " ".join(sentences), "synthetic"


def _download(repo: str, name: str, revision, attempts: int = 6) -> str:
    """Download one dataset file to the local cache, resuming after network errors."""
    import os
    import time

    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    from huggingface_hub import hf_hub_download

    for attempt in range(1, attempts + 1):
        try:
            return hf_hub_download(repo, name, repo_type="dataset", revision=revision)
        except Exception as error:  # network errors come in many types
            if attempt == attempts:
                raise
            wait = min(60, 5 * 2 ** (attempt - 1))
            print(f"  falha ao baixar {name} ({type(error).__name__}); nova tentativa em {wait}s", flush=True)
            time.sleep(wait)


def hf_documents(cfg: Config):
    """Yield (text, source) from a Hugging Face dataset, one parquet file at a time.

    The `datasets` streaming reader ran out of RAM on gigaverbo-v2 (it grew past
    16 GB before yielding rows), and ranged HTTP reads timed out on slow links.
    So each parquet file (~1.3 GB) is downloaded whole to the Hugging Face cache,
    with resume and retries, and then read one row group (~14k rows, ~90 MB) at
    a time. File order and row order are shuffled with the config seed, so the
    result is reproducible. Memory stays at about 1 GB; the cache keeps the files,
    so the sample and tokenize stages download each file only once.
    """
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    revision = cfg.hf_revision or None
    prefix = f"{cfg.hf_config}/" if cfg.hf_config else ""
    files = sorted(
        f for f in HfApi().list_repo_files(cfg.source, repo_type="dataset", revision=revision)
        if f.endswith(".parquet") and f.startswith(prefix)
        and f.rsplit("/", 1)[-1].startswith(f"{cfg.hf_split}-")
    )
    if not files:
        raise SystemExit(f"Nenhum arquivo parquet encontrado em {cfg.source} ({prefix}{cfg.hf_split}).")
    rng = random.Random(cfg.seed)
    if cfg.shuffle_buffer:
        rng.shuffle(files)
    for name in files:
        print(f"  baixando e lendo {name}", flush=True)
        parquet = pq.ParquetFile(_download(cfg.source, name, revision))
        columns = [c for c in (cfg.text_column, "source") if c in parquet.schema_arrow.names]
        groups = list(range(parquet.num_row_groups))
        if cfg.shuffle_buffer:
            rng.shuffle(groups)
        for group in groups:
            table = parquet.read_row_group(group, columns=columns).to_pydict()
            texts = table[cfg.text_column]
            sources = table.get("source") or [cfg.source] * len(texts)
            order = list(range(len(texts)))
            if cfg.shuffle_buffer:
                rng.shuffle(order)
            for i in order:
                yield texts[i] or "", sources[i] or cfg.source
            del table, texts, sources


def clean_documents(cfg: Config, stats: dict):
    """Yield (text, source, hash) after scrubbing and exact deduplication."""
    raw = synthetic_documents(cfg.seed) if cfg.source == "synthetic" else hf_documents(cfg)
    seen = set()
    for text, source in raw:
        text = text.strip()
        if not text:
            continue
        digest = int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big")
        if digest in seen:
            stats["duplicates_removed"] += 1
            continue
        seen.add(digest)
        text, replaced = scrub(text)
        stats["pii_replacements"] += replaced
        yield text, source, digest


# ---------------------------------------------------------------- stages


def make_sample(cfg: Config, force: bool = False) -> None:
    path = cfg.data_dir / "sample.jsonl"
    meta_path = cfg.data_dir / "sample.meta.json"
    meta = {
        "source": cfg.source, "hf_config": cfg.hf_config, "hf_revision": cfg.hf_revision,
        "chars": cfg.tokenizer_sample_chars, "seed": cfg.seed,
    }
    if not force and path.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == meta:
        print(f"Amostra já existe em {path}.")
        return
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    chars = docs = 0
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        for text, source, _ in clean_documents(cfg, defaultdict(int)):
            handle.write(json.dumps({"text": text, "source": source}, ensure_ascii=False) + "\n")
            chars += len(text)
            docs += 1
            if chars >= cfg.tokenizer_sample_chars:
                break
    tmp.replace(path)
    meta_path.write_text(json.dumps(meta))
    print(f"Amostra salva: {docs} documentos, {chars} caracteres.")


class _Split:
    def __init__(self, path, target):
        self.path, self.target = path, target
        self.tmp = path.with_suffix(".tmp")
        self.handle = self.tmp.open("wb")
        self.tokens = 0
        self.documents = 0

    @property
    def full(self):
        return self.tokens >= self.target

    def write(self, ids) -> int:
        ids = ids[: self.target - self.tokens]
        if ids:
            np.asarray(ids, dtype=np.uint16).tofile(self.handle)
            self.tokens += len(ids)
            self.documents += 1
        return len(ids)

    def close(self):
        self.handle.close()


def tokenize(cfg: Config, force: bool = False) -> None:
    if not tokenizer_file(cfg).exists():
        raise SystemExit("Tokenizer não encontrado. Rode: python -m mesh.tokenizer --config CFG")
    manifest_path = cfg.data_dir / "manifest.json"
    request = {
        "source": cfg.source, "hf_config": cfg.hf_config, "hf_split": cfg.hf_split,
        "hf_revision": cfg.hf_revision, "shuffle_buffer": cfg.shuffle_buffer, "seed": cfg.seed,
        "train_tokens_target": cfg.train_tokens, "val_tokens_target": cfg.val_tokens,
        "tokenizer_sha256": tokenizer_hash(cfg),
    }
    outputs = [cfg.data_dir / "train.bin", cfg.data_dir / "val.bin"]
    if not force and manifest_path.exists() and all(p.exists() for p in outputs):
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if all(previous.get(k) == v for k, v in request.items()):
            print(f"Dados já tokenizados em {cfg.data_dir}.")
            return
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.unlink(missing_ok=True)

    tokenizer = Tokenizer.from_file(str(tokenizer_file(cfg)))
    eos = tokenizer.token_to_id("<|endoftext|>")
    train = _Split(outputs[0], cfg.train_tokens)
    val = _Split(outputs[1], cfg.val_tokens)
    val_per_million = max(1, round(1e6 * cfg.val_tokens / (cfg.train_tokens + cfg.val_tokens)))
    stats = defaultdict(int)
    sources = defaultdict(lambda: {"documents": 0, "tokens": 0})
    next_report = 0.1

    def flush(batch):
        encodings = tokenizer.encode_batch([text for text, _, _ in batch], add_special_tokens=False)
        for (_, source, split), encoding in zip(batch, encodings):
            written = split.write(encoding.ids + [eos])
            if written:
                sources[source]["documents"] += 1
                sources[source]["tokens"] += written

    batch = []
    for text, source, digest in clean_documents(cfg, stats):
        split = val if digest % 1_000_000 < val_per_million else train
        if not split.full:
            batch.append((text, source, split))
        if len(batch) >= 256:
            flush(batch)
            batch = []
            if train.tokens >= next_report * train.target:
                print(f"  {train.tokens:,} de {train.target:,} tokens de treino", flush=True)
                next_report = train.tokens / train.target + 0.1
        if train.full and val.full:
            break
    if batch:
        flush(batch)
    train.close()
    val.close()

    for name, split in (("treino", train), ("validação", val)):
        if split.tokens <= cfg.context_length:
            raise SystemExit(f"Poucos tokens de {name} ({split.tokens}); a fonte acabou cedo demais.")
        if not split.full:
            print(f"Aviso: a fonte acabou com {split.tokens:,} de {split.target:,} tokens de {name}.")
        split.tmp.replace(split.path)

    manifest = dict(
        request,
        train_tokens=train.tokens,
        val_tokens=val.tokens,
        train_documents=train.documents,
        val_documents=val.documents,
        duplicates_removed=stats["duplicates_removed"],
        pii_replacements=stats["pii_replacements"],
        sources=dict(sorted(sources.items())),
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Dados prontos: {train.tokens:,} tokens de treino, {val.tokens:,} de validação.")


def main() -> None:
    parser = config_parser("Prepara os dados de treino e validação.")
    parser.add_argument("--stage", choices=["all", "sample", "tokenize"], default="all")
    parser.add_argument("--force", action="store_true", help="refaz mesmo se já existir")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.stage in ("all", "sample"):
        make_sample(cfg, args.force)
    if args.stage == "all":
        train_tokenizer(cfg, args.force)
    if args.stage in ("all", "tokenize"):
        tokenize(cfg, args.force)


if __name__ == "__main__":
    import os
    import sys

    main()
    # streaming download threads can hang the interpreter at shutdown
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
