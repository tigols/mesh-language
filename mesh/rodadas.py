"""Time-based rounds: one base machine that never waits, guests that come and go.

The base trains for a fixed time, adds whatever guests delivered meanwhile,
publishes the new shared weights and starts the next round:

    python -m mesh.rodadas --config CFG --share hf://ORG/REPO --run viagem --base

A guest downloads the latest weights, trains for a few minutes, delivers the
difference and repeats. It can be closed at any moment:

    python -m mesh.rodadas --config GUEST_CFG --share hf://ORG/REPO --run viagem --entrar notebook

The merge is a plain average weighted by the tokens each one processed (DiLoCo
with an outer learning rate of 1 and no outer momentum), so a round without
guests is exactly ordinary training. Both sides need the same tokenizer: the base
publishes it, a guest gets it with mesh.diloco --tokenizer fetch.

Running the same command again resumes from the last finished round.
"""

import dataclasses
import json
import os
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from mesh.config import Config, config_parser, load_config
from mesh.diloco import Trainer, finish, get_weights, load_delta, open_share, save_state, set_weights
from mesh.tokenizer import tokenizer_file, tokenizer_hash
from mesh.train import lr_factor

MODEL_FIELDS = ("vocab_size", "hidden_size", "num_layers", "num_heads", "intermediate_size",
                "context_length", "tie_weights")


def combine(start: dict, deltas: list, tokens: list) -> dict:
    """start minus the token-weighted mean of the deltas (start minus local weights)."""
    total = sum(tokens)
    result = {}
    for name, value in start.items():
        for delta, count in zip(deltas, tokens):
            value = value - delta[name] * (count / total)
        result[name] = value
    return result


def model_key(cfg: Config) -> str:
    return json.dumps([getattr(cfg, f) for f in MODEL_FIELDS] + [tokenizer_hash(cfg)])


def read_meta(path: Path) -> dict:
    with safe_open(path, framework="pt") as handle:
        return handle.metadata() or {}


def write_tensors(path: Path, weights: dict, meta: dict) -> None:
    save_file({n: t.half() for n, t in weights.items()}, path,
              metadata={k: str(v) for k, v in meta.items()})


def train_for(trainer: Trainer, minutes: float, tokens_before: int, budget: int) -> int:
    """One step at a time until the time is up (at least one step). Returns the tokens processed."""
    start, done = time.time(), 0
    while True:
        trainer.train(1, tokens_before + done, trainer.step_tokens)
        done += trainer.step_tokens
        if time.time() - start >= minutes * 60 or tokens_before + done >= budget:
            return done


# ---------------------------------------------------------------- base


def collect(share, run: str, version: int, weights: dict) -> tuple:
    """Read what the guests delivered. A bad or old delivery is skipped, never fatal."""
    names = share.names(f"{run}/entregas")
    guests, deltas, tokens = [], [], []
    for name in names:
        try:
            found = share.get(name)
            meta = read_meta(found)
            # made from the current weights, or from the ones just before
            if not version - 1 <= int(meta["base"]) <= version:
                print(f"  {meta['name']}: entrega antiga demais, ignorada.", flush=True)
                continue
            count = int(meta["tokens"])
            if count <= 0:
                continue
            deltas.append(load_delta(found, weights))
            tokens.append(count)
            guests.append(meta["name"])
            share.discard(found)
        except (Exception, SystemExit) as error:
            print(f"  entrega {name} recusada ({error}).", flush=True)
    share.delete(names)
    return guests, deltas, tokens


def run_base(cfg: Config, data, args) -> None:
    folder = Path(cfg.out_dir) / "rodadas" / args.run / "base"
    folder.mkdir(parents=True, exist_ok=True)
    share = open_share(args.share)
    trainer = Trainer(cfg, data, worker=0)
    weights = get_weights(trainer.model)
    state_path, log_path = folder / "state.pt", folder / "rodadas.jsonl"
    version, total = 0, 0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        weights, version, total = state["weights"], state["version"], state["tokens"]
        trainer.load_state(state["inner"])
        print(f"Retomando depois da rodada {version} ({total:,} de {cfg.train_tokens:,} tokens).", flush=True)
    else:
        published = share.get(f"{args.run}/global.safetensors")
        if published and int(read_meta(published)["version"]) > 0:
            raise SystemExit(f"O --run {args.run} já tem uma corrida de outro computador base. "
                             "Começar do zero apagaria o que foi treinado. Use outro --run.")
        print("Começando do zero.", flush=True)

    def online(action, what):
        """The network may fail for hours: keep training anyway."""
        try:
            return action()
        except Exception as error:
            print(f"  sem conseguir {what} ({type(error).__name__}); sigo treinando.", flush=True)

    def publish():
        path = folder / "global.safetensors"
        lr = cfg.lr * lr_factor(int(total / cfg.batch_tokens), cfg)
        write_tensors(path, weights, {"version": version, "lr": lr, "model": model_key(cfg)})
        online(lambda: share.put(f"{args.run}/global.safetensors", path), "publicar os pesos")
        # what mesh.status shows
        status = {"rodada": version, "tokens": total}
        if log_path.exists():
            last = json.loads(log_path.read_text(encoding="utf-8").splitlines()[-1])
            if last["rodada"] == version:
                status |= {"convidados": last["convidados"], "hora": last["hora"]}
        (folder / "status.json").write_text(json.dumps(status), encoding="utf-8")
        online(lambda: share.put(f"{args.run}/status.json", folder / "status.json"), "publicar a situação")
        online(share.squash, "liberar espaço")

    for name in ("tokenizer.json", "tokenizer_config.json"):
        share.put(f"{args.run}/tokenizer/{name}", cfg.tokenizer_dir / name)
    share.attempts = 3
    publish()

    finished_rounds = 0
    while total < cfg.train_tokens and (not args.max_rounds or version < args.max_rounds):
        set_weights(trainer.model, weights)
        trainer.model.train()
        print(f"Rodada {version + 1} | {args.round_minutes:g} min | {total:,} tokens até aqui", flush=True)
        own = train_for(trainer, args.round_minutes, total, cfg.train_tokens)
        local = get_weights(trainer.model)
        found = online(lambda: collect(share, args.run, version, weights), "buscar entregas")
        guests, deltas, tokens = found or ([], [], [])
        if deltas:
            mine = {n: weights[n] - local[n] for n in weights}
            weights = combine(weights, [mine, *deltas], [own, *tokens])
        else:
            weights = local
        version, total = version + 1, total + own + sum(tokens)
        finished_rounds += 1
        save_state(state_path, {"weights": weights, "version": version, "tokens": total,
                                "inner": trainer.state()})
        with log_path.open("a", encoding="utf-8") as log:
            log.write(json.dumps({"rodada": version, "tokens": total, "meus_tokens": own,
                                  "convidados": guests, "tokens_convidados": sum(tokens),
                                  "hora": time.strftime("%d/%m %H:%M")}) + "\n")
        who = f" com {', '.join(guests)}" if guests else " sozinho"
        print(f"Rodada {version} fechada{who} | {100 * total / cfg.train_tokens:.1f}% do total", flush=True)
        publish()

    if total >= cfg.train_tokens:
        set_weights(trainer.model, weights)
        finish(cfg, trainer, folder, "rodadas", [f"rodadas: {version}", f"tokens: {total}",
                                                 f"gpu: {trainer.hw.name}"])


# ---------------------------------------------------------------- guest


def run_guest(cfg: Config, data, args) -> None:
    folder = Path(cfg.out_dir) / "rodadas" / args.run / args.entrar
    folder.mkdir(parents=True, exist_ok=True)
    share = open_share(args.share)
    cfg = dataclasses.replace(cfg, warmup_steps=0, min_lr_ratio=1.0)  # the base sends the learning rate
    worker = 1 + zlib.crc32(args.entrar.encode()) % 1_000_000  # own random batches
    trainer = Trainer(cfg, data, worker)
    # a small machine cannot hold spare copies of the model: only names and shapes are needed here
    reference = dict(trainer.model.named_parameters())
    last = cached = None
    print(f"{args.entrar}: {trainer.hw.label}. Pode fechar quando quiser.", flush=True)
    while True:
        found = share.get(f"{args.run}/global.safetensors")
        meta = read_meta(found) if found else {}
        if not found or meta["version"] == last:
            print("  esperando o computador base publicar a próxima rodada", flush=True)
            time.sleep(args.poll)
            continue
        if meta["model"] != model_key(cfg):
            raise SystemExit("O modelo ou o tokenizer são diferentes dos do computador base.")
        start = load_delta(found, reference)  # same checks: names, shapes, finite values
        # keep only the newest download; deleting the current one would fetch it again on every poll
        if cached and cached.resolve() != found.resolve():
            share.discard(cached)
        cached = found
        set_weights(trainer.model, start)
        start = {n: t.half() for n, t in start.items()}  # published in fp16, so nothing is lost
        trainer.model.train()
        trainer.cfg = dataclasses.replace(cfg, lr=float(meta["lr"]))
        print(f"Treinando {args.minutes:g} min a partir da rodada {meta['version']}", flush=True)
        count = train_for(trainer, args.minutes, 0, 10**15)
        # one tensor at a time, letting go of the starting point as it is used
        delta = {n: (start.pop(n) - p.detach().to("cpu", torch.float32)).half() for n, p in reference.items()}
        path = folder / "entrega.safetensors"
        write_tensors(path, delta, {"base": meta["version"], "tokens": count, "name": args.entrar})
        del delta
        share.put(f"{args.run}/entregas/{args.entrar}-{meta['version']}.safetensors", path)
        last = meta["version"]
        print(f"Entregue: {count:,} tokens. Obrigado!", flush=True)
        if args.once:
            return


def main() -> None:
    parser = config_parser("Treino em rodadas por tempo.")
    parser.add_argument("--share", required=True, help="hf://usuario/repositorio ou uma pasta comum")
    parser.add_argument("--run", default="viagem", help="nome da corrida")
    role = parser.add_mutually_exclusive_group(required=True)
    role.add_argument("--base", action="store_true", help="o computador que fica ligado")
    role.add_argument("--entrar", metavar="NOME", help="participar como convidado")
    parser.add_argument("--round-minutes", type=float, default=30.0, help="duração da rodada (base)")
    parser.add_argument("--max-rounds", type=int, default=0, help="parar nesta rodada; 0 = até o fim")
    parser.add_argument("--minutes", type=float, default=10.0, help="treino de cada entrega (convidado)")
    parser.add_argument("--once", action="store_true", help="convidado: uma entrega e sai")
    parser.add_argument("--cpu", action="store_true", help="não usar a placa de vídeo")
    parser.add_argument("--poll", type=float, default=30.0, help="segundos entre consultas")
    args = parser.parse_args()
    if args.cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    cfg = load_config(args.config)
    for needed in (cfg.data_dir / "train.bin", tokenizer_file(cfg)):
        if not needed.exists():
            raise SystemExit(f"Falta {needed}. Prepare os dados com mesh.data.")
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["tokenizer_sha256"] != tokenizer_hash(cfg):
        raise SystemExit("train.bin foi gerado com outro tokenizer. Rode mesh.data --stage tokenize.")
    data = np.memmap(cfg.data_dir / "train.bin", dtype=np.uint16, mode="r")
    (run_base if args.base else run_guest)(cfg, data, args)


if __name__ == "__main__":
    main()
