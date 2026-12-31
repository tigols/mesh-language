"""DiLoCo: several machines train one model, exchanging weights only once per round.

Every machine runs the same command with its own --worker number:

    python -m mesh.diloco --config CFG --share hf://USER/REPO --run e005 --worker 0 --steps 50
    python -m mesh.diloco --config CFG --share hf://USER/REPO --run e005 --worker 1 --steps 150

Before that, both need the same tokenizer: one runs with --tokenizer publish, the
other with --tokenizer fetch and then redoes mesh.data --stage tokenize.

--share is a Hugging Face model repository (hf://user/repo) or a folder both
machines can write to. In each round a machine trains --steps optimizer steps on
its own, publishes the difference to the shared weights, waits for the others and
applies the same outer update (Nesterov momentum) as everyone else. No machine
coordinates the others, and each one checks that all got identical weights.

    --solo N   train alone with a budget of N tokens (the control experiment)

Data and tokenizer must already be prepared with mesh.data and mesh.tokenizer.
Running the same command again resumes from the last finished round.
"""

import argparse
import dataclasses
import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers import PreTrainedTokenizerFast

from mesh.config import Config, config_parser, load_config
from mesh.evaluate import perplexity
from mesh.hardware import detect, suggest_micro_batch
from mesh.model import build_model, count_parameters
from mesh.tokenizer import tokenizer_file, tokenizer_hash
from mesh.train import lr_factor, sample_batches

# settings that must be identical on every machine
SHARED_FIELDS = (
    "name", "seed", "vocab_size", "hidden_size", "num_layers", "num_heads", "intermediate_size",
    "context_length", "tie_weights", "train_tokens", "batch_tokens", "lr", "min_lr_ratio",
    "warmup_steps", "weight_decay", "beta1", "beta2", "grad_clip",
)


# ---------------------------------------------------------------- shared storage


class FolderShare:
    """A folder that every machine can read and write (network drive, synced folder)."""

    def __init__(self, root):
        self.root = Path(root)

    def put(self, name: str, path: Path) -> None:
        target = self.root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        shutil.copyfile(path, tmp)
        tmp.replace(target)

    def get(self, name: str):
        path = self.root / name
        return path if path.exists() else None

    def discard(self, path: Path) -> None:
        pass

    def names(self, prefix: str) -> list:
        folder = self.root / prefix
        if not folder.is_dir():
            return []
        return sorted(f"{prefix}/{p.name}" for p in folder.iterdir() if p.suffix != ".tmp")

    def delete(self, names: list) -> None:
        for name in names:
            (self.root / name).unlink(missing_ok=True)

    def squash(self) -> None:
        pass

    def cleanup(self, run: str) -> None:
        for path in (self.root / run).glob("round_*/*.safetensors"):
            path.unlink()


class HubShare:
    """A Hugging Face model repository. Every collaborator needs a write token."""

    def __init__(self, repo: str):
        from huggingface_hub import HfApi, get_token

        if not get_token():
            raise SystemExit("Sem token do Hugging Face. Rode: hf auth login")
        self.repo, self.api, self.attempts = repo, HfApi(), 8
        _retry(lambda: self.api.create_repo(repo, exist_ok=True), "abrir o repositório")

    def put(self, name: str, path: Path) -> None:
        _retry(
            lambda: self.api.upload_file(path_or_fileobj=str(path), path_in_repo=name, repo_id=self.repo),
            f"enviar {name}",
            self.attempts,
        )

    def get(self, name: str):
        if not _retry(lambda: self.api.file_exists(self.repo, name), f"procurar {name}", self.attempts):
            return None
        return Path(_retry(lambda: self.api.hf_hub_download(self.repo, name), f"baixar {name}", self.attempts))

    def discard(self, path: Path) -> None:
        """Delete a downloaded file from the local cache; it can be fetched again."""
        for target in (path.resolve(), path):
            target.unlink(missing_ok=True)

    def names(self, prefix: str) -> list:
        files = _retry(lambda: self.api.list_repo_files(self.repo), "listar os arquivos", self.attempts)
        return sorted(n for n in files if n.startswith(prefix + "/"))

    def delete(self, names: list) -> None:
        if names:
            _retry(lambda: self.api.delete_files(self.repo, list(names)), "apagar arquivos", self.attempts)

    def squash(self) -> None:
        """Drop the history, so replaced and deleted files stop using storage."""
        _retry(lambda: self.api.super_squash_history(self.repo), "liberar espaço", self.attempts)

    def cleanup(self, run: str) -> None:
        """Remove the weight files of a finished run and free the storage for good."""
        names = [n for n in self.api.list_repo_files(self.repo)
                 if n.startswith(f"{run}/round_") and n.endswith(".safetensors")]
        for start in range(0, len(names), 100):
            self.api.delete_files(self.repo, names[start : start + 100])
        self.api.super_squash_history(self.repo)  # deleted files still count until this


def _retry(action, what: str, attempts: int = 8):
    for attempt in range(1, attempts + 1):
        try:
            return action()
        except Exception as error:  # network errors come in many types
            if attempt == attempts:
                raise
            wait = min(120, 5 * 2 ** (attempt - 1))
            print(f"  falha ao {what} ({type(error).__name__}); nova tentativa em {wait}s", flush=True)
            time.sleep(wait)


def open_share(spec: str):
    return HubShare(spec[5:]) if spec.startswith("hf://") else FolderShare(spec)


def wait_for(share, name: str, poll: float, timeout: float) -> Path:
    start = last_notice = time.time()
    while True:
        found = share.get(name)
        if found:
            return found
        now = time.time()
        if timeout and now - start > timeout * 60:
            raise SystemExit(f"Esperei {timeout:.0f} min por {name}. Rode o mesmo comando para continuar.")
        if now - last_notice > 60:
            print(f"  esperando a outra máquina ({name}), há {int((now - start) / 60)} min", flush=True)
            last_notice = now
        time.sleep(poll)


# ---------------------------------------------------------------- weights


def get_weights(model) -> dict:
    """Trainable weights on the CPU in fp32. Tied weights appear once."""
    return {n: p.detach().to("cpu", torch.float32).clone() for n, p in model.named_parameters()}


@torch.no_grad()
def set_weights(model, weights: dict) -> None:
    for name, param in model.named_parameters():
        param.copy_(weights[name])


def weights_hash(weights: dict) -> str:
    digest = hashlib.sha256()
    for name in sorted(weights):
        digest.update(name.encode())
        digest.update(weights[name].contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_delta(path: Path, reference: dict) -> dict:
    """Read a peer's update. safetensors cannot run code; still check what is inside."""
    delta = load_file(path)
    if delta.keys() != reference.keys():
        raise SystemExit(f"{path.name}: os pesos recebidos não são deste modelo.")
    for name, tensor in delta.items():
        if tensor.shape != reference[name].shape or tensor.dtype not in (torch.float32, torch.float16):
            raise SystemExit(f"{path.name}: formato errado em {name}.")
        if not torch.isfinite(tensor).all():
            raise SystemExit(f"{path.name}: {name} tem NaN ou infinito. A rodada foi recusada.")
    return {name: tensor.float() for name, tensor in delta.items()}


def outer_step(weights: dict, momentum: dict, deltas: list, tokens: list, lr: float, beta: float) -> None:
    """Nesterov step on the token-weighted mean of the deltas (global minus local).

    Only element-wise multiplications and additions, each rounded the same way on
    every CPU, so all machines reach bit-identical weights.
    """
    total = sum(tokens)
    for name in sorted(weights):
        gradient = torch.zeros_like(weights[name])
        for delta, count in zip(deltas, tokens):
            gradient = gradient + delta[name] * (count / total)
        momentum[name] = momentum[name] * beta + gradient
        step = gradient + momentum[name] * beta
        weights[name] = weights[name] - step * lr


# ---------------------------------------------------------------- local training


class Trainer:
    """Inner AdamW loop, the same as mesh.train on a single device."""

    def __init__(self, cfg: Config, data, worker: int):
        self.cfg, self.data, self.worker = cfg, data, worker
        self.hw = detect()
        self.device = torch.device(self.hw.device)
        random.seed(cfg.seed)
        np.random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        self.model = build_model(cfg)
        self.model.config.use_cache = False
        self.model.to(self.device).train()
        self.micro = cfg.micro_batch or suggest_micro_batch(cfg, self.hw)
        self.accum = max(1, math.ceil(cfg.batch_tokens / (self.micro * cfg.context_length)))
        self.step_tokens = self.micro * self.accum * cfg.context_length
        params = list(self.model.parameters())
        self.optimizer = torch.optim.AdamW(
            [
                {"params": [p for p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
                {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
            ],
            lr=cfg.lr, betas=(cfg.beta1, cfg.beta2), fused=self.hw.device == "cuda",
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.hw.precision == "fp16")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(self.hw.precision)
        self.autocast = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else nullcontext
        self.steps_done = 0

    def train(self, steps: int, tokens_before: float, tokens_span: float) -> float:
        """Run some steps; the learning rate follows the global token count."""
        cfg, loss_value = self.cfg, float("nan")
        for k in range(steps):
            position = (tokens_before + tokens_span * k / steps) / cfg.batch_tokens
            for group in self.optimizer.param_groups:
                group["lr"] = cfg.lr * lr_factor(int(position), cfg)
            loss_sum = torch.zeros((), device=self.device)
            batches = sample_batches(self.data, cfg, self.steps_done, self.worker, self.micro, self.accum)
            for batch in batches:
                batch = batch.to(self.device, non_blocking=True)
                with self.autocast():
                    loss = self.model(input_ids=batch, labels=batch, use_cache=False).loss
                self.scaler.scale(loss / self.accum).backward()
                loss_sum += loss.detach().float() / self.accum
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self.steps_done += 1
            if self.steps_done % cfg.log_every == 0 or k == steps - 1:
                loss_value = loss_sum.item()
                print(f"  passo local {self.steps_done} | loss {loss_value:.4f}", flush=True)
        return loss_value

    def state(self) -> dict:
        return {
            "optimizer": self.optimizer.state_dict(),
            "scaler": self.scaler.state_dict(),
            "steps_done": self.steps_done,
        }

    def load_state(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        if state["scaler"] and self.scaler.is_enabled():
            self.scaler.load_state_dict(state["scaler"])
        self.steps_done = state["steps_done"]


def save_state(path: Path, state: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def finish(cfg: Config, trainer: Trainer, folder: Path, label: str, extra: list) -> float:
    """Save the model, measure perplexity on val.bin and print the report."""
    final = folder / "final"
    trainer.model.save_pretrained(final)
    PreTrainedTokenizerFast.from_pretrained(cfg.tokenizer_dir).save_pretrained(final)
    shutil.copyfile(tokenizer_file(cfg), final / "tokenizer.json")
    torch.save(
        {"step": trainer.steps_done, "elapsed": 0.0, "tokenizer_sha256": tokenizer_hash(cfg)},
        final / "trainer_state.pt",
    )
    trainer.model.eval()
    val = np.memmap(cfg.data_dir / "val.bin", dtype=np.uint16, mode="r")
    value = perplexity(trainer.model, val, cfg, trainer.micro, trainer.device, trainer.autocast)
    report = ["MESH · relatório DiLoCo", f"modelo: {cfg.name} ({label})", f"perplexidade: {value:.2f}", *extra]
    (folder / "relatorio.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n" + "\n".join(report), flush=True)
    return value


# ---------------------------------------------------------------- solo control


def run_solo(cfg: Config, data, budget: int, checkpoint_every: int) -> None:
    folder = Path(cfg.out_dir) / f"solo-{budget}"
    folder.mkdir(parents=True, exist_ok=True)
    cfg = dataclasses.replace(cfg, train_tokens=budget)  # schedule only; the data stays the same
    trainer = Trainer(cfg, data, worker=0)
    steps = math.ceil(budget / trainer.step_tokens)
    state_path, elapsed = folder / "state.pt", 0.0
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        set_weights(trainer.model, state["weights"])
        trainer.load_state(state["inner"])
        elapsed = state["elapsed"]
        print(f"Retomando do passo {trainer.steps_done}.")
    print(f"Controle: sozinho, {budget:,} tokens, {steps} passos.", flush=True)
    while trainer.steps_done < steps:
        start = time.time()
        chunk = min(checkpoint_every, steps - trainer.steps_done)
        trainer.train(chunk, trainer.steps_done * trainer.step_tokens, chunk * trainer.step_tokens)
        elapsed += time.time() - start
        save_state(state_path, {
            "weights": get_weights(trainer.model), "inner": trainer.state(), "elapsed": elapsed,
        })
    finish(cfg, trainer, folder, "sozinho", [f"tokens: {budget}", f"tempo: {elapsed / 60:.0f} min",
                                             f"gpu: {trainer.hw.name}"])


# ---------------------------------------------------------------- DiLoCo


def hello(cfg: Config, trainer: Trainer, args) -> dict:
    return {
        "worker": args.worker,
        "workers": args.workers,
        "steps": args.steps,
        "step_tokens": trainer.step_tokens,
        "outer_lr": args.outer_lr,
        "outer_momentum": args.outer_momentum,
        "half": args.half,
        "config": {name: getattr(cfg, name) for name in SHARED_FIELDS},
        "tokenizer_sha256": tokenizer_hash(cfg),
        "gpu": trainer.hw.name,
        "precision": trainer.hw.precision,
        "torch": torch.__version__,
    }


def check_peers(peers: list, mine: dict) -> None:
    labels = {
        "workers": "o número de máquinas (--workers)",
        "outer_lr": "--outer-lr",
        "outer_momentum": "--outer-momentum",
        "half": "--half",
        "config": "o config (ou o commit)",
        "tokenizer_sha256": "o tokenizer",
    }
    for peer in peers:
        for key, label in labels.items():
            if peer[key] != mine[key]:
                raise SystemExit(
                    f"A máquina {peer['worker']} está com {label} diferente. "
                    "Deixem as duas iguais, ou usem um --run novo se os ajustes mudaram."
                )


def sync_tokenizer(cfg: Config, args) -> None:
    """Make both machines use one tokenizer: one publishes, the other fetches."""
    share = open_share(args.share)
    names = ("tokenizer.json", "tokenizer_config.json")
    if args.tokenizer == "publish":
        for name in names:
            share.put(f"{args.run}/tokenizer/{name}", cfg.tokenizer_dir / name)
        print(f"Tokenizer publicado em {args.run}/tokenizer.")
        return
    cfg.tokenizer_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        found = wait_for(share, f"{args.run}/tokenizer/{name}", args.poll, args.timeout)
        shutil.copyfile(found, cfg.tokenizer_dir / name)
    print("Tokenizer baixado. Agora rode: python -m mesh.data --config CFG --stage tokenize")


def run_diloco(cfg: Config, data, args) -> None:
    if args.worker is None or not 0 <= args.worker < args.workers:
        raise SystemExit("Informe --worker 0, 1, ... até --workers - 1.")
    if not args.share or args.steps < 1:
        raise SystemExit("Informe --share e --steps (passos locais por rodada).")
    folder = Path(cfg.out_dir) / "diloco" / args.run / f"worker{args.worker}"
    folder.mkdir(parents=True, exist_ok=True)
    share = open_share(args.share)
    trainer = Trainer(cfg, data, args.worker)
    weights = get_weights(trainer.model)
    mine = hello(cfg, trainer, args)

    def remote(round_, worker, suffix):
        return f"{args.run}/round_{round_:04d}/worker{worker}{suffix}"

    path = folder / "hello.json"
    path.write_text(json.dumps(mine, indent=2), encoding="utf-8")
    existing = share.get(f"{args.run}/hello/worker{args.worker}.json")
    if existing:
        previous = json.loads(existing.read_text(encoding="utf-8"))
        if any(previous[k] != mine[k] for k in ("steps", "step_tokens", "config", "tokenizer_sha256")):
            raise SystemExit(f"O --run {args.run} já começou com outros ajustes. Use um --run novo.")
    else:
        share.put(f"{args.run}/hello/worker{args.worker}.json", path)
    print(f"{count_parameters(trainer.model):,} parâmetros | {trainer.hw.label}, {trainer.hw.precision}", flush=True)
    peers = []
    for worker in range(args.workers):
        found = wait_for(share, f"{args.run}/hello/worker{worker}.json", args.poll, args.timeout)
        peers.append(json.loads(found.read_text(encoding="utf-8")))
    check_peers(peers, mine)

    # everyone starts from worker 0's weights, so library versions cannot make them differ
    init_name = f"{args.run}/init.safetensors"
    if args.worker == 0 and not share.get(init_name):
        save_file(weights, folder / "init.safetensors")
        share.put(init_name, folder / "init.safetensors")
    weights = load_delta(wait_for(share, init_name, args.poll, args.timeout), weights)

    per_round = [p["steps"] * p["step_tokens"] for p in peers]
    rounds = max(1, math.ceil(cfg.train_tokens / sum(per_round)))
    # shrink every round a little so the total stays at the budget
    scale = min(1.0, cfg.train_tokens / (rounds * sum(per_round)))
    steps = [max(1, round(p["steps"] * scale)) for p in peers]
    tokens = [s * p["step_tokens"] for s, p in zip(steps, peers)]
    print(
        f"{rounds} rodadas | sua parte: {steps[args.worker]} passos por rodada, "
        f"{rounds * tokens[args.worker]:,} de {rounds * sum(tokens):,} tokens",
        flush=True,
    )

    state_path = folder / "state.pt"
    momentum = {name: torch.zeros_like(w) for name, w in weights.items()}
    done, phase, clock = 0, "aggregated", {"train": 0.0, "idle": 0.0, "start": time.time()}
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        weights, momentum = state["weights"], state["momentum"]
        done, phase, clock = state["round"], state["phase"], state["clock"]
        trainer.load_state(state["inner"])
        print(f"Retomando depois da rodada {done}.", flush=True)

    def checkpoint(phase_name):
        save_state(state_path, {
            "weights": weights, "momentum": momentum, "round": done, "phase": phase_name,
            "clock": clock, "inner": trainer.state(),
        })

    delta_path = folder / "delta.safetensors"
    for round_ in range(done + 1, rounds + 1):
        if phase != "trained":
            set_weights(trainer.model, weights)
            trainer.model.train()
            print(f"Rodada {round_}/{rounds}", flush=True)
            start = time.time()
            trainer.train(steps[args.worker], (round_ - 1) * sum(tokens), sum(tokens))
            local = get_weights(trainer.model)
            delta = {name: weights[name] - local[name] for name in weights}
            if args.half:  # half the upload; every machine reads the same rounded values
                delta = {name: tensor.half() for name, tensor in delta.items()}
            save_file(delta, delta_path)
            clock["train"] += time.time() - start
            checkpoint("trained")  # from here on the delta is never recomputed
        start = time.time()
        if not share.get(remote(round_, args.worker, ".safetensors")):
            share.put(remote(round_, args.worker, ".safetensors"), delta_path)
        deltas = []
        for w in range(args.workers):
            found = wait_for(share, remote(round_, w, ".safetensors"), args.poll, args.timeout)
            deltas.append(load_delta(found, weights))
            share.discard(found)
        outer_step(weights, momentum, deltas, tokens, args.outer_lr, args.outer_momentum)

        digest = weights_hash(weights)
        check_path = folder / "check.txt"
        check_path.write_text(digest)
        share.put(remote(round_, args.worker, ".sha256"), check_path)
        for w in range(args.workers):
            other = wait_for(share, remote(round_, w, ".sha256"), args.poll, args.timeout).read_text().strip()
            if other != digest:
                raise SystemExit(f"Rodada {round_}: a máquina {w} chegou a pesos diferentes. Parei por segurança.")
        clock["idle"] += time.time() - start
        done, phase = round_, "aggregated"
        checkpoint(phase)
        idle = 100 * clock["idle"] / max(1e-9, clock["idle"] + clock["train"])
        print(f"Rodada {round_}/{rounds} combinada | {idle:.1f}% do tempo parado (envio e espera)", flush=True)

    set_weights(trainer.model, weights)
    total = clock["train"] + clock["idle"]
    finish(cfg, trainer, folder, "diloco", [
        f"rodadas: {rounds}",
        f"tempo: {total / 60:.0f} min",
        f"relógio: {(time.time() - clock['start']) / 3600:.1f} h desde o começo",
        f"parado: {100 * clock['idle'] / max(1e-9, total):.1f}%",
        "gpu: " + " + ".join(p["gpu"] for p in peers),
    ])


def main() -> None:
    parser = config_parser("Treina em várias máquinas com DiLoCo.")
    parser.add_argument("--share", help="hf://usuario/repositorio ou uma pasta comum")
    parser.add_argument("--run", default="e005", help="nome da corrida dentro do compartilhamento")
    parser.add_argument("--worker", type=int, help="número desta máquina, começando em 0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--steps", type=int, default=50, help="passos locais por rodada (H)")
    parser.add_argument("--outer-lr", type=float, default=0.7)
    parser.add_argument("--outer-momentum", type=float, default=0.9)
    parser.add_argument("--solo", type=int, metavar="TOKENS", help="controle: treina sozinho com esse total")
    parser.add_argument("--tokenizer", choices=["publish", "fetch"], help="só iguala o tokenizer das casas")
    parser.add_argument("--half", action="store_true", help="envia as mudanças em fp16 (metade do tamanho)")
    parser.add_argument("--cleanup", action="store_true", help="depois da corrida: apaga os pesos das rodadas")
    parser.add_argument("--poll", type=float, default=10.0, help="segundos entre consultas")
    parser.add_argument("--timeout", type=float, default=0.0, help="minutos de espera; 0 = sem limite")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
    cfg = load_config(args.config)
    if args.cleanup:
        if not args.share:
            raise SystemExit("Informe --share.")
        open_share(args.share).cleanup(args.run)
        print(f"Pesos das rodadas de {args.run} apagados.")
        return
    if args.tokenizer:
        if not args.share:
            raise SystemExit("Informe --share.")
        sync_tokenizer(cfg, args)
        return
    for needed in (cfg.data_dir / "train.bin", cfg.data_dir / "val.bin", tokenizer_file(cfg)):
        if not needed.exists():
            raise SystemExit(f"Falta {needed}. Prepare os dados com mesh.data e mesh.tokenizer.")
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["tokenizer_sha256"] != tokenizer_hash(cfg):
        raise SystemExit("train.bin foi gerado com outro tokenizer. Rode mesh.data --stage tokenize.")
    data = np.memmap(cfg.data_dir / "train.bin", dtype=np.uint16, mode="r")
    if args.solo:
        run_solo(cfg, data, args.solo, checkpoint_every=cfg.checkpoint_every or 250)
    else:
        run_diloco(cfg, data, args)


if __name__ == "__main__":
    main()
