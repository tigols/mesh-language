"""Training loop.

Usage:
    python -m mesh.train --config CFG [--resume auto|PATH] [--max-steps N]
    torchrun --nproc_per_node=2 -m mesh.train --config CFG --resume auto

--max-steps stops after optimizer step N and saves a checkpoint; the learning
rate schedule still follows the total number of steps defined by the config.
"""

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
import torch.distributed as dist
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

from mesh.config import Config, config_parser, load_config
from mesh.hardware import detect, suggest_micro_batch
from mesh.model import build_model, count_parameters
from mesh.tokenizer import tokenizer_file, tokenizer_hash


def latest_checkpoint(cfg: Config):
    pointer = cfg.checkpoint_dir / "latest"
    if not pointer.exists():
        return None
    return cfg.checkpoint_dir / pointer.read_text().strip()


def lr_factor(step: int, cfg: Config) -> float:
    """Linear warmup followed by cosine decay, as a multiple of cfg.lr."""
    warmup = min(cfg.warmup_steps, cfg.total_steps // 10) if cfg.total_steps > 1 else 0
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, cfg.total_steps - warmup))
    return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


def sample_batches(data, cfg: Config, step: int, rank: int, micro: int, accum: int):
    """Random windows that depend only on (seed, step, rank), so resuming is exact."""
    rng = np.random.default_rng([cfg.seed, step, rank])
    starts = rng.integers(0, len(data) - cfg.context_length + 1, size=(accum, micro))
    for row in starts:
        windows = np.stack([data[s : s + cfg.context_length] for s in row])
        yield torch.from_numpy(windows.astype(np.int64))


def save_checkpoint(cfg, model, tokenizer, optimizer, scheduler, scaler, step, elapsed):
    name = f"step_{step:06d}"
    final = cfg.checkpoint_dir / name
    tmp = cfg.checkpoint_dir / (name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    # byte-identical copy, so a new session can restore <out_dir>/tokenizer from a checkpoint
    shutil.copyfile(tokenizer_file(cfg), tmp / "tokenizer.json")
    np_state = np.random.get_state()
    torch.save(
        {
            "step": step,
            "elapsed": elapsed,
            "tokenizer_sha256": tokenizer_hash(cfg),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            # plain types only, so the file loads with weights_only=True
            "rng": {
                "python": random.getstate(),
                "numpy": [np_state[0], np_state[1].tolist(), *np_state[2:]],
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
            },
        },
        tmp / "trainer_state.pt",
    )
    shutil.rmtree(final, ignore_errors=True)
    tmp.rename(final)
    pointer = cfg.checkpoint_dir / "latest.tmp"
    pointer.write_text(name)
    pointer.replace(cfg.checkpoint_dir / "latest")
    if cfg.keep_checkpoints > 0:
        saved = sorted(p for p in cfg.checkpoint_dir.glob("step_*") if p.suffix != ".tmp")
        for old in saved[: -cfg.keep_checkpoints]:
            if old != final:
                shutil.rmtree(old, ignore_errors=True)
    print(f"Checkpoint salvo em {final}", flush=True)
    upload_checkpoint(cfg, final)


def upload_checkpoint(cfg: Config, path: Path) -> None:
    if not cfg.hub_repo:
        return
    try:
        from huggingface_hub import HfApi, get_token

        if not get_token():
            print("Aviso: hub_repo definido, mas não há token do Hugging Face; upload ignorado.")
            return
        api = HfApi()
        api.create_repo(cfg.hub_repo, private=True, exist_ok=True)
        api.upload_folder(
            repo_id=cfg.hub_repo, folder_path=str(path), path_in_repo=f"checkpoints/{path.name}"
        )
    except Exception as error:  # an upload problem must never stop training
        print(f"Aviso: falha no upload do checkpoint: {error}", flush=True)


def load_state(path: Path, optimizer, scheduler, scaler):
    state = torch.load(path / "trainer_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if state["scaler"] and scaler.is_enabled():
        scaler.load_state_dict(state["scaler"])
    rng = state["rng"]
    random.setstate(rng["python"])
    name, keys, *rest = rng["numpy"]
    np.random.set_state((name, np.array(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state(rng["cuda"])
    return state


def trim_metrics(cfg: Config, step: int) -> None:
    """Drop entries written after the checkpoint we are resuming from."""
    if not cfg.metrics_path.exists():
        return
    kept = []
    for line in cfg.metrics_path.read_text().splitlines():
        try:
            if json.loads(line)["step"] <= step:
                kept.append(line + "\n")
        except (ValueError, KeyError):
            pass  # partial line from an interrupted run
    cfg.metrics_path.write_text("".join(kept))


def start_tracker(cfg: Config):
    if cfg.tracker != "trackio":
        return None
    try:
        import trackio

        trackio.init(project="mesh", name=cfg.name, resume="allow")
        return trackio
    except Exception:
        return None


def main() -> None:
    parser = config_parser("Treina o modelo.")
    parser.add_argument("--resume", help='"auto" ou o caminho de um checkpoint')
    parser.add_argument("--max-steps", type=int, help="para depois do passo N")
    args = parser.parse_args()
    cfg = load_config(args.config)
    session_start = time.time()

    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    hw = detect()
    if world > 1:
        dist.init_process_group("nccl" if hw.device == "cuda" else "gloo")
    device = torch.device(f"cuda:{local_rank}" if hw.device == "cuda" else "cpu")
    if hw.device == "cuda":
        torch.cuda.set_device(device)
    main_process = rank == 0

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    train_file = cfg.data_dir / "train.bin"
    manifest_file = cfg.data_dir / "manifest.json"
    if not train_file.exists() or not manifest_file.exists():
        raise SystemExit("Dados não encontrados. Rode: python -m mesh.data --config CFG")
    if json.loads(manifest_file.read_text(encoding="utf-8"))["tokenizer_sha256"] != tokenizer_hash(cfg):
        raise SystemExit("train.bin foi gerado com outro tokenizer. Rode mesh.data --stage tokenize.")
    data = np.memmap(train_file, dtype=np.uint16, mode="r")
    tokenizer = PreTrainedTokenizerFast.from_pretrained(cfg.tokenizer_dir)
    if len(tokenizer) > cfg.vocab_size:
        raise SystemExit("O tokenizer é maior que o vocab_size do config.")

    resume = None
    if args.resume == "auto":
        resume = latest_checkpoint(cfg)
    elif args.resume:
        resume = Path(args.resume)
    elif latest_checkpoint(cfg):
        raise SystemExit(
            f"Já existem checkpoints em {cfg.checkpoint_dir}. Use --resume auto ou apague a pasta."
        )

    if resume:
        model = LlamaForCausalLM.from_pretrained(resume, dtype=torch.float32, attn_implementation="sdpa", use_kernels=False)
    else:
        model = build_model(cfg)
    model.config.use_cache = False
    model.to(device).train()

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
        fused=hw.device == "cuda",
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, cfg))
    scaler = torch.amp.GradScaler("cuda", enabled=hw.precision == "fp16")

    step, previous_elapsed = 0, 0.0
    if resume:
        state = load_state(resume, optimizer, scheduler, scaler)
        if state["tokenizer_sha256"] != tokenizer_hash(cfg):
            raise SystemExit("O checkpoint foi treinado com outro tokenizer; não dá para retomar.")
        step, previous_elapsed = state["step"], state["elapsed"]

    total = cfg.total_steps
    stop = min(total, args.max_steps) if args.max_steps is not None else total

    micro = cfg.micro_batch or suggest_micro_batch(cfg, hw, world)
    accum = max(1, math.ceil(cfg.batch_tokens / (micro * cfg.context_length * world)))
    step_tokens = micro * accum * world * cfg.context_length

    incomplete = Path(cfg.out_dir) / "INCOMPLETE"
    tracker = None
    if main_process:
        cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        incomplete.unlink(missing_ok=True)
        trim_metrics(cfg, step)
        tracker = start_tracker(cfg)
        if resume:
            print(f"Retomando de {resume} (passo {step}).")
        print(
            f"{cfg.name}: {count_parameters(model):,} parâmetros | {hw.label}, {hw.precision}, "
            f"{world} processo(s) | micro-lote {micro} x acumulação {accum} = "
            f"{step_tokens:,} tokens por passo | passos {step} a {stop} de {total}",
            flush=True,
        )
    if step >= stop:
        if main_process:
            print("Nada a fazer: o treino já chegou a esse passo.")
        if world > 1:
            dist.destroy_process_group()
        return

    ddp = None
    if world > 1:
        ddp = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if hw.device == "cuda" else None
        )
    network = ddp or model

    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(hw.precision)
    autocast = lambda: torch.autocast("cuda", dtype=dtype) if dtype else nullcontext()

    session_first = step
    slowest = 0.0
    window_tokens, window_start = 0, time.time()
    while step < stop:
        step_start = time.time()
        lr = optimizer.param_groups[0]["lr"]
        loss_sum = torch.zeros((), device=device)
        for i, batch in enumerate(sample_batches(data, cfg, step, rank, micro, accum)):
            batch = batch.to(device, non_blocking=True)
            sync = nullcontext() if ddp is None or i == accum - 1 else ddp.no_sync()
            with sync:
                with autocast():
                    loss = network(input_ids=batch, labels=batch, use_cache=False).loss
                scaler.scale(loss / accum).backward()
            loss_sum += loss.detach().float() / accum
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        window_tokens += step_tokens
        slowest = max(slowest, time.time() - step_start)

        out_of_time = False
        if cfg.max_hours > 0:
            # keep room for one more step before the limit
            flag = torch.tensor(
                float(time.time() - session_start + 1.5 * slowest >= cfg.max_hours * 3600), device=device
            )
            if world > 1:
                dist.broadcast(flag, src=0)
            out_of_time = bool(flag.item()) and step < total

        done = step >= stop or out_of_time
        elapsed = previous_elapsed + time.time() - session_start
        if step % cfg.log_every == 0 or step == session_first + 1 or done:
            if world > 1:
                dist.all_reduce(loss_sum)
                loss_sum /= world
            value = loss_sum.item()
            speed = window_tokens / max(1e-9, time.time() - window_start)
            window_tokens, window_start = 0, time.time()
            if main_process:
                record = {
                    "step": step, "loss": value, "lr": lr, "tokens_per_sec": round(speed, 1),
                    "time": round(elapsed, 2), "gpu": hw.name, "gpu_count": world,
                }
                with cfg.metrics_path.open("a") as handle:
                    handle.write(json.dumps(record) + "\n")
                print(f"passo {step}/{total} | loss {value:.4f} | lr {lr:.2e} | {speed:,.0f} tokens/s", flush=True)
                if tracker:
                    try:
                        tracker.log({"loss": value, "lr": lr, "tokens_per_sec": speed}, step=step)
                    except Exception:
                        tracker = None
        if main_process and (done or (cfg.checkpoint_every and step % cfg.checkpoint_every == 0)):
            save_checkpoint(cfg, model, tokenizer, optimizer, scheduler, scaler, step, elapsed)
            window_start = time.time()
        if out_of_time:
            if main_process:
                incomplete.write_text(str(step))
                print(f"Limite de {cfg.max_hours} h atingido no passo {step}. Rode de novo com --resume auto.")
            break

    if tracker:
        try:
            tracker.finish()
        except Exception:
            pass
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
