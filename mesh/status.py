"""Show how a time-based run is going. Reads only; works on any machine.

    python -m mesh.status
    python -m mesh.status --config CFG --share hf://ORG/REPO --run viagem

The base publishes status.json with each round. A base started before that file
existed publishes only the weights, whose learning rate still tells the progress.
"""

import json
import math
from pathlib import Path

from mesh.config import config_parser, load_config
from mesh.train import lr_factor


def bar(fraction: float, width: int = 30) -> str:
    filled = int(width * min(1.0, max(0.0, fraction)))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


def tokens_from_lr(lr: float, cfg):
    """Tokens trained, recovered from the learning rate of the published weights."""
    for step in range(cfg.total_steps + 1):
        if math.isclose(cfg.lr * lr_factor(step, cfg), lr, rel_tol=1e-9):
            return step * cfg.batch_tokens
    return None


def read(share: str, run: str) -> tuple:
    """Metadata of the shared weights, status.json (or None) and who has a delivery waiting."""
    weights, status = f"{run}/global.safetensors", f"{run}/status.json"
    if share.startswith("hf://"):
        from huggingface_hub import HfApi

        api, repo = HfApi(), share[5:]
        names = api.list_repo_files(repo)
        meta = api.parse_safetensors_file_metadata(repo, weights).metadata if weights in names else None
        found = Path(api.hf_hub_download(repo, status)) if status in names else None
    else:
        from safetensors import safe_open

        root = Path(share)
        names = [p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()]
        meta = None
        if weights in names:
            with safe_open(root / weights, framework="pt") as handle:
                meta = handle.metadata()
        found = root / status if status in names else None
    waiting = sorted(Path(n).stem.rsplit("-", 1)[0] for n in names
                     if n.startswith(f"{run}/entregas/") and n.endswith(".safetensors"))
    return meta, json.loads(found.read_text(encoding="utf-8")) if found else None, waiting


def main() -> None:
    parser = config_parser("Situação de uma corrida em rodadas.")
    for action in parser._actions:  # every other command asks for --config; here it has a default
        if action.dest == "config":
            action.required, action.default = False, "configs/language-001-125m.yaml"
    parser.add_argument("--share", default="hf://mesh-network/mesh-rodadas")
    parser.add_argument("--run", default="viagem", help="nome da corrida")
    args = parser.parse_args()
    cfg = load_config(args.config)
    meta, status, waiting = read(args.share, args.run)
    if not meta:
        raise SystemExit(f"Nenhum computador base publicou a corrida {args.run} ainda.")
    version = int(meta["version"])
    if status and status["rodada"] != version:  # left over from an older base
        status = None
    tokens = status["tokens"] if status else tokens_from_lr(float(meta["lr"]), cfg)

    print(f"Modelo: {cfg.name} (corrida {args.run})")
    if tokens is None:
        print("Progresso: não dá para calcular (o --config é o da base?)")
    else:
        done = min(1.0, tokens / cfg.train_tokens)
        millions = f"{tokens / 1e6:,.0f} de {cfg.train_tokens / 1e6:,.0f} milhões de tokens".replace(",", ".")
        print(f"Progresso: {bar(done)} {f'{done:.1%}'.replace('.', ',')}")
        print(f"           {millions}")
    print(f"Rodada: {version + 1} em andamento ({version} fechadas)")
    if status and "convidados" in status:
        print(f"Última rodada fechada: {' + '.join(['base', *status['convidados']])} ({status['hora']})")
    else:
        print("Última rodada fechada: a base ainda não publica quem participou")
    print(f"Entregas esperando a junção: {', '.join(waiting) or 'nenhuma'}")


if __name__ == "__main__":
    main()
