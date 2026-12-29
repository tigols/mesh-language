#!/usr/bin/env bash
# Reproduce a run end to end: prepare data, train, evaluate.
#   bash scripts/run.sh --config configs/piloto-20m.yaml
# Safe to run again: finished steps are skipped and training resumes.
# NPROC overrides the number of GPUs; PYTHON overrides the interpreter.
set -euo pipefail

CONFIG=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --config) CONFIG="${2:-}"; shift 2 ;;
    --config=*) CONFIG="${1#*=}"; shift ;;
    *) echo "Argumento desconhecido: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$CONFIG" ]]; then
  echo "Uso: bash scripts/run.sh --config configs/ARQUIVO.yaml" >&2
  exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
PY="${PYTHON:-python}"

"$PY" -m mesh.hardware
"$PY" -m mesh.data --config "$CONFIG" --stage sample
"$PY" -m mesh.tokenizer --config "$CONFIG"
"$PY" -m mesh.data --config "$CONFIG" --stage tokenize

NPROC="${NPROC:-$("$PY" -c 'import torch; print(torch.cuda.device_count())')}"
if [[ "$NPROC" -gt 1 ]]; then
  "$PY" -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
    -m mesh.train --config "$CONFIG" --resume auto
else
  "$PY" -m mesh.train --config "$CONFIG" --resume auto
fi

OUT_DIR="$("$PY" -c 'import sys; from mesh.config import load_config; print(load_config(sys.argv[1]).out_dir)' "$CONFIG")"
if [[ -f "$OUT_DIR/INCOMPLETE" ]]; then
  echo "Treino incompleto (limite de tempo). Rode este comando de novo para continuar."
  exit 0
fi

"$PY" -m mesh.evaluate --config "$CONFIG"
