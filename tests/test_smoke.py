"""End-to-end smoke test on CPU with the tiny synthetic config."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from mesh.config import load_config
from mesh.data import scrub
from mesh.hardware import choose_precision
from mesh.model import build_model, count_parameters

ROOT = Path(__file__).resolve().parent.parent
ENV = dict(os.environ, PYTHONPATH=str(ROOT), OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")


def run(*args):
    result = subprocess.run(
        [sys.executable, "-m", *args], cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def make_config(tmp_path, name, **changes):
    raw = yaml.safe_load((ROOT / "configs/teste-cpu.yaml").read_text())
    raw.update(out_dir=str(tmp_path / name), log_every=1, **changes)
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(raw))
    return path


def prepare(path):
    run("mesh.data", "--config", str(path), "--stage", "sample")
    run("mesh.tokenizer", "--config", str(path))
    run("mesh.data", "--config", str(path), "--stage", "tokenize")


def metrics(cfg):
    return {r["step"]: r for r in map(json.loads, cfg.metrics_path.read_text().splitlines())}


def test_pipeline_interrupt_and_resume(tmp_path):
    path = make_config(tmp_path, "run")
    cfg = load_config(path)
    prepare(path)

    train = np.memmap(cfg.data_dir / "train.bin", dtype=np.uint16, mode="r")
    assert len(train) == cfg.train_tokens and train.max() < cfg.vocab_size
    manifest = json.loads((cfg.data_dir / "manifest.json").read_text())
    assert manifest["sources"]["synthetic"]["tokens"] == manifest["train_tokens"] + manifest["val_tokens"]

    # uninterrupted reference run of 8 steps
    reference_path = make_config(tmp_path, "reference")
    reference = load_config(reference_path)
    prepare(reference_path)
    run("mesh.train", "--config", str(reference_path), "--max-steps", "8")

    run("mesh.train", "--config", str(path), "--max-steps", "4")
    assert (cfg.checkpoint_dir / "latest").read_text() == "step_000004"
    output = run("mesh.train", "--config", str(path), "--resume", "auto", "--max-steps", "8")
    assert "(passo 4)" in output
    assert (cfg.checkpoint_dir / "latest").read_text() == "step_000008"

    resumed, expected = metrics(cfg), metrics(reference)
    assert sorted(resumed) == list(range(1, 9))
    for step in range(1, 9):
        assert resumed[step]["loss"] == pytest.approx(expected[step]["loss"], abs=1e-4)
        assert resumed[step]["lr"] == pytest.approx(expected[step]["lr"])
    assert resumed[8]["time"] > resumed[4]["time"]

    lines = run("mesh.evaluate", "--config", str(path)).strip().splitlines()
    assert lines[-5] == "MESH · relatório de reprodução"
    assert lines[-4] == "modelo: teste-cpu"
    assert lines[-3].startswith("perplexidade: ") and len(lines[-3].split(".")[-1]) == 2
    assert lines[-2].startswith("tempo: ") and lines[-2].endswith(" min")
    assert lines[-1] == "gpu: cpu x1"


def test_two_process_ddp_on_cpu(tmp_path):
    path = make_config(tmp_path, "ddp")
    prepare(path)
    run("torch.distributed.run", "--standalone", "--nproc_per_node=2",
        "-m", "mesh.train", "--config", str(path), "--max-steps", "3")
    records = metrics(load_config(path))
    assert sorted(records) == [1, 2, 3] and records[3]["gpu_count"] == 2


def test_time_limit_saves_and_marks_incomplete(tmp_path):
    path = make_config(tmp_path, "limit", max_hours=1e-9)
    prepare(path)
    run("mesh.train", "--config", str(path))
    cfg = load_config(path)
    assert (cfg.checkpoint_dir / "latest").read_text() == "step_000001"
    assert (Path(cfg.out_dir) / "INCOMPLETE").exists()


def test_scrub_personal_data():
    text = ("Contato: joao.silva@exemplo.com.br, CPF 123.456.789-09 ou 52998224725, "
            "tel. (11) 91234-5678, +55 21 3333-4444, 98765-4321.")
    cleaned, count = scrub(text)
    assert count == 6
    assert not any(c.isdigit() for c in cleaned.replace("<", ""))
    untouched = "Entre 1999-2004 houve 12345678901 casos; lei 8.112/1990, CEP 01310-100."
    assert scrub(untouched) == (untouched, 0)


def test_precision_choice():
    assert choose_precision(None, False) == "fp32"
    assert choose_precision((6, 1), False) == "fp32"
    assert choose_precision((7, 5), True) == "fp16"
    assert choose_precision((8, 9), True) == "bf16"


@pytest.mark.parametrize(
    "name, low, high",
    [("teste-cpu", 0.3e6, 1.5e6), ("piloto-20m", 18e6, 22e6), ("language-001-125m", 118e6, 132e6)],
)
def test_parameter_counts(name, low, high):
    cfg = load_config(ROOT / f"configs/{name}.yaml")
    with torch.device("meta"):
        count = count_parameters(build_model(cfg))
    print(f"{name}: {count:,}")
    assert low <= count <= high
