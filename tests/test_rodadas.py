"""Time-based rounds: a base machine that never waits and guests that come and go."""

import gc
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from mesh import rodadas
from mesh.config import load_config
from mesh.diloco import FolderShare
from mesh.model import build_model
from mesh.rodadas import combine
from mesh.status import bar, tokens_from_lr
from mesh.train import lr_factor
from tests.test_smoke import ENV, ROOT, make_config, prepare, run


def rounds(cfg, name):
    path = Path(cfg.out_dir) / "rodadas" / name / "base" / "rodadas.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_combine_weights_each_delta_by_its_tokens():
    start = {"w": torch.tensor([10.0])}
    result = combine(start, [{"w": torch.tensor([2.0])}, {"w": torch.tensor([6.0])}], [3, 1])
    assert torch.equal(result["w"], torch.tensor([7.0]))


def test_base_runs_alone_guest_joins_and_bad_delivery_is_ignored(tmp_path):
    path = make_config(tmp_path, "base")
    prepare(path)
    cfg = load_config(path)
    share = tmp_path / "share"
    base = ["mesh.rodadas", "--config", str(path), "--share", str(share), "--run", "v",
            "--base", "--round-minutes", "0.001"]

    run(*base, "--max-rounds", "1")
    first = rounds(cfg, "v")[-1]
    assert first["rodada"] == 1 and first["convidados"] == [] and first["tokens"] > 0
    assert (share / "v" / "global.safetensors").exists()

    run("mesh.rodadas", "--config", str(path), "--share", str(share), "--run", "v",
        "--entrar", "note", "--minutes", "0.001", "--once")
    delivered = list((share / "v" / "entregas").glob("*.safetensors"))
    assert len(delivered) == 1
    garbage = share / "v" / "entregas" / "lixo.safetensors"
    save_file({"x": torch.zeros(1)}, garbage, metadata={"base": "1", "tokens": "999", "name": "lixo"})
    (share / "v" / "entregas" / "quebrado.safetensors").write_bytes(b"not a tensor file")

    output = run(*base, "--max-rounds", "2")
    assert "Retomando" in output
    second = rounds(cfg, "v")[-1]
    assert second["rodada"] == 2 and second["convidados"] == ["note"]
    assert second["tokens"] > 2 * first["tokens"]
    assert not list((share / "v" / "entregas").glob("*"))


def test_base_keeps_training_when_the_share_stops_working(tmp_path, monkeypatch):
    path = make_config(tmp_path, "offline")
    prepare(path)
    cfg = load_config(path)

    class Falls(FolderShare):
        """Works for the start-up, then every round fails."""

        puts = 0

        def put(self, name, source):
            self.puts += 1
            if self.puts > 3:
                raise ConnectionError("sem internet")
            super().put(name, source)

        def names(self, prefix):
            raise ConnectionError("sem internet")

    monkeypatch.setattr(rodadas, "open_share", lambda spec: Falls(spec))
    monkeypatch.setattr("sys.argv", ["rodadas", "--config", str(path), "--share", str(tmp_path / "s"),
                                     "--run", "v", "--base", "--round-minutes", "0.001",
                                     "--max-rounds", "2"])
    rodadas.main()
    assert [r["rodada"] for r in rounds(cfg, "v")] == [1, 2]


def test_a_second_base_does_not_overwrite_a_run_in_progress(tmp_path):
    path = make_config(tmp_path, "first")
    prepare(path)
    share = tmp_path / "share"
    base = ["mesh.rodadas", "--share", str(share), "--run", "v", "--base", "--round-minutes", "0.001"]
    run(*base, "--config", str(path), "--max-rounds", "1")
    published = (share / "v" / "global.safetensors").read_bytes()

    other = make_config(tmp_path, "second")
    prepare(other)
    result = subprocess.run([sys.executable, "-m", *base, "--config", str(other), "--max-rounds", "1"],
                            cwd=ROOT, env=ENV, capture_output=True, text=True, timeout=600)
    assert result.returncode != 0 and "já tem uma corrida" in result.stderr
    assert (share / "v" / "global.safetensors").read_bytes() == published


def test_guest_holds_no_spare_copies_of_the_weights_between_rounds(tmp_path, monkeypatch):
    path = make_config(tmp_path, "magro")
    prepare(path)
    share = tmp_path / "share"
    run("mesh.rodadas", "--config", str(path), "--share", str(share), "--run", "v",
        "--base", "--round-minutes", "0.001", "--max-rounds", "1")
    held = []

    class Waits(FolderShare):
        """Stops the guest at its first poll after a delivery, and counts what it still holds."""

        delivered = False

        def put(self, name, source):
            super().put(name, source)
            self.delivered = True

        def get(self, name):
            if not self.delivered:
                return super().get(name)
            gc.collect()
            live = {}
            for item in gc.get_objects():
                if issubclass(type(item), torch.Tensor) and item.numel() >= 1000:
                    live[item.data_ptr()] = item.numel() * item.element_size()
            held.append(sum(live.values()))
            raise KeyboardInterrupt

    monkeypatch.setattr(rodadas, "open_share", lambda spec: Waits(spec))
    monkeypatch.setattr("sys.argv", ["rodadas", "--config", str(path), "--share", str(share),
                                     "--run", "v", "--entrar", "note", "--minutes", "0.001"])
    gc.collect()
    before = {item.data_ptr() for item in gc.get_objects() if issubclass(type(item), torch.Tensor)}
    with pytest.raises(KeyboardInterrupt):
        rodadas.main()
    model = build_model(load_config(path))
    size = sum(p.numel() * p.element_size() for p in model.parameters())
    # the model itself and the two AdamW moments
    assert held[0] < 3.5 * size, f"{held[0] / size:.1f} cópias dos pesos"


def test_status_shows_progress_round_and_participants(tmp_path):
    path = make_config(tmp_path, "painel")
    prepare(path)
    cfg = load_config(path)
    share = tmp_path / "share"
    common = ["--config", str(path), "--share", str(share), "--run", "v"]
    base = ["mesh.rodadas", *common, "--base", "--round-minutes", "0.001"]
    run(*base, "--max-rounds", "1")
    run("mesh.rodadas", *common, "--entrar", "note", "--minutes", "0.001", "--once")

    waiting = run("mesh.status", *common)
    assert "Rodada: 2 em andamento" in waiting and "Entregas esperando a junção: note" in waiting

    run(*base, "--max-rounds", "2")
    output = run("mesh.status", *common)
    done = rounds(cfg, "v")[-1]["tokens"]
    assert "Modelo: painel" in output or f"Modelo: {cfg.name}" in output
    assert "Rodada: 3 em andamento" in output
    assert f"{min(1, done / cfg.train_tokens):.1%}".replace(".", ",") in output and "[" in output
    assert "Última rodada fechada: base + note" in output
    assert "Entregas esperando a junção: nenhuma" in output


def test_progress_can_be_read_from_the_published_learning_rate():
    cfg = load_config(ROOT / "configs" / "language-001-125m.yaml")
    for step in (0, 120, 498, 566, 4000):
        lr = cfg.lr * lr_factor(step, cfg)
        assert tokens_from_lr(lr, cfg) == step * cfg.batch_tokens


def test_progress_bar_fills_in_proportion():
    assert bar(0.0, 10) == "[░░░░░░░░░░]"
    assert bar(0.25, 8) == "[██░░░░░░]"
    assert bar(1.3, 4) == "[████]"
