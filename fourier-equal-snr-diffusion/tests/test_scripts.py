"""Run train.py and export_samples.py end to end on tiny synthetic data (no download)."""

import json
import runpy
import sys
from pathlib import Path

import pytest
import torch
import torchvision
from PIL import Image

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


class FakeMNIST(torch.utils.data.Dataset):
    def __init__(self, transform=None, **_):
        g = torch.Generator().manual_seed(0)
        self.images = torch.randint(0, 256, (32, 28, 28), dtype=torch.uint8, generator=g).numpy()
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.transform(Image.fromarray(self.images[i])), 0


def run(script, *args):
    argv, sys.argv = sys.argv, [script, *map(str, args)]
    try:
        runpy.run_path(str(SCRIPTS / script), run_name="__main__")
    finally:
        sys.argv = argv


def train(outdir, *extra):
    run("train.py", "--dataset", "mnist", "--batch_size", 4, "--T", 50, "--steps_ddim", 2, "--num_workers", 0,
        "--log_every", 1, "--save_every", 2, "--sample_every", 2, "--ema_warmup", 2, "--n_C_batches", 4,
        "--outdir", outdir, *extra)


@pytest.fixture(autouse=True)
def small_and_offline(monkeypatch):
    monkeypatch.setattr(torchvision.datasets, "MNIST", FakeMNIST)
    monkeypatch.setenv("MPLBACKEND", "Agg")


@pytest.mark.parametrize("schedule", ["ddpm", "power_law"])
def test_train_resume_export(tmp_path, schedule):
    train(tmp_path, "--schedule", schedule, "--lam", 0.5, "--iters", 2)
    suffix = "_lam0.5" if schedule == "power_law" else ""
    ckpt_path = tmp_path / "checkpoints" / f"mnist_{schedule}{suffix}_step2.pt"
    ckpt = torch.load(ckpt_path)
    assert ckpt["step"] == 2 and len(ckpt["losses"]) == 2
    assert (ckpt["C_diag"] is None) == (schedule == "ddpm")
    assert (tmp_path / "plots" / f"mnist_{schedule}_samples_step2.png").exists()
    assert (tmp_path / "plots" / f"mnist_{schedule}{suffix}_spectrum_step2.png").exists()
    assert json.loads(next((tmp_path / "plots").glob("*_run.json")).read_text())["schedule"] == schedule

    train(tmp_path / "resumed", "--schedule", schedule, "--lam", 0.5, "--iters", 3, "--resume", ckpt_path)
    final = next((tmp_path / "resumed" / "checkpoints").glob("*_seed0_*.pt"))
    assert len(torch.load(final)["losses"]) == 3

    run("export_samples.py", "--ckpt", final, "--outdir", tmp_path / "png", "--num", 3, "--batch_size", 2, "--steps", 2)
    files = sorted((tmp_path / "png").iterdir())
    assert [f.name for f in files] == ["000000.png", "000001.png", "000002.png"]
    assert Image.open(files[0]).size == (28, 28)


def test_resume_and_init_from_ckpt_conflict(tmp_path):
    with pytest.raises(ValueError, match="not both"):
        train(tmp_path, "--schedule", "ddpm", "--resume", "a", "--init_from_ckpt", "b")
