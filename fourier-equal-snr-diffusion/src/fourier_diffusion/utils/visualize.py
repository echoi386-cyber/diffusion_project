"""Figures written during training."""

import os

import torch
import torchvision.utils as vutils
from PIL import Image

from .fft import radial_power_spectrum


def save_image_grid(x: torch.Tensor, path: str, nrow: int = 8) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    x = (x.clamp(-1, 1) + 1.0) * 0.5
    if x.shape[1] == 1:
        x = x.repeat(1, 3, 1, 1)
    grid = vutils.make_grid(x, nrow=nrow, padding=2)
    arr = (grid.permute(1, 2, 0).cpu().numpy() * 255.0).round().astype("uint8")
    Image.fromarray(arr).save(path)


def save_loglog_spectrum_plot(real: torch.Tensor, gen: torch.Tensor, path: str, title: str = "") -> None:
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(path), exist_ok=True)
    real_spec = radial_power_spectrum(real).detach().cpu().clamp_min(1e-12)
    gen_spec = radial_power_spectrum(gen).detach().cpu().clamp_min(1e-12)
    n = min(real_spec.numel(), gen_spec.numel())
    bins = torch.arange(1, n + 1).numpy()

    plt.figure(figsize=(6, 4))
    plt.loglog(bins, real_spec[:n].numpy(), label="real")
    plt.loglog(bins, gen_spec[:n].numpy(), label="generated")
    plt.xlabel("radial frequency bin")
    plt.ylabel("power")
    if title:
        plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()
