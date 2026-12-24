"""Small deterministic computations whose results are pinned in reference_values.json.

The values were recorded from the code as it was before the cleanup. If a test
fails, the numbers your experiments produce have changed. Only when that is
intended, re-record with:  PYTHONPATH=src python tests/reference_cases.py
"""

import json
from pathlib import Path

import torch

from fourier_diffusion.diffusion.covariance import estimate_C_diag_rfft2, make_sigma_diag
from fourier_diffusion.diffusion.forward_process import FourierDiffusionConfig, FourierForwardProcess
from fourier_diffusion.diffusion.losses import loss_x0_fourier_weighted
from fourier_diffusion.diffusion.sampling import ddim_sample
from fourier_diffusion.utils.fft import radial_power_spectrum

REFERENCE_FILE = Path(__file__).with_name("reference_values.json")
CPU = torch.device("cpu")
SCHEDULES = {
    "ddpm": {},
    "equal_snr": {},
    "equal_snr_uncalibrated": {"calibrate_alpha_bar": False},
    "flipped_snr": {},
    "power_law_0.5": {"lam": 0.5},
    "power_law_1.0": {"lam": 1.0},
}


def make_images(n=16, channels=3, size=16, seed=0):
    """Random images with a natural-image-like 1/f spectrum, in [-1, 1]."""
    g = torch.Generator().manual_seed(seed)
    freq = torch.fft.rfft2(torch.randn(n, channels, size, size, generator=g))
    fy = torch.fft.fftfreq(size)[:, None] * size
    fx = torch.arange(size // 2 + 1)[None]
    x = torch.fft.irfft2(freq / (1 + (fy**2 + fx**2).sqrt()), s=(size, size))
    return (x / x.abs().max()).float()


def shrink_model(x, t):
    """Stand-in denoiser: cheap, deterministic and dependent on both inputs."""
    return torch.tanh(x) * (1.0 - t.view(-1, 1, 1, 1).float() / 2000.0)


def make_process(case, C_diag):
    name = "power_law" if case.startswith("power_law") else case.removesuffix("_uncalibrated")
    cfg = FourierDiffusionConfig(T=1000, schedule=name, **SCHEDULES[case])
    return FourierForwardProcess(cfg, None if name == "ddpm" else C_diag, CPU)


def summarise(x):
    x = x.double()
    samples = x.flatten()[:: max(1, x.numel() // 8)].tolist()
    return [x.mean().item(), x.std().item(), x.min().item(), x.max().item(), *samples]


def compute():
    x0 = make_images()
    C = estimate_C_diag_rfft2([(x0[:8], None), (x0[8:], None)], CPU)
    out = {"C_diag": summarise(C), "radial_power_spectrum": radial_power_spectrum(x0).tolist()}
    for lam in (0.0, 0.5, 1.5):
        out[f"sigma/power_law_{lam}"] = summarise(make_sigma_diag("power_law", C, lam=lam))
    out["sigma/flipped_snr"] = summarise(make_sigma_diag("flipped_snr", C))

    t = torch.linspace(1, 1000, x0.shape[0]).long()
    for case in SCHEDULES:
        fwd = make_process(case, C)
        out[f"alpha_bar/{case}"] = summarise(fwd.alpha_bar)
        torch.manual_seed(1)
        out[f"q_sample/{case}"] = summarise(fwd.q_sample(x0, t)[0])
        for floor in (1e-3, 0.0):
            torch.manual_seed(2)
            loss, _ = loss_x0_fourier_weighted(shrink_model, fwd, x0, t, c_floor_rel=floor)
            out[f"loss/{case}/floor={floor}"] = [loss.item()]
        torch.manual_seed(3)
        out[f"ddim/{case}"] = summarise(ddim_sample(shrink_model, fwd, (4, 3, 16, 16), steps=10))
    return out


if __name__ == "__main__":
    REFERENCE_FILE.write_text(json.dumps(compute(), indent=1) + "\n")
    print("recorded", REFERENCE_FILE)
