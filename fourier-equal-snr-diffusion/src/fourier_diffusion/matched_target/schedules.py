"""PRESERVE and DESTROY noise schedules.

Both give the target band the same noise and inject the same total noise.
They differ only in how noise is split between the context and reservoir bands.
"""

import math
from dataclasses import dataclass
from typing import Literal

import torch

Profile = Literal["preserve", "destroy"]


@dataclass(frozen=True)
class BandNoise:
    """Cumulative noise variance per coefficient, one value per step 0..T."""

    context: torch.Tensor
    target: torch.Tensor
    reservoir: torch.Tensor


def cosine_alpha_bar(steps: int = 128, s: float = 0.008) -> torch.Tensor:
    """Signal power a_t^2 at steps 0..T, starting at exactly 1."""
    t = torch.arange(steps + 1, dtype=torch.float64) / steps
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return f / f[0]


def synthetic_noise(alpha_bar: torch.Tensor, profile: Profile, scale: float = 9.0, shift: float = 0.85) -> BandNoise:
    """Section 5: b_t = 9 (1 - alpha_bar), moved by d_t = 0.85 b_t alpha_bar between context and reservoir."""
    b = scale * (1 - alpha_bar)
    d = shift * b * alpha_bar
    if profile == "preserve":
        return BandNoise(context=b - d, target=b, reservoir=b + d)
    if profile == "destroy":
        return BandNoise(context=b + d, target=b, reservoir=b - d)
    raise ValueError(f"Unknown profile: {profile}")


def min_innovation_variance(alpha_bar: torch.Tensor, variance: torch.Tensor) -> float:
    """Smallest per-step noise variance; the schedule is a valid Markov chain only if this is >= 0 (A.6)."""
    decay = alpha_bar[1:] / alpha_bar[:-1]
    return (variance[1:] - decay * variance[:-1]).min().item()
