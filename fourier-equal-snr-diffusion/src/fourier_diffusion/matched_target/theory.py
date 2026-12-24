"""Closed-form context-only predictions (Proposition 2)."""

import torch

from .schedules import synthetic_noise


def clean_noisy_correlation(alpha_bar: torch.Tensor, noise: torch.Tensor, signal_variance: float) -> torch.Tensor:
    signal = alpha_bar * signal_variance
    return torch.sqrt(signal / (signal + noise))


def explained_variance(rho: torch.Tensor, degree: int = 2) -> torch.Tensor:
    """Share of a degree-m Hermite target explained by context at clean-noisy correlation rho."""
    return rho ** (2 * degree)


def context_only_advantage(alpha_bar: torch.Tensor, context_variance: float) -> torch.Tensor:
    """h(k) = rho_P^4 - rho_D^4: normalized MSE that PRESERVE saves over DESTROY."""
    rho = {
        p: clean_noisy_correlation(alpha_bar, synthetic_noise(alpha_bar, p).context, context_variance)
        for p in ("preserve", "destroy")
    }
    return explained_variance(rho["preserve"]) - explained_variance(rho["destroy"])


def evaluation_window(advantage: torch.Tensor) -> torch.Tensor:
    """Steps where the predicted advantage is at least half its maximum. Uses no measured errors."""
    return torch.nonzero(advantage >= advantage.max() / 2).flatten()
