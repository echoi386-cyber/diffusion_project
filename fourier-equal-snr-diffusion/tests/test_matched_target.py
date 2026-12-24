"""Check the matched-target construction against the claims in the manuscript."""

import pytest
import torch

from fourier_diffusion.matched_target.experiment import MatchedTargetExperiment
from fourier_diffusion.matched_target.schedules import min_innovation_variance
from fourier_diffusion.matched_target.synthetic import BAND_POWER, SIZE, dct_matrix


@pytest.fixture(scope="module")
def exp():
    return MatchedTargetExperiment()


@pytest.fixture(scope="module")
def sample(exp):
    return exp.bands.sample(100_000, generator=torch.Generator().manual_seed(0))


def test_dct_is_orthonormal():
    d = dct_matrix(SIZE)
    assert torch.allclose(d @ d.T, torch.eye(SIZE, dtype=d.dtype), atol=1e-12)


def test_bands_are_disjoint(exp):
    b = exp.bands
    assert len(set(torch.cat([b.context, b.target, b.reservoir]).tolist())) == 24 + 56 + 24


def test_only_context_and_reservoir_noise_differ(exp):
    p, d = exp.noise["preserve"], exp.noise["destroy"]
    assert torch.equal(p.target, d.target)
    assert torch.allclose(p.context + p.reservoir, d.context + d.reservoir)  # equal band sizes: same trace
    assert (p.context <= d.context).all() and (p.reservoir >= d.reservoir).all()
    assert torch.allclose(p.context[[0, -1]], d.context[[0, -1]])


def test_schedules_are_valid_markov_chains(exp):
    for noise in exp.noise.values():
        for variance in (noise.context, noise.target, noise.reservoir):
            assert min_innovation_variance(exp.alpha_bar, variance) >= 0


def test_theory_curve_matches_figure_2(exp):
    assert exp.advantage.max().item() == pytest.approx(0.204, abs=0.002)
    assert exp.window[0].item() / 128 == pytest.approx(0.26, abs=0.01)
    assert exp.window[-1].item() / 128 == pytest.approx(0.69, abs=0.01)


def test_target_has_zero_covariance_with_context_but_the_right_power(sample):
    c, t, _ = sample
    corr = (c.T @ t) / len(c) / (c.std(0)[:, None] * t.std(0)[None])
    assert corr.abs().max() < 0.025
    assert t.var(0).sum().item() == pytest.approx(BAND_POWER, rel=0.03)
    assert t.mean(0).abs().max() < 0.1


@pytest.mark.parametrize("rho", [0.5, 0.8])
def test_proposition_2_mmse(exp, sample, rho):
    c, t, _ = sample
    std = exp.bands.context_variance**0.5
    noisy = rho * c + (1 - rho**2) ** 0.5 * std * torch.randn(c.shape, generator=torch.Generator().manual_seed(1))
    best = rho**2 * exp.bands.target_from_context(noisy)
    assert ((t - best).square().sum(1).mean() / BAND_POWER).item() == pytest.approx(1 - rho**4, abs=0.02)


def test_scrambling_removes_the_dependence_but_keeps_target_power(exp):
    c, t, _ = exp.bands.sample(50_000, scrambled=True, generator=torch.Generator().manual_seed(0))
    predicted = exp.bands.target_from_context(c)
    assert abs((predicted * t).sum(1).mean().item()) / BAND_POWER < 0.02
    assert t.var(0).sum().item() == pytest.approx(BAND_POWER, rel=0.03)
