"""The Frechet distance has a closed form for diagonal covariances."""

import numpy as np
import pytest

from fourier_diffusion.utils.fid import calculate_frechet_distance


def test_frechet_matches_closed_form():
    mu1, mu2 = np.array([0.0, 1.0, 2.0]), np.array([1.0, 1.0, 0.0])
    var1, var2 = np.array([1.0, 4.0, 9.0]), np.array([4.0, 1.0, 16.0])
    expected = ((mu1 - mu2) ** 2).sum() + ((np.sqrt(var1) - np.sqrt(var2)) ** 2).sum()
    assert calculate_frechet_distance(mu1, np.diag(var1), mu2, np.diag(var2)) == pytest.approx(expected)


def test_frechet_of_identical_distributions_is_zero():
    cov = np.cov(np.random.default_rng(0).normal(size=(100, 5)), rowvar=False)
    assert calculate_frechet_distance(np.ones(5), cov, np.ones(5), cov) == pytest.approx(0, abs=1e-6)
