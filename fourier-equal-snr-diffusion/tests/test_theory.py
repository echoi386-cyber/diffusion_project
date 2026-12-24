"""Properties that should hold according to the method itself."""

import pytest
import torch
from reference_cases import CPU, make_images

from fourier_diffusion.diffusion.covariance import estimate_C_diag_rfft2, make_sigma_diag
from fourier_diffusion.diffusion.forward_process import (
    FourierDiffusionConfig,
    FourierForwardProcess,
    sample_valid_rfft2_noise,
)
from fourier_diffusion.diffusion.schedules import snr_from_alpha_bar
from fourier_diffusion.utils.fft import irfft2, rfft2, rfft2_onesided_weights


@pytest.fixture(scope="module")
def C_diag():
    return estimate_C_diag_rfft2([make_images(64)], CPU)


def snr(schedule, C_diag, **kw):
    fwd = FourierForwardProcess(FourierDiffusionConfig(schedule=schedule, **kw), C_diag, CPU)
    return snr_from_alpha_bar(fwd.alpha_bar.double(), C_diag.double(), fwd.Sigma_diag.double())


@pytest.mark.parametrize("size", [15, 16])
def test_fft_roundtrip_and_parseval(size):
    x = torch.randn(2, 3, size, size)
    y = rfft2(x)
    assert torch.allclose(irfft2(y, size, size), x, atol=1e-5)
    energy = (y.abs().square() * rfft2_onesided_weights(size, size)).sum()
    assert energy.item() == pytest.approx(x.square().sum().item(), rel=1e-4)


def test_fourier_noise_has_unit_variance():
    torch.manual_seed(0)
    noise = sample_valid_rfft2_noise(4000, 1, 8, 8, CPU)
    assert torch.allclose(noise.abs().square().mean(0), torch.ones(1, 8, 5), atol=0.12)


def test_equal_snr_is_equal_across_frequencies(C_diag):
    s = snr("equal_snr", C_diag)[500]
    assert s.max().item() == pytest.approx(s.min().item(), rel=1e-5)


def test_power_law_one_matches_calibrated_equal_snr(C_diag):
    a, b = snr("power_law", C_diag, lam=1.0)[1:900], snr("equal_snr", C_diag)[1:900]
    assert torch.allclose(a, b, rtol=1e-2)


def test_power_law_zero_is_white_noise(C_diag):
    assert torch.allclose(make_sigma_diag("power_law", C_diag, lam=0.0), torch.ones_like(C_diag), atol=1e-5)


@pytest.mark.parametrize("lam", [0.5, 1.0, 2.0])
def test_power_law_keeps_total_noise_power(C_diag, lam):
    w = rfft2_onesided_weights(16, 16)
    sigma = make_sigma_diag("power_law", C_diag, lam=lam)
    assert (sigma * w).sum().item() == pytest.approx(w.sum().item() * 3, rel=1e-4)
