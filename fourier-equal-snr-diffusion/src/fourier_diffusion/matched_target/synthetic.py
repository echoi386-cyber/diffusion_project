"""Synthetic data whose target is predictable from context although their covariance is exactly zero."""

import math

import torch

SIZE = 32
BAND_POWER = float(SIZE**2)  # total variance of each non-empty band


def dct_matrix(n: int) -> torch.Tensor:
    """Orthonormal DCT-II; row k is the k-th basis vector."""
    k, x = torch.arange(n, dtype=torch.float64)[:, None], torch.arange(n, dtype=torch.float64)[None]
    m = torch.cos(math.pi * (2 * x + 1) * k / (2 * n)) * math.sqrt(2 / n)
    m[0] /= math.sqrt(2)
    return m


class SyntheticBands:
    """24 context, 56 target and 24 reservoir DCT modes; all other clean coefficients are zero.

    The paper fixes the band sizes but not which modes they hold. Here modes are
    ordered by radial frequency: context takes the lowest non-DC modes, target
    the next ones, and reservoir the highest.
    """

    def __init__(self, n_context: int = 24, n_target: int = 56):
        self.n_context, self.n_target, self.n_reservoir = n_context, n_target, n_context
        ky, kx = torch.meshgrid(torch.arange(SIZE), torch.arange(SIZE), indexing="ij")
        order = torch.argsort((ky**2 + kx**2).flatten(), stable=True)[1:]  # skip DC
        self.context = order[:n_context]
        self.target = order[n_context : n_context + n_target]
        self.reservoir = order[-n_context:]
        self.context_variance = BAND_POWER / n_context
        self.target_variance = BAND_POWER / n_target  # mean per coefficient

        d = dct_matrix(SIZE)
        basis = torch.einsum("ay,bx->abyx", d, d).reshape(SIZE**2, SIZE**2)
        phi_c, phi_t = basis[self.context], basis[self.target]
        # T_j = c^T A_j c - E[c^T A_j c]: the squared context image projected on target mode j
        A = torch.einsum("jp,kp,lp->jkl", phi_t, phi_c, phi_c)
        raw_total_variance = 2 * self.context_variance**2 * A.square().sum()
        self.A = (A * torch.sqrt(BAND_POWER / raw_total_variance)).float()
        self.offset = self.context_variance * torch.einsum("jkk->j", self.A)

    def target_from_context(self, c: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bk,jkl,bl->bj", c, self.A, c) - self.offset

    def sample(self, n: int, scrambled: bool = False, generator: torch.Generator | None = None):
        """Return clean (context, target, reservoir). Scrambling pairs each target with an unrelated context."""
        std = math.sqrt(self.context_variance)
        c = torch.randn(n, self.n_context, generator=generator) * std
        source = torch.randn(n, self.n_context, generator=generator) * std if scrambled else c
        r = torch.randn(n, self.n_reservoir, generator=generator) * std
        return c, self.target_from_context(source), r
