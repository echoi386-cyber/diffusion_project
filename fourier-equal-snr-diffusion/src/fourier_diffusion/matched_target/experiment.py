"""Train target-band denoisers and measure the matched-target effect."""

import math

import torch
import torch.nn as nn

from .schedules import cosine_alpha_bar, synthetic_noise
from .synthetic import SyntheticBands
from .theory import context_only_advantage, evaluation_window

CONDITIONS = ("structured", "scrambled")
PROFILES = ("preserve", "destroy")


class BandDenoiser(nn.Module):
    """Predict the clean target from noisy context, target and reservoir coefficients.

    Other modes hold only independent noise in this data, so they are left out.
    """

    def __init__(self, bands: SyntheticBands, width: int = 384):
        super().__init__()
        n_in = bands.n_context + bands.n_target + bands.n_reservoir
        self.inp = nn.Linear(n_in + 2, width)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(2)
        )
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, bands.n_target))

    def forward(self, y: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        h = self.inp(torch.cat([y, torch.cos(math.pi * tau), torch.sin(math.pi * tau)], dim=1))
        for block in self.blocks:
            h = h + block(h)
        return self.out(h)


class MatchedTargetExperiment:
    def __init__(self, steps: int = 128):
        self.steps = steps
        self.bands = SyntheticBands()
        self.alpha_bar = cosine_alpha_bar(steps)
        self.noise = {p: synthetic_noise(self.alpha_bar, p) for p in PROFILES}
        self.advantage = context_only_advantage(self.alpha_bar, self.bands.context_variance)
        self.window = evaluation_window(self.advantage)

    def corrupt(self, clean, k: torch.Tensor, profile: str, eps: torch.Tensor) -> torch.Tensor:
        """Noisy bands at step k, scaled to unit variance per band so inputs are easy to learn from."""
        n, bands = self.noise[profile], self.bands
        ab = self.alpha_bar[k][:, None]
        signal = (bands.context_variance, bands.target_variance, bands.context_variance)
        out, start = [], 0
        for x, var, noise in zip(clean, signal, (n.context, n.target, n.reservoir)):
            v = noise[k][:, None]
            e = eps[:, start : start + x.shape[1]]
            out.append((ab.sqrt() * x + v.sqrt() * e) / (ab * var + v).sqrt())
            start += x.shape[1]
        return torch.cat(out, dim=1).float()

    def train(self, condition: str, profile: str, seed: int, iters: int, batch_size: int = 256, lr: float = 1e-3):
        torch.manual_seed(seed)
        model = BandDenoiser(self.bands)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
        scale = math.sqrt(self.bands.target_variance)
        for _ in range(iters):
            clean = self.bands.sample(batch_size, scrambled=condition == "scrambled")
            k = torch.randint(1, self.steps + 1, (batch_size,))
            y = self.corrupt(clean, k, profile, torch.randn(batch_size, sum(x.shape[1] for x in clean)))
            loss = (model(y, k[:, None].float() / self.steps) - clean[1] / scale).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        return model.eval()

    @torch.no_grad()
    def target_mse(self, model, condition: str, profile: str, steps, n: int = 4096, seed: int = 12345) -> list[float]:
        """Target MSE / target variance. The fixed seed pairs images and noise across profiles."""
        g = torch.Generator().manual_seed(seed)
        clean = self.bands.sample(n, scrambled=condition == "scrambled", generator=g)
        eps = torch.randn(n, sum(x.shape[1] for x in clean), generator=g)
        truth = clean[1] / math.sqrt(self.bands.target_variance)
        out = []
        for step in steps:
            k = torch.full((n,), int(step))
            pred = model(self.corrupt(clean, k, profile, eps), k[:, None].float() / self.steps)
            out.append((pred - truth).square().mean().item())
        return out
