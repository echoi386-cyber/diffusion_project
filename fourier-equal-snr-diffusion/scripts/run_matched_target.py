#!/usr/bin/env python3
"""Matched-target synthetic experiment: does cleaner context make an unchanged target easier to denoise?"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import torch

from fourier_diffusion.matched_target.experiment import CONDITIONS, PROFILES, MatchedTargetExperiment


def run_one(job):
    condition, profile, seed, iters, steps = job
    torch.set_num_threads(1)
    exp = MatchedTargetExperiment()
    model = exp.train(condition, profile, seed, iters)
    return exp.target_mse(model, condition, profile, steps)


def save_plot(tau, effects, theory, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4))
    for condition in CONDITIONS:
        plt.plot(tau, effects[condition], marker="o", label=condition)
    plt.plot(tau, theory, "--", color="gray", label="context-only theory")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.xlabel("diffusion time")
    plt.ylabel("normalized target MSE: destroy - preserve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--iters", type=int, default=20000)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--outdir", type=Path, default=Path("outputs/matched_target"))
    args = p.parse_args()

    exp = MatchedTargetExperiment()
    steps = [round(t * exp.steps) for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
    in_window = [i for i, k in enumerate(steps) if k in exp.window.tolist()]
    keys = list(product(CONDITIONS, PROFILES, range(args.seeds)))
    with ProcessPoolExecutor(args.workers) as pool:
        mse = dict(zip(keys, pool.map(run_one, [(*key, args.iters, steps) for key in keys])))

    effects, window_mean = {}, {}
    for c in CONDITIONS:
        per_seed = torch.tensor(
            [[d - q for d, q in zip(mse[c, "destroy", s], mse[c, "preserve", s])] for s in range(args.seeds)]
        )
        effects[c] = per_seed.mean(0).tolist()
        window_mean[c] = per_seed[:, in_window].mean(1).tolist()
    did = [a - b for a, b in zip(window_mean["structured"], window_mean["scrambled"])]

    tau = [k / exp.steps for k in steps]
    args.outdir.mkdir(parents=True, exist_ok=True)
    result = {"tau": tau, "effect": effects, "window_mean_per_seed": window_mean, "did_per_seed": did,
              "theory": exp.advantage[steps].tolist(), "iters": args.iters}
    (args.outdir / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    save_plot(tau, effects, result["theory"], args.outdir / "effect.png")

    mean = {c: sum(v) / len(v) for c, v in window_mean.items()}
    print(f"profile effect  structured {mean['structured']:.5f}  scrambled {mean['scrambled']:.5f}")
    print(f"difference-in-differences {sum(did) / len(did):.5f}  per seed {[round(d, 5) for d in did]}")
    print(f"removed by scrambling {100 * (1 - mean['scrambled'] / mean['structured']):.1f}%")
    print("saved", args.outdir)


if __name__ == "__main__":
    main()
