#!/usr/bin/env python3
import argparse
import copy
import json
import os
from datetime import datetime

import torch

from fourier_diffusion.data.cifar10 import get_cifar10
from fourier_diffusion.data.mnist import get_grayscale_mnist
from fourier_diffusion.diffusion.covariance import estimate_C_diag_rfft2
from fourier_diffusion.diffusion.forward_process import FourierDiffusionConfig, FourierForwardProcess
from fourier_diffusion.diffusion.losses import loss_x0_fourier_weighted
from fourier_diffusion.diffusion.sampling import ddim_sample
from fourier_diffusion.models.factory import build_model, get_model_name
from fourier_diffusion.utils.ema import EMA
from fourier_diffusion.utils.seed import get_device, seed_all
from fourier_diffusion.utils.visualize import save_image_grid, save_loglog_spectrum_plot


def load_model_weights_only_from_ckpt(model: torch.nn.Module, ckpt_path: str, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device)

    if "ema_state" in ckpt and isinstance(ckpt["ema_state"], dict) and "shadow" in ckpt["ema_state"]:
        src = ckpt["ema_state"]["shadow"]
        print(f"loaded EMA weights only from checkpoint: {ckpt_path}")
    else:
        src = ckpt["model_state"]
        print(f"loaded raw model weights only from checkpoint: {ckpt_path}")

    model_sd = model.state_dict()
    copied = 0
    for k in model_sd:
        if k in src and src[k].shape == model_sd[k].shape:
            model_sd[k] = src[k].to(device=device, dtype=model_sd[k].dtype)
            copied += 1

    model.load_state_dict(model_sd, strict=False)
    print(f"copied {copied} tensors from checkpoint into model")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["mnist", "cifar10"], required=True)
    p.add_argument("--schedule", choices=["ddpm", "equal_snr", "flipped_snr", "power_law"], required=True)
    p.add_argument("--iters", type=int, default=800000)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--lam", type=float, default=0.0)
    p.add_argument("--calibration", choices=["fixed_trace"], default="fixed_trace")

    p.add_argument("--init_from_hf", action="store_true")
    p.add_argument("--hf_repo_id", type=str, default="google/ddpm-cifar10-32")

    p.add_argument("--n_C_batches", type=int, default=200)
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--sample_every", type=int, default=5000)
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--steps_ddim", type=int, default=200)
    p.add_argument("--num_workers", type=int, default=4)

    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--ema_warmup", type=int, default=2000)
    p.add_argument("--c_floor_rel", type=float, default=1e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--no_calibrate_alpha_bar", action="store_true")

    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--outdir", type=str, default="outputs")
    p.add_argument("--resume", type=str, default="")
    p.add_argument(
        "--init_from_ckpt",
        type=str,
        default="",
        help="Load model weights only from a local checkpoint. Prefer EMA weights if available. "
        "Does not load optimizer, scaler, or step.",
    )
    p.add_argument("--no_amp", action="store_true")
    args = p.parse_args()
    if args.resume and args.init_from_ckpt:
        raise ValueError("Use either --resume or --init_from_ckpt, not both.")
    return args


def main() -> None:
    args = parse_args()
    device = get_device()
    seed_all(args.seed)

    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    use_amp = (device.type == "cuda" and not args.no_amp)

    ckpt_dir = os.path.join(args.outdir, "checkpoints")
    plot_dir = os.path.join(args.outdir, "plots")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(plot_dir, exist_ok=True)

    if args.dataset == "mnist":
        _, dl = get_grayscale_mnist(args.batch_size, root="./data", num_workers=args.num_workers)
        in_ch, H, W = 1, 28, 28
    else:
        _, dl = get_cifar10(args.batch_size, root="./data", num_workers=args.num_workers)
        in_ch, H, W = 3, 32, 32

    run_name = f"{args.dataset}_{args.schedule}"
    lam_run_name = f"{run_name}_lam{args.lam}" if args.schedule == "power_law" else run_name
    model_name = get_model_name(args.dataset, args.init_from_hf)

    C_diag = None
    if args.schedule != "ddpm":
        C_diag = estimate_C_diag_rfft2(dl, device=device, n_batches=args.n_C_batches)

    fwd = FourierForwardProcess(
        FourierDiffusionConfig(
            T=args.T,
            schedule=args.schedule,
            lam=args.lam,
            calibration=args.calibration,
            calibrate_alpha_bar=(not args.no_calibrate_alpha_bar),
        ),
        C_diag=C_diag,
        device=device,
    )

    model = build_model(model_name, in_ch, H, args.hf_repo_id).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = EMA(model, decay=args.ema_decay, warmup_steps=args.ema_warmup, device=device)

    losses = []
    loader_iter = iter(dl)
    last_x0 = None
    start_step = 1

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"], strict=True)
        opt.load_state_dict(ckpt["opt_state"])

        if "scaler_state" in ckpt and ckpt["scaler_state"] is not None:
            scaler.load_state_dict(ckpt["scaler_state"])

        if "ema_state" in ckpt and ckpt["ema_state"] is not None:
            ema.load_state_dict(ckpt["ema_state"])
        losses = ckpt.get("losses", [])
        start_step = int(ckpt["step"]) + 1
        print(f"resumed full training state from {args.resume} at step {start_step}")

    elif args.init_from_ckpt:
        load_model_weights_only_from_ckpt(model, args.init_from_ckpt, device)
        ema = EMA(model, decay=args.ema_decay, warmup_steps=args.ema_warmup, device=device)
        print(f"initialized model from checkpoint weights only: {args.init_from_ckpt}")

    elif args.init_from_hf:
        print(f"initialized model from HF repo: {args.hf_repo_id}")

    else:
        print("training from random initialization")

    def build_ema_model() -> torch.nn.Module:
        ema_model = copy.deepcopy(model).to(device)
        ema.apply_to(ema_model)
        ema_model.eval()
        return ema_model

    def save_ckpt(path: str, step: int) -> None:
        torch.save(
            {
                "step": step,
                "dataset": args.dataset,
                "schedule": args.schedule,
                "model_name": model_name,
                "hf_repo_id": args.hf_repo_id if args.init_from_hf else "",
                "lam": args.lam,
                "calibration": args.calibration,
                "calibrate_alpha_bar": (not args.no_calibrate_alpha_bar),
                "seed": args.seed,
                "T": args.T,
                "in_ch": in_ch,
                "H": H,
                "W": W,
                "model_state": model.state_dict(),
                "ema_state": ema.state_dict(),
                "opt_state": opt.state_dict(),
                "scaler_state": scaler.state_dict(),
                "C_diag": C_diag.detach().cpu() if C_diag is not None else None,
                "losses": losses,
                "args": vars(args),
            },
            path,
        )

    def save_samples(grid_name: str, spectrum_name: str, title_suffix: str = "") -> None:
        """Sample from the EMA model; save an image grid and a spectrum comparison with the last batch."""
        samp = ddim_sample(build_ema_model(), fwd, (64, in_ch, H, W), steps=args.steps_ddim).clamp(-1, 1)
        save_image_grid(samp, os.path.join(plot_dir, grid_name), nrow=8)
        if last_x0 is not None:
            save_loglog_spectrum_plot(
                last_x0[:64],
                samp,
                os.path.join(plot_dir, spectrum_name),
                title=f"{args.dataset} {args.schedule} log-log radial spectrum{title_suffix}",
            )

    print(f"device={device} dataset={args.dataset} schedule={args.schedule} model={model_name} amp={use_amp}")

    model.train()

    for step in range(start_step, args.iters + 1):
        try:
            x0, _ = next(loader_iter)
        except StopIteration:
            loader_iter = iter(dl)
            x0, _ = next(loader_iter)

        x0 = x0.to(device, non_blocking=True).float()
        last_x0 = x0

        t = fwd.sample_t(x0.shape[0])

        opt.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", enabled=use_amp):
            loss, _ = loss_x0_fourier_weighted(
                model=model,
                fwd=fwd,
                x0=x0,
                t=t,
                c_floor_rel=args.c_floor_rel,
            )

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()

        ema.update(model, step=step)

        if step % args.log_every == 0:
            losses.append(float(loss.detach().cpu()))
            print(f"[{args.dataset} {args.schedule}] step {step}/{args.iters} loss {loss.item():.6f}")

        if step % args.save_every == 0:
            save_ckpt(os.path.join(ckpt_dir, f"{lam_run_name}_step{step}.pt"), step)

        if step % args.sample_every == 0:
            save_samples(
                f"{run_name}_samples_step{step}.png",
                f"{lam_run_name}_spectrum_step{step}.png",
                title_suffix=f" @ step {step}",
            )

    final_tag = f"{lam_run_name}_seed{args.seed}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    ckpt_path = os.path.join(ckpt_dir, f"{final_tag}.pt")
    save_ckpt(ckpt_path, args.iters)
    save_samples(f"{final_tag}_samples.png", f"{final_tag}_spectrum_loglog.png")

    with open(os.path.join(plot_dir, f"{final_tag}_run.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    print("saved checkpoint:", ckpt_path)


if __name__ == "__main__":
    main()
