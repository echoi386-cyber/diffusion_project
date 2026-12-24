"""Build models by the name stored in checkpoints, so training and export always agree."""

import torch

from .diffusers_unet import DiffusersUNet
from .unet import SimpleUNet


def get_model_name(dataset: str, init_from_hf: bool = False) -> str:
    if dataset == "cifar10":
        return "diffusers_unet_hf" if init_from_hf else "diffusers_unet"
    return "simple_unet"


def build_model(model_name: str, in_ch: int, sample_size: int, hf_repo_id: str = "") -> torch.nn.Module:
    if model_name == "diffusers_unet_hf":
        if not hf_repo_id:
            raise ValueError("model_name=diffusers_unet_hf needs a non-empty hf_repo_id")
        return DiffusersUNet(in_ch=in_ch, sample_size=sample_size, base_channels=128, repo_id=hf_repo_id)
    if model_name == "diffusers_unet":
        return DiffusersUNet(in_ch=in_ch, sample_size=sample_size, base_channels=128)
    if model_name == "simple_unet":
        return SimpleUNet(in_ch=in_ch, base=64, t_dim=128)
    raise ValueError(f"Unknown model_name: {model_name}")
