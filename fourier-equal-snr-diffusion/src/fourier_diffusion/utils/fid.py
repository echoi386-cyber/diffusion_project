#!/usr/bin/env python3
"""
Calculates the Frechet Inception Distance (FID) to evaluate GANs / diffusion samples.

The FID metric calculates the distance between two distributions of images.
Typically, we have summary statistics (mean & covariance matrix) of one
distribution, while the 2nd distribution is given by generated samples.

When run as a stand-alone program, it compares the distribution of
images stored as PNG/JPEG/etc. at a specified location with another
directory of images or with a distribution given by summary statistics
stored in an .npz archive.

Code adapted from https://github.com/bioinf-jku/TTUR to use PyTorch
instead of TensorFlow.
"""

import glob
import os
import pathlib
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser

import numpy as np
import torch
import torchvision.transforms as TF
from PIL import Image
from pytorch_fid.inception import InceptionV3
from scipy import linalg
from torch.nn.functional import adaptive_avg_pool2d
from tqdm import tqdm

IMAGE_EXTENSIONS = {"bmp", "jpg", "jpeg", "pgm", "png", "ppm", "tif", "tiff", "webp"}


class ImagePathDataset(torch.utils.data.Dataset):
    def __init__(self, files, transforms=None):
        self.files = files
        self.transforms = transforms

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        path = self.files[i]
        img = Image.open(path).convert("RGB")
        if self.transforms is not None:
            img = self.transforms(img)
        return img


def get_activations(files, model, batch_size=50, dims=2048, device="cpu", num_workers=1):
    """
    Calculates the activations of the pool_3 layer for all images.

    Params:
    -- files       : List of image file paths
    -- model       : Inception model
    -- batch_size  : Batch size
    -- dims        : Dimensionality of features returned by Inception
    -- device      : Device to run calculations
    -- num_workers : Number of parallel dataloader workers

    Returns:
    -- A numpy array of shape (num_images, dims) containing activations.
    """
    model.eval()

    if len(files) == 0:
        raise RuntimeError("No image files found for FID computation.")

    if batch_size > len(files):
        print("Warning: batch size is bigger than the data size. Setting batch size to data size.")
        batch_size = len(files)

    dataset = ImagePathDataset(
        files,
        transforms=TF.Compose(
            [
                TF.ToTensor(),
            ]
        ),
    )

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=(str(device).startswith("cuda")),
        persistent_workers=(num_workers > 0),
    )

    pred_arr = np.empty((len(files), dims), dtype=np.float64)
    start_idx = 0

    for batch in tqdm(dataloader):
        batch = batch.to(device, non_blocking=True)

        with torch.no_grad():
            pred = model(batch)[0]

        if pred.size(2) != 1 or pred.size(3) != 1:
            pred = adaptive_avg_pool2d(pred, output_size=(1, 1))

        pred = pred.squeeze(3).squeeze(2).cpu().numpy()
        pred_arr[start_idx : start_idx + pred.shape[0]] = pred
        start_idx += pred.shape[0]

    return pred_arr


def calculate_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Numpy implementation of the Fréchet Distance.

    The Fréchet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is

        d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2))
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)

    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    if mu1.shape != mu2.shape:
        raise ValueError("Training and test mean vectors have different lengths")
    if sigma1.shape != sigma2.shape:
        raise ValueError("Training and test covariances have different dimensions")

    diff = mu1 - mu2

    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        print(f"FID calculation produced singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real

    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def calculate_activation_statistics(files, model, batch_size=50, dims=2048, device="cpu", num_workers=1):
    """
    Calculates the statistics used by FID.

    Returns:
    -- mu    : Mean of Inception activations
    -- sigma : Covariance of Inception activations
    """
    act = get_activations(files, model, batch_size, dims, device, num_workers)
    mu = np.mean(act, axis=0)
    sigma = np.cov(act, rowvar=False)
    return mu, sigma


def compute_statistics_of_path(path, model, batch_size, dims, num, device, num_workers=1):
    if path.endswith(".npz"):
        with np.load(path) as f:
            m, s = f["mu"][:], f["sigma"][:]
    else:
        path = pathlib.Path(path)
        files = sorted(
            file
            for ext in IMAGE_EXTENSIONS
            for file in glob.glob(os.path.join(path, f"**/*.{ext}"), recursive=True)
        )
        files = files[:num]
        if len(files) == 0:
            raise RuntimeError(f"No valid image files found in: {path}")
        m, s = calculate_activation_statistics(files, model, batch_size, dims, device, num_workers)

    return m, s


def calculate_fid_given_paths(paths, batch_size, device, dims, num, num_workers=1):
    """
    Calculates FID between two paths.
    """
    for p in paths:
        if not os.path.exists(p):
            raise RuntimeError(f"Invalid path: {p}")

    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    m1, s1 = compute_statistics_of_path(paths[0], model, batch_size, dims, num, device, num_workers)
    m2, s2 = compute_statistics_of_path(paths[1], model, batch_size, dims, num, device, num_workers)

    return calculate_frechet_distance(m1, s1, m2, s2)


def save_fid_stats(paths, batch_size, device, dims, num, num_workers=1):
    """
    Saves FID statistics for a directory of images.
    paths[0] = input image directory
    paths[1] = output .npz file
    """
    if not os.path.exists(paths[0]):
        raise RuntimeError(f"Invalid path: {paths[0]}")

    if os.path.exists(paths[1]):
        raise RuntimeError(f"Existing output file: {paths[1]}")

    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)

    print(f"Saving statistics for {paths[0]}")
    m1, s1 = compute_statistics_of_path(paths[0], model, batch_size, dims, num, device, num_workers)
    np.savez_compressed(paths[1], mu=m1, sigma=s1)


def parse_args():
    parser = ArgumentParser(formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size to use",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        help="Number of processes to use for data loading. Defaults to min(8, num_cpus).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use, e.g. cuda, cuda:0, or cpu",
    )
    parser.add_argument(
        "--dims",
        type=int,
        default=2048,
        choices=list(InceptionV3.BLOCK_INDEX_BY_DIM),
        help="Dimensionality of Inception features to use. Default uses pool3 features.",
    )
    parser.add_argument(
        "--num",
        type=int,
        default=50000,
        help="Maximum number of images to evaluate",
    )
    parser.add_argument(
        "--save-stats",
        action="store_true",
        help=(
            "Generate an npz archive from a directory of samples. "
            "The first path is used as input and the second as output."
        ),
    )
    parser.add_argument(
        "path",
        type=str,
        nargs=2,
        help="Paths to the generated images or to .npz statistic files",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    if args.num_workers is None:
        try:
            num_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            num_cpus = os.cpu_count()
        num_workers = min(num_cpus, 8) if num_cpus is not None else 0
    else:
        num_workers = args.num_workers

    print("num_workers:", num_workers)

    if args.save_stats:
        save_fid_stats(args.path, args.batch_size, device, args.dims, args.num, num_workers)
        return

    print("path:", args.path)
    fid_value = calculate_fid_given_paths(
        args.path,
        args.batch_size,
        device,
        args.dims,
        args.num,
        num_workers,
    )
    print(fid_value)


if __name__ == "__main__":
    main()
