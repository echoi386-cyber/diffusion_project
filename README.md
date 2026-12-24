# Fourier Equal-SNR Diffusion

Diffusion models whose forward noise has a different variance at each spatial
frequency. The model predicts the clean image `x0`; `C_i` is the variance of
the training data at frequency `i`, and `Sigma_i` is the noise variance there.

| `--schedule`  | Noise variance                                              |
|---------------|-------------------------------------------------------------|
| `ddpm`        | `Sigma_i = 1` (white noise, standard baseline)              |
| `equal_snr`   | `Sigma_i = C_i` (same SNR at every frequency)               |
| `flipped_snr` | `Sigma_i = C_i / C_flip(i)` (radially reversed SNR)         |
| `power_law`   | `Sigma_i ∝ C_i^lam`, scaled to the total power of `ddpm`    |

`power_law` with `--lam 0` is white noise; `--lam 1` has the same SNR as `equal_snr`.

## Setup

```bash
cd fourier-equal-snr-diffusion
pip install -e .
```

Run everything below from `fourier-equal-snr-diffusion/`. Datasets download to `./data`.

## Usage

Train:

```bash
python scripts/train.py --dataset cifar10 --schedule power_law --lam 1.0 --outdir outputs/lam1
```

Continue a run with `--resume CKPT`; start a new run from existing weights with `--init_from_ckpt CKPT`.

Train several values of lambda on one GPU, one after another:

```bash
python scripts/run_cifar_lambda_sweep.py --gpu 0 --lams 0,0.5,1.0,1.5
```

Generate samples (pass `--seed` to make them reproducible):

```bash
python scripts/export_samples.py --ckpt CKPT --outdir samples/lam1 --num 50000 --seed 0
```

Evaluate against the CIFAR-10 test set:

```bash
python scripts/create_cifar10_test_png.py
python src/fourier_diffusion/utils/fid.py data/cifar10_test_png samples/lam1
python scripts/eval_transformed_metrics.py --real_dir data/cifar10_test_png --gen_dir samples/lam1
```

## Matched-target experiment

A reimplementation of the synthetic experiment in *Denoising Is Relational:
Forward Noise Controls Access to Predictive Context* (E. Choi, unpublished
manuscript, 2026), written from the manuscript's description.

Two schedules give a target band the same noise and inject the same total noise.
PRESERVE keeps a predictive context band cleaner; DESTROY makes it noisier. The
target is a quadratic function of the context, so their covariance is zero.

```bash
python scripts/run_matched_target.py --iters 1500 --seeds 3
```

| Extra target MSE under DESTROY     | Real pairs | Scrambled pairs |
|------------------------------------|-----------:|----------------:|
| Manuscript (3 seeds)               |     0.0266 |          0.0006 |
| This code, command above (3 seeds) |     0.0380 |         -0.0000 |

The magnitudes are not directly comparable. This version uses a small MLP on the
DCT coefficients, 1,500 training steps, its own choice of modes for each band,
MSE divided by target variance, and a coarser grid of evaluation times. The
CIFAR-10 experiments are not included.

## Layout

```
scripts/                   command-line entry points
src/fourier_diffusion/
  data/                    MNIST and CIFAR-10 loaders
  diffusion/               schedules, noise covariance, forward process, loss, DDIM sampler
  matched_target/          schedules, theory, data and training for the experiment above
  models/                  U-Nets, and factory.py which builds them by name
  utils/                   FFT helpers, EMA, FID, plots, seeding
tests/                     see below
```

## Tests

```bash
pip install pytest
python -m pytest
```

- `test_reference.py`: results still match numbers recorded before the code was cleaned up
- `test_theory.py`: the schedules have the properties in the table above
- `test_matched_target.py`: the synthetic construction has the properties claimed in the manuscript
- `test_scripts.py`: train, resume and export run end to end on synthetic images
- `test_fid.py`: the Fréchet distance matches its closed form

## Acknowledgements

The code cleanup, tests, matched-target reimplementation and project website were
developed with assistance from a generative model.
