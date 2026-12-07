# Coherence Through Cooperation: Multi-Level Relational Learning for Industrial Anomaly Detection via Geometry-Aware Diffusion Inversion

<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-wanxuancai%2FDiCoAD-black?logo=github)](https://github.com/wanxuancai/DiCoAD)
[![Python](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.5.1-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg)]()

</div>

## Overview

**DiCoAD** detects industrial defects without reconstruction. A frozen EfficientNet-b4 extracts multi-scale features from a query image, a Diffusion Transformer (DiT) deterministically inverts them into latent variables via DDIM, and three cooperative modules — **CCG**, **SCCS**, and **CTA** — transform the latent distribution into a high-quality anomaly score.

Unlike prior work that compares reconstructions against originals, DiCoAD exploits a simple statistical prior: for normal images, the inverted latents follow a standard Gaussian; for anomalous images, they deviate. The three cooperative modules sharpen this signal at every stage — training, channel scoring, and spatial aggregation — yielding leading detection and localization performance on MVTec AD and VisA.

> **Code.** The source code of our DiCoAD implementation is available at [https://github.com/wanxuancai/DiCoAD](https://github.com/wanxuancai/DiCoAD).

### Three Cooperative Modules

| Module | Stage | What it does |
|--------|-------|---------------|
| **CCG** *(Channel Cooperative Geometry)* | Training loss | Adds a correlation-preserving regulariser to the denoising objective: the denoised estimate must preserve the channel correlation structure of the clean feature map. Gates itself off at high noise levels via $\bar{\alpha}_t$. Zero inference cost. |
| **SCCS** *(Shapley-Calibrated Cooperative Channel Scoring)* | Channel scoring | Replaces isotropic L2 with exact Shapley-value channel contributions. Treats 272 backbone channels as players in a quadratic cooperative game calibrated by the Mahalanobis energy of category-specific normal statistics; the closed-form Shapley solution requires one matrix-vector multiplication — no Monte Carlo. |
| **CTA** *(Coherent Tail Aggregation)* | Spatial aggregation | Replaces max‑minus‑range with a chance-corrected, spatially-aware risk score. Top-K% highest-anomaly positions are rewarded for spatial contiguity (8-neighbourhood) and penalised for random scattering. Parameter‑free except for three interpretable hyperparameters. |

All three modules are independent boolean switches — you can ablate any combination.

## Architecture

```
Query image (3, 256, 256)
       │
       ▼
┌──────────────────────┐
│  EfficientNet‑b4      │  frozen, ImageNet pre‑trained
│  multi‑scale fusion   │  outputs f₀ = (272, 16, 16)
└──────────────────────┘
       │
       ▼  DDIM deterministic inversion (N steps, η = 0)
┌──────────────────────┐
│  DiT‑gigant           │  1,224 M params, depth = 16, width = 2048
│  (or UNet, 1,434 M)   │  trains on normal-only features via ε‑prediction
└──────────────────────┘
       │
       ▼  z_T = (272, 16, 16)   ──── NLL branch: −log p(z_T | 𝒩(0, I))
       │
       ▼
┌──────────────────────┐
│  SCCS channel scoring │  φ_c = x_c · (P x)_c   →   positive-only aggregation
└──────────────────────┘
       │
       ▼  anomaly map (16, 16)
       │
       ▼
┌──────────────────────┐
│  CTA aggregation      │  S = μ_global·γ + Δ_tail·(1 + λ·C_tail)
└──────────────────────┘
       │
       ▼
  S_final = α · S_spatial + S_NLL     →     anomaly score
```

### Key design choices

- **Reconstruction-free.** No image reconstruction, no pixel-wise comparison. The latent distribution itself carries the anomaly signal.
- **Training on normals only.** The DiT learns "what normal features look like under noise." Anomalous features fall outside the learned distribution.
- **EMA-smoothed inference.** An exponential moving average of the denoising weights is maintained during training for stable evaluation.
- **Class-conditioned DiT.** One model serves all categories of a dataset (15 for MVTec AD, 12 for VisA) via learned class embeddings.

## Quick Start

```bash
# 1. Clone and install
git clone https://github.com/wanxuancai/DiCoAD.git && cd DiCoAD
conda create -n dicoad python=3.12 -y
conda activate dicoad
pip install torch==2.5.1 torchvision==0.20.1 numpy==1.26.4
pip install timm==1.0.12 einops==0.8.0 pyyaml matplotlib scipy scikit-learn \
            scikit-image pandas pillow tqdm rich wandb python-dotenv

# 2. Detect anomalies on any image
python detect.py --path input/your_image.png --device auto --steps 4

# 3. Evaluate a pre-trained model on MVTec AD
python test.py        # edit CATEGORY and BASELINE_SAVE_DIR at the top first

# 4. Train from scratch (lightweight smoke test, ~5 min)
#    CONFIG is already config/mvtec_ad/default.yml; set EPOCHS = 5, BATCH = 1 in train.py
python train.py
```

## Installation

### Requirements

- Python 3.10–3.12 (3.12 recommended)
- PyTorch ≥ 2.0 (CUDA for NVIDIA; MPS for Apple Silicon)
- NVIDIA RTX 4090 48G (turbo/blower) recommended for DiT‑gigant training; Apple Silicon with ≥ 32 GB and CPU are also supported

### Conda (recommended)

```bash
conda create -n dicoad python=3.12 -y
conda activate dicoad
pip install torch==2.5.1 torchvision==0.20.1 numpy==1.26.4
pip install timm==1.0.12 einops==0.8.0 pyyaml matplotlib scipy scikit-learn \
            scikit-image pandas pillow tqdm rich wandb python-dotenv
```

Validated with Python 3.12.13, PyTorch 2.5.1, and torchvision 0.20.1. Device selection is automatic (`CUDA > MPS > CPU`) and can be overridden with `DEVICE = "cuda" / "mps" / "cpu"`.

### Datasets

Download the datasets and place them under `datasets/`:

```
datasets/
  mvtec_ad/         # MVTec AD (15 categories)
    bottle/train/good/  ...  bottle/test/  ...
    cable/  ...  zipper/
  visa/             # VisA (12 categories)
    candle/  ...  pipe_fryum/
    split_csv/1cls.csv    ← required for label parsing
  mpdd/             # MPDD (6 categories)
    bracket_black/  ...  tubes/
```

Experiments are reported on **MVTec AD** and **VisA**; the MPDD loader is included for completeness.

MVTec AD: [mvtec.com/company/research/datasets](https://www.mvtec.com/company/research/datasets/mvtec-ad)
VisA: [github.com/amazon-science/spot-diff](https://github.com/amazon-science/spot-diff)
MPDD: [Resource for industrial anomaly detection](https://github.com/abc-125/MPDD)

## Pre-trained Models

| Model | Dataset | Params | Path |
|-------|---------|--------|------|
| DiT‑gigant | MVTec AD (15‑class) | 1,224 M | `weights/dit_gigant_mvtecad/` |
| DiT‑gigant | VisA (12‑class) | 1,224 M | `weights/dit_gigant_visa/` |

Each directory contains `config.yaml` (architecture record) and `model.pth` (weights). The test script auto-detects DiT vs UNet from `config.yaml`. Checkpoints are not tracked in the Git repository; place the downloaded files under the paths above.

## Training

Edit the 13 TODO parameters at the top of `train.py`, then run:

```bash
python train.py
```

### Key training parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CONFIG` | `config/mvtec_ad/default.yml` | YAML config for optimiser, scheduler, logging (VisA users: `config/visa/all.yml`) |
| `DIFFUSION_NETWORK` | `dit` | `dit` (transformer) or `unet` (DDPM) |
| `SCALE` | `full` | DiT size: `micro` (5 M) → `full` (1,224 M) |
| `CATEGORY` | `all` | single class name, or `all` for joint 15‑class training |
| `EPOCHS` | `100` | total training epochs |
| `BATCH` | `16` | per‑device batch size |
| `OPTIMIZER` | `adamw` | `adamw` (recommended) or `sgd` (memory‑saving) |
| `AMP` | `False` | bf16 mixed‑precision (MPS) / fp16 (CUDA) |
| `DEVICE` | `auto` | `auto` (CUDA > MPS > CPU) or forced `cuda` / `mps` / `cpu` |

### Innovation switches

| Switch | Default | Effect |
|--------|---------|--------|
| `USE_CCG` | `True` | Channel Cooperative Geometry loss during training |
| `USE_SCCS` | `True` | Shapley-Calibrated Cooperative Channel Scoring at evaluation |
| `USE_CTA` | `True` | Coherent Tail Aggregation at evaluation |

Each innovation has its own hyperparameters (CCG weight, SCCS shrinkage, CTA tail ratio, coherence weight) exposed directly in the TODO block with recommended ablation ranges.

### Output structure

```
output/train/<timestamp>_<dataset>_<category>_ep<N>_dit_full/
  config.yaml              ← reproducible snapshot of all settings
  checkpoints/
    model_latest.pth        ← most recent weights
    model_ema_latest.pth    ← EMA-smoothed weights (use for inference)
    model_best.pth          ← highest mAD checkpoint
    checkpoint.pth          ← full resume state (model + optimiser + scheduler)
  curves/
    loss_curve.png          ← loss & LR dual-panel
    eval_metrics.png        ← 7‑metric evaluation panel
  evals/ep<N>/              ← per-evaluation-cycle outputs
    summary.json
    per_image/  (JSON + CSV)
    anomaly_maps/  (PNG)
    visualizations/  (side-by-side comparison pages)
  train.log                 ← full terminal log
```

### Resuming

```python
RESUME = "output/train/<your_run>/"
```

The checkpoint restores model weights, EMA weights, optimiser state, LR scheduler state, epoch counter, and all visualisation history.

## Evaluation

Edit the TODO parameters at the top of `test.py`, then run:

```bash
python test.py
```

### Key evaluation parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `DATASET` | `mvtecad` | dataset tag (informational — weights are selected by `BASELINE_SAVE_DIR` / `CCG_SAVE_DIR`) |
| `CATEGORY` | `all` | single class, comma‑separated list, or `all` |
| `EVAL_STEP` | `4` | DDIM inversion steps (4 = fast, 10 = precise) |
| `VIS` | `True` | generate side‑by‑side visual comparison pages |
| `USE_CCG` | `False` | selects which weight directory to load |
| `USE_SCCS` | `True` | Shapley-Calibrated Cooperative Channel Scoring at inference |
| `USE_CTA` | `True` | CTA aggregation at inference |
| `FUSION_ALPHA` | `1.0` | spatial vs NLL branch weight |
| `DEVICE` | `auto` | `auto` (CUDA > MPS > CPU) or forced `cuda` / `mps` / `cpu` |

The three innovation switches (`USE_SCCS`, `USE_CTA`) control inference behaviour. `USE_CCG` selects the weight directory (standard MSE vs CCG‑trained). `BASELINE_SAVE_DIR` must point to a directory containing `config.yaml` and a `.pth` checkpoint in the root or under `checkpoints/`.

### Metrics reported

At **image level**: AU‑ROC, AP, F1‑max.
At **pixel level**: AU‑ROC, AP, F1‑max, AU‑PRO.
Aggregate: **mAD** (mean of all seven).

All per-image scores are written to `per_image.json` and `per_image.csv`. Summary statistics are in `summary.json`.

## Inference on Arbitrary Images

```bash
python detect.py --path /path/to/image.png       # single image
python detect.py --path /path/to/folder/          # batch directory
python detect.py --cls bottle                     # specify MVTec AD class
python detect.py --device auto --steps 4          # auto: CUDA > MPS > CPU
```

Generates four‑column comparison pages (original | heatmap | overlay | jet) plus standalone anomaly maps in `output/detect/`.

## Configuration System

Training parameters live in two layers:

**YAML configs** (`config/<dataset>/*.yml`) define the skeleton — model architecture, data pipeline, optimiser, logging, and evaluation cadence.

**TODO parameters** (top of `train.py` / `test.py`) override or supplement the YAML — diffusion network, DiT scale, training epochs, batch size, and all innovation switches.

| YAML variant | Purpose |
|-------------|---------|
| `all.yml` | Full-dataset multi-class training (GPU reference) |
| `single.yml` | Single-category template |
| `default.yml` | Portable conservative baseline (works on Mac and NVIDIA GPUs) |

The effective configuration is written to `config.yaml` at the output root before training begins — every run is self-documenting.

### Innovation routing layer

`scripts/innovations/__init__.py` provides a central routing layer:

- `InnovationSettings.from_spec("shapley,cta")` — parse human‑readable innovation specs
- `score_latent_map()` — dispatches to SCCS or L2 scoring
- `aggregate_spatial_score()` — dispatches to CTA or max‑minus‑range aggregation
- `create_cta_aggregator()` — instantiates CTA with validated hyperparameters

All evaluation code goes through this layer; calling code never imports innovation modules directly.

## Project Structure

```
DiCoAD/
├── train.py                 ← training entry point (13 TODO params)
├── test.py                  ← evaluation entry point (9 TODO params)
├── detect.py                ← single/batch inference entry point
│
├── config/
│   ├── mvtec_ad/            default.yml / all.yml / single.yml
│   └── visa/                all.yml / single.yml
│
├── scripts/
│   ├── training.py           ← training loop (EMA, AMP, gradient accumulation)
│   ├── evaluation.py         ← inversion inference + metrics + visualisation
│   ├── check_hardware.py     ← pre‑flight hardware, dataset & weight validator
│   ├── utils.py              ← device selection, optimiser & scheduler factories
│   │
│   ├── innovations/          ← ★ the three cooperative modules
│   │   ├── __init__.py               routing layer & InnovationSettings
│   │   ├── innovation_01_... .py     CCG — Channel Cooperative Geometry loss
│   │   ├── innovation_02_... .py     SCCS — Shapley-Calibrated Cooperative Channel Scoring
│   │   └── innovation_03_... .py     CTA — Coherent Tail Aggregation
│   │
│   ├── models/               ← denoising networks
│   │   ├── denoiser.py               Denoiser wrapper (training loss + DDIM inversion)
│   │   ├── dit.py                    DiT — Diffusion Transformer
│   │   └── unet.py                   DDPM UNet (comparison architecture)
│   │
│   ├── diffusion/            ← diffusion kernels
│   │   ├── gaussian_diffusion.py     q_sample, training_losses, DDIM reverse sample
│   │   └── respace.py               1000‑step → N‑step DDIM spacing
│   │
│   ├── backbones/            ← feature extractors
│   │   └── __init__.py               BackboneWrapper — EfficientNet‑b4 multi‑scale fusion
│   │
│   ├── datasets/             ← data loaders
│   │   ├── mvtec_ad.py              MVTec AD (15 categories)
│   │   ├── visa.py                  VisA (12 categories, CSV‑based labels)
│   │   └── mpdd.py                  MPDD (6 categories)
│   │
│   └── adeval/               ← evaluation metrics (AUROC, AP, AU‑PRO, F1)
│
├── tests/
│   └── test_anomaly_scoring.py   ← 18 unit tests for CCG, SCCS, CTA, routing
│
├── weights/                  ← pre-trained checkpoints (not tracked in Git)
├── datasets/                 ← (user-provided) MVTec AD / VisA / MPDD
└── output/                   ← (generated) training runs, evaluations, detections
```

## Running the Tests

```bash
python -m unittest tests/test_anomaly_scoring.py -v
```

Covers: InnovationSettings spec parsing, CCG invariance properties & signal gating, SCCS Shapley efficiency & closed‑form exactness, CTA spatial coherence rewards & dimension guards, and end‑to‑end SCCS reference fitting.

## Hardware Notes

- **NVIDIA GPU (CUDA):** Recommended. An RTX 4090 48G (turbo/blower) runs DiT‑gigant + AdamW at ~20 GB; AMP uses float16 + GradScaler.
- **Apple Silicon (MPS):** Fully supported. Set `num_workers=0` (macOS spawn limitation). The 48 GB MacBook Pro runs DiT‑gigant + AdamW comfortably. float64 is unavailable on MPS — SCCS covariance inversion happens on CPU float64 and is moved back.
- **CPU:** Fallback for all platforms. Slow but stable — useful for `detect.py` one‑offs.

## Acknowledgements

We thank the authors of Denoising Diffusion Probabilistic Models (DDPM), Denoising Diffusion Implicit Models (DDIM), and Scalable Diffusion Models with Transformers (DiT) for their foundational work on diffusion models and transformer-based diffusion architectures.

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
