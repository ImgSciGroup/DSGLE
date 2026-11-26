# DSGLE

Optical/SAR cloud removal with structure-aware fusion, band-collaborative latent construction, and time-modulated latent evolution.

[中文说明](README_zh-CN.md) · [Architecture and compatibility](docs/architecture.md)

The model takes **13 cloudy optical bands + 2 SAR bands** and reconstructs **13 clear optical bands**. Its default latent dimension is 39 and it has **231,334 trainable parameters (0.2313 M)**. Model computations and checkpoint parameter names are preserved from the original experiment implementation.

## Project layout

```text
DSGLE/
├── train.py                    # Training command
├── test.py                     # Grouped evaluation command
├── configs/                    # Portable JSON defaults
├── dsgle/
│   ├── models/                 # Fusion, condition, Mamba, evolution, decoder
│   ├── data/                   # Dataset, pairing, splits, normalization
│   ├── engine/                 # Training loop, restoration, evaluation
│   ├── utils/                  # Checkpoint discovery and loading
│   ├── config.py               # JSON + command-line configuration
│   ├── losses.py               # Charbonnier and edge losses
│   └── metrics.py              # SID, SSIM, PSNR, RMSE, MAE, SAM
├── tests/                      # Unit and small real-CUDA integration tests
├── requirements.txt
└── pyproject.toml
```

## Installation

Use Python 3.10 and a CUDA-enabled PyTorch/Mamba environment. The verified environment uses PyTorch **2.1.1+cu118**, Mamba **1.1.3**, causal-conv1d **1.1.1**, and NumPy **1.26.4**. Other tested runtime package versions are recorded in `requirements.txt`.

From this directory, an example setup is:

```bash
conda create -n dsgle python=3.10 -y
conda activate dsgle
python -m pip install torch==2.1.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt --no-build-isolation
python -m pip install -e . --no-deps --no-build-isolation
```

Building the native `mamba-ssm` and `causal-conv1d` extensions may require a CUDA development toolchain compatible with PyTorch. If you already have a working environment with the listed dependencies, only the editable-install command is needed. The full model requires CUDA; the component and configuration tests also exercise CPU code.

Run the following without loading model dependencies:

```bash
python train.py --help
python test.py --help
```

## Dataset layout

Paths can be anywhere on disk. The default configurations use `data/` relative to the current working directory. Optical values are clipped to `[0, 10000]`, SAR values to `[-25, 0]` dB; both are normalized to `[-1, 1]`.

Training and validation support a flat split:

```text
data/
├── train/
│   ├── cloud/                  # 13-band cloudy optical GeoTIFFs
│   ├── S1/                     # 2-band SAR GeoTIFFs
│   └── S2/                     # 13-band clear optical GeoTIFFs
├── val/
│   ├── cloud/
│   ├── S1/
│   └── S2/
├── train_set.txt               # Optional cloudy-image filenames, one per line
└── val_set.txt                 # Optional; filelist order is respected
```

Alternatively, each split can contain the five cloud-cover groups below, each containing `cloud/`, `S1/`, and `S2/`. Training/validation use all five groups; grouped evaluation accepts the existing nonempty groups in this order:

```text
data/test/
├── 0-20%/{cloud,S1,S2}/
├── 20%-40%/{cloud,S1,S2}/
├── 40%-60%/{cloud,S1,S2}/
├── 60%-80%/{cloud,S1,S2}/
└── 80%-100%/{cloud,S1,S2}/
```

Example filename pairing:

```text
cloud/ROIs1158_spring_s2_cloudy_1_p100.tif
S1/ROIs1158_spring_s1_1_p100.tif
S2/ROIs1158_spring_s2_1_p100.tif
```

The clear optical file can also have the same filename as the cloudy file; that match takes precedence. Lowercase `s1/` and `s2/` directories are accepted. Images in a triplet must have matching spatial dimensions. The model expects a square, even-sized image (for example, 256 × 256).

## Training

```bash
python train.py --config configs/train.json --data-root /path/to/dataset
```

On Windows, quote paths containing spaces:

```powershell
python train.py --config configs/train.json --data-root "D:\datasets\cloud removal" --checkpoint-dir "checkpoints/train"
```

Defaults match the original executable training entry point: 500 epochs, batch size 1, learning rate `5e-5`, 39 latent channels, three time-grid points, no AMP, and loss `0.8 × Charbonnier + 0.2 × Edge`. `evolve_steps=3` means **two updates** between three time points; parameters are shared between updates.

Command-line flags override JSON values. Relative paths in both JSON and command-line options are resolved from the **current working directory**. For a local configuration, copy a JSON file to `configs/train.local.json` (ignored by Git).

```bash
python train.py --config configs/train.json --batch-size 2 --num-workers 0 --no-resume
python train.py --config configs/train.json --seed 42
```

The optional seed controls initialization and sampling; it does not promise identical results across CUDA versions or hardware. No seed is set by default, matching the original script. When using the second example, supply `--data-root` if your dataset is outside `data/`.

Training resumes from `mamba_rf_latest.pth` in the checkpoint directory by default. Use `--no-resume` to start a new run. Training writes only `.pth` checkpoints, `training_log.txt`, and the effective `config.json`; it does not save images. Checkpoints include `mamba_rf_best.pth`, periodic epoch checkpoints, and optimizer, scaler, and scheduler state.

## Evaluation

```bash
python test.py --config configs/test.json --data-root /path/to/dataset/test --checkpoint /path/to/mamba_rf_best.pth
```

`--checkpoint` also accepts a directory: the best checkpoint is preferred, then the latest. The loader reads `latent_dim`, `evolve_steps`, and `loss_alpha` from checkpoint metadata and accepts the legacy `velocity_predictor.` key prefix. Loading is strict by default; `--allow-partial-checkpoint` explicitly enables the old non-strict behavior and prints missing/unexpected-key warnings.

Evaluation only computes metrics: it prints per-image results and aggregates per-group and overall results. The output root contains only `test_results.txt` with per-group and overall metrics; no images or group output folders are saved. Evaluation averages per-image metrics over all samples, so larger groups contribute proportionally. RMSE/MAE/PSNR/SSIM use `[0, 1]` optical values; SAM is in radians. The original metric definitions are retained.

## Python API

```python
import torch
from dsgle.models import TimeModulatedLatentEvolution
from dsgle.engine.trainer import TimeModulatedEvolutionTrainer

device = torch.device("cuda")
model = TimeModulatedLatentEvolution(evolve_steps=3).to(device).eval()
restorer = TimeModulatedEvolutionTrainer(model, device, evolve_steps=3)
condition = torch.zeros(1, 15, 256, 256, device=device)  # normalized optical + SAR
with torch.no_grad():
    prediction = restorer.restore(condition)           # [1, 13, 256, 256], [-1, 1]
```

For a trained model, use `dsgle.utils.checkpoints.load_checkpoint(path, device)` to obtain the restorer. The network retains its explicit initial-state/evolution/decoder API; inference uses `restore`, rather than `model(condition)`.

## Verification

```bash
python -m unittest discover -s tests -v
```

Tests use temporary synthetic GeoTIFF inputs and never download a dataset or pretrained weights. Tests cover data reading, pairing, normalization, configuration, checkpoints and model components. CUDA tests cover native Mamba evolution, checkpoint loading, one small training epoch followed by resume, and metric-only grouped evaluation. These tests skip when the native CUDA backend is unavailable.

The refactor was checked against the original implementation: all 163 state-dictionary keys/shapes match, and a real-CUDA comparison of initial states, evolved states, velocities, and decoded output on a 6 × 6 input had maximum absolute error **0**. The compatibility details are documented in [docs/architecture.md](docs/architecture.md).
