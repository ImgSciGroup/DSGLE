# Architecture and compatibility

## Module boundaries

| Module | Responsibility |
|---|---|
| `models/common.py` | Convolution/normalization blocks, GroupNorm groups, SE block |
| `models/fusion.py` | Structure-aware fusion, cross fusion, band collaboration, initial latent |
| `models/condition.py` | SAR-guided condition initialization and residual condition update |
| `models/mamba.py` | VMamba, global directional scanning and local window scanning |
| `models/evolution.py` | Time embedding, velocity prediction and latent memory |
| `models/decoder.py` | Residual texture reconstruction |
| `models/network.py` | Initial state, single evolution step and full time-grid integration |
| `engine/trainer.py` | Reconstruction loss and restoration interface |
| `engine/training.py` | Optimization, accumulation, validation and saving/resuming |
| `engine/evaluation.py` | Cloud-cover groups, per-image metric reporting and metric aggregation |
| `data/paths.py` | Pairing, filelists, legacy split helpers and cloud-cover ordering |
| `data/dataset.py` | GeoTIFF loading and normalized dataset samples |
| `utils/checkpoints.py` | Best/latest discovery, old-prefix conversion and model restoration |

Model attributes retain their original names. Moving a class to another Python file does not change its `state_dict` prefix. Package imports have no logging configuration, stream reconfiguration, warning suppression or automatic training side effects. Native Mamba imports are delayed until the relevant block is constructed.

## Model flow

```mermaid
flowchart LR
    X[Cloudy optical: 13 bands] --> F[Structure-aware fusion]
    R[SAR: 2 bands] --> F
    F --> B[Band-collaborative construction]
    B --> S[Initial latent: 39 channels]
    F --> C[SAR-guided initial condition]
    S --> V[Time-modulated velocity]
    C --> V
    V --> M[Latent update and memory]
    M --> U[SAR-guided condition update]
    U --> V
    M --> D[Residual texture decoder]
    D --> Y[Clear optical: 13 bands]
```

The initial latent interleaves the optical, mediation and SAR states **per band**. All time steps reuse the same modules. `evolve_steps` specifies time-grid points, so the default value of three performs two updates.

For a projected SAR state `P = sar_proj(S_sar)`, the condition branch computes a shared response `F(X)` from concatenated Sobel magnitude and `X - AvgPool3x3(X)`, followed by `Conv1x1 -> GroupNorm -> GELU`:

```text
E       = F(S_next) - F(P)
I       = E * P
delta_C = Tanh(Conv1x1(concat(C_prev, E, P, I)))
T       = Sigmoid(Linear(SiLU(Linear([t, 1 - t]))))
C_next  = C_prev + dt * T * delta_C
```

## Preserved experiment behavior

- All model computational operations, layer attributes, parameter shapes and key ordering.
- Optical/SAR clipping and scaling, pairing rules and all legacy split helper APIs.
- Charbonnier plus Sobel edge loss, original gradient accumulation/scaling and optimizer settings.
- Original six metric definitions, validation's batch-based aggregation, and test evaluation's sample-based aggregation.
- Existing checkpoint filenames and legacy velocity-prefix conversion.

## Repository-level changes

- Paths and hyperparameters are passed through JSON/CLI configuration, without developer-specific paths.
- Training writes only checkpoints, its text log and effective JSON configuration; it does not save images.
- Evaluation prints per-image metrics and writes only `test_results.txt` with per-group and overall metrics, without image exports or per-group output folders.
- CLI configuration rejects invalid values and unsupported latent dimensions before constructing the model.
- Evaluation uses strict checkpoint loading by default; partial loading remains available explicitly.
- New checkpoints also save/restore scheduler state; checkpoints lacking that field remain loadable with the previous scheduler-initialization behavior.
- Evaluation result headers use actual paths and checkpoint hyperparameters.
- Training only requires train/validation data; it no longer discovers an unused test split before starting.

## Verification record

Verified using Python 3.10.20, PyTorch 2.1.1+cu118, native Mamba 1.1.3 and a CUDA device:

- 17 extracted model definitions retained identical computational ASTs after ignoring documentation and delayed dependency imports.
- All **163** state-dictionary keys, tensor shapes and ordering match the original.
- The default model retains **231,334** trainable parameters.
- Strict loading of the original model's state dictionary into the refactored model passed.
- A real-CUDA 6 × 6 inference comparison covered all initial-state outputs, latent states, condition states, velocities and decoded prediction. Every maximum absolute error was **0**.
- Standalone tests cover configuration, GeoTIFF reading, pairing, normalization, checkpoints, model components and native inference.
- Temporary 6 × 6 fixtures exercise a training epoch, optimizer/scheduler resume and metric-only grouped evaluation.

These checks establish source and small-input compatibility. They are not a retraining experiment or a new dataset-quality benchmark. Data and pretrained weights are not bundled.
