# Environment setup

## Core dependencies

The reference Python version is 3.10. The main model, data loading, loss and inference code require `torch`, `numpy`, `rasterio` and `tqdm`. Pinned versions are listed in [requirements.txt](../requirements.txt). Install them from the repository root:

```bash
python -m pip install -r requirements.txt
```

For GPU execution, select a PyTorch build compatible with the device and driver. The reference experiments used PyTorch 2.11.0 and CUDA 13.0. The main model and compatibility checks can run on CPU, but this does not reproduce the numerical execution path used for GPU training in the paper.

## Dependencies for published comparison models

```bash
python -m pip install -r requirements-comparison.txt
```

Additional dependencies include `torchvision`, `Pillow`, `einops` and `monai==1.3.0`. DMLCDNet and CDMamba require CUDA and the actual Mamba selective-scan extension, built for the installed Python/PyTorch/CUDA toolchain:

```bash
python -m pip install mamba-ssm==2.3.1 --no-build-isolation
```

This command may require the corresponding CUDA development toolchain. Incompatible prebuilt extensions must be rebuilt following the upstream instructions. Neither model has a CPU approximation fallback. The main model and the other nine published architectures support CPU forward passes. Running SAGE-CD alone does not import the Mamba backend.

The current adapters do not require `timm`, `causal-conv1d` or `xFormers`. All comparison architectures are trained from scratch, with no implicit downloads of pretrained weights. See the [comparison-method notes](../compare/METHOD_REFERENCES.md) for the scope of architecture, modality and loss adaptations.

## Execution precision and checkpoint resume

The common experiment protocol uses a batch size of 8, CUDA BF16 autocast for training, FP32 parameters and optimizer states, and FP32 forward passes with TF32 permitted for validation and testing. Training does not use GradScaler. See the [protocol](protocol.md) for the complete settings.

Execution records include the device, precision, software backend and input protocol. Native checkpoints save optimizer, scheduler and random-number-generator states. Resuming training verifies the execution and experiment identities; changing the backend does not guarantee an exactly equivalent continuation. Historical v5 checkpoints require an independently obtained trusted SHA manifest and support compatible weight-based inference only.

## Development checks

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

CUDA and optional-backend checks require the corresponding runtime environment. Passing the CPU checks alone does not establish that the full GPU comparison experiments have been run.
