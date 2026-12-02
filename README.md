# SAGE-CD

**Susceptibility-Adaptive Graph Energy Network for Landslide Change Detection**

SAGE-CD detects landslide changes from bitemporal Sentinel-2 multispectral imagery and a relative susceptibility prior. The model has **5,012,608** parameters and three core modules: **JDR** (joint difference representation), **OAGI** (optical affinity graph inference), and **LRBP** (local susceptibility basis potentials).

This repository provides the main model, three structural deletion ablations, 11 published comparison architectures, and a common workflow for training, evaluation, and GeoTIFF inference.

## Installation

Use Python 3.10. To create an optional virtual environment, run the following command from the repository root, then activate the environment in your terminal or IDE:

```bash
python -m venv .venv
```

Install the dependencies in the active environment:

```bash
python -m pip install -r requirements.txt
```

`requirements.txt` pins the core dependencies. GPU users need a PyTorch build compatible with their hardware and driver. The main model also supports CPU execution. Install the additional dependencies for the published comparison architectures with:

```bash
python -m pip install -r requirements-comparison.txt
```

DMLCDNet and CDMamba additionally require CUDA and the genuine `mamba-ssm==2.3.1` selective-scan extension compiled for the corresponding PyTorch/CUDA toolchain. See the [environment guide](docs/environment.md) for setup and the [comparison method reference](compare/METHOD_REFERENCES.md) for architecture adaptations, training differences, and licenses.

Add `--device cpu` to a single-model training, evaluation, or prediction command to run the main model on CPU. The complete comparison suite requires the CUDA dependencies described above.

## Data and weights

**Training data and model weights are not distributed with this Git repository, and no public download URL is currently configured.** Prepare data in the [documented format](data/README.md) before training. Evaluation and prediction require a compatible checkpoint produced by this implementation.

The standalone data preparation tools cover raster alignment, label rasterization, whole-scene susceptibility computation, and nonoverlapping patch export with train, validation, and test splits within each event. [Dataset preparation](tools/data_preparation/README.md)

| Resource | Default location | Environment variable |
|---|---|---|
| Prepared dataset | `data/dataset/` | `SAGE_CD_DATA_ROOT` |
| Training, evaluation, and prediction outputs | `outputs/` | `SAGE_CD_OUTPUT_ROOT` |
| Default inference checkpoint | `weights/seed42.pt` | `SAGE_CD_CHECKPOINT` |
| Trusted manifest for legacy checkpoints | `weights/manifest.json` | `SAGE_CD_TRUST_MANIFEST` |

Set these environment variables or create `local/runtime_paths.json`. Use the Git-ignored `local/` directory for machine-specific records, messages, and unpublished drafts. An example using relative paths is:

```json
{
  "data_root": "data/dataset",
  "output_root": "outputs",
  "checkpoint": "weights/seed42.pt",
  "trust_manifest": "weights/manifest.json"
}
```

This file configures filesystem locations only. Environment variables take precedence over its values; see [utils/paths.py](utils/paths.py). Experiment JSON files can explicitly set `data.root`, `data.split_dir`, `output_root`, and `output_dir` and be selected with `--config`. Explicit custom locations take precedence. Relative paths are resolved from the repository root. Relocating data preserves the checks on file hashes, split membership, and the input protocol.

Native checkpoints produced by this implementation can be loaded directly. Legacy v5 checkpoints require an independently obtained, trusted `weights/manifest.json` and weights whose SHA256 matches that manifest exactly. Use `SAGE_CD_TRUST_MANIFEST` to select another trusted manifest location. Never generate a trust manifest for an untrusted checkpoint. Unknown files are read with the restricted checkpoint reader and have no unrestricted pickle fallback.

## Training and evaluation

The default configuration requires disjoint patch footprints in the prepared dataset. Configure the dataset location before training. This single-run example sets an explicit output directory, which is reused by the subsequent commands. [Default configuration](configs/default.json)

```bash
python train.py --config configs/default.json --output-dir outputs/runs/sage_cd/seed42
```

Evaluate the validation-selected checkpoint on the validation or test split:

```bash
python evaluate.py --checkpoint outputs/runs/sage_cd/seed42/best.pt --split val
python test.py --checkpoint outputs/runs/sage_cd/seed42/best.pt
```

By default, evaluation reads the model, seed, and input protocol recorded in the checkpoint. If its recorded data directory is unavailable, the configured default data location is used. To select a different directory explicitly, provide a compatible `--config` that preserves the checkpoint's seed, normalization, and susceptibility exposure. Checkpoints are selected using validation data only; the evaluation threshold is fixed at 0.5.

Resume training with the full checkpoint and saved configuration from the same run:

```bash
python train.py --config outputs/runs/sage_cd/seed42/config.json --resume outputs/runs/sage_cd/seed42/last.pt --epochs 400
```

Resume checks cover the source implementation, data, training recipe, execution precision, optimizer, and random-number states. Legacy v5 checkpoints support inference but cannot resume their original training state.

## Experiment suite

The batch runner uses seeds 42, 123, 2026, 3407, and 777. All conditions share the [training and evaluation protocol](docs/protocol.md).

The experiment catalog contains the comparison, deletion, and prior-control configurations. Select a single recipe with `python train.py --config 'configs/experiments.json#compare/bit'`. The loader also accepts existing `--config` paths such as `configs/compare/bit.json`. [Experiment catalog](configs/experiments.json)

| Group | Training runs | Contents |
|---|---:|---|
| `main` | 5 | Full SAGE-CD |
| `comparison` | 55 | 11 published architectures |
| `ablation` | 15 | Separate JDR, OAGI, and LRBP deletions |
| `prior` | 20 | SAGE-CD neutral/shuffled; CDMamba and SMOW-Net neutral |
| `all` | 95 | All groups above |

```bash
python run_experiments.py all --dry-run
python run_experiments.py all --background
python run_experiments.py --follow
python run_experiments.py --status
```

Suite results are stored under `suites/<suite>/runs/<experiment-key>/` within the output root, separately from the single-run example above. The runner evaluates validation data after training by default. Add `--evaluate-test` to also evaluate the selected checkpoint on the test split. `--follow` shows total progress, the active run, epochs, and batches; Ctrl+C exits the viewer without stopping the background job. To resume a suite, pass the suite directory printed by the runner:

```bash
python run_experiments.py --resume outputs/suites/your-suite --background
```

## Supplementary campaign

The [supplementary campaign](docs/supplementary_experiments.md) reuses the
95 existing endpoints, adds 140 five-seed training runs, and schedules spatial
evidence exports, mechanism diagnostics, input stress tests and resource
measurements. Preview or launch the campaign using an explicit private
checkpoint index:

```bash
python run_supplementary.py --dry-run --existing-index local/experiment_index.json
python run_supplementary.py --background --existing-index local/experiment_index.json
python run_supplementary.py --follow
```

## Geospatial prediction

Export patch probabilities, binary GeoTIFFs, and event mosaics from the prepared dataset:

```bash
python predict.py --checkpoint weights/seed42.pt --split test --output outputs/predictions/test
```

Predict a full scene from new, aligned rasters without labels:

```bash
python predict.py --checkpoint weights/seed42.pt --before inputs/before.tif --after inputs/after.tif --valid inputs/valid.tif --susceptibility inputs/susceptibility.tif --output outputs/predictions/scene
```

Each optical image must contain six UInt8 bands in the order B2/B3/B4/B8/B11/B12. `valid` is an explicit 0/1 binary mask of the common observation domain, and susceptibility is a Float32 relative index. New-raster mode requires neither labels nor the prepared dataset directory. Full-scene inference averages overlapping probabilities and refuses to overwrite a nonempty output directory. See the [protocol](docs/protocol.md) for input, normalization, and NoData conventions.

The full main model supports optional `--fast-inference`, disabled by default. This inference-only path uses the same weights. FP32 operation ordering introduces small rounding differences, and separate prior-correction diagnostics are unavailable on this path.

## Results and scope

On the fixed random overlapping-patch split, SAGE-CD achieves a test unique-pixel IoU of **77.568±0.784%** across five seeds. Its mean exceeds those of the 11 evaluated published architectures under observed input. Its mean gain over the independently retrained neutral condition is **1.015 pp**. The three structural deletion controls also have lower mean IoU.

These results do not establish superiority for every seed or event, or statistical significance. The observed condition does not outperform distribution-preserving shuffled input. Spatial overlap across splits limits claims about independent geographic generalization. See the [results](docs/results.md) for the complete 12-model comparison, prior controls, ablations, and limitations.

## Repository structure and checks

```text
models/       Main model, structural deletions, and optional fast inference
compare/      Adaptations and references for 11 published architectures
third_party/  Required upstream sources, provenance, and licenses
datasets/     Input loading, prior controls, and data integrity checks
losses/       Masked BCE
metrics/      Unique-pixel, event, and susceptibility-stratified metrics
configs/      Main, comparison, ablation, and prior-control configurations
utils/        Configuration, training, checkpoint, and raster inference tools
docs/         Protocol, results, and scientific metric tables
tests/        Unit and resume tests
```

Install the development dependencies and run the checks with:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

Checks involving CUDA or optional backends require the corresponding dependencies. Third-party code retains its original terms of use; see [third_party/README.md](third_party/README.md).
