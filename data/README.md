# Data format

Download the uncropped source scenes and build the prepared dataset before training. The default prepared dataset root is `data/dataset/`. To use another location, set `SAGE_CD_DATA_ROOT` or `data.root` in an experiment configuration. [Dataset download](../README.md#dataset-download)

Use the [standalone data preparation tools](../tools/data_preparation/README.md) to generate aligned patches, split lists and a dataset receipt from full-scene rasters and inventories.

## Prepared dataset

Training and evaluation on the prepared dataset use the following structure. Relative paths to individual rasters are recorded in `manifest.json`:

```text
dataset/
├── manifest.json
├── event_summary.json
├── DATASET_HASHES.json
├── splits/joint/
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
├── data/before/
├── data/after/
├── data/susceptibility/
├── label/
└── masks/valid/
```

- `before`, `after`: six-band UInt8 GeoTIFFs, with bands ordered and described as B2/B3/B4/B8/B11/B12.
- `susceptibility`: a single Float32 band that retains the relative 0–1 scale of the full scene. It is not a calibrated probability of landslide occurrence.
- `label`: a single UInt8 band, with 0 for background and 1 for landslides.
- `valid`: a single UInt8 band defining the common observation domain with values 0/1. Labels outside this domain are converted to the ignore value −100 when loaded.
- All rasters for a sample must have matching dimensions, CRS and spatial transforms. Both byte values 0 and 255 can represent valid optical observations and must not be used to infer missing data.

`manifest.json` records sample IDs, events, row/column offsets in the original scene and paths for each raster role. `event_summary.json` describes the event grids. `DATASET_HASHES.json` records the byte counts and SHA256 hashes of core files. Data loading and checkpoint compatibility checks verify file contents, not just filenames.

When `data.split_dir` is `null`, training uses `splits/joint`. New builds store the participating events and split counts in `splits/joint/protocol.json`. Each event contributes patches to training, validation, and test. Its three split lists are available under `splits/events/<event>/`. The default training configuration verifies disjoint scene and patch footprints.

The historical paper experiments used six events and 1,294 patches of 256×256 pixels, with 903 training, 193 validation, and 198 test patches. Random allocation within events shared spatial pixels across subsets. The reported results apply to that historical split and its label-filtered sampling. [Historical training protocol](../docs/protocol.md)

## Inference on new imagery

The new-raster mode in `predict.py` reads aligned `before`, `after`, `valid` and `susceptibility` GeoTIFFs directly. It does not require the dataset manifest, split lists or labels described above. See [Geospatial prediction](../README.md#geospatial-prediction) for input requirements and command examples.
