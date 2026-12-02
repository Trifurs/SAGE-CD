# Standalone dataset preparation

These commands prepare geospatial inputs before model training. Run them from the repository root with Python 3.10. The tool directory and its Python dependencies can also be used independently as a package.

```bash
python -m pip install -r tools/data_preparation/requirements.txt
```

| Command | Inputs | Output |
| --- | --- | --- |
| `align_raster` | Source GeoTIFF and a target-grid reference | Aligned GeoTIFF with an internal validity mask |
| `rasterize_labels` | Polygon GeoJSON and a target-grid reference | Binary landslide labels on the reference grid |
| `susceptibility` | Whole-scene elevation raster | Relative susceptibility GeoTIFF and optional diagnostics |
| `crop_patches` | Scene list containing aligned, labeled raster inputs | Crops, manifest, event grids, split lists, and SHA256 receipt |

Use fresh output paths. Store private scene lists, source rasters, and preparation reports under the Git-ignored `local/` directory. Append `--help` to a command for the complete argument list.

## Align the scene inputs

Use one north-up, metre-projected reference grid for each event. The paper recipe uses 10 m cells. Align the two optical observations and DEM before producing event-wide susceptibility scores. Copy or align an existing label raster with `--kind label`, or rasterize an inventory onto the reference grid.

```bash
python -m tools.data_preparation.align_raster --kind optical \
  --source local/inputs/before.tif --reference local/inputs/grid_10m.tif --output local/work/event_a/before.tif
python -m tools.data_preparation.align_raster --kind optical \
  --source local/inputs/after.tif --reference local/inputs/grid_10m.tif --output local/work/event_a/after.tif
python -m tools.data_preparation.align_raster --kind dem \
  --source local/inputs/elevation.tif --reference local/inputs/grid_10m.tif --output local/work/event_a/dem.tif
python -m tools.data_preparation.rasterize_labels \
  --inventory local/inputs/landslides.geojson --reference local/inputs/grid_10m.tif --output local/work/event_a/label.tif
```

Use six UInt8 optical bands with the descriptions `B2`, `B3`, `B4`, `B8`, `B11`, `B12`. If band descriptions are missing, pass the corresponding one-based source indexes with `--bands`, in that order. Three-band visual RGB exports can serve as a grid reference. Optical model inputs require the original six multispectral bands. The tools retain byte values 0 and 255 wherever the source mask marks them valid.

Alignment uses nearest-neighbor sampling for optical data, labels and masks. Elevation uses bilinear sampling by default. A provided prior uses nearest-neighbor sampling by default. Polygon rasterization uses pixel centers and writes classes 0 and 1. Use `--source-crs` for inventories supplied in a CRS other than longitude–latitude WGS 84. Use `--valid-mask` with a binary raster on the reference grid when the inventory only covers part of that grid. Otherwise the supplied inventory defines labels over the full reference grid.

## Compute the susceptibility prior

```bash
python -m tools.data_preparation.susceptibility \
  --dem local/work/event_a/dem.tif --output local/work/event_a/susceptibility.tif \
  --report local/work/event_a/susceptibility.json
```

Use elevation in metres. The calculation runs over the entire DEM. It uses Priority-Flood depression filling, metre-scaled D8 routing and Sobel slope on the filled grid. It derives upstream contributing-cell count and mean finite upstream slope, multiplies their per-event fractional ranks using average ranks for ties, and smooths the pixelwise product with a valid-mask-normalized Gaussian. The default sigma is 2 pixels, equivalent to 20 m along each axis of the paper grid. Internal NoData and scene boundaries are open drainage boundaries. Pixels without a complete slope neighborhood are masked.

The output is a Float32 relative terrain score in [0, 1] with an internal mask and NoData value −9999. The tool uses the archived SAGE-CD pixelwise implementation of the simplified morphometric prior. The method background is described by [Woodard and Mirus (2025)](https://doi.org/10.1126/sciadv.adt1541).

## Crop and package aligned training inputs

Create `local/work/scenes.json` with one entry per event. If you supply multiple events, their scene footprints must be disjoint. Relative paths resolve against the scene-list file. `positive_code` defaults to 1. Use 255 for a source label raster coded as 0/255. An optional `valid` path supplies an additional aligned 0/1 mask.

```json
{
  "scenes": [
    {
      "event": "event_a",
      "before": "event_a/before.tif",
      "after": "event_a/after.tif",
      "susceptibility": "event_a/susceptibility.tif",
      "label": "event_a/label.tif"
    }
  ]
}
```

```bash
python -m tools.data_preparation.crop_patches --scenes local/work/scenes.json --output local/prepared_dataset
SAGE_CD_DATA_ROOT=local/prepared_dataset python train.py --config configs/default.json
```

The default grid uses 256×256 windows at a 256-pixel stride, with trailing partial windows omitted. A custom stride must be at least the crop size. After filtering, the command shuffles each event's patches using `--split-seed` (default 42). Each event contributes roughly 70% training, 15% validation, and 15% test patches, with at least one per split. An event must yield at least three eligible patches. The joint protocol records the resulting counts and event membership.

The common-valid fraction must reach 90%. The foreground threshold is 1% of the full window and low-positive windows are capped at 30% of each selected event pool. Eligibility uses both optical masks, labels, susceptibility, and any optional validity raster. Foreground counts use binary source labels over the full window. Cropping preserves source UInt8 optical values and the original scene-relative prior scale.

Pass `--selection path/to/manifest.json` to replay recorded IDs, offsets, crop size, and split membership. Replay checks positive and valid counts when available and enforces the same spatial rules by default. For historical paper-data reconstruction, use `--allow-legacy-overlap` with `--selection` and the original aligned six-band scenes and labels. The historical overlapping split is rejected by the default training configuration.

See the [dataset format](../../data/README.md) for the resulting paths and raster roles. The output receipt hashes the prepared files for later verification.
