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

Use fresh output paths and keep scene inputs and generated rasters outside tracked source files. Append `--help` to a command for the complete argument list.

## Align the scene inputs

Use one north-up, metre-projected reference grid for each event. The paper recipe uses 10 m cells. Align the two optical observations and DEM before producing event-wide susceptibility scores. Copy or align an existing label raster with `--kind label`, or rasterize an inventory onto the reference grid.

```bash
python -m tools.data_preparation.align_raster --kind optical \
  --source inputs/before.tif --reference inputs/grid_10m.tif --output work/before.tif
python -m tools.data_preparation.align_raster --kind optical \
  --source inputs/after.tif --reference inputs/grid_10m.tif --output work/after.tif
python -m tools.data_preparation.align_raster --kind dem \
  --source inputs/elevation.tif --reference inputs/grid_10m.tif --output work/dem.tif
python -m tools.data_preparation.rasterize_labels \
  --inventory inputs/landslides.geojson --reference inputs/grid_10m.tif --output work/label.tif
```

Use six UInt8 optical bands with the descriptions `B2`, `B3`, `B4`, `B8`, `B11`, `B12`. If band descriptions are missing, pass the corresponding one-based source indexes with `--bands`, in that order. Three-band visual RGB exports can serve as a grid reference. Optical model inputs require the original six multispectral bands. The tools retain byte values 0 and 255 wherever the source mask marks them valid.

Alignment uses nearest-neighbor sampling for optical data, labels and masks. Elevation uses bilinear sampling by default. A provided prior uses nearest-neighbor sampling by default. Polygon rasterization uses pixel centers and writes classes 0 and 1. Use `--source-crs` for inventories supplied in a CRS other than longitude–latitude WGS 84. Use `--valid-mask` with a binary raster on the reference grid when the inventory only covers part of that grid. Otherwise the supplied inventory defines labels over the full reference grid.

## Compute the susceptibility prior

```bash
python -m tools.data_preparation.susceptibility \
  --dem work/dem.tif --output work/susceptibility.tif --report work/susceptibility.json
```

Use elevation in metres. The calculation runs over the entire DEM. It uses Priority-Flood depression filling, metre-scaled D8 routing and Sobel slope on the filled grid. It derives upstream contributing-cell count and mean finite upstream slope, multiplies their per-event fractional ranks using average ranks for ties, and smooths the pixelwise product with a valid-mask-normalized Gaussian. The default sigma is 2 pixels, equivalent to 20 m along each axis of the paper grid. Internal NoData and scene boundaries are open drainage boundaries. Pixels without a complete slope neighborhood are masked.

The output is a Float32 relative terrain score in [0, 1] with an internal mask and NoData value −9999. The tool uses the archived SAGE-CD pixelwise implementation of the simplified morphometric prior. The method background is described by [Woodard and Mirus (2025)](https://doi.org/10.1126/sciadv.adt1541).

## Crop and package aligned training inputs

Create `work/scenes.json` with one entry per event. Relative paths resolve against the scene-list file. `positive_code` defaults to 1. Use 255 for a source label raster coded as 0/255. An optional `valid` path supplies an additional aligned 0/1 mask.

```json
{
  "scenes": [
    {
      "event": "example_event",
      "before": "before.tif",
      "after": "after.tif",
      "susceptibility": "susceptibility.tif",
      "label": "label.tif"
    }
  ]
}
```

```bash
python -m tools.data_preparation.crop_patches --scenes work/scenes.json --output outputs/prepared
```

The defaults follow the 256-pixel, stride-96 recipe used for SAGE-CD. Full windows are anchored at both scene edges, with evenly distributed steps of at most 96 pixels. The common-valid fraction must reach 90%. The foreground threshold is 1% of the full window and low-positive windows are capped at 30% of the selected event pool. Eligibility uses the masks of the two optical observations, labels, any provided validity raster, and susceptibility. Foreground counts use binary source labels over the full window. Cropping preserves the source UInt8 optical values and the original scene-relative prior scale. Event-wise random allocation uses 70% train and 15% validation rounded down, with the remaining patches assigned to test. The joint lists each require at least one patch. Overlapping patches can share spatial support across the three subsets.

Pass `--selection path/to/manifest.json` to replay an existing selection. Replay uses its patch IDs, offsets, size and split membership. It checks the recorded positive and valid counts when available. Paper-data reconstruction requires the corresponding aligned full-scene inputs, including both dates’ six original optical bands and the label sources used to build the manifest. The archive code used the same preparation kernel in both the stride-64 and stride-96 variants. This command defaults to stride 96.

See the [dataset format](../../data/README.md) for the resulting paths and raster roles. The output receipt hashes the prepared files for later verification.
