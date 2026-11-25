"""Shared grid and GeoTIFF output steps for the preparation commands."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import rasterio


OPTICAL_BANDS = ('B2', 'B3', 'B4', 'B8', 'B11', 'B12')


def read_grid(reference):
    with rasterio.open(reference) as src:
        if src.crs is None or src.transform.is_degenerate:
            raise ValueError('Reference raster requires a CRS and an invertible affine transform')
        return src.crs, src.transform, src.shape


def write_raster(path, grid, data, descriptions, valid, *, nodata=None, tags=None):
    """Publish a complete GeoTIFF with an internal mask at a new path."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    crs, transform, (height, width) = grid
    with TemporaryDirectory(prefix='.sage-raster-', dir=path.parent) as temp:
        staged = Path(temp) / 'raster.tif'
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True), rasterio.open(
            staged, 'w', driver='GTiff', width=width, height=height, count=len(data),
            crs=crs, transform=transform, dtype=data.dtype, nodata=nodata, compress='deflate',
        ) as dst:
            dst.write(data)
            dst.descriptions = descriptions
            dst.write_mask(valid.astype('uint8') * 255)
            if tags:
                dst.update_tags(**tags)
        os.link(staged, path)
