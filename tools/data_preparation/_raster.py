"""Shared grid and GeoTIFF output steps for the preparation commands."""

from itertools import combinations
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import rasterio
from rasterio.crs import CRS
from rasterio.transform import Affine, array_bounds
from rasterio.warp import transform_bounds


OPTICAL_BANDS = ('B2', 'B3', 'B4', 'B8', 'B11', 'B12')
SPLITS = ('train', 'val', 'test')
RANDOM_SPLIT_POLICY = 'event_random_nonoverlapping_grid'
REPLAY_SPLIT_POLICY = 'selection_manifest_nonoverlapping'


def require_disjoint_scene_grids(summaries):
    """Reject intersecting scene areas, including scenes with different CRSs."""
    grids = {}
    for summary in summaries:
        event = summary['event']
        height, width = summary['height'], summary['width']
        crs = CRS.from_user_input(summary['crs'])
        transform = Affine(*summary['transform'][:6])
        if (event in grids or type(height) is not int or type(width) is not int
                or min(height, width) <= 0 or not crs.is_projected or crs.linear_units_factor[1] != 1
                or not all(map(math.isfinite, transform)) or transform.a <= 0 or transform.e >= 0
                or transform.b != 0 or transform.d != 0):
            raise ValueError(f'Expected a unique north-up metre-projected grid: {event}')
        grids[event] = crs, array_bounds(height, width, transform)

    def longitude_boxes(bounds):
        west, south, east, north = bounds
        if west > east:  # GDAL reports a wrapped longitude interval at the antimeridian.
            return ((west, south, 180, north), (-180, south, east, north))
        return (bounds,)

    def intersects(a, b):
        return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])

    geographic = {}
    if len({crs for crs, _ in grids.values()}) > 1:
        for event, (crs, bounds) in grids.items():
            envelope = transform_bounds(crs, 'EPSG:4326', *bounds, densify_pts=101)
            if not all(map(math.isfinite, envelope)) or envelope[1] >= envelope[3] or envelope[0] == envelope[2]:
                raise ValueError(f'Could not verify geographic bounds for {event}')
            geographic[event] = longitude_boxes(envelope)
    for a, b in combinations(grids, 2):
        crs_a, bounds_a = grids[a]
        crs_b, bounds_b = grids[b]
        overlap = (intersects(bounds_a, bounds_b) if crs_a == crs_b else
                   any(intersects(left, right) for left in geographic[a] for right in geographic[b]))
        if overlap:
            raise ValueError(f'Scene footprints overlap: {a} and {b}')


def check_disjoint_patches(patches, crop_size):
    """Check for overlap within an event, allowing shared pixel boundaries."""
    cells = {}
    for patch in patches:
        event, row, col = patch['event'], patch['row'], patch['col']
        i, j = row // crop_size, col // crop_size
        for neighbor_i in range(i - 1, i + 2):
            for neighbor_j in range(j - 1, j + 2):
                other = cells.get((event, neighbor_i, neighbor_j))
                if other and abs(row - other['row']) < crop_size and abs(col - other['col']) < crop_size:
                    raise ValueError(f'Patch footprints overlap: {other["id"]} and {patch["id"]}')
        cells[event, i, j] = patch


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
