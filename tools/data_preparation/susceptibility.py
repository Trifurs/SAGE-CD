"""Compute a whole-scene relative susceptibility prior from a metric DEM.

The dataset recipe combines ranks of contributing area and mean upstream
slope. It follows the SAGE-CD dataset build, with morphometric motivation
from Woodard and Mirus (2025, doi:10.1126/sciadv.adt1541).
"""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import hashlib
import heapq
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np
import rasterio
from scipy import ndimage as ndi
from scipy.stats import rankdata

from ._raster import write_raster


D8_OFFSETS = ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))
NEIGHBORHOOD = np.ones((3, 3), dtype=bool)
OUTPUT_NODATA = -9999.0


def priority_flood(dem, valid, log=None):
    """Fill depressions and retain discovery parents for routing across flats."""
    height, width = dem.shape
    count = int(valid.sum())
    if count == 0:
        raise ValueError('The DEM has no valid cells')
    filled = dem.astype(np.float64, copy=True)
    filled[~valid] = np.nan
    # Both the raster edge and holes in its valid footprint are open boundaries.
    boundary = valid & ~ndi.binary_erosion(valid, structure=NEIGHBORHOOD, border_value=0)
    visited = boundary.copy()
    parents = np.full(dem.shape, -2, dtype=np.int32)
    parents[boundary] = -1
    flat = filled.ravel()
    heap = [(float(flat[index]), int(index)) for index in np.flatnonzero(boundary)]
    heapq.heapify(heap)
    pit = deque()
    popped = 0
    last_log = time.monotonic()
    while heap or pit:
        level, index = pit.popleft() if pit else heapq.heappop(heap)
        row, col = divmod(index, width)
        popped += 1
        for dr, dc in D8_OFFSETS:
            rr, cc = row + dr, col + dc
            if not (0 <= rr < height and 0 <= cc < width) or visited[rr, cc] or not valid[rr, cc]:
                continue
            visited[rr, cc] = True
            parents[rr, cc] = index
            z = float(filled[rr, cc])
            neighbor = rr * width + cc
            if z <= level:
                filled[rr, cc] = level
                pit.append((level, neighbor))
            else:
                heapq.heappush(heap, (z, neighbor))
        if log and popped % 100000 == 0 and time.monotonic() - last_log > 15:
            log(f'Priority-Flood: {popped:,} / {count:,} cells')
            last_log = time.monotonic()
    if popped != count:
        raise RuntimeError('Priority-Flood did not reach every valid DEM cell')
    return filled, parents


def slope_degrees(filled, valid, dx, dy):
    """Measure slope on the filled terrain where the full Sobel window is valid."""
    safe = np.where(valid, filled, 0.0)
    gx = ndi.sobel(safe, axis=1, mode='nearest') / (8 * dx)
    gy = ndi.sobel(safe, axis=0, mode='nearest') / (8 * dy)
    slope = np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)
    complete = ndi.binary_erosion(valid, structure=NEIGHBORHOOD, border_value=0)
    slope[~complete] = np.nan
    return slope


def d8_receivers(filled, valid, parents, dx, dy):
    """Choose the steepest downhill adjacent cell, using discovery parents on flats."""
    height, width = filled.shape
    receivers = parents.copy()
    best = np.zeros(filled.shape, dtype=np.float64)
    for dr, dc in D8_OFFSETS:
        r0, r1 = max(0, -dr), min(height, height - dr)
        c0, c1 = max(0, -dc), min(width, width - dc)
        center = np.s_[r0:r1, c0:c1]
        neighbor = np.s_[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
        drop = (filled[center] - filled[neighbor]) / math.hypot(dc * dx, dr * dy)
        steeper = valid[center] & valid[neighbor] & (drop > best[center])
        rows = np.arange(r0 + dr, r1 + dr, dtype=np.int32)[:, None]
        cols = np.arange(c0 + dc, c1 + dc, dtype=np.int32)[None, :]
        receivers[center][steeper] = np.broadcast_to(rows * width + cols, drop.shape)[steeper]
        best[center][steeper] = drop[steeper]
    receivers[~valid] = -2
    return receivers.ravel()


def accumulate(receivers, slope, valid, log=None):
    """Accumulate area and average finite upstream slopes in topological order."""
    mask = valid.ravel()
    angles = slope.ravel()
    size = receivers.size
    count = int(mask.sum())
    indegree = np.bincount(receivers[receivers >= 0], minlength=size).astype(np.int32)
    initial = np.flatnonzero(mask & (indegree == 0))
    queue = np.empty(count, dtype=np.int32)
    tail = len(initial)
    queue[:tail] = initial
    head = 0
    area = mask.astype(np.float64)
    finite = mask & np.isfinite(angles)
    slope_sum = np.where(finite, angles, 0.0).astype(np.float64)
    slope_count = finite.astype(np.float64)
    last_log = time.monotonic()
    while head < tail:
        node = int(queue[head])
        head += 1
        destination = int(receivers[node])
        if destination >= 0:
            area[destination] += area[node]
            slope_sum[destination] += slope_sum[node]
            slope_count[destination] += slope_count[node]
            indegree[destination] -= 1
            if indegree[destination] == 0:
                queue[tail] = destination
                tail += 1
        if log and head % 100000 == 0 and time.monotonic() - last_log > 15:
            log(f'Flow accumulation: {head:,} / {count:,} cells')
            last_log = time.monotonic()
    if head != count:
        raise RuntimeError('Cycle in D8 flow routing')
    outlet = mask & (receivers == -1)
    if area[outlet].sum() != count:
        raise RuntimeError('D8 flow routing did not conserve contributing area')
    beta = np.divide(slope_sum, slope_count, out=np.full(size, np.nan), where=slope_count > 0)
    # Cast before ranking so that tied slopes match the original dataset.
    return area.reshape(valid.shape), beta.reshape(valid.shape).astype(np.float32), int(outlet.sum())


def rank_product(beta, area, eligible):
    score = np.full(beta.shape, np.nan, dtype=np.float32)
    count = int(eligible.sum())
    if count == 0:
        raise ValueError('There are no terrain cells with a complete valid 3 × 3 neighborhood')
    if count == 1:
        score[eligible] = 0.0
    else:
        b = rankdata(beta[eligible].astype(np.float64), method='average')
        a = rankdata(area[eligible].astype(np.float64), method='average')
        score[eligible] = ((b - 1) / (count - 1) * (a - 1) / (count - 1)).astype(np.float32)
    return score


def masked_smooth(score, sigma):
    if sigma == 0:
        return score.copy()
    keep = np.isfinite(score)
    denominator = ndi.gaussian_filter(keep.astype(np.float64), sigma, mode='reflect')
    numerator = ndi.gaussian_filter(np.where(keep, score, 0.0).astype(np.float64), sigma, mode='reflect')
    result = np.full(score.shape, np.nan, dtype=np.float32)
    result[keep] = (numerator[keep] / denominator[keep]).astype(np.float32)
    return np.clip(result, 0.0, 1.0)


def calculate(dem, valid, dx=10.0, dy=10.0, sigma=2.0, log=None):
    """Return a Float32 score array with NaN outside valid support and diagnostics."""
    dem = np.asarray(dem)
    valid = np.asarray(valid, dtype=bool)
    if dem.ndim != 2 or dem.shape != valid.shape or min(dem.shape) < 3:
        raise ValueError('The DEM and mask must describe the same grid, at least 3 × 3 cells')
    if not all(math.isfinite(d) and d > 0 for d in (dx, dy)):
        raise ValueError('Pixel dimensions must be finite positive distances in metres')
    if dem.size > np.iinfo(np.int32).max:
        raise ValueError('The DEM exceeds the supported D8 index range')
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('Gaussian sigma must be finite and non-negative')
    valid = valid & np.isfinite(dem)
    filled, parents = priority_flood(dem, valid, log)
    slope = slope_degrees(filled, valid, dx, dy)
    receivers = d8_receivers(filled, valid, parents, dx, dy)
    del parents
    area, beta, outlets = accumulate(receivers, slope, valid, log)
    eligible = valid & np.isfinite(slope) & np.isfinite(beta) & (slope >= 0)
    if log:
        log('Ranking terrain predictors and smoothing the valid scores')
    score = masked_smooth(rank_product(beta, area, eligible), sigma)
    values = score[eligible]
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise RuntimeError('Computed susceptibility values are outside the expected range [0, 1]')
    report = dict(
        valid_dem_cells=int(valid.sum()),
        valid_susceptibility_cells=int(eligible.sum()),
        valid_dem_boundary_cells_excluded=int((valid & ~eligible).sum()),
        filled_cells=int((filled[valid] > dem[valid]).sum()),
        maximum_fill_m=float((filled[valid] - dem[valid]).max()),
        outlets=outlets,
        outlet_area_cells=int(valid.sum()),
        acyclic=True,
        score_min=float(values.min()),
        score_max=float(values.max()),
        score_mean=float(values.mean()),
        score_std=float(values.std()),
        formula='average_rank_ecdf(upstream_mean_slope) * average_rank_ecdf(contributing_cells)',
        aggregation='pixel',
        gaussian_sigma_pixels=sigma,
        gaussian_sigma_m=[sigma * dx, sigma * dy],
        pixel_size_m=[dx, dy],
        input='whole-scene DEM',
        score_type='relative terrain susceptibility',
    )
    return score, report


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def progress(message):
    print(message, flush=True)


def compute_raster(dem, output, *, sigma=2.0, report=None, memory_limit_gb=6.0):
    """Compute the prior over one DEM and publish a GeoTIFF and optional JSON report."""
    dem = Path(dem).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    report = Path(report).expanduser().absolute() if report is not None else None
    if output.suffix.lower() not in ('.tif', '.tiff'):
        raise ValueError('The output must end in .tif or .tiff')
    destinations = (output,) if report is None else (output, report)
    if len({path.resolve() for path in destinations}) != len(destinations):
        raise ValueError('The raster and report must use different paths')
    for path in destinations:
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Output already exists: {path}')
    if not math.isfinite(memory_limit_gb) or memory_limit_gb <= 0:
        raise ValueError('Memory limit must be finite and positive')
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('Gaussian sigma must be finite and non-negative')

    dem_hash = digest(dem) if report is not None else None
    started = time.monotonic()
    with rasterio.open(dem) as src:
        crs, transform = src.crs, src.transform
        if (src.count != 1 or crs is None or not crs.is_projected or crs.linear_units_factor[1] != 1.0
                or transform.b != 0 or transform.d != 0 or transform.a <= 0 or transform.e >= 0
                or not all(math.isfinite(v) for v in transform[:6])):
            raise ValueError('Expected a single-band DEM on a north-up metre-projected grid')
        width, height = src.width, src.height
        cells = width * height
        if cells > np.iinfo(np.int32).max:
            raise ValueError('The DEM exceeds the supported D8 index range')
        estimated_gb = cells * 160 / 1024**3
        if estimated_gb > memory_limit_gb:
            raise MemoryError(f'Estimated terrain memory {estimated_gb:.2f} GiB exceeds the limit {memory_limit_gb:g} GiB')
        raw = src.read(1)
        valid = (src.read_masks(1) > 0) & np.isfinite(raw)
        if src.nodata is not None:
            valid &= raw != src.nodata
    dx, dy = transform.a, -transform.e
    progress(f'Computing whole-scene susceptibility for {width:,} × {height:,} cells')
    score, diagnostics = calculate(raw, valid, dx=dx, dy=dy, sigma=sigma, log=progress)
    keep = np.isfinite(score)
    diagnostics.update(width=width, height=height, crs=str(crs), transform=list(transform)[:6],
                       elapsed_seconds=round(time.monotonic() - started, 2), estimated_memory_gib=estimated_gb)

    with ExitStack() as stack:
        staged = []
        for path in destinations:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = stack.enter_context(TemporaryDirectory(prefix='.susceptibility-', dir=path.parent))
            staged.append(Path(temporary) / path.name)
        write_raster(
            staged[0], (crs, transform, (height, width)), np.where(keep, score, np.float32(OUTPUT_NODATA))[None],
            ('relative_morphometric_susceptibility',), keep, nodata=OUTPUT_NODATA,
            tags=dict(dem_only='true', formula=diagnostics['formula'], aggregation='pixel',
                      computed_before_cropping='true', gaussian_sigma_pixels=str(sigma), relative_score='true'),
        )
        if report is not None:
            if digest(dem) != dem_hash:
                raise RuntimeError('The source DEM changed during computation')
            diagnostics.update(source_dem=dem.name, source_dem_sha256=dem_hash,
                               output=output.name, output_sha256=digest(staged[0]))
            staged[1].write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        # Linking a complete file prevents concurrently replacing an existing result.
        os.link(staged[0], output)
        if report is not None:
            try:
                os.link(staged[1], report)
            except OSError:
                output.unlink()
                raise
    return diagnostics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dem', type=Path, required=True, help='Whole-scene DEM with elevation in metres')
    parser.add_argument('--output', type=Path, required=True, help='Output one-band Float32 GeoTIFF')
    parser.add_argument('--sigma', type=float, default=2.0, help='Gaussian width in pixels (default: 2)')
    parser.add_argument('--report', type=Path, help='Optional JSON diagnostics and file hashes')
    parser.add_argument('--memory-limit-gb', type=float, default=6.0, help='Estimated memory limit in GiB (default: 6)')
    args = parser.parse_args(argv)
    try:
        result = compute_raster(args.dem, args.output, sigma=args.sigma, report=args.report,
                                memory_limit_gb=args.memory_limit_gb)
    except (OSError, ValueError, MemoryError, RuntimeError) as error:
        parser.exit(1, f'{parser.prog}: {error}\n')
    progress(f'Wrote {args.output} ({result["valid_susceptibility_cells"]:,} valid cells)')


if __name__ == '__main__':
    main()
