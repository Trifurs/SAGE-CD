"""Reproject a geospatial input onto the exact grid of a reference raster."""

import argparse
from pathlib import Path

import numpy as np
import rasterio
from rasterio.warp import Resampling, reproject

from ._raster import OPTICAL_BANDS, read_grid, write_raster


ROLES = ('optical', 'label', 'mask', 'dem', 'prior')


def optical_indexes(src, indexes):
    if indexes is None:
        names = [str(name or '').strip().upper() for name in src.descriptions]
        if any(names.count(band) != 1 for band in OPTICAL_BANDS):
            raise ValueError('Name the six optical bands or supply their source indexes with --bands')
        indexes = [names.index(band)+1 for band in OPTICAL_BANDS]
    if len(set(indexes)) != len(OPTICAL_BANDS) or any(i not in src.indexes for i in indexes):
        raise ValueError('Supply six distinct, valid one-based optical source band indexes')
    return indexes


def align(source, reference, output, kind, *, indexes=None, resampling=None):
    if kind not in ROLES:
        raise ValueError('Unknown input role: ' + kind)
    grid = read_grid(reference)
    dst_crs, dst_transform, shape = grid
    continuous = kind in ('dem', 'prior')
    method = resampling or ('bilinear' if kind == 'dem' else 'nearest')
    if method != 'nearest' and not continuous:
        raise ValueError('Use nearest resampling for optical byte values, labels and masks')
    if indexes is not None and kind != 'optical':
        raise ValueError('--bands applies to optical input')

    with rasterio.open(source) as src:
        if src.crs is None or src.transform.is_degenerate:
            raise ValueError('Source raster requires a CRS and an invertible affine transform')
        if kind == 'optical':
            indexes = optical_indexes(src, indexes)
            if any(src.dtypes[i-1] != 'uint8' for i in indexes):
                raise ValueError('Optical source bands must already be scaled to UInt8')
        else:
            if src.count != 1:
                raise ValueError('This input role requires a single source band')
            indexes = [1]
        data = src.read(indexes)
        valid = (src.read_masks(indexes) > 0).all(axis=0) & np.isfinite(data).all(axis=0)
        warp = dict(src_crs=src.crs, src_transform=src.transform,
                    dst_crs=dst_crs, dst_transform=dst_transform)

    if kind == 'label' and not np.issubdtype(data.dtype, np.integer):
        raise ValueError('Use an integer raster for class labels')
    if kind == 'mask' and not np.isin(data[:, valid], (0, 1)).all():
        raise ValueError('A validity mask must use 0 and 1')
    if kind == 'prior' and ((data[:, valid] < 0) | (data[:, valid] > 1)).any():
        raise ValueError('Valid susceptibility scores must lie in [0, 1]')

    support = np.zeros(shape, dtype='uint8')
    reproject(valid.astype('uint8'), support, dst_nodata=0, resampling=Resampling.nearest, **warp)
    output_dtype = 'float32' if continuous else ('uint8' if kind == 'mask' else data.dtype)
    aligned = np.empty((len(indexes), *shape), dtype=output_dtype)
    for band, dest in zip(data, aligned, strict=True):
        if continuous:
            values = np.where(valid, band, np.nan).astype('float32')
            reproject(values, dest, src_nodata=np.nan, dst_nodata=np.nan,
                      resampling=Resampling[method], **warp)
        else:
            reproject(band, dest, dst_nodata=0, resampling=Resampling.nearest, **warp)
    valid_out = (support == 1) & np.isfinite(aligned).all(axis=0)
    if not valid_out.any():
        raise ValueError('No valid source cells intersect the reference grid')
    nodata = -9999.0 if kind == 'prior' else None
    aligned[:, ~valid_out] = nodata if nodata is not None else 0
    descriptions = OPTICAL_BANDS if kind == 'optical' else ({'mask': 'valid', 'prior': 'susceptibility'}.get(kind, kind),)
    write_raster(output, grid, aligned, descriptions, valid_out, nodata=nodata,
                 tags={'preparation_role': kind, 'resampling': method})
    return int(valid_out.sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Raster defining the target grid')
    parser.add_argument('--output', type=Path, required=True, help='New GeoTIFF path')
    parser.add_argument('--kind', choices=ROLES, required=True)
    parser.add_argument('--bands', type=int, nargs=6, metavar='INDEX',
                        help='One-based source indexes in output order B2 B3 B4 B8 B11 B12')
    parser.add_argument('--resampling', choices=('nearest', 'bilinear'), help='Bilinear is available for DEM and prior')
    args = parser.parse_args(argv)
    try:
        count = align(args.source, args.reference, args.output, args.kind,
                      indexes=args.bands, resampling=args.resampling)
    except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')
    print(f'Wrote {args.output} with {count:,} valid cells')


if __name__ == '__main__':
    main()
