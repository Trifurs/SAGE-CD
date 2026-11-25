"""Rasterize a landslide polygon GeoJSON onto a reference raster grid."""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom

from ._raster import read_grid, write_raster


def burn_labels(inventory, reference, output, *, source_crs=None, valid_mask=None):
    grid = read_grid(reference)
    crs, transform, shape = grid
    document = json.loads(Path(inventory).read_text(encoding='utf-8-sig'))
    if not isinstance(document, dict) or document.get('type') != 'FeatureCollection':
        raise ValueError('The inventory must be a GeoJSON FeatureCollection of polygons')
    if 'crs' in document and source_crs is None:
        raise ValueError('Provide --source-crs for GeoJSON with a custom CRS declaration')
    features = document.get('features')
    if not isinstance(features, list):
        raise ValueError('GeoJSON requires a features array')
    geometry = []
    for i, feature in enumerate(features, 1):
        polygon = feature.get('geometry') if isinstance(feature, dict) else None
        if not isinstance(polygon, dict) or polygon.get('type') not in ('Polygon', 'MultiPolygon'):
            raise ValueError(f'Inventory feature {i} requires Polygon or MultiPolygon geometry')
        geometry.append(transform_geom(source_crs or 'OGC:CRS84', crs, polygon))
    labels = (rasterize(geometry, out_shape=shape, transform=transform, fill=0,
                        default_value=1, all_touched=False, dtype='uint8', skip_invalid=False)
              if geometry else np.zeros(shape, dtype='uint8'))
    if valid_mask is None:
        valid = np.ones(shape, dtype=bool)
    else:
        with rasterio.open(valid_mask) as mask:
            if mask.count != 1 or (mask.crs, mask.transform, mask.shape) != grid:
                raise ValueError('Validity mask must be a single band on the reference grid')
            values = mask.read(1)
            observed = mask.read_masks(1) > 0
            if not np.isin(values[observed], (0, 1)).all():
                raise ValueError('Validity mask must use 0 and 1')
            valid = (values == 1) & observed
    labels[~valid] = 0
    write_raster(output, grid, labels[None], ('label',), valid, tags={'rasterization': 'pixel_center'})
    return int(labels.sum())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True, help='Landslide polygon GeoJSON')
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='New binary label GeoTIFF')
    parser.add_argument('--source-crs', help='Inventory CRS when it differs from WGS 84 longitude and latitude')
    parser.add_argument('--valid-mask', type=Path, help='Optional 0/1 mask of the label observation domain')
    args = parser.parse_args(argv)
    try:
        count = burn_labels(args.inventory, args.reference, args.output,
                            source_crs=args.source_crs, valid_mask=args.valid_mask)
    except (ValueError, OSError, rasterio.errors.RasterioError) as exc:
        parser.exit(2, f'{parser.prog}: {exc}\n')
    print(f'Wrote {args.output} with {count:,} landslide cells')


if __name__ == '__main__':
    main()
