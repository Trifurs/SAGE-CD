"""Crop aligned landslide scenes and write a SAGE-CD dataset manifest."""

import argparse
from contextlib import ExitStack
import hashlib
import json
import math
from pathlib import Path
import random
import re
import tempfile

import numpy as np
import rasterio
from rasterio.windows import Window

from ._raster import (OPTICAL_BANDS as BANDS, RANDOM_SPLIT_POLICY, REPLAY_SPLIT_POLICY, SPLITS,
                      check_disjoint_patches, read_grid, require_disjoint_scene_grids)

ROLES = {'before': 'data/before', 'after': 'data/after',
         'susceptibility': 'data/susceptibility', 'label': 'label', 'valid': 'masks/valid'}
PRIOR_NODATA = -9999.0


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', value):
        raise ValueError(f'Invalid event or patch identifier: {value!r}')
    return value


def read_scenes(source):
    rows = read_json(source)['scenes']
    if not isinstance(rows, list) or not rows:
        raise ValueError('The scene file must contain a nonempty scenes list')
    scenes = {}
    for row in rows:
        event = identifier(row['event'])
        if event in scenes:
            raise ValueError(f'Duplicate event: {event}')
        code = row.get('positive_code', 1)
        if type(code) is not int or code not in (1, 255):
            raise ValueError(f'positive_code must be 1 or 255: {event}')
        paths = {role: (source.parent / Path(row[role]).expanduser()).resolve()
                 for role in ROLES if role != 'valid' or row.get('valid') is not None}
        scenes[event] = (paths, code)
    return dict(sorted(scenes.items()))


def read_selection(path, scenes):
    manifest = read_json(path)
    if manifest.get('complete') is not True or type(manifest.get('crop_size')) is not int:
        raise ValueError('Expected a complete selection manifest with an integer crop_size')
    selection = {event: [] for event in scenes}
    ids, locations = set(), set()
    for source in manifest['patches']:
        patch = {key: source[key] for key in ('id', 'event', 'row', 'col', 'split')}
        for key in ('grid_row', 'grid_col', 'valid_pixels', 'positive_pixels'):
            if key in source:
                patch[key] = source[key]
        name, event, row, col, split = (patch[key] for key in ('id', 'event', 'row', 'col', 'split'))
        identifier(name)
        if event not in selection or split not in SPLITS:
            raise ValueError(f'Unknown event or split in selection: {name}')
        if any(type(offset) is not int or offset < 0 for offset in (row, col)):
            raise ValueError(f'Invalid selected coordinate: {name}')
        location = (event, row, col)
        if name in ids or location in locations:
            raise ValueError(f'Duplicate selected patch or coordinate: {name}')
        ids.add(name)
        locations.add(location)
        selection[event].append(patch)
    if any(not rows for rows in selection.values()):
        raise ValueError('Selection must contain patches for every supplied event')
    return manifest['crop_size'], selection


class Scene:
    """Read scene-level masks once and stream optical pixel values by window."""

    def __init__(self, stack, event, paths, positive_code):
        self.event = event
        self.inputs = {role: stack.enter_context(rasterio.open(path)) for role, path in paths.items()}
        self.reference = self.inputs['before']
        transform = self.reference.transform
        crs = self.reference.crs
        if (crs is None or not crs.is_projected or crs.linear_units_factor[1] != 1
                or transform.a <= 0 or transform.e >= 0 or transform.b != 0 or transform.d != 0):
            raise ValueError(f'Expected a north-up metre-projected grid: {event}')
        self.height, self.width = self.reference.shape
        for role, src in self.inputs.items():
            if (src.shape != self.reference.shape or src.crs != crs or src.transform != transform):
                raise ValueError(f'Grid mismatch: {event} {role}')
            if role in ('before', 'after'):
                if src.count != len(BANDS) or src.dtypes != ('uint8',) * len(BANDS) or src.descriptions != BANDS:
                    raise ValueError(f'Expected six named UInt8 bands in B2/B3/B4/B8/B11/B12 order: {event} {role}')
            elif src.count != 1:
                raise ValueError(f'Expected one band: {event} {role}')

        label_src = self.inputs['label']
        label = label_src.read(1)
        label_valid = label_src.read_masks(1) != 0
        if not np.isin(label[label_valid], (0, positive_code)).all():
            raise ValueError(f'Label uses values other than 0 and positive_code on its valid domain: {event}')
        self.label = ((label == positive_code) & label_valid).astype(np.uint8)
        self.observed = label_valid
        for role in ('before', 'after'):
            self.observed &= np.all(self.inputs[role].read_masks() != 0, axis=0)
        if 'valid' in self.inputs:
            common_src = self.inputs['valid']
            common = common_src.read(1)
            common_valid = common_src.read_masks(1) != 0
            if not np.isin(common[common_valid], (0, 1)).all():
                raise ValueError(f'Optional valid raster must be binary 0/1: {event}')
            self.observed &= common_valid & (common == 1)

        prior_src = self.inputs['susceptibility']
        if prior_src.dtypes != ('float32',):
            raise ValueError(f'Expected a Float32 susceptibility raster: {event}')
        self.prior = prior_src.read(1)
        self.prior_valid = prior_src.read_masks(1) != 0
        values = self.prior[self.prior_valid]
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f'Susceptibility values on its valid domain must be finite and in [0, 1]: {event}')
        self.prior[~self.prior_valid] = PRIOR_NODATA
        self.valid = self.observed & self.prior_valid

    def counts(self, row, col, size):
        if row + size > self.height or col + size > self.width:
            raise ValueError(f'Patch at ({row}, {col}) is outside {self.event}')
        tile = np.s_[row:row+size, col:col+size]
        return int(self.label[tile].sum()), int(self.valid[tile].sum())

    def candidates(self, size, stride):
        for i, row in enumerate(range(0, self.height - size + 1, stride), 1):
            for j, col in enumerate(range(0, self.width - size + 1, stride), 1):
                positive, valid = self.counts(row, col, size)
                yield dict(id=f'{self.event}_{i}_{j}', event=self.event, row=row, col=col,
                           grid_row=i, grid_col=j, positive_pixels=positive, valid_pixels=valid)

    def write(self, root, patch, size):
        row, col = patch['row'], patch['col']
        tile = np.s_[row:row+size, col:col+size]
        window = Window(col, row, size, size)
        transform = self.reference.window_transform(window)
        arrays = {'label': self.label[tile][None], 'valid': self.valid[tile][None].astype(np.uint8),
                  'susceptibility': self.prior[tile][None]}
        for role in ('before', 'after'):
            arrays[role] = self.inputs[role].read(window=window)
        patch['paths'] = {}
        for role, folder in ROLES.items():
            relative = f'{folder}/{patch["id"]}.tif'
            patch['paths'][role] = relative
            data = arrays[role]
            nodata = PRIOR_NODATA if role == 'susceptibility' else None
            with rasterio.open(root/relative, 'w', driver='GTiff', count=data.shape[0], height=size,
                               width=size, transform=transform, crs=self.reference.crs, dtype=data.dtype,
                               nodata=nodata, compress='deflate') as dst:
                dst.write(data)
                dst.descriptions = BANDS if role in ('before', 'after') else (role,)
                if role in ('before', 'after'):
                    dst.write_mask(self.observed[tile].astype(np.uint8) * 255)
                elif role == 'susceptibility':
                    dst.write_mask(self.prior_valid[tile].astype(np.uint8) * 255)


def filtered_patches(scene, size, stride, minimum_ratio, maximum_background, minimum_valid, seed, split_seed):
    positives, low_positive = [], []
    area = size**2
    for patch in scene.candidates(size, stride):
        if patch['valid_pixels'] / area >= minimum_valid:
            pool = positives if patch['positive_pixels'] / area >= minimum_ratio else low_positive
            pool.append(patch)
    if not positives:
        raise ValueError(f'No eligible positive patches: {scene.event}')
    low_positive.sort(key=lambda patch: patch['id'])
    quota = math.floor(len(positives) * maximum_background / (1 - maximum_background) + 1e-10)
    count = min(quota, len(low_positive))
    choices = np.random.default_rng(seed).choice(len(low_positive), size=count, replace=False) if count else []
    selected = sorted(positives + [low_positive[i] for i in choices], key=lambda patch: patch['id'])
    if len(selected) < len(SPLITS):
        raise ValueError(f'At least three eligible patches are required for train, validation and test: {scene.event}')
    sequence = list(range(len(selected)))
    random.Random(split_seed).shuffle(sequence)
    train_end = min(len(sequence) - 2, len(sequence) * 70 // 100)
    val_end = train_end + max(1, len(sequence) * 15 // 100)
    for split, indices in zip(SPLITS, (sequence[:train_end], sequence[train_end:val_end], sequence[val_end:])):
        for index in indices:
            selected[index]['split'] = split
    return selected


def write_splits(directory, patches):
    directory.mkdir(parents=True)
    counts = {}
    for split in SPLITS:
        ids = sorted(patch['id'] for patch in patches if patch['split'] == split)
        (directory/f'{split}.txt').write_text(''.join(f'{name}\n' for name in ids), encoding='utf-8')
        counts[split] = len(ids)
    return counts


def seal(root):
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                digest = hashlib.sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b''):
                    digest.update(block)
            files[path.relative_to(root).as_posix()] = dict(bytes=path.stat().st_size, sha256=digest.hexdigest())
    write_json(root/'DATASET_HASHES.json', dict(algorithm='sha256', files=files))


def build(args):
    scenes = read_scenes(args.scenes.expanduser().resolve())
    legacy = getattr(args, 'allow_legacy_overlap', False)
    if legacy and not args.selection:
        raise ValueError('--allow-legacy-overlap requires --selection')
    if args.selection:
        size, selection = read_selection(args.selection.expanduser(), scenes)
        if args.crop_size is not None and args.crop_size != size:
            raise ValueError('--crop-size differs from the selection manifest')
    else:
        size, selection = args.crop_size if args.crop_size is not None else 256, None
    stride = size if args.stride is None else args.stride
    if size < 1 or (selection is None and stride < size):
        raise ValueError('Expected a positive crop size and stride at least as large as the crop')
    if not (0 <= args.min_landslide_ratio <= 1 and 0 <= args.max_background_ratio < 1
            and 0 < args.minimum_valid_ratio <= 1 and args.seed >= 0):
        raise ValueError('Invalid selection threshold or seed')

    if not legacy:
        if selection is not None:
            check_disjoint_patches((patch for patches in selection.values() for patch in patches), size)
        grids = []
        for event, (paths, _) in scenes.items():
            crs, transform, (height, width) = read_grid(paths['before'])
            grids.append(dict(event=event, height=height, width=width, crs=str(crs), transform=list(transform)[:6]))
        require_disjoint_scene_grids(grids)

    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    all_patches, summaries = [], []
    with tempfile.TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as scratch:
        root = Path(scratch)/'dataset'
        for folder in ROLES.values():
            (root/folder).mkdir(parents=True, exist_ok=True)
        with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
            for index, (event, (paths, code)) in enumerate(scenes.items()):
                with ExitStack() as stack:
                    scene = Scene(stack, event, paths, code)
                    selected = (selection[event] if selection is not None else
                                filtered_patches(scene, size, stride, args.min_landslide_ratio,
                                                 args.max_background_ratio, args.minimum_valid_ratio,
                                                 args.seed+index, args.split_seed+index))
                    for patch in selected:
                        positive, valid = scene.counts(patch['row'], patch['col'], size)
                        if not valid or (positive, valid) != (patch.get('positive_pixels', positive),
                                                            patch.get('valid_pixels', valid)):
                            raise ValueError(f'Counts differ from selection or patch has no valid pixels: {patch["id"]}')
                        patch.update(positive_pixels=positive, valid_pixels=valid,
                                     landslide_ratio=positive/size**2, valid_ratio=valid/size**2)
                        scene.write(root, patch, size)
                    counts = write_splits(root/'splits'/'events'/event, selected)
                    summaries.append(dict(event=event, width=scene.width, height=scene.height,
                                          crs=str(scene.reference.crs), transform=list(scene.reference.transform)[:6],
                                          split_counts=counts, selected_tiles=len(selected)))
                    all_patches.extend(selected)
        joint = root/'splits'/'joint'
        counts = write_splits(joint, all_patches)
        if not all(counts.values()):
            raise ValueError('The joint train, validation and test splits must each contain a patch')
        policy = RANDOM_SPLIT_POLICY
        if selection is not None:
            policy = 'selection_manifest' if legacy else REPLAY_SPLIT_POLICY
        if not legacy:
            events = {split: sorted({patch['event'] for patch in all_patches if patch['split'] == split})
                      for split in SPLITS}
            write_json(joint/'protocol.json', dict(name=policy, counts=counts, events=events,
                                                  spatially_independent=True))
        manifest = dict(complete=True, crop_size=size, bands=list(BANDS), total_samples=len(all_patches),
                        label_codes={'background': 0, 'landslide': 1}, patches=all_patches,
                        split_policy=policy, overlap_between_splits_possible=legacy)
        if selection is None:
            manifest.update(stride=stride, minimum_overlap=0,
                            min_landslide_ratio=args.min_landslide_ratio,
                            max_background_ratio=args.max_background_ratio, minimum_valid_ratio=args.minimum_valid_ratio,
                            seed=args.seed, split_seed=args.split_seed)
        write_json(root/'manifest.json', manifest)
        write_json(root/'event_summary.json', summaries)
        seal(root)
        if output.exists():
            raise FileExistsError(f'Output already exists: {output}')
        root.rename(output)
    return len(all_patches)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', required=True, type=Path, help='JSON manifest of aligned source scenes')
    parser.add_argument('--output', required=True, type=Path, help='New dataset directory')
    parser.add_argument('--selection', type=Path, help='Replay IDs, coordinates and split roles from a prepared manifest')
    parser.add_argument('--allow-legacy-overlap', action='store_true',
                        help='Replay a historical --selection without enforcing spatial independence')
    parser.add_argument('--crop-size', type=int, help='Patch width/height. Defaults to 256 or the selection crop size')
    parser.add_argument('--stride', type=int, help='Fixed patch spacing (defaults to crop size)')
    parser.add_argument('--min-landslide-ratio', type=float, default=.01)
    parser.add_argument('--max-background-ratio', type=float, default=.30)
    parser.add_argument('--minimum-valid-ratio', type=float, default=.90)
    parser.add_argument('--seed', type=int, default=114514)
    parser.add_argument('--split-seed', type=int, default=42)
    args = parser.parse_args(argv)
    try:
        count = build(args)
    except (ValueError, OSError, KeyError, TypeError, rasterio.errors.RasterioError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')
    print(f'Saved {count} patches to {args.output.expanduser().resolve()}')


if __name__ == '__main__':
    main()
