"""Read-only source and split checks shared by loading and experiment receipts."""
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.data_preparation._raster import (OPTICAL_BANDS, RANDOM_SPLIT_POLICY, REPLAY_SPLIT_POLICY, SPLITS,
                                            check_disjoint_patches, require_disjoint_scene_grids)


ROLES = ('before', 'after', 'susceptibility', 'label', 'valid')


def dataset_path(root, relative):
    root = Path(root).expanduser().resolve()
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Path escapes dataset root: {relative}')
    return path


def validate_manifest(manifest):
    if manifest.get('complete') is not True:
        raise ValueError('Dataset manifest is incomplete')
    crop = manifest.get('crop_size')
    if type(crop) is not int or crop < 1:
        raise ValueError('crop_size must be a positive integer')
    if tuple(manifest.get('bands', ())) != OPTICAL_BANDS:
        raise ValueError(f'Expected optical band order {OPTICAL_BANDS}')
    rows = manifest.get('patches')
    if not isinstance(rows, list) or not rows:
        raise ValueError('Manifest must contain patches')
    if manifest.get('total_samples', len(rows)) != len(rows):
        raise ValueError('Manifest total_samples does not match patches')
    ids, positions, paths = set(), set(), set()
    for row in rows:
        sample_id, event = row.get('id'), row.get('event')
        if not isinstance(sample_id, str) or not sample_id or sample_id in ids:
            raise ValueError(f'Empty or duplicate sample ID: {sample_id}')
        if not isinstance(event, str) or not event:
            raise ValueError(f'Missing event: {sample_id}')
        ids.add(sample_id)
        if any(type(row.get(k)) is not int or row[k] < 0 for k in ('row', 'col')):
            raise ValueError(f'Patch offsets must be nonnegative integers: {sample_id}')
        position = (event, row['row'], row['col'])
        if position in positions:
            raise ValueError(f'Duplicate geographic patch: {sample_id}')
        positions.add(position)
        for role in ROLES:
            path = row.get('paths', {}).get(role)
            if not isinstance(path, str) or not path or Path(path).is_absolute():
                raise ValueError(f'Missing or nonrelative {role} path: {sample_id}')
            if path in paths:
                raise ValueError(f'Reused raster path: {sample_id}: {path}')
            paths.add(path)
        for key in ('valid_pixels', 'positive_pixels'):
            count = row.get(key)
            if count is not None and (type(count) is not int or not 0 <= count <= crop * crop):
                raise ValueError(f'Invalid {key}: {sample_id}')
    return {row['id']: row for row in rows}


def audit_split(root, split_dir=None, manifest=None, *, require_disjoint_patches=False):
    """Check membership, and verify scene and patch footprints for strict splits."""
    if type(require_disjoint_patches) is not bool:
        raise ValueError('require_disjoint_patches must be a boolean')
    root = Path(root).expanduser().resolve()
    manifest = manifest or json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    lookup = validate_manifest(manifest)
    directory = Path(split_dir).expanduser().resolve() if split_dir else root / 'splits/joint'
    memberships = {}
    for role in SPLITS:
        ids = [x.strip() for x in (directory / f'{role}.txt').read_text(encoding='utf-8').splitlines() if x.strip()]
        if not ids:
            raise ValueError(f'Empty split: {role}')
        if len(ids) != len(set(ids)):
            raise ValueError(f'Duplicate IDs in {role}')
        if not set(ids) <= lookup.keys():
            raise ValueError(f'Unknown IDs in {role}')
        memberships[role] = ids
    pairs = (('train', 'val'), ('train', 'test'), ('val', 'test'))
    for a, b in pairs:
        if set(memberships[a]) & set(memberships[b]):
            raise ValueError(f'IDs shared by {a} and {b}')
    # Event-specific lists, when supplied, cover that complete event only.
    event_directory = root / 'splits/events'
    expected = {k for k, row in lookup.items() if row['event'] == directory.name} if directory.parent == event_directory else set(lookup)
    observed = set().union(*(set(ids) for ids in memberships.values()))
    if observed != expected:
        raise ValueError(f'Split lists do not cover their manifest scope: missing={len(expected-observed)}, extra={len(observed-expected)}')
    events = {s: sorted({lookup[k]['event'] for k in ids}) for s, ids in memberships.items()}
    event_independent = all(not (set(events[a]) & set(events[b])) for a, b in pairs)
    protocol_path = directory / 'protocol.json'
    metadata = json.loads(protocol_path.read_text(encoding='utf-8')) if protocol_path.exists() else None
    checked_policies = (RANDOM_SPLIT_POLICY, REPLAY_SPLIT_POLICY)
    strict = (require_disjoint_patches or (metadata or {}).get('name') in checked_policies
              or manifest.get('split_policy') in checked_policies)
    crop = manifest['crop_size']
    overlap = {f'{a}_{b}': 0 for a, b in pairs}
    if strict:
        summaries = json.loads((root / 'event_summary.json').read_text(encoding='utf-8'))
        if {row['event'] for row in summaries} != {row['event'] for row in lookup.values()}:
            raise ValueError('event_summary.json events differ from manifest')
        require_disjoint_scene_grids(summaries)
        check_disjoint_patches((row for sample_id, row in lookup.items() if sample_id in observed), crop)
    else:
        for a, b in pairs:
            for event in set(events[a]) & set(events[b]):
                left = np.array([(lookup[k]['row'], lookup[k]['col']) for k in memberships[a] if lookup[k]['event'] == event])
                right = np.array([(lookup[k]['row'], lookup[k]['col']) for k in memberships[b] if lookup[k]['event'] == event])
                overlap[f'{a}_{b}'] += int(np.count_nonzero((np.abs(left[:, None] - right[None, :]) < crop).all(axis=-1)))
    counts = {s: len(ids) for s, ids in memberships.items()}
    if metadata is not None:
        if 'counts' in metadata and metadata['counts'] != counts:
            raise ValueError('protocol.json counts differ from split lists')
        if 'events' in metadata and metadata['events'] != events:
            raise ValueError('protocol.json events differ from split lists')
        event_fields = ('test_event', 'validation_event', 'training_events')
        if any(key in metadata for key in event_fields):
            if not all(key in metadata for key in event_fields):
                raise ValueError('Incomplete event-held-out protocol metadata')
            expected_events = {'train': sorted(metadata['training_events']), 'val': [metadata['validation_event']], 'test': [metadata['test_event']]}
            if events != expected_events or any(set(events[a]) & set(events[b]) for a, b in pairs):
                raise ValueError('protocol.json event-held-out claims contradict split lists')
        if metadata.get('spatially_independent') is True and any(overlap.values()):
            raise ValueError('protocol.json claims spatial independence despite overlapping patches')
    return dict(directory=str(directory), counts=counts, events=events,
                complete_manifest_coverage=observed == set(lookup),
                event_independent=event_independent,
                spatially_independent=not any(overlap.values()),
                overlap_patch_pairs=overlap,
                disjoint_footprints_verified=strict,
                spatial_check=('disjoint scene bounds and patch footprints' if strict else
                               'intersection of patch footprints within each event'),
                metadata=metadata, memberships=memberships)


def verify_dataset_snapshot(root):
    """Hash current core bytes and reject stale/missing audit receipts.

    Call once at experiment startup and reuse the returned receipt. No data is
    written and no cross-process cache can hide later changes to a source file.
    """
    root = Path(root).expanduser().resolve()
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    validate_manifest(manifest)
    snapshot = json.loads((root / 'DATASET_HASHES.json').read_text(encoding='utf-8'))
    if snapshot.get('algorithm') != 'sha256' or not isinstance(snapshot.get('files'), dict):
        raise ValueError('Expected a SHA256 DATASET_HASHES.json file receipt')
    core = {'manifest.json', 'event_summary.json'}
    core.update(path for row in manifest['patches'] for path in row['paths'].values())
    files = {}
    for relative in sorted(core):
        expected = snapshot['files'].get(relative)
        if not isinstance(expected, dict):
            raise ValueError(f'Core file missing from DATASET_HASHES.json: {relative}')
        path = dataset_path(root, relative)
        if not path.is_file() or path.stat().st_size != expected.get('bytes'):
            raise ValueError(f'Dataset file missing or size differs from snapshot: {relative}')
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        actual = {'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
        if actual != expected:
            raise ValueError(f'Dataset SHA256 differs from snapshot: {relative}')
        files[relative] = actual
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(algorithm='sha256', files=files, core_sha256=digest)
