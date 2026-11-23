"""Export original-patch predictions and reproducible supplemental evidence.

The worker never trains, changes a threshold, crops a new inference ROI, or
uses labels as model input. Each endpoint is exported separately; shared
assets preserve the original observed prior even for neutral/shuffled models.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import rasterio
from rasterio.transform import Affine

from metrics import BinaryMetrics, MosaicAccumulator

SCHEMA_VERSION = 1
SEEDS = (42, 123, 2026, 3407, 777)
PRIOR_EDGES = (0., .05, .1, .2, .4, .6, .8, 1.)
AREA_EDGES = (0., 1000., 5000., 10000., 50000., float('inf'))
ELONGATION_EDGES = (1., 2., 3., 5., 10., float('inf'))
COMPACTNESS_EDGES = (0., .1, .2, .4, .6, .8, 1.000001)
SPECTRAL_EDGES = (0., .05, .1, .2, .4, .6, .8, 1.000001)


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


@contextmanager
def output_lock(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@contextmanager
def atomic_directory(path):
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'Nonempty output cannot be overwritten: {path}')
    temporary = Path(tempfile.mkdtemp(prefix='.' + path.name + '-', dir=path.parent))
    try:
        yield temporary
        if path.exists():
            path.rmdir()
        temporary.rename(path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def checked_inputs(probability, label, valid=None):
    probability, label = np.asarray(probability), np.asarray(label)
    valid = label != -100 if valid is None else np.asarray(valid, dtype=bool)
    if probability.shape != label.shape or valid.shape != label.shape:
        raise ValueError('Probability, label and valid shapes must agree')
    if not valid.any():
        raise ValueError('No valid observations')
    p, y = probability[valid], label[valid]
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Valid pixels require finite probabilities in [0,1] and binary labels')
    return p.astype(np.float64), y.astype(bool), valid


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def probability_metrics(probability, label, valid=None, *, thresholds=None, ece_bins=20,
                        log_epsilon=1e-7):
    """Return JSON-safe metrics and exact, unsampled PR arrays.

    Calibration bins refer to foreground probability, not maximum class
    confidence. Threshold operating points use >=, including exact ties.
    NLL alone clips probabilities to the declared epsilon.
    """
    p, y, _ = checked_inputs(probability, label, valid)
    if type(ece_bins) is not int or ece_bins < 1:
        raise ValueError('ece_bins must be a positive integer')
    if not 0 < log_epsilon < .5:
        raise ValueError('log_epsilon must lie in (0,.5)')
    grid = np.asarray(np.linspace(0, 1, 101) if thresholds is None else thresholds, dtype=float)
    if grid.ndim != 1 or not len(grid) or not np.isfinite(grid).all() or ((grid < 0) | (grid > 1)).any():
        raise ValueError('Threshold grid must be finite and within [0,1]')
    order = np.argsort(-p, kind='stable')
    score, truth = p[order], y[order]
    end = np.r_[np.flatnonzero(score[1:] != score[:-1]), len(score) - 1]
    cumulative = np.cumsum(truth, dtype=np.int64)
    tp = cumulative[end]
    fp = end + 1 - tp
    positive, negative = int(y.sum()), int((~y).sum())
    precision = tp / (tp + fp)
    recall = tp / positive if positive else np.zeros_like(precision)
    ap = float(np.sum(np.diff(np.r_[0., recall]) * precision)) if positive else None
    pr_auc = float(np.trapezoid(np.r_[1., precision], np.r_[0., recall])) if positive else None
    exact = dict(threshold=score[end].astype(np.float32), precision=precision,
                 recall=recall if positive else np.full_like(recall, np.nan), tp=tp, fp=fp,
                 positive_pixels=np.array(positive), negative_pixels=np.array(negative))
    ascending = score[::-1]
    prefix = np.r_[0, np.cumsum(truth[::-1], dtype=np.int64)]
    operating = []
    for threshold in grid:
        first = int(np.searchsorted(ascending, threshold, side='left'))
        true_positive = positive - int(prefix[first])
        false_positive = len(p) - first - true_positive
        false_negative = positive - true_positive
        true_negative = negative - false_positive
        operating.append(dict(threshold=float(threshold), tp=true_positive, fp=false_positive,
            fn=false_negative, tn=true_negative, precision=ratio(true_positive, true_positive + false_positive),
            recall=ratio(true_positive, positive), iou=ratio(true_positive, true_positive + false_positive + false_negative),
            f1=ratio(2 * true_positive, 2 * true_positive + false_positive + false_negative)))
    bins = np.minimum((p * ece_bins).astype(np.int64), ece_bins - 1)
    counts = np.bincount(bins, minlength=ece_bins)
    sums = np.bincount(bins, weights=p, minlength=ece_bins)
    positives = np.bincount(bins, weights=y, minlength=ece_bins)
    calibration, ece = [], 0.
    for i, n in enumerate(counts):
        mean = ratio(sums[i], n)
        frequency = ratio(positives[i], n)
        gap = abs(mean - frequency) if n else None
        if n:
            ece += n / len(p) * gap
        calibration.append(dict(lower=i / ece_bins, upper=(i + 1) / ece_bins,
            upper_inclusive=i == ece_bins - 1, count=int(n), positive_pixels=int(positives[i]),
            mean_probability=mean, foreground_frequency=frequency, absolute_gap=gap))
    clipped = np.clip(p, log_epsilon, 1 - log_epsilon)
    summary = dict(valid_pixels=len(p), positive_pixels=positive, negative_pixels=negative,
        average_precision=ap, pr_trapezoidal_auc=pr_auc,
        brier_score=float(np.mean((p - y) ** 2)),
        negative_log_likelihood=float(-np.mean(y * np.log(clipped) + (~y) * np.log1p(-clipped))),
        nll_clip_epsilon=log_epsilon, ece=float(ece), ece_bins=calibration,
        calibration_definition='equal-width foreground-probability bins, final bin inclusive',
        threshold_response=operating, positive_class='landslide',
        pr_definition='exact distinct-score thresholds; AP is the precision-weighted recall increment sum',
        uncertainty_note='No pixel-independent confidence interval; spatial observations are dependent')
    return summary, exact


def metric_counts(probability, label, valid, threshold=.5):
    metric = BinaryMetrics(threshold)
    metric.update(np.asarray(probability), np.where(valid, label, -100))
    return metric.compute()


def strata_metrics(probability, label, valid, field, edges, threshold=.5):
    result = []
    for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        selected = valid & (field >= lower) & ((field <= upper) if i == len(edges) - 2 else (field < upper))
        metric = BinaryMetrics(threshold)
        metric.update(probability[selected], label[selected])
        result.append(dict(lower=float(lower), upper=float(upper), final_upper_inclusive=i == len(edges) - 2,
                           metrics=metric.compute()))
    return result


def _spatial_dependencies():
    try:
        from scipy import ndimage
        from scipy.optimize import linear_sum_assignment
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
    except ImportError as error:
        raise RuntimeError('Spatial evidence requires scipy; install requirements-evidence.txt') from error
    return ndimage, linear_sum_assignment, coo_matrix, connected_components


def component_properties(mask, valid, pixel_size=(10., 10.), *, prior=None, spectral=None):
    """Eight-connected proxy objects; perimeter uses physical cell-edge lengths."""
    ndi, _, _, _ = _spatial_dependencies()
    mask, valid = np.asarray(mask, bool), np.asarray(valid, bool)
    if mask.shape != valid.shape or mask.ndim != 2:
        raise ValueError('Component masks must have equal two-dimensional shape')
    dy, dx = map(float, pixel_size)
    if not np.isfinite([dy, dx]).all() or min(dy, dx) <= 0:
        raise ValueError('Pixel spacings must be positive finite metres')
    labels, n = ndi.label(mask & valid, structure=np.ones((3, 3), bool))
    near_missing = ndi.binary_dilation(~valid, structure=np.ones((3, 3), bool), border_value=1)
    truncated = set(np.unique(labels[near_missing])) - {0}
    objects = []
    for object_id, sl in enumerate(ndi.find_objects(labels), 1):
        if sl is None:
            continue
        obj = labels[sl] == object_id
        rr, cc = np.nonzero(obj)
        padded = np.pad(obj, 1)
        perimeter = float(np.count_nonzero(padded[1:] != padded[:-1]) * dx +
                          np.count_nonzero(padded[:, 1:] != padded[:, :-1]) * dy)
        area = float(len(rr) * dy * dx)
        coordinates = np.column_stack((rr * dy, cc * dx))
        centered = coordinates - coordinates.mean(axis=0)
        covariance = centered.T @ centered / len(rr) + np.diag([dy * dy / 12, dx * dx / 12])
        eig = np.linalg.eigvalsh(covariance)
        row = dict(id=object_id, pixels=len(rr), area_m2=area, perimeter_m=perimeter,
            compactness=float(4 * math.pi * area / perimeter ** 2),
            elongation=float(math.sqrt(eig[-1] / eig[0])), truncated=object_id in truncated,
            bbox_rc=[sl[0].start, sl[1].start, sl[0].stop, sl[1].stop],
            centroid_rc=[float(rr.mean() + sl[0].start), float(cc.mean() + sl[1].start)])
        for name, field in [('prior_mean', prior), ('spectral_contrast', spectral)]:
            if field is not None:
                values = np.asarray(field)[sl][obj]
                if not np.isfinite(values).all():
                    raise ValueError(f'Non-finite {name} on object support')
                row[name] = float(values.mean())
        objects.append(row)
    return labels, objects


def match_components(gt, pred, *, threshold=.5):
    """Maximum-cardinality, then maximum-IoU one-to-one matching.

    Dense assignment is limited to connected candidate subgraphs, avoiding a
    full GT-by-background-fragment cost matrix.
    """
    _, assignment, sparse, components = _spatial_dependencies()
    gt, pred = np.asarray(gt), np.asarray(pred)
    if gt.shape != pred.shape or not 0 < threshold <= 1:
        raise ValueError('Component grids must agree and matching threshold must be in (0,1]')
    ng, npred = int(gt.max()), int(pred.max())
    ga, pa = np.bincount(gt.ravel(), minlength=ng + 1), np.bincount(pred.ravel(), minlength=npred + 1)
    both = (gt > 0) & (pred > 0)
    if not both.any():
        return dict(matches=[], overlap_edges=[], gt_objects=ng, predicted_objects=npred,
                    fragmented_gt=0, merged_predictions=0)
    code, intersection = np.unique(gt[both].astype(np.int64) * (npred + 1) + pred[both], return_counts=True)
    gi, pi = code // (npred + 1), code % (npred + 1)
    iou = intersection / (ga[gi] + pa[pi] - intersection)
    edges = [dict(gt_id=int(g), pred_id=int(p), intersection=int(n), iou=float(v))
             for g, p, n, v in zip(gi, pi, intersection, iou)]
    eligible = iou >= threshold
    matches = []
    if eligible.any():
        g, p, score = gi[eligible] - 1, pi[eligible] - 1, iou[eligible]
        graph = sparse((np.ones(2 * len(g)), (np.r_[g, p + ng], np.r_[p + ng, g])), shape=(ng + npred, ng + npred))
        _, membership = components(graph, directed=False)
        for group in np.unique(membership[g]):
            indices = np.flatnonzero(membership[g] == group)
            gs, ps = np.unique(g[indices]), np.unique(p[indices])
            lookup_g, lookup_p = {v: i for i, v in enumerate(gs)}, {v: i for i, v in enumerate(ps)}
            benefit = np.zeros((len(gs), len(ps)), float)
            bonus = min(len(gs), len(ps)) + 1
            for k in indices:
                benefit[lookup_g[g[k]], lookup_p[p[k]]] = bonus + score[k]
            rows, cols = assignment(benefit, maximize=True)
            for row, col in zip(rows, cols):
                if benefit[row, col] > 0:
                    matches.append(dict(gt_id=int(gs[row] + 1), pred_id=int(ps[col] + 1),
                                        iou=float(benefit[row, col] - bonus)))
    gd, pd = np.bincount(gi, minlength=ng + 1), np.bincount(pi, minlength=npred + 1)
    return dict(matches=matches, overlap_edges=edges, gt_objects=ng, predicted_objects=npred,
                fragmented_gt=int(np.count_nonzero(gd[1:] > 1)),
                merged_predictions=int(np.count_nonzero(pd[1:] > 1)))


def boundary_metrics(predicted, truth, valid, pixel_size=(10., 10.), tolerances=(10., 20., 30.)):
    ndi, _, _, _ = _spatial_dependencies()
    predicted, truth, valid = map(lambda x: np.asarray(x, bool), (predicted, truth, valid))
    if not (predicted.shape == truth.shape == valid.shape) or valid.ndim != 2:
        raise ValueError('Boundary masks must have matching two-dimensional shapes')
    dy, dx = map(float, pixel_size)
    if min(dy, dx) <= 0 or not np.isfinite([dy, dx]).all():
        raise ValueError('Boundary distances require positive finite metre pixel spacings')
    structure = np.ones((3, 3), bool)
    gt_boundary = truth & valid & ~ndi.binary_erosion(truth & valid, structure=structure, border_value=0)
    pred_boundary = predicted & valid & ~ndi.binary_erosion(predicted & valid, structure=structure, border_value=0)
    support_distance = ndi.distance_transform_edt(np.pad(valid, 1), sampling=(dy, dx))[1:-1, 1:-1]
    result = []
    for tolerance in tolerances:
        if tolerance <= 0 or not math.isfinite(tolerance):
            raise ValueError('Boundary tolerances must be positive finite metres')
        safe = valid & (support_distance > tolerance)
        g, p = gt_boundary & safe, pred_boundary & safe
        ng, npred = int(g.sum()), int(p.sum())
        matched_pred = int(np.count_nonzero(p & (ndi.distance_transform_edt(~g, sampling=(dy, dx)) <= tolerance))) if ng else 0
        matched_gt = int(np.count_nonzero(g & (ndi.distance_transform_edt(~p, sampling=(dy, dx)) <= tolerance))) if npred else 0
        precision, recall = ratio(matched_pred, npred), ratio(matched_gt, ng)
        f1 = 2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall else (0. if ng + npred else None)
        result.append(dict(tolerance_m=float(tolerance), precision=precision, recall=recall, f1=f1,
            gt_boundary_pixels=ng, predicted_boundary_pixels=npred, matched_predicted_pixels=matched_pred,
            matched_gt_pixels=matched_gt, safe_valid_pixels=int(safe.sum()),
            excluded_gt_boundary_pixels=int(gt_boundary.sum()) - ng,
            excluded_predicted_boundary_pixels=int(pred_boundary.sum()) - npred))
    return result


def object_bins(objects, matches, field, edges):
    selected = {m['gt_id'] for m in matches}
    result = []
    for i, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        group = [x for x in objects if field in x and lower <= x[field] < upper]
        independent = [x for x in group if not x['truncated']]
        found = sum(x['id'] in selected for x in group)
        found_independent = sum(x['id'] in selected for x in independent)
        result.append(dict(lower=None if not math.isfinite(lower) else float(lower),
            upper=None if not math.isfinite(upper) else float(upper), interval='[lower,upper)',
            gt_objects=len(group), truncated_gt_objects=len(group) - len(independent),
            matched_gt_objects=found, recall=ratio(found, len(group)),
            uncensored_gt_objects=len(independent), uncensored_matched_gt_objects=found_independent,
            uncensored_recall=ratio(found_independent, len(independent))))
    return result


def spatial_metrics(probability, label, valid, pixel_size=(10., 10.), threshold=.5,
                    match_iou=.5, spectral_contrast=None, prior=None):
    probability, label, valid = np.asarray(probability), np.asarray(label), np.asarray(valid, bool)
    checked_inputs(probability, label, valid)
    g, gt = component_properties((label == 1) & valid, valid, pixel_size, prior=prior, spectral=spectral_contrast)
    p, predictions = component_properties((probability >= threshold) & valid, valid, pixel_size,
                                         prior=prior, spectral=spectral_contrast)
    matching = match_components(g, p, threshold=match_iou)
    found = len(matching['matches'])
    matching.update(tp=found, fp=len(predictions) - found, fn=len(gt) - found,
                    precision=ratio(found, len(predictions)), recall=ratio(found, len(gt)),
                    match_iou_threshold=match_iou,
                    matching_rule='maximum cardinality, then maximum sum IoU, one-to-one',
                    fragment_merge_rule='positive-area overlaps, independent of matching IoU threshold')
    bins = dict(area_m2=object_bins(gt, matching['matches'], 'area_m2', AREA_EDGES),
                elongation=object_bins(gt, matching['matches'], 'elongation', ELONGATION_EDGES),
                compactness=object_bins(gt, matching['matches'], 'compactness', COMPACTNESS_EDGES))
    if spectral_contrast is not None:
        bins['spectral_contrast'] = object_bins(gt, matching['matches'], 'spectral_contrast', SPECTRAL_EDGES)
    return dict(objects=matching, gt_object_properties=gt, predicted_object_properties=predictions,
        object_bins=bins, boundary=boundary_metrics(probability >= threshold, label == 1, valid, pixel_size),
        pixel_size_m=list(map(float, pixel_size)),
        definitions=dict(connectivity=8, objects='connected-component proxies, not original inventory instance IDs',
            truncation='component touches the canvas edge or an 8-neighbour invalid pixel',
            boundary='inner 8-neighbour boundary; remove points within tolerance of invalid/outside support',
            perimeter='exposed physical raster-cell edges, including clipped edges',
            elongation='sqrt(max/min physical second moments), including within-cell moments',
            spectral='mean absolute normalized six-band temporal difference, averaged over original patch contexts'))


def metric_pixel_size(crs, transform):
    """Return row/column spacings in metres; reject geographic or sheared grids."""
    crs = rasterio.crs.CRS.from_user_input(crs)
    transform = Affine(*transform[:6]) if not isinstance(transform, Affine) else transform
    if not crs.is_projected:
        raise ValueError('Physical object/boundary metrics require a projected metric grid')
    factor = float(crs.linear_units_factor[1])
    col, row = np.array([transform.a, transform.d]), np.array([transform.b, transform.e])
    dx, dy = float(np.linalg.norm(col)), float(np.linalg.norm(row))
    if min(dx, dy, factor) <= 0 or abs(np.dot(col, row)) > 1e-6 * dx * dy:
        raise ValueError('Physical metrics require positive, orthogonal pixel axes; reproject sheared grids first')
    return dy * factor, dx * factor


def write_geotiff(path, values, crs, transform, *, nodata=None, descriptions=None, valid=None):
    values = np.asarray(values)
    values = values[None] if values.ndim == 2 else values
    if values.ndim != 3:
        raise ValueError('GeoTIFF array must be HW or CHW')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    transform = Affine(*transform[:6]) if not isinstance(transform, Affine) else transform
    with rasterio.open(path, 'w', driver='GTiff', width=values.shape[2], height=values.shape[1],
                       count=values.shape[0], dtype=values.dtype, crs=crs, transform=transform,
                       nodata=nodata, compress='deflate', BIGTIFF='IF_SAFER') as stream:
        stream.write(values)
        if descriptions:
            if len(descriptions) != values.shape[0]:
                raise ValueError('Band descriptions must match the band count')
            stream.descriptions = tuple(descriptions)
        if valid is not None:
            stream.write_mask(np.asarray(valid, np.uint8) * 255)


def artifact_hashes(directory):
    directory = Path(directory)
    return {p.relative_to(directory).as_posix(): sha256_file(p)
            for p in sorted(directory.rglob('*')) if p.is_file() and p.name != 'manifest.json'}


def checked_manifest(directory, *, kind=None):
    directory = Path(directory).expanduser().resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    if manifest.get('status') != 'complete' or (kind and manifest.get('kind') != kind):
        raise ValueError('Evidence receipt is incomplete or has the wrong kind')
    for name, expected in manifest.get('files', {}).items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory) or not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f'Evidence artifact content differs from its receipt: {name}')
    return manifest


def _event_name(name):
    if not isinstance(name, str) or not name or Path(name).name != name or name in ('.', '..'):
        raise ValueError('Event IDs must be safe filename components')
    return name


def build_assets(dataset, assets_root, *, dataset_core_sha256, normalization):
    """Build immutable, shared original inputs/GT/P on each event support bbox."""
    identity = digest(dict(schema_version=SCHEMA_VERSION, dataset_core_sha256=dataset_core_sha256,
        ordered_rows=dataset.rows, normalization=normalization, worker_sha256=sha256_file(__file__)))
    destination = Path(assets_root).expanduser().resolve() / identity
    with output_lock(destination.parent / ('.' + identity + '.lock')):
        if (destination / 'manifest.json').is_file():
            receipt = checked_manifest(destination, kind='supplement_evidence_assets')
            if receipt['identity'] != identity:
                raise ValueError('Shared asset identity mismatch')
            return destination, {**receipt, '_cache_hit': True}
        extents = MosaicAccumulator(dataset).extents
        with atomic_directory(destination) as staging:
            records = {}
            for event in sorted(extents):
                _event_name(event)
                r0, c0, r1, c1 = extents[event]
                h, w = r1 - r0, c1 - c0
                counts = np.zeros((h, w), np.uint32)
                label = np.full((h, w), -100, np.int8)
                prior = np.full((h, w), np.nan, np.float32)
                before = np.zeros((6, h, w), np.uint8)
                after = np.zeros_like(before)
                contrast_sum = np.zeros((h, w), np.float32)
                for row in dataset.rows:
                    if row['event'] != event:
                        continue
                    valid = dataset.read(row, 'valid')[0].astype(bool)
                    y = dataset.read(row, 'label')[0]
                    p = dataset.read(row, 'susceptibility')[0]
                    first, last = dataset.read(row, 'before'), dataset.read(row, 'after')
                    area = np.s_[row['row'] - r0:row['row'] - r0 + len(valid),
                                 row['col'] - c0:row['col'] - c0 + valid.shape[1]]
                    previous = counts[area] > 0
                    shared = previous & valid
                    if shared.any():
                        if (not np.array_equal(label[area][shared], y[shared]) or
                            not np.array_equal(prior[area][shared], p[shared]) or
                            not np.array_equal(before[(slice(None), *area)][:, shared], first[:, shared]) or
                            not np.array_equal(after[(slice(None), *area)][:, shared], last[:, shared])):
                            raise ValueError('Overlapping raw assets disagree on shared valid pixels')
                    if not np.isfinite(p[valid]).all() or ((p[valid] < 0) | (p[valid] > 1)).any():
                        raise ValueError('Original prior must be finite and within [0,1]')
                    label[area][valid] = y[valid]
                    prior[area][valid] = p[valid]
                    before[(slice(None), *area)][:, valid] = first[:, valid]
                    after[(slice(None), *area)][:, valid] = last[:, valid]
                    difference = np.mean(np.abs(dataset._normalize(last, valid) - dataset._normalize(first, valid)), axis=0)
                    contrast_sum[area] += np.where(valid, difference, 0)
                    counts[area] += valid.astype(np.uint32)
                valid = counts > 0
                contrast = np.divide(contrast_sum, counts, out=np.zeros_like(contrast_sum), where=valid)
                contrast[~valid] = np.nan
                summary = dataset.event_summaries[event]
                transform = Affine(*summary['transform'][:6]) * Affine.translation(c0, r0)
                spacing = metric_pixel_size(summary['crs'], transform)
                directory = staging / 'events' / event
                directory.mkdir(parents=True)
                np.savez_compressed(directory / 'assets.npz', label=label, valid=valid, prior=prior,
                    overlap_count=counts, before=before, after=after, spectral_contrast=contrast)
                common = dict(crs=summary['crs'], transform=transform)
                write_geotiff(directory / 'label.tif', np.where(valid, label, 255).astype(np.uint8),
                              **common, nodata=255, descriptions=['label'])
                write_geotiff(directory / 'valid.tif', valid.astype(np.uint8), **common, descriptions=['valid'])
                write_geotiff(directory / 'prior.tif', np.where(valid, prior, -9999).astype(np.float32),
                              **common, nodata=-9999, descriptions=['susceptibility'])
                for name, arr in [('before', before), ('after', after)]:
                    write_geotiff(directory / (name + '.tif'), arr, **common, valid=valid,
                                  descriptions=['B2', 'B3', 'B4', 'B8', 'B11', 'B12'])
                write_geotiff(directory / 'spectral_contrast.tif', np.where(valid, contrast, -9999).astype(np.float32),
                              **common, nodata=-9999, descriptions=['normalized_temporal_contrast'])
                records[event] = dict(file=f'events/{event}/assets.npz', shape=[h, w], origin_rc=[r0, c0],
                    crs=summary['crs'], transform=list(transform)[:6], pixel_size_m=list(spacing),
                    valid_pixels=int(valid.sum()), positive_pixels=int(np.count_nonzero(label[valid] == 1)))
            receipt = dict(schema_version=SCHEMA_VERSION, kind='supplement_evidence_assets', status='complete',
                identity=identity, dataset_core_sha256=dataset_core_sha256, normalization=normalization,
                domain='unique valid union of original selected patches; bounding rectangles retain gaps',
                optical_units='prepared UInt8; not reflectance',
                spectral_units='mean absolute six-band normalized date difference, averaged over original patch contexts',
                prior='original observed P, independent of checkpoint exposure', events=records,
                files=artifact_hashes(staging))
            write_json(staging / 'manifest.json', receipt)
        return destination, {**receipt, '_cache_hit': False}


def _combine_boundary(rows):
    result = []
    for index, tolerance in enumerate((10., 20., 30.)):
        keys = ('gt_boundary_pixels', 'predicted_boundary_pixels', 'matched_predicted_pixels',
                'matched_gt_pixels', 'safe_valid_pixels', 'excluded_gt_boundary_pixels',
                'excluded_predicted_boundary_pixels')
        row = {key: sum(event[index][key] for event in rows) for key in keys}
        precision = ratio(row['matched_predicted_pixels'], row['predicted_boundary_pixels'])
        recall = ratio(row['matched_gt_pixels'], row['gt_boundary_pixels'])
        row.update(tolerance_m=tolerance, precision=precision, recall=recall,
                   f1=(2 * precision * recall / (precision + recall) if precision is not None and recall is not None and precision + recall
                       else 0. if row['gt_boundary_pixels'] + row['predicted_boundary_pixels'] else None))
        result.append(row)
    return result


def save_display_curve(path, summary, exact, maximum=2001):
    """Thin only the stored display line; exact AP/AUC are already computed."""
    if maximum < 3:
        raise ValueError('Display curve budget must allow endpoints and the fixed operating point')
    total = len(exact['threshold'])
    selected = np.unique(np.linspace(0, total - 1, min(total, maximum - 1), dtype=np.int64))
    values = {key: exact[key][selected] for key in ('threshold', 'precision', 'recall', 'tp', 'fp')}
    fixed = next(x for x in summary['threshold_response'] if x['threshold'] == .5)
    keep = values['threshold'] != .5
    for key, field in [('threshold', 'threshold'), ('precision', 'precision'), ('recall', 'recall'), ('tp', 'tp'), ('fp', 'fp')]:
        value = fixed[field]
        values[key] = np.r_[values[key][keep], np.nan if value is None else value]
    order = np.argsort(-values['threshold'], kind='stable')
    values = {key: array[order] for key, array in values.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **values)
    summary.update(exact_distinct_score_points=total, saved_display_points=len(order),
        display_curve_definition='at most 2001 deterministic original-threshold points plus fixed 0.5 within that budget; exact AP/AUC use all scores')


def analyze_predictions(prediction_root, event_records, assets_directory, assets_receipt, output,
                        *, threshold=.5, match_iou=.5, include_spatial=True):
    output, prediction_root, assets_directory = map(Path, (output, prediction_root, assets_directory))
    output.mkdir(parents=True, exist_ok=True)
    if include_spatial:
        _spatial_dependencies()
    pooled = BinaryMetrics(threshold)
    prior_bins = [BinaryMetrics(threshold) for _ in range(len(PRIOR_EDGES) - 1)]
    low = BinaryMetrics(threshold)
    events, probabilities, labels, boundaries = {}, [], [], []
    object_totals = dict(tp=0, fp=0, fn=0, fragmented_gt=0, merged_predictions=0)
    for event in sorted(event_records):
        record = event_records[event]
        geometry = assets_receipt['events'][event]
        with np.load(prediction_root / record['file'], allow_pickle=False) as saved:
            probability = saved['probability']
        with np.load(assets_directory / geometry['file'], allow_pickle=False) as saved:
            valid, label, prior = saved['valid'], saved['label'], saved['prior']
            spectral = saved['spectral_contrast']
        p, y, _ = checked_inputs(probability, label, valid)
        probabilities.append(p.astype(np.float32))
        labels.append(y)
        pooled.update(p, y)
        primary = metric_counts(probability, label, valid, threshold)
        prob, curves = probability_metrics(probability, label, valid)
        curves_path = Path('curves') / 'events' / (event + '_pr.npz')
        (output / curves_path).parent.mkdir(parents=True, exist_ok=True)
        save_display_curve(output / curves_path, prob, curves)
        prob['exact_pr_file'] = curves_path.as_posix()
        strata = strata_metrics(probability, label, valid, prior, PRIOR_EDGES, threshold)
        for i, row in enumerate(strata):
            lower, upper = PRIOR_EDGES[i:i + 2]
            selected = valid & (prior >= lower) & ((prior <= upper) if i == len(prior_bins) - 1 else (prior < upper))
            prior_bins[i].update(probability[selected], label[selected])
        low_support = valid & (prior < .1)
        low.update(probability[low_support], label[low_support])
        result = dict(unique_pixel=primary, probability=prob, prior_bins=strata,
            low_prior=metric_counts(probability, label, low_support, threshold),
            spectral_bins=strata_metrics(probability, label, valid, spectral, SPECTRAL_EDGES, threshold))
        if include_spatial:
            spatial = spatial_metrics(probability, label, valid, geometry['pixel_size_m'],
                                      threshold, match_iou, spectral, prior)
            object_path = Path('objects') / (event + '.json')
            write_json(output / object_path, spatial)
            result['spatial'] = dict(file=object_path.as_posix(), object_bins=spatial['object_bins'],
                boundary=spatial['boundary'], objects={k: v for k, v in spatial['objects'].items()
                if k not in ('matches', 'overlap_edges')})
            boundaries.append(spatial['boundary'])
            for key in object_totals:
                object_totals[key] += spatial['objects'][key]
        events[event] = result
    global_probability, curve = probability_metrics(np.concatenate(probabilities), np.concatenate(labels))
    curve_path = Path('curves/global_pr.npz')
    (output / curve_path).parent.mkdir(parents=True, exist_ok=True)
    save_display_curve(output / curve_path, global_probability, curve)
    global_probability['exact_pr_file'] = curve_path.as_posix()
    macro = {}
    macro_counts = {}
    for key in ('iou', 'precision', 'recall', 'f1', 'miou', 'accuracy'):
        values = [x['unique_pixel'][key] for x in events.values() if x['unique_pixel'][key] is not None]
        macro[key] = float(np.mean(values)) if values else None
        macro_counts[key] = len(values)
    report = dict(unique_pixel=pooled.compute(), events=events, probability=global_probability,
        event_macro=macro, event_macro_defined_counts=macro_counts,
        prior_bins=[dict(lower=lower, upper=upper, upper_inclusive=i == len(prior_bins) - 1,
                        metrics=prior_bins[i].compute())
                    for i, (lower, upper) in enumerate(zip(PRIOR_EDGES[:-1], PRIOR_EDGES[1:]))],
        low_prior=low.compute(), low_prior_cutoff=.1, threshold=threshold,
        domain='unique valid union of the selected original patches',
        selection='no test threshold fitting or checkpoint selection', spatial_metrics=include_spatial)
    if include_spatial:
        object_totals.update(precision=ratio(object_totals['tp'], object_totals['tp'] + object_totals['fp']),
                             recall=ratio(object_totals['tp'], object_totals['tp'] + object_totals['fn']))
        report['spatial'] = dict(objects=object_totals, boundary=_combine_boundary(boundaries))
    return report


def export_predictions(model, dataset, loader, device, output, assets_directory, assets_receipt,
                       *, threshold=.5, include_spatial=True, match_iou=.5):
    """Evaluate the unmodified original loader batches and aggregate FP32 probabilities."""
    import torch
    output = Path(output)
    mosaic = MosaicAccumulator(dataset)
    empty = dict(patches=0, fp=0, valid_pixels=0, domain='original patch observations, overlap counted')
    was_training = model.training
    model.eval()
    try:
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        phase_start = time.perf_counter()
        with torch.inference_mode():
            for batch in loader:
                image = batch['image'].to(device)
                logits = model(image)
                target, valid = batch['label'].numpy(), batch['valid'].numpy()
                if tuple(logits.shape) != (len(image), 1, *target.shape[-2:]) or not np.array_equal(valid, target != -100):
                    raise ValueError('Model output, explicit support and label dimensions differ')
                selected = torch.as_tensor(valid, dtype=torch.bool, device=logits.device)
                if not torch.isfinite(logits[:, 0][selected]).all():
                    raise ValueError('Non-finite logits on valid observations')
                probability = logits.float().sigmoid()[:, 0].cpu().numpy()
                for sample, p, y, v in zip(batch['id'], probability, target, valid):
                    mosaic.update(sample, p, y)
                    if not np.any(y == 1):
                        empty['patches'] += 1
                        empty['valid_pixels'] += int(v.sum())
                        empty['fp'] += int(np.count_nonzero(v & (p >= threshold)))
        if mosaic.missing_ids:
            raise ValueError('Original inference loader omitted samples')
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        inference_seconds = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        records = {}
        for event, probability, label, valid in mosaic.probabilities():
            geometry = assets_receipt['events'][event]
            with np.load(Path(assets_directory) / geometry['file'], allow_pickle=False) as saved:
                if not np.array_equal(saved['valid'], valid) or not np.array_equal(saved['label'], label):
                    raise ValueError('Shared GT/support differ from the actual inference accumulation')
            probability[~valid] = np.nan
            directory = output / 'events' / event
            directory.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(directory / 'probability.npz', probability=probability)
            common = dict(crs=geometry['crs'], transform=geometry['transform'])
            write_geotiff(directory / 'probability.tif', np.where(valid, probability, -9999).astype(np.float32),
                          **common, nodata=-9999, descriptions=['probability'])
            write_geotiff(directory / 'binary.tif', np.where(valid, probability >= threshold, 255).astype(np.uint8),
                          **common, nodata=255, descriptions=['landslide'])
            records[event] = dict(file=f'events/{event}/probability.npz', shape=geometry['shape'],
                                 probability_tif=f'events/{event}/probability.tif', binary_tif=f'events/{event}/binary.tif')
        # Release full rectangular mosaic sums before exact PR sorting and EDTs.
        del mosaic
        export_seconds = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        report = analyze_predictions(output, records, assets_directory, assets_receipt, output,
                                     threshold=threshold, include_spatial=include_spatial, match_iou=match_iou)
        empty['false_positive_rate'] = ratio(empty['fp'], empty['valid_pixels'])
        report.update(empty_foreground_patches=empty, complete=True, evaluated_samples=len(dataset))
        report['timings'] = dict(original_patch_loader_preprocess_inference_stitch_seconds=inference_seconds,
            probability_geotiff_array_export_seconds=export_seconds,
            probability_spatial_postprocess_seconds=time.perf_counter() - phase_start,
            workflow='prepared original patches, not raw full-scene operational inference',
            device_forward_only=False, inference_gpu_boundaries_synchronized=True)
        write_json(output / 'metrics.json', report)
        return records, report
    finally:
        model.train(was_training)


def _group_identity(config, assets_identity):
    comparable = copy.deepcopy(config)
    for key in ('output_root', 'output_dir'):
        comparable.pop(key, None)
    for key in ('root', 'split_dir'):
        comparable.get('data', {}).pop(key, None)
    for key in ('seed', 'device', 'num_workers'):
        comparable.get('training', {}).pop(key, None)
    return digest(dict(config=comparable, assets_identity=assets_identity))


def run_export(args):
    started = time.perf_counter()
    import torch
    from utils import resolve_device, seed_everything
    from utils.checkpoint import load_checkpoint, load_model_weights
    from utils.engine import (inference_config, validate_checkpoint, data_identity,
        make_dataset, make_loader, make_model, source_identity, execution_identity)
    from utils.optim import configure_runtime

    checkpoint = load_checkpoint(args.checkpoint, trust_manifest=args.trust_manifest)
    if checkpoint.get('incomplete_smoke') or checkpoint['selection_run']['status'] != 'complete':
        raise ValueError('Supplemental evidence requires a complete validation-selected checkpoint')
    config = inference_config(checkpoint, args.config)
    if args.data_root:
        old_root = Path(config['data']['root']).expanduser().resolve()
        new_root = Path(args.data_root).expanduser().resolve()
        configured_split = config['data'].get('split_dir')
        if configured_split:
            old_split = Path(configured_split).expanduser().resolve()
            if old_split.is_relative_to(old_root):
                config['data']['split_dir'] = str(new_root / old_split.relative_to(old_root))
        config['data']['root'] = str(new_root)
    if args.split_dir:
        config['data']['split_dir'] = str(Path(args.split_dir).expanduser().resolve())
    # Same strict checks as evaluate.py, with actual bytes hashed once rather
    # than twice so the verified identity is also available to the receipt.
    validate_checkpoint(checkpoint, config, verify_data=False)
    identity = data_identity(config)
    trained = checkpoint['signature']['data_identity']
    if identity['verified_core'] != trained['verified_core'] or identity['split_files'] != trained['split_files']:
        raise ValueError('Dataset bytes or split membership differ from the trained checkpoint')
    seed_everything(config['training']['seed'])
    device = resolve_device(args.device or config['training']['device'])
    configure_runtime(config, device)
    execution = execution_identity(device, False)
    implementation = source_identity()
    dataset = make_dataset(config, args.split)
    validation_seconds = time.perf_counter() - started
    output = Path(args.output).expanduser().resolve()
    key = dict(checkpoint_sha256=checkpoint['_checkpoint_sha256'], split=args.split,
        dataset_core_sha256=identity['verified_core']['core_sha256'], split_files=identity['split_files'],
        rows=dataset.rows, threshold=.5, implementation=implementation,
        worker_sha256=sha256_file(__file__), execution=execution,
        match_iou=args.match_iou, include_spatial=not args.no_spatial)
    fingerprint = digest(key)
    with output_lock(output.parent / ('.' + output.name + '.lock')):
        if (output / 'manifest.json').is_file():
            receipt = checked_manifest(output, kind='supplement_evidence_export')
            if receipt['fingerprint'] != fingerprint:
                raise ValueError('Existing evidence belongs to a different checkpoint/protocol/execution')
            print(f'Reusing verified evidence: {output}', flush=True)
            return receipt
        normalization = config['data'].get('normalization', 'per_patch_minmax')
        phase_start = time.perf_counter()
        assets, assets_receipt = build_assets(dataset, args.assets_root or output.parent / '_assets',
            dataset_core_sha256=identity['verified_core']['core_sha256'], normalization=normalization)
        asset_seconds = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        model = load_model_weights(make_model(config, device), checkpoint).eval()
        if torch.device(device).type == 'cuda':
            torch.cuda.synchronize(device)
        model_load_seconds = time.perf_counter() - phase_start
        with atomic_directory(output) as staging:
            records, report = export_predictions(model, dataset, make_loader(config, dataset), device,
                staging, assets, assets_receipt, include_spatial=not args.no_spatial, match_iou=args.match_iou)
            report['timings'].update(checkpoint_data_protocol_validation_seconds=validation_seconds,
                shared_input_asset_export_or_verify_seconds=asset_seconds,
                shared_assets_cache='warm verified' if assets_receipt['_cache_hit'] else 'cold built',
                model_build_load_seconds=model_load_seconds,
                prepared_workflow_through_metrics_seconds=time.perf_counter() - started)
            write_json(staging / 'metrics.json', report)
            receipt = dict(schema_version=SCHEMA_VERSION, kind='supplement_evidence_export', status='complete',
                fingerprint=fingerprint, checkpoint_sha256=checkpoint['_checkpoint_sha256'],
                model=config['model'], seed=config['training']['seed'],
                exposure=config['data'].get('susceptibility_exposure', 'observed'),
                condition=args.condition, split=args.split, threshold=.5,
                prediction_backend='original', implementation=implementation,
                worker_sha256=sha256_file(__file__), execution=execution,
                dataset_core_sha256=identity['verified_core']['core_sha256'], split_files=identity['split_files'],
                input_protocol=dict(normalization=normalization,
                    susceptibility_exposure=config['data'].get('susceptibility_exposure', 'observed'),
                    neutral_susceptibility_value=config['data'].get('neutral_susceptibility_value'),
                    training_prior_dropout_probability=config['data'].get('training_prior_dropout_probability', 0.)),
                assets_identity=assets_receipt['identity'], assets_directory=str(assets),
                assets_manifest_sha256=sha256_file(assets / 'manifest.json'),
                group_identity=_group_identity(config, assets_receipt['identity']),
                evaluated_samples=len(dataset), complete=True, events=records, metrics_file='metrics.json',
                metrics_sha256=sha256_file(staging / 'metrics.json'), timings=report['timings'],
                files=artifact_hashes(staging))
            receipt['prepared_workflow_wall_seconds'] = time.perf_counter() - started
            write_json(staging / 'manifest.json', receipt)
        print(f'Exported {config["model"]["name"]} seed{config["training"]["seed"]}: '
              f'IoU={report["unique_pixel"]["iou"]}; output={output}', flush=True)
        return receipt


def run_metrics(args):
    source = Path(args.input).expanduser().resolve()
    receipt = checked_manifest(source, kind='supplement_evidence_export')
    assets = Path(receipt['assets_directory'])
    if sha256_file(assets / 'manifest.json') != receipt['assets_manifest_sha256']:
        raise ValueError('Shared assets receipt changed')
    assets_receipt = checked_manifest(assets, kind='supplement_evidence_assets')
    output = Path(args.output).expanduser().resolve()
    if output == source:
        raise ValueError('Postprocessing must not overwrite the immutable original export')
    fingerprint = digest(dict(export_sha256=sha256_file(source / 'manifest.json'), worker=sha256_file(__file__),
                              match_iou=args.match_iou, spatial=not args.no_spatial))
    with output_lock(output.parent / ('.' + output.name + '.lock')):
        if (output / 'manifest.json').is_file():
            existing = checked_manifest(output, kind='supplement_evidence_metrics')
            if existing['fingerprint'] != fingerprint:
                raise ValueError('Postprocessing cache identity mismatch')
            return existing
        with atomic_directory(output) as staging:
            metrics = analyze_predictions(source, receipt['events'], assets, assets_receipt, staging,
                threshold=receipt['threshold'], match_iou=args.match_iou, include_spatial=not args.no_spatial)
            write_json(staging / 'metrics.json', metrics)
            result = dict(schema_version=SCHEMA_VERSION, kind='supplement_evidence_metrics', status='complete',
                fingerprint=fingerprint, source_export=str(source), metrics_file='metrics.json', files=artifact_hashes(staging))
            write_json(staging / 'manifest.json', result)
    return result


def aggregate_exports(inputs, output, *, expected_seeds=SEEDS):
    """Aggregate independent endpoint arrays; no individual result is replaced."""
    inputs = [Path(x).expanduser().resolve() for x in inputs]
    receipts = [checked_manifest(x, kind='supplement_evidence_export') for x in inputs]
    if len(set(inputs)) != len(inputs) or not 2 <= len(inputs) < 255:
        raise ValueError('Aggregate requires between 2 and 254 distinct complete exports')
    seeds = [x['seed'] for x in receipts]
    if len(set(seeds)) != len(seeds) or set(seeds) != set(expected_seeds) or len(seeds) != len(expected_seeds):
        raise ValueError('Aggregate seed coverage differs from the complete expected seed set')
    first = receipts[0]
    for receipt in receipts[1:]:
        for key in ('group_identity', 'assets_identity', 'model', 'exposure', 'split', 'threshold', 'implementation'):
            if receipt[key] != first[key]:
                raise ValueError(f'Cannot aggregate incompatible exports: {key}')
        if set(receipt['events']) != set(first['events']):
            raise ValueError('Aggregate events differ')
    assets_directory = Path(first['assets_directory'])
    assets = checked_manifest(assets_directory, kind='supplement_evidence_assets')
    if sha256_file(assets_directory / 'manifest.json') != first['assets_manifest_sha256']:
        raise ValueError('Aggregate shared assets receipt changed')
    output = Path(output).expanduser().resolve()
    fingerprint = digest(dict(inputs=sorted(sha256_file(x / 'manifest.json') for x in inputs),
                              worker=sha256_file(__file__), expected_seeds=sorted(expected_seeds)))
    with output_lock(output.parent / ('.' + output.name + '.lock')):
        if (output / 'manifest.json').is_file():
            existing = checked_manifest(output, kind='supplement_evidence_aggregate')
            if existing['fingerprint'] != fingerprint:
                raise ValueError('Aggregate cache identity mismatch')
            return existing
        with atomic_directory(output) as staging:
            records, summaries = {}, {}
            for event in sorted(first['events']):
                geometry = assets['events'][event]
                with np.load(assets_directory / geometry['file'], allow_pickle=False) as saved:
                    valid, label = saved['valid'], saved['label']
                mean = np.zeros(valid.shape, np.float64)
                m2 = np.zeros_like(mean)
                votes = np.zeros(valid.shape, np.uint8)
                for n, (directory, receipt) in enumerate(zip(inputs, receipts), 1):
                    with np.load(directory / receipt['events'][event]['file'], allow_pickle=False) as saved:
                        probability = saved['probability']
                    checked_inputs(probability, label, valid)
                    delta = np.where(valid, probability - mean, 0.)
                    mean += delta / n
                    m2 += np.where(valid, delta * (probability - mean), 0.)
                    votes += (valid & (probability >= first['threshold'])).astype(np.uint8)
                sd = np.sqrt(np.maximum(m2 / (len(inputs) - 1), 0)).astype(np.float32)
                mean = mean.astype(np.float32)
                fraction = votes.astype(np.float32) / len(inputs)
                entropy = np.zeros(valid.shape, np.float32)
                uncertain = valid & (votes > 0) & (votes < len(inputs))
                entropy[uncertain] = -(fraction[uncertain] * np.log2(fraction[uncertain]) +
                    (1 - fraction[uncertain]) * np.log2(1 - fraction[uncertain]))
                mean[~valid], sd[~valid], entropy[~valid] = np.nan, np.nan, np.nan
                directory = staging / 'events' / event
                directory.mkdir(parents=True)
                np.savez_compressed(directory / 'aggregate.npz', probability=mean,
                                    sample_sd=sd, positive_votes=votes, vote_entropy=entropy)
                common = dict(crs=geometry['crs'], transform=geometry['transform'])
                for name, values in [('mean_probability', mean), ('sample_sd', sd), ('vote_entropy', entropy)]:
                    write_geotiff(directory / (name + '.tif'), np.where(valid, values, -9999).astype(np.float32),
                                  **common, nodata=-9999, descriptions=[name])
                write_geotiff(directory / 'positive_votes.tif', np.where(valid, votes, 255).astype(np.uint8),
                              **common, nodata=255, descriptions=['positive_votes'])
                summaries[event] = dict(valid_pixels=int(valid.sum()),
                    disagreeing_binary_pixels=int(uncertain.sum()),
                    binary_disagreement_fraction=ratio(uncertain.sum(), valid.sum()),
                    mean_sample_sd=float(sd[valid].mean()), mean_vote_entropy=float(entropy[valid].mean()),
                    ensemble_unique_pixel=metric_counts(mean, label, valid, first['threshold']))
                records[event] = dict(file=f'events/{event}/aggregate.npz', shape=geometry['shape'])
            result = dict(schema_version=SCHEMA_VERSION, kind='supplement_evidence_aggregate', status='complete',
                fingerprint=fingerprint, source_exports=[str(x) for x in inputs], seeds=seeds, n=len(seeds),
                model=first['model'], exposure=first['exposure'], split=first['split'],
                threshold=first['threshold'], assets_identity=first['assets_identity'],
                assets_directory=str(assets_directory), group_identity=first['group_identity'],
                events=records, summaries=summaries,
                interpretation='optimization-seed disagreement, not calibrated Bayesian or geographic uncertainty',
                ensemble_note='metrics of mean probabilities are ensemble metrics, distinct from mean single-seed metrics',
                files=artifact_hashes(staging))
            write_json(staging / 'manifest.json', result)
        return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    export = sub.add_parser('export', help='Run one complete checkpoint on its original split patches')
    export.add_argument('--checkpoint', required=True)
    export.add_argument('--data-root')
    export.add_argument('--split-dir')
    export.add_argument('--split', choices=['train', 'val', 'test', 'full'], default='test')
    export.add_argument('--output', required=True)
    export.add_argument('--assets-root')
    export.add_argument('--config')
    export.add_argument('--trust-manifest')
    export.add_argument('--device')
    export.add_argument('--condition')
    export.add_argument('--match-iou', type=float, default=.5)
    export.add_argument('--no-spatial', action='store_true', help='Only export probability/pixel evidence')
    metrics = sub.add_parser('metrics', help='Recompute diagnostics from immutable exported arrays')
    metrics.add_argument('--input', required=True)
    metrics.add_argument('--output', required=True)
    metrics.add_argument('--match-iou', type=float, default=.5)
    metrics.add_argument('--no-spatial', action='store_true')
    aggregate = sub.add_parser('aggregate', help='Aggregate the complete expected seed set')
    aggregate.add_argument('--inputs', nargs='+', required=True)
    aggregate.add_argument('--output', required=True)
    aggregate.add_argument('--expected-seeds', nargs='+', type=int, default=list(SEEDS))
    args = parser.parse_args(argv)
    if hasattr(args, 'match_iou') and not 0 < args.match_iou <= 1:
        parser.error('--match-iou must lie in (0,1]')
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == 'export':
        return run_export(args)
    if args.command == 'metrics':
        return run_metrics(args)
    return aggregate_exports(args.inputs, args.output, expected_seeds=args.expected_seeds)


if __name__ == '__main__':
    main()
