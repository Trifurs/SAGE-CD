"""Average overlapping probabilities before scoring each geographic pixel once."""
from itertools import islice
import numpy as np
import torch

from .binary import BinaryMetrics


class MosaicAccumulator:
    def __init__(self, dataset, threshold=0.5, max_canvas_bytes=1024 ** 3):
        self.dataset, self.threshold = dataset, float(threshold)
        if not np.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError('threshold must be finite and in [0,1]')
        self.extents, self.shapes, self.seen_ids = {}, {}, set()
        self.max_canvas_bytes = int(max_canvas_bytes)
        self.allocated_bytes = 0
        for row in dataset.rows:
            if row['id'] in self.shapes:
                raise ValueError(f'Duplicate dataset sample ID: {row["id"]}')
            if any(type(row[k]) is not int or row[k] < 0 for k in ('row', 'col')):
                raise ValueError(f'Invalid geographic patch origin: {row["id"]}')
            event = row['event']
            # Allocate only the bounding rectangle of selected patches per event.
            if hasattr(dataset, 'crop_size'):
                height = width = dataset.crop_size
            else:
                height, width = dataset.read(row, 'valid').shape[-2:]
            if height < 1 or width < 1:
                raise ValueError(f'Empty patch: {row["id"]}')
            self.shapes[row['id']] = (height, width)
            extent = (row['row'], row['col'], row['row'] + height, row['col'] + width)
            old = self.extents.get(event)
            self.extents[event] = extent if old is None else (
                min(old[0], extent[0]), min(old[1], extent[1]),
                max(old[2], extent[2]), max(old[3], extent[3]))
        self.canvases = {}

    @property
    def missing_ids(self):
        return set(self.shapes) - self.seen_ids

    def _canvas(self, event):
        if event not in self.canvases:
            r0, c0, r1, c1 = self.extents[event]
            shape = r1 - r0, c1 - c0
            # UInt32 avoids counter wraparound. Int8 stores {-100,0,1} exactly.
            size = shape[0] * shape[1] * 9
            if self.allocated_bytes + size > self.max_canvas_bytes:
                raise MemoryError('Geographic mosaics exceed the memory budget; evaluate one event at a time or increase max_canvas_bytes explicitly')
            self.canvases[event] = dict(sum=np.zeros(shape, np.float32),
                                        count=np.zeros(shape, np.uint32),
                                        label=np.full(shape, -100, np.int8))
            self.allocated_bytes += size
        return self.canvases[event]

    def update(self, sample_id, probability, label):
        if sample_id not in self.shapes:
            raise ValueError(f'Unknown evaluation sample ID: {sample_id}')
        if sample_id in self.seen_ids:
            raise ValueError(f'Duplicate evaluation sample ID: {sample_id}')
        probability, label = np.asarray(probability), np.asarray(label)
        if label.shape != self.shapes[sample_id] or probability.shape != label.shape:
            raise ValueError(f'Prediction/label shape differs from patch: {sample_id}')
        if not np.isin(label, (-100, 0, 1)).all():
            raise ValueError(f'Expected binary labels or ignore index -100: {sample_id}')
        valid = label != -100
        observed = probability[valid]
        if not np.isfinite(observed).all() or (observed < 0).any() or (observed > 1).any():
            raise ValueError(f'Expected finite probabilities in [0,1] on valid pixels: {sample_id}')
        row = self.dataset.by_id[sample_id]
        canvas = self._canvas(row['event'])
        r0, c0, _, _ = self.extents[row['event']]
        r, c = row['row'] - r0, row['col'] - c0
        h, w = label.shape
        area = np.s_[r:r+h, c:c+w]
        old = canvas['label'][area]
        if np.any(valid & (old != -100) & (old != label)):
            raise ValueError(f'Conflicting labels on overlapping pixels: {sample_id}')
        old[valid] = label[valid]
        canvas['sum'][area] += np.where(valid, probability, 0)
        canvas['count'][area] += valid.astype(np.uint32)
        self.seen_ids.add(sample_id)

    def probabilities(self):
        for event, canvas in self.canvases.items():
            covered = canvas['count'] > 0
            probability = np.divide(canvas['sum'], canvas['count'],
                                    out=np.zeros_like(canvas['sum']), where=covered)
            yield event, probability, canvas['label'], covered

    def compute(self):
        global_metrics = BinaryMetrics(self.threshold)
        events = {}
        # Score bounded strips, avoiding full-size probability/boolean temporaries
        # for every event during each training validation epoch.
        for event, canvas in self.canvases.items():
            metric = BinaryMetrics(self.threshold)
            strip_height = max(1, 1024 ** 2 // canvas['sum'].shape[1])
            for start in range(0, canvas['sum'].shape[0], strip_height):
                area = np.s_[start:start + strip_height, :]
                count = canvas['count'][area]
                probability = np.divide(canvas['sum'][area], count,
                                        out=np.zeros_like(canvas['sum'][area]), where=count > 0)
                label = canvas['label'][area]
                metric.update(probability, label)
                global_metrics.update(probability, label)
            events[event] = metric.compute()
        return global_metrics.compute(), events


def susceptibility_strata(mosaic):
    """Score fixed prior bins after predictions; never pass this prior to a model.

    This optional test-only diagnostic also applies to optical-only runs. It
    preserves the same union/overlap policy as the primary geographic metric.
    """
    prior_maps = {}
    for row in mosaic.dataset.rows:
        if row['id'] not in mosaic.seen_ids:
            continue
        event = row['event']
        canvas = mosaic.canvases[event]
        if event not in prior_maps:
            prior_maps[event] = np.full(canvas['label'].shape, np.nan, np.float32)
        valid = mosaic.dataset.read(row, 'valid')[0].astype(bool)
        prior = mosaic.dataset.read(row, 'susceptibility')[0].astype(np.float32)
        if not np.isfinite(prior[valid]).all() or ((prior[valid] < 0) | (prior[valid] > 1)).any():
            raise ValueError('Invalid observed susceptibility in test diagnostics')
        r0, c0, _, _ = mosaic.extents[event]
        r, c = row['row'] - r0, row['col'] - c0
        h, w = prior.shape
        view = prior_maps[event][r:r+h, c:c+w]
        shared = valid & np.isfinite(view)
        if not np.array_equal(view[shared], prior[shared]):
            raise ValueError('Conflicting observed susceptibility in overlapping test patches')
        view[valid] = prior[valid]
    edges = (0., .05, .1, .2, .4, .6, .8, 1.)
    totals = [BinaryMetrics(mosaic.threshold) for _ in range(len(edges) - 1)]
    low = BinaryMetrics(mosaic.threshold)
    events = {}
    for event, probability, label, covered in mosaic.probabilities():
        prior = prior_maps[event]
        if not np.isfinite(prior[covered]).all():
            raise ValueError('Missing observed susceptibility in covered test domain')
        event_low = BinaryMetrics(mosaic.threshold)
        selected = covered & (prior < .1)
        low.update(probability[selected], label[selected])
        event_low.update(probability[selected], label[selected])
        events[event] = event_low.compute()
        for index, (lower, upper) in enumerate(zip(edges, edges[1:])):
            selected = covered & (prior >= lower) & ((prior <= upper) if index == len(totals) - 1 else (prior < upper))
            totals[index].update(probability[selected], label[selected])
    return dict(
        source='observed susceptibility, read only after prediction for test stratification',
        domain='unique valid union; same averaged probabilities and threshold as primary IoU',
        low_prior_cutoff=.1, low_prior=low.compute(), low_prior_events=events,
        bins=[dict(lower=lower, upper=upper, upper_inclusive=index == len(totals)-1,
                   metrics=metric.compute())
              for index, (lower, upper, metric) in enumerate(zip(edges, edges[1:], totals))],
    )


@torch.inference_mode()
def evaluate(model, loader, device, threshold=0.5, max_batches=None):
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError('max_batches must be a positive integer')
    if not len(loader.dataset):
        raise ValueError('Cannot evaluate an empty dataset')
    was_training = model.training
    patch_metrics = BinaryMetrics(threshold)
    mosaic = MosaicAccumulator(loader.dataset, threshold)
    diagnostics_enabled = getattr(loader.dataset, 'susceptibility_diagnostics', False)
    empty_patches = empty_fp = empty_valid = 0
    model.eval()
    try:
        batches = loader if max_batches is None else islice(loader, max_batches)
        for batch in batches:
            labels = batch['label'].numpy()
            if labels.ndim != 3:
                raise ValueError('Evaluation labels must have shape [B,H,W]')
            if 'valid' in batch:
                valid = batch['valid'].numpy()
                if valid.shape != labels.shape or not np.array_equal(valid, labels != -100):
                    raise ValueError('Evaluation valid mask and ignored label domain disagree')
            logits = model(batch['image'].to(device, non_blocking=True))
            if not isinstance(logits, torch.Tensor) or tuple(logits.shape) != (len(labels), 1, *labels.shape[-2:]):
                raise ValueError('Evaluation model must return logits with shape [B,1,H,W] matching labels')
            valid_logits = logits[:, 0][torch.as_tensor(labels != -100, device=logits.device)]
            if not torch.isfinite(valid_logits).all():
                raise ValueError('Non-finite evaluation logits on valid pixels')
            probability = logits.float().sigmoid()[:, 0].cpu().numpy()
            if len(batch['id']) != len(labels):
                raise ValueError('Evaluation sample IDs and batch size differ')
            patch_metrics.update(probability, labels)
            for sample_id, p, label in zip(batch['id'], probability, labels):
                mosaic.update(sample_id, p, label)
                if diagnostics_enabled and not np.any(label == 1):
                    empty_patches += 1
                    empty_valid += int(np.count_nonzero(label != -100))
                    empty_fp += int(np.count_nonzero((label != -100) & (p >= threshold)))
        complete = not mosaic.missing_ids
        if max_batches is None and not complete:
            raise ValueError(f'Incomplete evaluation loader: {len(mosaic.missing_ids)} sample IDs were not evaluated')
        unique, events = mosaic.compute()
        macro = {}
        macro_counts = {}
        for key in ('precision', 'recall', 'f1', 'iou', 'miou', 'accuracy'):
            values = [metrics[key] for metrics in events.values() if metrics[key] is not None]
            macro[key] = float(np.mean(values)) if values else None
            macro_counts[key] = len(values)
        extra = {}
        if diagnostics_enabled:
            extra = dict(susceptibility_strata=susceptibility_strata(mosaic),
                         empty_foreground_patches=dict(patches=empty_patches, fp=empty_fp,
                             valid_pixels=empty_valid, false_positive_rate=empty_fp/empty_valid if empty_valid else None,
                             domain='patch observations; overlap counted, descriptive only'))
        return dict(patch=patch_metrics.compute(), unique_pixel=unique, events=events,
                    **extra,
                    event_macro=macro, event_macro_defined_counts=macro_counts,
                    expected_events=sorted(mosaic.extents), evaluated_events=sorted(events),
                    event_macro_domain='observed events; undefined metric values excluded per key',
                    evaluated_samples=len(mosaic.seen_ids), complete=complete,
                    missing_samples=len(mosaic.missing_ids),
                    allocated_mosaic_bytes=mosaic.allocated_bytes,
                    threshold=threshold, evaluation_domain='valid union of selected split patches; not a full-scene census',
                    overlap_aggregation='mean probability, then threshold once per event pixel')
    finally:
        model.train(was_training)
