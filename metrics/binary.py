"""Explicit valid-pixel binary confusion metrics (undefined ratios are None)."""
import math
import numpy as np
import torch


class BinaryMetrics:
    def __init__(self, threshold=0.5):
        self.threshold = float(threshold)
        if not math.isfinite(self.threshold) or not 0 <= self.threshold <= 1:
            raise ValueError('threshold must be finite and lie in [0, 1]')
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, probability, label):
        if isinstance(probability, torch.Tensor):
            probability = probability.detach().float().cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()
        probability, label = np.asarray(probability), np.asarray(label)
        if probability.ndim == label.ndim + 1:
            if probability.ndim >= 2 and probability.shape[1] == 1 and probability[:, 0].shape == label.shape:
                probability = probability[:, 0]
            elif probability.shape[0] == 1 and probability[0].shape == label.shape:
                probability = probability[0]
        if probability.shape != label.shape:
            raise ValueError(f'Prediction/label shapes differ: {probability.shape}, {label.shape}')
        valid = label != -100
        p, y = probability[valid], label[valid]
        if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError('Expected binary labels and finite probabilities in [0,1]')
        pred, truth = p >= self.threshold, y.astype(bool)
        self.tp += int(np.count_nonzero(pred & truth))
        self.fp += int(np.count_nonzero(pred & ~truth))
        self.fn += int(np.count_nonzero(~pred & truth))
        self.tn += int(np.count_nonzero(~pred & ~truth))

    def compute(self):
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        def ratio(a, b):
            return a / b if b else None
        iou = ratio(tp, tp + fp + fn)
        background_iou = ratio(tn, tn + fp + fn)
        defined = [v for v in (iou, background_iou) if v is not None]
        return dict(precision=ratio(tp, tp + fp), recall=ratio(tp, tp + fn),
                    f1=ratio(2 * tp, 2 * tp + fp + fn), iou=iou,
                    miou=sum(defined) / len(defined) if defined else None,
                    accuracy=ratio(tp + tn, tp + fp + fn + tn),
                    specificity=ratio(tn, tn + fp), tp=tp, fp=fp, fn=fn, tn=tn,
                    valid_pixels=tp + fp + fn + tn)
