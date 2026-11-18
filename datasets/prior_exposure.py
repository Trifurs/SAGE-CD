"""Model-input interventions that leave the observed raster and masks intact."""

import hashlib
import json
import math
from numbers import Real

import numpy as np


PRIOR_EXPOSURES = ('observed', 'neutral', 'shuffled')
TRAIN_NEUTRAL_SUSCEPTIBILITY = 0.27659374797433367
PERMUTATION_DEFINITION = (
    'For each image, enumerate the supplied common valid domain in row-major '
    'order. For n>1 choose a=104729 mod n, increment modulo n until gcd(a,n)=1; '
    'b=13007 mod n, replacing b=0 by 1. Assign output[i]=input[(a*i+b) mod n]. '
    'The bijection includes valid P=0, uses no RNG, labels, sample IDs or other '
    'images, and leaves the common valid mask unchanged. Outside it output is 0.'
)
TRAINING_PRIOR_DROPOUT_DEFINITION = (
    'Training with augmentation only: encode [landslide-prior-dropout-v1, '
    'integer seed, integer epoch, sample ID] as compact UTF-8 JSON. Interpret '
    'the first eight SHA256 bytes as an unsigned big-endian integer and drop '
    'when it is below floor(probability * 2**64). A dropped model-input prior '
    'is the fixed train-only susceptibility mean on the supplied common valid '
    'mask and zero outside. Exposure, labels, optical data, observed prior, '
    'validity and all process RNG states remain unchanged.'
)


def validate_training_prior_dropout_probability(probability):
    """Validate the config without silently accepting booleans or strings."""
    if (isinstance(probability, (bool, np.bool_)) or not isinstance(probability, Real)
            or not 0 <= probability <= 1 or not math.isfinite(float(probability))):
        raise ValueError('training_prior_dropout_probability must be a finite number in 0..1, not bool')
    return float(probability)


def drop_training_prior(sample_id, seed, epoch, probability):
    """Sample-stable Bernoulli choice without reading labels or using any RNG.

    Dataset order, batch boundaries, worker count and exposure are deliberately
    absent from this key, pairing the intervention across experimental arms.
    """
    probability = validate_training_prior_dropout_probability(probability)
    if probability == 0:
        return False
    if probability == 1:
        return True
    payload = json.dumps(['landslide-prior-dropout-v1', int(seed), int(epoch), str(sample_id)],
                         ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    draw = int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big')
    return draw < int(probability * (1 << 64))


def expose_prior(prior, valid, exposure='observed',
                 neutral_value=TRAIN_NEUTRAL_SUSCEPTIBILITY):
    """Return a fresh 1HW float32 input without mutating observed susceptibility.

    ``valid`` is the explicit stored observation mask, never ``prior > 0`` or an
    inferred optical nonzero mask. Nodata outside this domain is not inspected.
    """
    if exposure not in PRIOR_EXPOSURES:
        raise ValueError('susceptibility_exposure must be observed, neutral or shuffled')
    prior = np.asarray(prior)
    valid = np.asarray(valid, dtype=bool)
    if prior.shape != (1, *valid.shape) or valid.ndim != 2:
        raise ValueError('Expected one aligned susceptibility channel and a HW valid mask')
    values = prior[0, valid]
    if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
        raise ValueError('Susceptibility must lie in 0..1 on valid pixels')
    result = np.zeros(prior.shape, dtype=np.float32)
    if exposure == 'neutral':
        if (not np.isfinite(neutral_value)
                or float(neutral_value) != TRAIN_NEUTRAL_SUSCEPTIBILITY):
            raise ValueError('Neutral exposure uses the fixed train-only susceptibility mean')
        result[0, valid] = neutral_value
    elif exposure == 'observed' or values.size < 2:
        result[0, valid] = values
    else:
        count = values.size
        multiplier = 104729 % count
        while math.gcd(multiplier, count) != 1:
            multiplier = (multiplier + 1) % count
        shift = 13007 % count or 1
        order = (multiplier * np.arange(count, dtype=np.int64) + shift) % count
        result[0, valid] = values[order]
    return result


__all__ = ['PRIOR_EXPOSURES', 'TRAIN_NEUTRAL_SUSCEPTIBILITY',
           'PERMUTATION_DEFINITION', 'expose_prior',
           'TRAINING_PRIOR_DROPOUT_DEFINITION', 'drop_training_prior',
           'validate_training_prior_dropout_probability']
