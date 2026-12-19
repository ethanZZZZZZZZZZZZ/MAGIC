"""Gaussian sufficient statistics, paired mean transport and balanced feature sampling."""
from collections.abc import Mapping
from contextlib import contextmanager, nullcontext
import hashlib
import json
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from . import convergence as cv


_FORMAT = 'mic_feature_calibration_full_cov_v1'
_DEFAULTS = dict(epochs=100, lr=.01, momentum=.9, weight_decay=5e-4,
                 batch_size=256, samples_per_class=256, feature_batch_size=64,
                 shrinkage=.1, jitter_scale=1e-4, jitter_floor=1e-6, seed=31993)
_INT_OPTIONS = {'epochs', 'batch_size', 'samples_per_class', 'feature_batch_size', 'seed'}


def feature_calibration_options(config):
    if config is None:
        return None
    if not isinstance(config, Mapping) or set(config) - set(_DEFAULTS):
        raise ValueError('Unknown feature_calibration option; allowed: ' + ', '.join(_DEFAULTS))
    result = {}
    for name, default in _DEFAULTS.items():
        value = config.get(name, default)
        if name in _INT_OPTIONS:
            minimum = 0 if name == 'seed' else 2 if name == 'samples_per_class' else 1
            if (isinstance(value, bool) or not isinstance(value, int) or value < minimum
                    or (name == 'seed' and value > 2**63 - 1)):
                raise ValueError('Invalid feature-calibration integer option: ' + name)
            result[name] = value
        else:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError('Feature-calibration numeric options must be finite: ' + name)
            if (value < 0 or (name in ('lr', 'jitter_scale', 'jitter_floor') and value <= 0)
                    or (name == 'momentum' and value >= 1) or (name == 'shrinkage' and value > 1)):
                raise ValueError('Feature-calibration numeric option outside its domain: ' + name)
            result[name] = float(value)
    return result


def _options(config):
    result = feature_calibration_options(config)
    if result is None:
        raise ValueError('Feature calibration must be explicitly enabled')
    return result


def _features_labels(features, labels, dimension=None):
    if (not torch.is_tensor(features) or not features.is_floating_point()
            or features.ndim != 2 or features.shape[1] < 1 or not len(features)
            or not bool(torch.isfinite(features).all())
            or (dimension is not None and features.shape[1] != dimension)):
        raise ValueError('Expected nonempty finite [sample,raw-feature] values')
    if (not torch.is_tensor(labels) or labels.ndim != 1 or len(labels) != len(features)
            or labels.dtype not in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)
            or bool((labels < 0).any())):
        raise ValueError('Expected one nonnegative integer class ID per feature')
    return (features.detach().to(device='cpu', dtype=torch.float32).contiguous(),
            labels.detach().to(device='cpu', dtype=torch.long).contiguous())


def _tensor_bytes(value):
    return value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()


def _tensor_sha(value):
    h = hashlib.sha256(str((tuple(value.shape), value.dtype)).encode())
    h.update(_tensor_bytes(value))
    return h.hexdigest()


def model_tensor_digest(model, *, heads=False):
    """Hash parameters and buffers; head identity is the existing heads.* prefix."""
    h = hashlib.sha256()
    for kind, items in (('parameter', model.named_parameters()), ('buffer', model.named_buffers())):
        for name, value in items:
            if name.startswith('heads.') == heads:
                h.update((kind + ':' + name).encode())
                h.update(str((tuple(value.shape), value.dtype)).encode())
                h.update(_tensor_bytes(value))
    return h.hexdigest()


@contextmanager
def _preserve_execution_state(model):
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    torch_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    modes = [(module, module.training) for module in model.modules()]
    # Optimizer.zero_grad(set_to_none=True) detaches references instead of editing
    # old gradient tensors. No non-head optimizer is constructed in this module.
    parameter_state = [(parameter, parameter.requires_grad, parameter.grad)
                       for parameter in model.parameters()]
    try:
        model.eval()
        yield
    finally:
        for parameter, requires_grad, gradient in parameter_state:
            parameter.requires_grad_(requires_grad)
            parameter.grad = gradient
        for module, training in modes:
            module.training = training
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)




def _device(model):
    devices = {parameter.device for parameter in model.parameters()}
    if len(devices) != 1:
        raise ValueError('Feature calibration requires a model on one device')
    return next(iter(devices))








def covariance_from_features(features, options):
    """Unbiased full covariance, diagonal shrinkage and trace-scaled jitter."""
    options = _options(options)
    if (not torch.is_tensor(features) or features.ndim != 2 or len(features) < 2
            or features.shape[1] < 1 or not features.is_floating_point()
            or not bool(torch.isfinite(features).all())):
        raise ValueError('Estimate full covariance from at least two finite current training features')
    values = features.detach().to(device='cpu', dtype=torch.float64)
    mean = values.mean(0)
    centered = values - mean
    covariance = centered.T @ centered / (len(values)-1)
    variance_scale = float(covariance.diagonal().mean())
    shrinkage = options['shrinkage']
    covariance = ((1-shrinkage) * covariance +
                  shrinkage * torch.diag(covariance.diagonal()))
    jitter = max(options['jitter_floor'], options['jitter_scale'] * variance_scale)
    covariance.diagonal().add_(jitter)
    covariance = (covariance + covariance.T) * .5
    mean, covariance = mean.float(), covariance.float()
    if not bool(torch.isfinite(mean).all()) or not bool(torch.isfinite(covariance).all()):
        raise ValueError('Class statistics overflowed FP32 storage')
    # Test the actual stored matrix; do not silently replace it by another metric.
    torch.linalg.cholesky(covariance.double())
    return mean, covariance, dict(rows=len(values), dimension=values.shape[1],
        covariance_denominator=len(values)-1, shrinkage=shrinkage,
        empirical_variance_scale=variance_scale, jitter=jitter,
        mean_sha256=_tensor_sha(mean), covariance_sha256=_tensor_sha(covariance),
        full_covariance=True, positive_definite=True)


def _validate_bank(bank):
    keys = {'format', 'class_ids', 'means', 'covariances', 'counts'}
    if not isinstance(bank, Mapping) or set(bank) != keys or bank['format'] != _FORMAT:
        raise ValueError('Unsupported feature-calibration statistics bank')
    ids, means, covariance, counts = (bank[key] for key in ('class_ids', 'means', 'covariances', 'counts'))
    if (any(not torch.is_tensor(value) or value.device.type != 'cpu' for value in (ids, means, covariance, counts))
            or ids.dtype != torch.long or ids.ndim != 1 or not len(ids)
            or not torch.equal(ids, torch.arange(len(ids)))
            or means.dtype != torch.float32 or means.ndim != 2 or len(means) != len(ids) or means.shape[1] < 1
            or covariance.dtype != torch.float32 or covariance.shape != (len(ids), means.shape[1], means.shape[1])
            or counts.dtype != torch.long or counts.shape != ids.shape or bool((counts < 2).any())
            or not bool(torch.isfinite(means).all()) or not bool(torch.isfinite(covariance).all())
            or not torch.equal(covariance, covariance.transpose(1, 2))):
        raise ValueError('Invalid full-covariance CPU bank tensors')
    return len(ids), means.shape[1]


def statistics_digest(bank):
    if bank is None:
        return None
    _validate_bank(bank)
    h = hashlib.sha256(_FORMAT.encode())
    for key in ('class_ids', 'means', 'covariances', 'counts'):
        h.update(key.encode()); h.update(_tensor_bytes(bank[key]))
    return h.hexdigest()


def statistics_storage_bytes(bank):
    _validate_bank(bank)
    return sum(value.numel() * value.element_size() for value in bank.values() if torch.is_tensor(value))


def update_statistics(bank, current_features, labels, old_before, old_after, old_labels, options):
    """Return a new bank: translate old means, retain old covariance, append new classes.

    ``old_before`` and ``old_after`` must be evaluations of the same ordered cache
    rows. Their shared label vector is validated; row-ID identity is the caller's
    responsibility because this API receives features, not a cache object.
    """
    options = _options(options)
    current_features, labels = _features_labels(current_features, labels)
    old_n, dimension = (0, current_features.shape[1]) if bank is None else _validate_bank(bank)
    if current_features.shape[1] != dimension:
        raise ValueError('Feature dimension changed across calibration stages')
    new_ids = labels.unique(sorted=True)
    if not torch.equal(new_ids, torch.arange(old_n, old_n+len(new_ids))):
        raise ValueError('Append only contiguous unseen classes; statistics cannot be committed twice')
    if bank is None:
        if any(value is not None for value in (old_before, old_after, old_labels)):
            raise ValueError('Base statistics must not contain previous-class replay features')
        means, covariances, counts = [], [], []
        transport = []
    else:
        before, old_y = _features_labels(old_before, old_labels, dimension)
        after, checked_y = _features_labels(old_after, old_labels, dimension)
        if (before.shape != after.shape or len(old_y) != old_n
                or not torch.equal(old_y.sort().values, bank['class_ids'])
                or not torch.equal(old_y, checked_y)):
            raise ValueError('Mean transport requires exactly one same-cache before/after row per old class')
        order = old_y.argsort()
        delta = after[order] - before[order]
        means = list((bank['means'] + delta).unbind())
        covariances = list(bank['covariances'].unbind())
        counts = bank['counts'].tolist()
        transport = [dict(class_id=label, replay_rows=1, mean_translation_l2=float(delta[label].norm()),
                          delta=delta[label].tolist(),
                          translation_sha256=_tensor_sha(delta[label]),
                          old_mean_sha256=_tensor_sha(bank['means'][label]),
                          translated_mean_sha256=_tensor_sha(means[label])) for label in range(old_n)]
    class_stats = []
    for label in new_ids.tolist():
        values = current_features[labels == label]
        mean, covariance, audit = covariance_from_features(values, options)
        means.append(mean); covariances.append(covariance); counts.append(len(values))
        class_stats.append(dict(class_id=label, **audit))
    result = dict(format=_FORMAT, class_ids=torch.arange(old_n+len(new_ids)),
                  means=torch.stack(means).detach().clone(),
                  covariances=torch.stack(covariances).detach().clone(),
                  counts=torch.tensor(counts, dtype=torch.long))
    _validate_bank(result)
    if old_n and not torch.equal(result['covariances'][:old_n], bank['covariances']):
        raise RuntimeError('Historical covariance must remain bitwise unchanged')
    return result, dict(class_ids=result['class_ids'].tolist(), old_class_ids=list(range(old_n)),
        new_class_ids=new_ids.tolist(), class_count=len(result['class_ids']),
        source_current_rows=len(labels), view='complete', normalized_features=False,
        transport=transport, transport_rule='old mean + student-after same-cache CLS - teacher-before same-cache CLS',
        old_covariances_unchanged=True, old_covariance_reestimated=False, current_class_statistics=class_stats,
        bank_sha256_before=statistics_digest(bank), bank_sha256_after=statistics_digest(result),
        tensor_storage_bytes=statistics_storage_bytes(result), stored_dtype='float32',
        full_covariance=True, old_raw_samples_used=0, test_samples_used=0,
        persistent_raw_samples=False, persistent_sample_features=False,
        scope='One replay anchor estimates a class translation; historical covariance is retained, not re-estimated')


def _sampling_inputs(bank, current_features, current_labels, replay_after, replay_labels):
    classes, dimension = _validate_bank(bank)
    current_features, current_labels = _features_labels(current_features, current_labels, dimension)
    new_ids = current_labels.unique(sorted=True)
    old_n = int(new_ids.min())
    if not old_n or not torch.equal(new_ids, torch.arange(old_n, classes)):
        raise ValueError('Classifier calibration requires old classes plus all current new classes')
    replay_after, replay_labels = _features_labels(replay_after, replay_labels, dimension)
    if len(replay_labels) != old_n or not torch.equal(replay_labels.sort().values, torch.arange(old_n)):
        raise ValueError('Require exactly one actual replay feature per old class')
    return current_features, current_labels, replay_after, replay_labels, old_n


def _sampling_factors(bank, old_n):
    return torch.linalg.cholesky(bank['covariances'][:old_n].double()).float()


def sample_calibration_epoch(bank, current_features, current_labels, replay_after, replay_labels,
                             options, generator, *, _factors=None):
    """Pure feature sampling: source codes 0=Gaussian, 1=replay, 2=current real.

    Old classes get N-1 Gaussian draws and their single actual replay feature;
    new classes get N draws with replacement from all current real features.
    Every class has N rows. This function returns class-grouped rows; the caller
    shuffles them with the same dedicated generator before SGD.
    """
    options = _options(options)
    current, labels, replay, replay_y, old_n = _sampling_inputs(
        bank, current_features, current_labels, replay_after, replay_labels)
    if not isinstance(generator, torch.Generator) or generator.device.type != 'cpu':
        raise ValueError('Feature sampling requires a dedicated CPU torch.Generator')
    factors = _sampling_factors(bank, old_n) if _factors is None else _factors
    if factors.shape != bank['covariances'][:old_n].shape or factors.device.type != 'cpu':
        raise ValueError('Gaussian factor layout differs from old-class full covariances')
    n, dimension = options['samples_per_class'], current.shape[1]
    values, targets, sources = [], [], []
    for label in bank['class_ids'].tolist():
        if label < old_n:
            noise = torch.randn(n-1, dimension, generator=generator, dtype=torch.float32)
            generated = noise @ factors[label].T + bank['means'][label]
            points = torch.cat((generated, replay[replay_y == label]), 0)
            source = torch.cat((torch.zeros(n-1, dtype=torch.long), torch.ones(1, dtype=torch.long)))
        else:
            available = current[labels == label]
            indices = torch.randint(len(available), (n,), generator=generator)
            points, source = available[indices], torch.full((n,), 2, dtype=torch.long)
        values.append(points); targets.append(torch.full((n,), label, dtype=torch.long)); sources.append(source)
    return torch.cat(values), torch.cat(targets), torch.cat(sources)
