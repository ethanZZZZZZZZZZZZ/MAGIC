"""Post-hoc stage-group affine calibration of fixed cosine prototype scores.

Nothing is attached to the model: phase-one training always sees its original
prototype logits. A separate checkpoint-level state stores positive group
scales and group biases for evaluation only. Base-group scores are copied
without arithmetic. Every stage starts again from identity calibration.
"""
from collections.abc import Mapping
import hashlib
import json

import torch
from torch import nn
from torch.nn import functional as F

from . import feature_calibration as fc
from .prototypes import MeanPrototypeHead


_FORMAT = 'mic_prototype_stage_affine_v1'


def prototype_calibration_options(config):
    """Same strictly validated feature/statistics/SGD settings as linear CA."""
    return fc.feature_calibration_options(config)


def _bounds(class_bounds, classes=None):
    if torch.is_tensor(class_bounds):
        if class_bounds.dtype != torch.long or class_bounds.ndim != 1 or class_bounds.device.type != 'cpu':
            raise ValueError('class_bounds must be a CPU int64 vector or an integer list')
        values = class_bounds.tolist()
    elif isinstance(class_bounds, (tuple, list)):
        values = list(class_bounds)
    else:
        raise ValueError('Expected stage-group class boundaries')
    if (len(values) < 2 or any(isinstance(v, bool) or not isinstance(v, int) for v in values)
            or values[0] != 0 or any(a >= b for a, b in zip(values[:-1], values[1:]))
            or (classes is not None and values[-1] != classes)):
        raise ValueError('Class boundaries must start at zero and strictly cover all score columns')
    return tuple(values)


def identity_state(class_bounds):
    bounds = _bounds(class_bounds)
    groups = len(bounds)-1
    return dict(format=_FORMAT, class_bounds=torch.tensor(bounds, dtype=torch.long),
                log_scales=torch.zeros(groups, dtype=torch.float32),
                biases=torch.zeros(groups, dtype=torch.float32))


def _validate_state(state, classes=None):
    if (not isinstance(state, Mapping)
            or set(state) != {'format', 'class_bounds', 'log_scales', 'biases'}
            or state['format'] != _FORMAT):
        raise ValueError('Unsupported prototype-score calibration state')
    bounds = _bounds(state['class_bounds'], classes)
    for name in ('log_scales', 'biases'):
        value = state[name]
        if (not torch.is_tensor(value) or value.device.type != 'cpu' or value.dtype != torch.float32
                or value.shape != (len(bounds)-1,) or value.requires_grad
                or not bool(torch.isfinite(value).all()) or float(value[0]) != 0.):
            raise ValueError('Saved affine values must be finite detached CPU FP32 vectors with base fixed at zero')
    scales = state['log_scales'].exp()
    if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
        raise ValueError('All saved prototype-group scales must be finite and positive')
    return bounds


def state_digest(state):
    bounds = _validate_state(state)
    h = hashlib.sha256((_FORMAT + ':' + repr(bounds)).encode())
    for name in ('log_scales', 'biases'):
        h.update(name.encode()); h.update(fc._tensor_bytes(state[name]))
    return h.hexdigest()


def state_parameter_count(state):
    """Number of fitted scalars, excluding the two fixed base-reference zeros."""
    return 2 * (len(_validate_state(state))-2)


def differentiable_group_affine(logits, class_bounds, nonbase_log_scales, nonbase_biases):
    """Pure FP32 score transform; differentiable only where supplied tensors are.

    The base prefix has no multiply/add operation. Within each other stage, all
    classes share one positive scale ``exp(log_a_g)`` and one bias ``b_g``.
    No per-class vector, feature mapping or prototype direction is learned.
    """
    if (not torch.is_tensor(logits) or not logits.is_floating_point() or logits.ndim != 2
            or logits.shape[1] < 1 or not bool(torch.isfinite(logits).all())):
        raise ValueError('Expected finite floating [sample,class] raw prototype logits')
    bounds = _bounds(class_bounds, logits.shape[1])
    count = len(bounds)-2
    for value in (nonbase_log_scales, nonbase_biases):
        if (not torch.is_tensor(value) or value.dtype != torch.float32 or value.device != logits.device
                or value.shape != (count,) or not bool(torch.isfinite(value).all())):
            raise ValueError('Expected one finite FP32 scale/bias variable per nonbase stage on the logits device')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        values = logits.float()
        scales = nonbase_log_scales.exp()
        if not bool(torch.isfinite(scales).all()) or bool((scales <= 0).any()):
            raise ValueError('Exponentiated group scales overflowed or underflowed')
        pieces = [values[:, :bounds[1]]]
        for group, (start, stop) in enumerate(zip(bounds[1:-1], bounds[2:])):
            pieces.append(values[:, start:stop] * scales[group] + nonbase_biases[group])
        result = torch.cat(pieces, dim=1)
        if not bool(torch.isfinite(result).all()):
            raise ValueError('Calibrated prototype scores are nonfinite')
        return result


def apply_scores(logits, state):
    """Apply a detached checkpoint-level calibration state at evaluation time."""
    if not torch.is_tensor(logits) or logits.ndim != 2:
        raise ValueError('Expected [sample,class] logits')
    bounds = _validate_state(state, logits.shape[1])
    return differentiable_group_affine(logits, bounds,
        state['log_scales'][1:].to(device=logits.device), state['biases'][1:].to(device=logits.device))


def calibrate_scores(model, bank, current_features, labels, replay_after, replay_labels,
                     options, stage, smoke=False):
    """Fit only external per-stage score scalars using balanced Gaussian features.

    The existing complete-view statistics, transport and class sampling protocol
    come from feature_calibration. Prototype heads and all model parameters and
    buffers stay bitwise unchanged, including their current/birth prototypes.
    """
    options = prototype_calibration_options(options)
    if options is None:
        raise ValueError('Prototype calibration must be explicitly enabled')
    if isinstance(stage, bool) or not isinstance(stage, int) or stage < 1 or not isinstance(smoke, bool):
        raise ValueError('Fit score calibration only after an incremental stage')
    current, labels, replay, replay_y, old_n = fc._sampling_inputs(
        bank, current_features, labels, replay_after, replay_labels)
    classes, dimension = fc._validate_bank(bank)
    if (not hasattr(model, 'heads') or len(model.heads) != stage+1
            or any(type(head) is not MeanPrototypeHead or head.in_features != dimension
                   or any(True for _ in head.parameters()) for head in model.heads)
            or sum(head.out_features for head in model.heads) != classes
            or sum(head.out_features for head in model.heads[:-1]) != old_n):
        raise ValueError('Score calibration requires original parameter-free prototype heads in stage/class order')
    bounds = [0]
    for head in model.heads:
        bounds.append(bounds[-1]+head.out_features)
    initial = identity_state(bounds)
    device = fc._device(model)
    nonhead_before = fc.model_tensor_digest(model)
    heads_before = fc.model_tensor_digest(model, heads=True)
    bank_before = fc.statistics_digest(bank)
    flags_before = [(name, p.requires_grad) for name, p in model.named_parameters()]
    epochs = min(2, options['epochs']) if smoke else options['epochs']
    seed = (options['seed']+stage) % 2**63
    generator = torch.Generator(device='cpu').manual_seed(seed)
    factors = fc._sampling_factors(bank, old_n)
    # These two small vectors are never registered on the model or its heads.
    log_scales = nn.Parameter(torch.zeros(stage, dtype=torch.float32, device=device))
    biases = nn.Parameter(torch.zeros(stage, dtype=torch.float32, device=device))
    history, steps, base_checks = [], 0, 0
    with fc._preserve_execution_state(model), torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.SGD([log_scales, biases], lr=options['lr'],
                                    momentum=options['momentum'], weight_decay=options['weight_decay'])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        for epoch in range(epochs):
            features, targets, sources = fc.sample_calibration_epoch(
                bank, current, labels, replay, replay_y, options, generator, _factors=factors)
            expected_sources = [old_n*(options['samples_per_class']-1), old_n,
                                (classes-old_n)*options['samples_per_class']]
            if (not bool(torch.isfinite(features).all())
                    or not torch.equal(torch.bincount(targets, minlength=classes),
                                       torch.full((classes,), options['samples_per_class']))
                    or torch.bincount(sources, minlength=3).tolist() != expected_sources):
                raise RuntimeError('Prototype calibration sample counts differ from the balanced protocol')
            order = torch.randperm(len(targets), generator=generator)
            total_ce, correct = 0., 0
            lr = float(optimizer.param_groups[0]['lr'])
            for start in range(0, len(order), options['batch_size']):
                pick = order[start:start+options['batch_size']]
                batch, target = features[pick].to(device), targets[pick].to(device)
                with torch.no_grad():
                    raw_logits = torch.cat([head(batch) for head in model.heads], dim=1)
                optimizer.zero_grad(set_to_none=True)
                calibrated = differentiable_group_affine(raw_logits, bounds, log_scales, biases)
                # Equality includes raw sign bits, not just numerical equality.
                if not torch.equal(calibrated[:, :bounds[1]].contiguous().view(torch.int32),
                                   raw_logits[:, :bounds[1]].contiguous().view(torch.int32)):
                    raise RuntimeError('Fixed base-group prototype scores changed')
                base_checks += 1
                loss = F.cross_entropy(calibrated, target)
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite prototype-calibration CE')
                loss.backward()
                if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in (log_scales, biases)):
                    raise RuntimeError('Missing/nonfinite group-affine gradient')
                optimizer.step()
                if (not bool(torch.isfinite(log_scales.exp()).all()) or bool((log_scales.exp() <= 0).any())
                        or not bool(torch.isfinite(biases).all())):
                    raise RuntimeError('Group-affine parameters became invalid')
                total_ce += float(loss.detach())*len(pick)
                correct += int((calibrated.detach().argmax(1) == target).sum())
                steps += 1
            scheduler.step()
            entry = dict(epoch=epoch+1, cross_entropy=total_ce/len(targets), oa=100.*correct/len(targets),
                         lr=lr, rows=len(targets), source_counts=dict(zip(('gaussian', 'replay', 'current_real'), expected_sources)))
            history.append(entry)
            if (epoch+1) % 10 == 0 or epoch+1 == epochs:
                print(json.dumps(dict(prototype_calibration=True, stage=stage, epoch=epoch+1,
                                      epochs=epochs, loss=entry['cross_entropy'], oa=entry['oa'], lr=lr)), flush=True)
    result = identity_state(bounds)
    result['log_scales'][1:] = log_scales.detach().cpu()
    result['biases'][1:] = biases.detach().cpu()
    _validate_state(result)
    nonhead_after = fc.model_tensor_digest(model)
    heads_after = fc.model_tensor_digest(model, heads=True)
    if nonhead_before != nonhead_after or heads_before != heads_after:
        raise RuntimeError('Score calibration changed model parameters or prototype buffers')
    if bank_before != fc.statistics_digest(bank):
        raise RuntimeError('Score calibration changed its feature-statistics bank')
    if flags_before != [(name, p.requires_grad) for name, p in model.named_parameters()]:
        raise RuntimeError('Score calibration failed to restore requires_grad flags')
    groups = [dict(group=group, class_start=start, class_stop=stop,
                   log_scale=float(result['log_scales'][group]),
                   scale=float(result['log_scales'][group].exp()),
                   bias=float(result['biases'][group]), trainable=group > 0)
              for group, (start, stop) in enumerate(zip(bounds[:-1], bounds[1:]))]
    return result, dict(enabled=True, stage=stage, options=options, epochs=epochs,
        configured_epochs=options['epochs'], final_epoch=epochs,
        checkpoint_selection='Final calibration epoch only; no validation/test selection',
        history=history, training_metrics='Online SGD predictions on each epoch resampled balanced feature set',
        optimizer='SGD on external nonbase log-scale/bias only',
        scheduler='CosineAnnealingLR per epoch, eta_min=0', optimizer_steps=steps,
        initial_lr=options['lr'], final_lr=float(optimizer.param_groups[0]['lr']), effective_seed=seed,
        class_bounds=bounds, groups=groups, calibration_parameters=state_parameter_count(result),
        serialized_scalar_count=2*(stage+1), score_state_sha256=state_digest(result),
        initial_state_sha256=state_digest(initial), reinitialized_identity=True,
        calibration_values_changed=state_digest(result) != state_digest(initial),
        state_tensor_bytes=sum(value.numel()*value.element_size() for value in result.values() if torch.is_tensor(value)),
        base_identity_exact=True, base_identity_bitwise_checks=base_checks,
        score_rule='group 0 unchanged; group g>0: exp(log_scale_g) * original prototype logit + bias_g',
        original_prototype_scales=[float(head.scale) for head in model.heads],
        old_class_ids=list(range(old_n)), new_class_ids=list(range(old_n, classes)),
        rows_per_epoch=classes*options['samples_per_class'], samples_per_class=options['samples_per_class'],
        sampling_per_class=dict(old=dict(gaussian=options['samples_per_class']-1, actual_replay=1),
                                new=dict(current_real=options['samples_per_class'], replacement=True)),
        old_replay_rows=old_n, current_real_rows=len(labels), full_covariance=True,
        statistics_bank_sha256=bank_before, feature_dimension=dimension, view='complete',
        nonhead_sha256_before=nonhead_before, nonhead_sha256_after=nonhead_after,
        heads_sha256_before=heads_before, heads_sha256_after=heads_after,
        all_model_tensors_unchanged=True, nonhead_unchanged=True, prototype_heads_unchanged=True,
        statistics_bank_unchanged=True, learned_prototype_parameters=0, model_trainable_parameters=0,
        feature_model_forwards=0, prototype_head_forwards=steps*len(model.heads),
        old_raw_samples_used=0, test_samples_used=0, replay_token_samples_added=0,
        persistent_sample_features=False, state_attached_to_model=False,
        rng_restored=True, training_modes_restored=True, requires_grad_restored=True, gradients_restored=True)
