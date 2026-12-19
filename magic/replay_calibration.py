"""Class-balanced feature calibration with one or more replay anchors per class.

Only raw Gaussian means are transported; prototype directions stay fixed.
For k=1 the original feature/prototype calibration functions are called directly
to preserve their exact arithmetic and random-number sequence. Otherwise each
old class uses the mean of its paired replay changes and N-k Gaussian plus k
actual cached-feature rows. No state is attached to the phase-one model.
"""
import json
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from . import feature_calibration as fc
from . import prototype_calibration as pc
from . import convergence as cv
from .prototype_calibration import (identity_state, differentiable_group_affine,
    _validate_state, state_parameter_count, state_digest)
from .prototypes import MeanPrototypeHead


def replay_calibration_options(config):
    return pc.prototype_calibration_options(config)


def _options(config):
    options = replay_calibration_options(config)
    if options is None:
        raise ValueError('Replay calibration must be explicitly enabled')
    return options


def _quota(features, labels, old_classes, dimension):
    features, labels = fc._features_labels(features, labels, dimension)
    if old_classes < 1 or not torch.equal(labels.unique(sorted=True), torch.arange(old_classes)):
        raise ValueError('Replay must cover exactly every old class')
    counts = torch.bincount(labels, minlength=old_classes)
    return features, labels, counts.tolist()


def _audit_counts(counts):
    return counts[0] if min(counts) == max(counts) else counts


def update_statistics(bank, current_features, labels, old_before, old_after, old_labels, options):
    """Append new statistics and move old raw means by mean of paired changes."""
    options = _options(options)
    if bank is None:
        return fc.update_statistics(None, current_features, labels, old_before, old_after, old_labels, options)
    old_n, dimension = fc._validate_bank(bank)
    current, labels = fc._features_labels(current_features, labels, dimension)
    before, replay_y, quota = _quota(old_before, old_labels, old_n, dimension)
    after, after_y, after_quota = _quota(old_after, old_labels, old_n, dimension)
    if before.shape != after.shape or quota != after_quota or not torch.equal(replay_y, after_y):
        raise ValueError('Before/after replay rows must be paired in exactly the same order')
    if max(quota) == 1:
        return fc.update_statistics(bank, current_features, labels, old_before, old_after, old_labels, options)
    if max(quota) > options['samples_per_class']:
        raise ValueError('Replay quota cannot exceed the balanced feature count per class')
    new_ids = labels.unique(sorted=True)
    if not torch.equal(new_ids, torch.arange(old_n, old_n+len(new_ids))):
        raise ValueError('Append exactly contiguous unseen current classes')
    paired_delta = after-before
    delta = torch.stack([paired_delta[replay_y == label].mean(0) for label in range(old_n)])
    moved_means = bank['means']+delta
    means, covariances, counts = list(moved_means.unbind()), list(bank['covariances'].unbind()), bank['counts'].tolist()
    transport = [dict(class_id=label, replay_rows=quota[label], mean_translation_l2=float(delta[label].norm()),
                      delta=delta[label].tolist(), translation_sha256=fc._tensor_sha(delta[label]),
                      old_mean_sha256=fc._tensor_sha(bank['means'][label]),
                      translated_mean_sha256=fc._tensor_sha(moved_means[label])) for label in range(old_n)]
    class_stats = []
    for label in new_ids.tolist():
        chosen = current[labels == label]
        mean, covariance, item = fc.covariance_from_features(chosen, options)
        means.append(mean); covariances.append(covariance); counts.append(len(chosen))
        class_stats.append(dict(class_id=label, **item))
    result = dict(format=bank['format'], class_ids=torch.arange(old_n+len(new_ids)),
                  means=torch.stack(means).detach().clone(),
                  covariances=torch.stack(covariances).detach().clone(),
                  counts=torch.tensor(counts, dtype=torch.long))
    fc._validate_bank(result)
    if not torch.equal(result['covariances'][:old_n], bank['covariances']):
        raise RuntimeError('Historical covariance changed during replay mean transport')
    return result, dict(class_ids=result['class_ids'].tolist(), old_class_ids=list(range(old_n)),
        new_class_ids=new_ids.tolist(), class_count=len(result['class_ids']),
        source_current_rows=len(labels), view='complete', normalized_features=False,
        replay_per_old_class=_audit_counts(quota), old_replay_rows=len(replay_y), transport=transport,
        transport_rule='old raw mean + class mean of (student-after - teacher-before) same-cache raw CLS',
        old_covariances_unchanged=True, old_covariance_reestimated=False, current_class_statistics=class_stats,
        bank_sha256_before=fc.statistics_digest(bank), bank_sha256_after=fc.statistics_digest(result),
        tensor_storage_bytes=fc.statistics_storage_bytes(result), stored_dtype='float32',
        full_covariance=True, old_raw_samples_used=0, test_samples_used=0,
        persistent_raw_samples=False, persistent_sample_features=False, prototype_directions_modified=False,
        scope='Paired per-class replay mean translation with retained historical covariance')


def _sampling_inputs(bank, current_features, current_labels, replay_after, replay_labels):
    classes, dimension = fc._validate_bank(bank)
    current, labels = fc._features_labels(current_features, current_labels, dimension)
    new_ids = labels.unique(sorted=True)
    old_n = int(new_ids.min())
    if old_n < 1 or not torch.equal(new_ids, torch.arange(old_n, classes)):
        raise ValueError('Calibration needs old Gaussian classes plus all current new classes')
    replay, replay_y, quota = _quota(replay_after, replay_labels, old_n, dimension)
    return current, labels, replay, replay_y, old_n, quota


def sample_calibration_epoch(bank, current_features, current_labels, replay_after, replay_labels,
                             options, generator, *, _factors=None):
    """Class-grouped samples: 0=Gaussian, 1=actual replay, 2=current real."""
    options = _options(options)
    current, labels, replay, replay_y, old_n, quota = _sampling_inputs(
        bank, current_features, current_labels, replay_after, replay_labels)
    if max(quota) == 1:
        return fc.sample_calibration_epoch(bank, current_features, current_labels, replay_after,
                                           replay_labels, options, generator, _factors=_factors)
    if not isinstance(generator, torch.Generator) or generator.device.type != 'cpu':
        raise ValueError('Require a dedicated CPU sampling generator')
    n, dimension = options['samples_per_class'], current.shape[1]
    if max(quota) > n:
        raise ValueError('Replay quota cannot exceed the per-class sampled feature count')
    factors = fc._sampling_factors(bank, old_n) if _factors is None else _factors
    if factors.shape != bank['covariances'][:old_n].shape or factors.device.type != 'cpu':
        raise ValueError('Gaussian factor layout differs from old full covariances')
    parts, targets, sources = [], [], []
    for label in bank['class_ids'].tolist():
        if label < old_n:
            k = quota[label]
            noise = torch.randn(n-k, dimension, generator=generator, dtype=torch.float32)
            generated = noise@factors[label].T+bank['means'][label]
            points = torch.cat((generated, replay[replay_y == label]), 0)
            source = torch.cat((torch.zeros(n-k, dtype=torch.long), torch.ones(k, dtype=torch.long)))
        else:
            available = current[labels == label]
            indices = torch.randint(len(available), (n,), generator=generator)
            points, source = available[indices], torch.full((n,), 2, dtype=torch.long)
        parts.append(points); targets.append(torch.full((n,), label, dtype=torch.long)); sources.append(source)
    return torch.cat(parts), torch.cat(targets), torch.cat(sources)


def calibrate_scores(model, bank, current_features, labels, replay_after, replay_labels,
                     options, stage, smoke=False, convergence=None, check_every=15, *, margin_config=None):
    """Fit only external per-stage score scalars using balanced Gaussian features.

    The original stage-affine optimizer is retained; only per-class replay
    sampling and its audited source counts differ. Prototype heads and all model parameters and
    buffers stay bitwise unchanged, including their current/birth prototypes.
    """
    options = replay_calibration_options(options)
    if options is None:
        raise ValueError('Prototype calibration must be explicitly enabled')
    if isinstance(stage, bool) or not isinstance(stage, int) or stage < 1 or not isinstance(smoke, bool):
        raise ValueError('Fit score calibration only after an incremental stage')
    current, labels, replay, replay_y, old_n, quota = _sampling_inputs(
        bank, current_features, labels, replay_after, replay_labels)
    draw = partial(sample_calibration_epoch, bank, current, labels, replay, replay_y, options)
    replay_count = sum(quota)
    policy = None if smoke else convergence
    if max(quota) == 1 and policy is None and margin_config is None:
        return pc.calibrate_scores(model, bank, current_features, labels, replay_after, replay_labels,
                                   options, stage, smoke=smoke)
    if max(quota) > options['samples_per_class']:
        raise ValueError('Replay quota cannot exceed the balanced feature count per class')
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
    observations = []
    margin_counts=torch.zeros(4,dtype=torch.long,device=device) if margin_config is not None else None
    with fc._preserve_execution_state(model), torch.enable_grad(), torch.autocast(device_type=device.type, enabled=False):
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.SGD([log_scales, biases], lr=options['lr'],
                                    momentum=options['momentum'], weight_decay=options['weight_decay'])
        if policy:
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: cv.rate_ratio(i/epochs, policy['tail_lr_ratio']))
            probe_gen = torch.Generator().manual_seed((seed+104729) % 2**63)
            probe, probe_y, _ = draw(probe_gen, _factors=factors)
            with torch.no_grad():
                probe = probe.to(device)
                probe_logits = torch.cat([head(probe) for head in model.heads], dim=1)
                probe_y = probe_y.to(device)
            del probe
        else:
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        for epoch in cv.epochs(epochs, policy):
            features, targets, sources = draw(generator, _factors=factors)
            expected_sources = [old_n*options['samples_per_class']-replay_count, replay_count,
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
                ce = F.cross_entropy(calibrated, target)
                loss = ce
                if margin_config is not None:
                    from magic.method.gaussian_margin import directional_losses
                    cfg,previous_affine=margin_config
                    prior=pc.apply_scores(raw_logits[:,:old_n],previous_affine)
                    extra,counts=directional_losses(calibrated,target,sources[pick].to(device),
                        prior.argmax(1)==target,old_n,cfg['margin_logits'])
                    margin_counts+=counts
                    loss=ce+cfg['weight']*extra
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError('Nonfinite prototype-calibration CE')
                loss.backward()
                if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in (log_scales, biases)):
                    raise RuntimeError('Missing/nonfinite group-affine gradient')
                optimizer.step()
                if (not bool(torch.isfinite(log_scales.exp()).all()) or bool((log_scales.exp() <= 0).any())
                        or not bool(torch.isfinite(biases).all())):
                    raise RuntimeError('Group-affine parameters became invalid')
                total_ce += float(ce.detach())*len(pick)
                correct += int((calibrated.detach().argmax(1) == target).sum())
                steps += 1
            scheduler.step()
            entry = dict(epoch=epoch+1, cross_entropy=total_ce/len(targets), oa=100.*correct/len(targets),
                         lr=lr, rows=len(targets), source_counts=dict(zip(('gaussian', 'replay', 'current_real'), expected_sources)))
            history.append(entry)
            if policy and (epoch+1) % check_every == 0:
                with torch.no_grad():
                    scores = differentiable_group_affine(probe_logits, bounds, log_scales, biases)
                    values = dict(probe_loss=float(F.cross_entropy(scores,probe_y)),
                                  probe_oa=float((scores.argmax(1)==probe_y).float().mean()*100))
                entry['convergence'] = cv.measure(observations, epoch+1, epochs, values, policy)
            if (epoch+1) % 10 == 0 or epoch+1 == epochs:
                print(json.dumps(dict(prototype_calibration=True, stage=stage, epoch=epoch+1,
                                      minimum_epochs=epochs, loss=entry['cross_entropy'], oa=entry['oa'], lr=lr)), flush=True)
            if entry.get('convergence', {}).get('converged'):
                break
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
    return result, dict(**(dict(gaussian_margin_counts=margin_counts.tolist()) if margin_config is not None else {}), enabled=True, stage=stage, options=options, epochs=len(history),
        configured_epochs=options['epochs'], final_epoch=len(history),
        convergence=(dict(policy=policy,minimum_epochs=epochs,actual_epochs=len(history),final=observations[-1],
                          diagnostic_interval=check_every,probe_seed=(seed+104729) % 2**63,test_rows_used=0) if policy else None),
        checkpoint_selection='Final converged training probe' if policy else 'Final configured calibration epoch',
        history=history, training_metrics='Online SGD predictions on each epoch resampled balanced feature set',
        optimizer='SGD on external nonbase log-scale/bias only',
        scheduler='Cosine with inverse-time positive tail' if policy else 'CosineAnnealingLR per epoch, eta_min=0', optimizer_steps=steps,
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
        sampling_per_class=dict(old=dict(gaussian=_audit_counts([options['samples_per_class']-k for k in quota]),
                                         actual_replay=_audit_counts(quota)),
                                new=dict(current_real=options['samples_per_class'], replacement=True)),
        old_replay_rows=replay_count, replay_per_old_class=_audit_counts(quota), current_real_rows=len(labels), full_covariance=True,
        statistics_bank_sha256=bank_before, feature_dimension=dimension, view='complete',
        nonhead_sha256_before=nonhead_before, nonhead_sha256_after=nonhead_after,
        heads_sha256_before=heads_before, heads_sha256_after=heads_after,
        all_model_tensors_unchanged=True, nonhead_unchanged=True, prototype_heads_unchanged=True,
        statistics_bank_unchanged=True, learned_prototype_parameters=0, model_trainable_parameters=0,
        feature_model_forwards=0, prototype_head_forwards=steps*len(model.heads),
        old_raw_samples_used=0, test_samples_used=0, replay_token_samples_added=0,
        persistent_sample_features=False, state_attached_to_model=False,
        rng_restored=True, training_modes_restored=True, requires_grad_restored=True, gradients_restored=True)
