"""Training-only plateau checks on repeated observations of the same populations."""
import math
from itertools import count


DEFAULTS = dict(checks=4, loss_atol=0.015, loss_rtol=0.03, oa_tolerance_pp=1.0,
                tail_lr_ratio=0.05)


def settings(overrides=None):
    if overrides is None:
        overrides = {}
    if not isinstance(overrides, dict) or set(overrides) - set(DEFAULTS):
        raise ValueError('Invalid convergence settings')
    values = dict(DEFAULTS, **overrides)
    if type(values['checks']) is not int or values['checks'] < 2:
        raise ValueError('Need at least two observations to establish a plateau')
    for key in ('loss_atol', 'loss_rtol', 'oa_tolerance_pp', 'tail_lr_ratio'):
        v = values[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise ValueError('Expected a finite positive convergence setting for ' + key)
    if values['tail_lr_ratio'] > 1:
        raise ValueError('Tail learning rate must not exceed the main rate')
    return values


def epochs(minimum, policy):
    return range(minimum) if policy is None else count()


def rate_ratio(progress, tail):
    """Cosine to a positive rate, then a continuous inverse-time decay."""
    if progress <= 1:
        return tail + (1 - tail) * 0.5 * (1 + math.cos(math.pi * progress))
    return tail / progress


def measure(history, epoch, minimum, values, policy):
    """Every monitored loss and OA must stabilize over the same recent window."""
    if not values or not all(math.isfinite(v) for v in values.values()):
        raise ValueError('Missing or nonfinite convergence diagnostic')
    point = dict(epoch=epoch, values=values)
    history.append(point)
    window = history[-policy['checks']:]
    ranges, tolerances = {}, {}
    for key in values:
        series = [p['values'][key] for p in window]
        ranges[key] = max(series) - min(series)
        tolerances[key] = (policy['oa_tolerance_pp'] if key.endswith('_oa') else
            max(policy['loss_atol'], policy['loss_rtol'] * abs(sum(series) / len(series))))
    point.update(ranges=ranges, tolerances=tolerances, window_start_epoch=window[0]['epoch'],
                 converged=epoch >= minimum and len(window) == policy['checks']
                 and all(ranges[key] <= tolerances[key] for key in values))
    return point


def fit_values(diagnostics, objective):
    current = diagnostics['train']
    values = dict(objective_loss=objective, current_loss=current['cross_entropy'],
                  current_oa=current['new_global_oa'])
    replay = diagnostics.get('replay')
    if replay is not None:
        values.update(replay_loss=replay['cross_entropy'], replay_oa=replay['global_oa'])
    return values
