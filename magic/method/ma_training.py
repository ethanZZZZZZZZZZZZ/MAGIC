"""Stage-end paired statistics for the classifier actually used at inference."""
import copy
import math

import numpy as np
import torch

from magic import prototype_calibration, soft_prototype_readout
from magic.models.model import RanPACTokenMoEModel
from .observations import STATES
from .ma_history import MissingAwareHistory
from .ma_model import MissingAwareMoEModel


def options(config):
    defaults = dict(beta_joint=1.0, beta_modality=1.0, gamma=1.0,
                    eps=1e-6, qr_init=False, statistics_batch_size=4)
    if not isinstance(config, dict) or set(config) - set(defaults) - {'gap_rule', 'response_scope'}:
        raise ValueError('Invalid missing_aware_history options')
    opts = dict(defaults, **config)
    if opts.get('response_scope', 'expert') not in ('expert', 'pool'):
        raise ValueError('Invalid missing_aware_history.response_scope')
    if opts.get('gap_rule', 'relative_gradient') not in ('relative_gradient', 'probability_margin'):
        raise ValueError('Invalid missing_aware_history.gap_rule')
    for key in ('beta_joint', 'beta_modality', 'gamma', 'eps'):
        value = opts[key]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value < 0 or (key == 'eps' and value == 0)):
            raise ValueError(f'Invalid missing_aware_history.{key}')
    if type(opts['qr_init']) is not bool:
        raise ValueError('qr_init must be boolean')
    if type(opts['statistics_batch_size']) is not int or opts['statistics_batch_size'] < 1:
        raise ValueError('statistics_batch_size must be a positive integer')
    return opts


def build_model(spec, device, *, native_base=False):
    cls = RanPACTokenMoEModel if native_base else MissingAwareMoEModel
    extra = {} if native_base else dict(qr_init=spec['missing_aware_history']['qr_init'],
        view_routing=spec.get('view_routing', 'fused'),
        expert_profile=spec.get('expert_profile', 'fixed_linear'))  # Earlier MA checkpoints.
    return cls.from_local_backbone(
        **spec['backbone_init'], in_chans=spec['input_channels'],
        hsi_channels=spec['hsi_channels'], expert_count=4, top_k=2, rank=8,
        classifier=spec['classifier'], base_full=False, **extra
    ).to(device)


def import_historical_base(destination, base):
    """Mirror the reference base handoff, including its training RNG position.

    The original response-model importer constructs a topology template, then
    validates a full load on a disposable model before loading the live model.
    These allocations advance the CPU RNG used for minibatches and replay.
    """
    saved = base.compact_state_dict()
    template = copy.deepcopy(destination)
    template.expand_stage(base.stage_class_ids[0], base.stage_state_support[0])
    template.freeze_interface()
    meta = template.get_extra_state()
    for key, value in saved['_extra_state'].items():
        if key != 'adapter_placement' and meta.get(key) != value:
            raise ValueError(f'Native base topology mismatch: {key}')
    saved['_extra_state'] = meta
    copy.deepcopy(destination).load_compact_state_dict(saved)
    destination.load_compact_state_dict(saved)
    return destination


def build_history(model, opts):
    return MissingAwareHistory(model.expert_weights(), view_routing=model.view_routing, eps=opts['eps'],
                              response_scope=opts.get('response_scope', 'expert'),
                              gap_rule=opts.get('gap_rule', 'relative_gradient'),
                              gamma=opts['gamma'], beta_joint=opts['beta_joint'],
                              beta_modality=opts['beta_modality']).to(next(model.parameters()).device)


def commit_stage(model, history, current, labels, stage, readout, affine, spec):
    """Each current object is visited once. Only genuine complete pairs get a gap."""
    device = next(model.parameters()).device
    batch_size = spec['missing_aware_history']['statistics_batch_size']
    model.eval()
    acc = history.new_accumulator()
    with soft_prototype_readout.use_readout(model, readout, spec['prototype_readout']['temperature']):
        for code, state in enumerate(STATES):
            positions = np.flatnonzero(current.codes == code)
            for start in range(0, len(positions), batch_size):
                rows = positions[start:start+batch_size]
                with torch.no_grad():
                    tokens = current.take(rows).encode(model).values
                views = {state: tokens}
                if state == 'complete':
                    views.update(hsi_only={'hsi': tokens['hsi']}, lidar_only={'lidar': tokens['lidar']})
                need_gradient = state == 'complete' and history.gap_rule == 'relative_gradient'
                with torch.set_grad_enabled(need_gradient), torch.autocast(device_type=device.type, enabled=False):
                    outputs = {}
                    for name, inputs in views.items():
                        out = model.forward_from_tokens(inputs, collect_inputs=True)
                        out['logits'] = prototype_calibration.apply_scores(out['logits'], affine)
                        outputs[name] = out
                    history.collect_batch(acc, model.expert_weights(), labels[rows].to(device), outputs)
                del outputs, out
    full, hsi, lidar = np.bincount(current.codes, minlength=3).tolist()
    expected = dict(complete=full, hsi_only=full+hsi, lidar_only=full+lidar)
    if acc['views'] != expected:
        raise RuntimeError('History collection did not cover the legal current views exactly once')
    return history.commit(acc, stage)
