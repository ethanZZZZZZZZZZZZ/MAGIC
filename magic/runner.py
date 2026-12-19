"""Run MAGIC on Houston2013, Houston2018 or MUUFL Gulfport."""
import argparse
import json
import os
from pathlib import Path

from . import center_replay, convergence, prototype_calibration

ROOT = Path(__file__).resolve().parents[1]


def local_path(value):
    path = Path(value).expanduser()
    return (path if path.is_absolute() else ROOT/path).resolve()


def validate_spec(spec):
    sizes = spec['task_sizes']
    if ([row['stage'] for row in spec['fixed_stages']] != list(range(1, len(sizes)))
            or spec['backbone_init']['seed'] != spec['seed']):
        raise ValueError('Check incremental schedules and initialization seed')
    expected = {'houston': (145, 144), 'muffle': (65, 64), 'houston2017': (51, 50)}
    if (spec['input_channels'], spec['hsi_channels']) != expected.get(spec['dataset']):
        raise ValueError('Check the HSI band count and the single LiDAR channel for this dataset')
    if (spec['classifier']['type'] != 'cosine_prototype' or not spec['replay_enabled']
            or not spec['replay_classification'] or spec['diagnostic_every'] < 1):
        raise ValueError('This protocol requires prototype classification and classification replay')
    center_replay.class_quotas(spec['replay_memory']['max_samples'], sum(sizes))
    prototype_calibration.prototype_calibration_options(spec['prototype_calibration'])
    convergence.settings(spec['training_convergence'])



def load_config(path, case, data_root=None):
    """Resolve one paper condition without modifying the dataset defaults."""
    from .method.ma_training import options

    spec = json.loads(local_path(path).read_text(encoding='utf-8'))
    cases = spec.pop('cases')
    if case not in cases:
        raise ValueError('Unknown case. Use one of ' + ', '.join(cases))
    pct, condition = case.split('_', 1)
    ratio = int(pct) / 100
    policy = spec.pop('missing_protocol')
    if not (0 <= ratio <= 1 and policy['both_ratio'] == 0.5
            and condition in {'both', 'missing_hsi', 'missing_lidar'}):
        raise ValueError('Invalid missing rate or condition')
    if set(cases[case]) != {'beta_joint', 'beta_modality'}:
        raise ValueError('Each case must define beta_joint and beta_modality')
    spec['missing_aware_history'] = options({**spec['missing_aware_history'], **cases[case]})
    spec['data_root'] = str(local_path(data_root or spec['data_root']))
    validate_spec(spec)
    formats = {'houston': 'preprocessed_npy', 'muffle': 'scene_mat', 'houston2017': 'scene_mat'}
    if (spec['input_format'] != formats[spec['dataset']]
            or spec['input_standardization'] != 'base_channel_zscore'
            or spec['B_weight'] or spec['C_weight'] or spec['base_run'] is not None
            or spec['replay_memory']['selection'] != 'nearest_class_center'
            or spec['view_routing'] != 'exclusive' or spec['expert_profile'] != 'historical_relu'
            or spec['missing_aware_history']['qr_init']):
        raise ValueError('Check the MAGIC input, routing and calibration settings')
    if 'gaussian_margin' in spec:
        margin = spec['gaussian_margin']
        if not all(margin[k] > 0 for k in ('weight', 'margin_logits', 'pseudo_per_class')):
            raise ValueError('Invalid Gaussian margin settings')
    return spec, policy, ratio, condition


def main():
    from .method.trainer import run_experiment

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/houston2013.json',
                        help='Dataset configuration relative to the repository root')
    parser.add_argument('--case', default='50_both', help='Case key from the JSON, e.g. 70_missing_hsi')
    parser.add_argument('--data-root', help='Override the directory containing the dataset files')
    parser.add_argument('--run', help='Output root. Each case is saved in a separate subdirectory.')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--smoke', action='store_true', help='Run two updates per stage on a short evaluation protocol')
    args = parser.parse_args()
    try:
        spec, policy, ratio, condition = load_config(args.config, args.case, args.data_root)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if not Path(spec['data_root']).is_dir():
        parser.error('Dataset directory does not exist. Pass --data-root or see README.md.')
    args.run = local_path(args.run or Path('runs') / Path(args.config).stem)
    if args.smoke:
        args.run = args.run / 'smoke'
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / ('.' + args.case + '.lock')).open('a') as lock:
        if os.name == 'posix':
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_experiment(args, spec, policy, ratio, condition)
