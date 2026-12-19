"""Visible-only sensor batches for Houston and MUFFLE with DeLo-style missing tables."""
import hashlib
import random

import numpy as np
import torch

from magic.data.houston_npy import HoustonNpyInputs


MODALITIES = ('hsi', 'lidar')
STATES = ('complete', 'hsi_only', 'lidar_only')


def table_for_task(size, ratio, condition, both_ratio, seed):
    """Apply DeLo BaseDataset's rule to the rows of one task and one split."""
    rng = random.Random(seed)
    selected = rng.sample(range(size), int(size * ratio))
    table = np.zeros(size, dtype=np.int8)
    if condition == 'missing_hsi':
        table[selected] = 2
    elif condition in ('missing_lidar', 'both'):
        table[selected] = 1
        if condition == 'both':
            table[rng.sample(selected, int(len(selected) * both_ratio))] = 2
    else:
        raise ValueError(f'Unknown missing condition: {condition}')
    return table


def visible(codes, modality):
    return np.flatnonzero(codes != (2 if modality == 'hsi' else 1))


class Observations:
    """One packed tensor per sensor. A hidden sensor has no stored row for that object."""

    def __init__(self, codes, values):
        self.codes = np.asarray(codes, dtype=np.int8)
        self.values = values
        self.indices = {}
        self.positions = {}
        if self.codes.ndim != 1 or not np.isin(self.codes, (0, 1, 2)).all():
            raise ValueError('Invalid observation codes')
        for name in MODALITIES:
            rows = visible(self.codes, name)
            if (name in values) != bool(len(rows)) or (len(rows) and len(values[name]) != len(rows)):
                raise ValueError('Visible row count does not match sensor tensors')
            self.indices[name] = rows
            positions = np.full(len(self.codes), -1, dtype=np.int64)
            positions[rows] = np.arange(len(rows))
            self.positions[name] = positions

    def rows_for(self, name, rows):
        positions = self.positions[name][rows]
        if (positions < 0).any():
            raise ValueError('Attempted to access an unobserved modality')
        if len(positions) == len(self.indices[name]) and np.array_equal(rows, self.indices[name]):
            return self.values[name]
        return self.values[name][positions.tolist()]

    def take(self, rows):
        rows = np.asarray(rows, dtype=np.int64)
        codes = self.codes[rows]
        values = {}
        for name in MODALITIES:
            selected = rows[visible(codes, name)]
            if len(selected):
                values[name] = self.rows_for(name, selected)
        return Observations(codes, values)

    def encode(self, model, augment=False):
        values = {}
        if augment:
            device = next(iter(self.values.values())).device
            flips = [torch.rand((len(self.codes), 1, 1, 1), device=device) < .5 for _ in range(3)]
        for name, value in self.values.items():
            if augment:
                idx = self.indices[name].tolist()
                for mask, axis in zip(flips[:2], (-1, -2)):
                    value = torch.where(mask[idx], value.flip(axis), value)
                value = torch.where(flips[2][idx], value.transpose(-2, -1), value)
            values[name] = model.encode_modality(name, value)
        return Observations(self.codes, values)

    def views(self, model, *, expand=False, features_only=False, accumulator=None):
        groups = {}
        for code, state in enumerate(STATES):
            rows = (self.indices[MODALITIES[code - 1]] if expand and code
                    else np.flatnonzero(self.codes == code))
            if len(rows):
                names = MODALITIES if code == 0 else (MODALITIES[code - 1],)
                inputs = {name:self.rows_for(name, rows) for name in names}
                options = {} if accumulator is None else {'response_accumulator': accumulator}
                out = model.forward_from_tokens(inputs, features_only=features_only, **options)
                groups[state] = (rows, out)
        return groups

    @staticmethod
    def in_input_order(groups, key):
        rows = np.concatenate([ix for ix, _ in groups.values()])
        if not np.array_equal(np.sort(rows), np.arange(len(rows))):
            raise ValueError('Natural-view predictions must cover each sample exactly once')
        values = torch.cat([out[key] for _, out in groups.values()])
        return values[np.argsort(rows).tolist()]

    def to(self, device, dtype):
        return Observations(self.codes, {k:v.to(device=device, dtype=dtype) for k,v in self.values.items()})

    def cpu_record(self):
        x = self.to('cpu', torch.float16)
        return dict(codes=x.codes.copy(), values={name:v.contiguous() for name,v in x.values.items()})

    @classmethod
    def concat(cls, packets):
        codes = np.concatenate([p.codes for p in packets])
        values = {}
        for name in MODALITIES:
            tensors = [p.values[name] for p in packets if name in p.values]
            if tensors:
                values[name] = torch.cat(tensors)
        return cls(codes, values)


class MaskedHouston:
    def __init__(self, data, protocol, ratio, condition, *, allow_absent_sensor=False):
        if not isinstance(data, HoustonNpyInputs) and not hasattr(data, 'sensor_patches'):
            raise TypeError('Expected Houston NPY inputs or a sensor patch reader')
        self.data, self.device, self.y, self.bounds = data, data.device, data.y, data.bounds
        self.tables, self.ids = {}, {}
        self.protocol = dict(ratio=ratio, condition=condition, both_ratio=protocol['both_ratio'],
            mask_seed=protocol['mask_seed'], states=STATES, table_counts={}, source_sha256=data.meta['source_sha256'],
            training_rows_sha256=data.meta['selected_row_ids_sha256'])
        for split_index, split in enumerate(('train', 'test')):
            table = np.full(len(self.y[split]), -1, dtype=np.int8)
            self.protocol['table_counts'][split] = []
            for stage, (lo, hi) in enumerate(zip(self.bounds, self.bounds[1:])):
                ids = (data.selected_train_ids(stage) if split == 'train'
                       else np.flatnonzero((self.y[split] >= lo) & (self.y[split] < hi)))
                self.ids[split,stage] = ids
                codes = table_for_task(len(ids), ratio, condition, protocol['both_ratio'],
                                       protocol['mask_seed'] + 1000*split_index + stage)
                table[ids] = codes
                self.protocol['table_counts'][split].append(np.bincount(codes,minlength=3).tolist())
            self.tables[split] = table
        self.protocol['table_sha256'] = {k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in self.tables.items()}
        channels = data.meta.get('channels', {}).get('hsi', 144)
        self.band_slices = dict(hsi=slice(0, channels), lidar=slice(channels, channels + 1))
        if data.meta.get('dataset') in ('muffle', 'houston2017'):
            self.protocol['scene'] = data.meta
        self.offset, self.scale = {}, {}
        self.protocol['base_standardization'] = {}
        ids = self.ids['train',0]
        for name, bands in self.band_slices.items():
            observed = ids[visible(self.tables['train'][ids], name)]
            if not len(observed):
                if allow_absent_sensor and ratio == 1 and condition == 'missing_' + name:
                    self.protocol['base_standardization'][name] = dict(rows=0, never_observed=True)
                    continue
                raise ValueError(f'No observed base samples for {name}')
            pixels = np.asarray(self._sensor_patches('train', observed, bands), dtype=np.float64)
            mean = pixels.mean(axis=(0,1,2)).astype(np.float32)
            std = pixels.std(axis=(0,1,2))
            scale = np.where(std > 0, std, 1.).astype(np.float32)
            self.offset[name] = torch.as_tensor(mean, device=self.device)[None,:,None,None]
            self.scale[name] = torch.as_tensor(scale, device=self.device)[None,:,None,None]
            self.protocol['base_standardization'][name] = dict(rows=len(observed), fit_split='train',
                fit_ids_sha256=hashlib.sha256(observed.tobytes()).hexdigest(), mean=mean.tolist(), scale=scale.tolist())

    def _sensor_patches(self, split, ids, bands):
        if hasattr(self.data, 'sensor_patches'):
            return self.data.sensor_patches(split, ids, bands)
        return self.data._patches[split][ids, :, :, bands]

    def batch(self, split, ids):
        ids = np.asarray(ids, dtype=np.int64)
        codes = self.tables[split][ids]
        if np.any(codes < 0):
            raise ValueError('Unselected training rows cannot enter the run')
        values = {}
        for name, bands in self.band_slices.items():
            observed = ids[visible(codes, name)]
            if len(observed):
                a = self._sensor_patches(split, observed, bands).transpose(0,3,1,2)
                x = torch.as_tensor(np.ascontiguousarray(a), device=self.device)
                values[name] = x.sub(self.offset[name]).div_(self.scale[name])
        return Observations(codes, values)
