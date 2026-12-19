"""Read supplied Houston 11x11 patches without changing their preprocessing.

The NPY row order and train/test membership are authoritative. Coordinates are
not available here, so this adapter makes no claim about spatial overlap or the
upstream scene-normalization recipe.
"""
import hashlib
from pathlib import Path

import numpy as np
import torch

def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()


TEST_CLASS_COUNTS = (
    1101, 1104, 547, 1094, 1092, 175, 1118, 1094, 1102, 1077, 1085, 1083, 319, 278, 510,
)
SOURCE_NAMES = (
    'train_patches.npy', 'train_labels.npy', 'test_patches.npy', 'test_labels.npy',
)


class HoustonNpyInputs:
    """Use stored NHWC patches; retain the existing 150/100 training budget."""

    def __init__(self, data_root, device, task_sizes=(6, 3, 3, 3)):
        _require(isinstance(task_sizes, (tuple, list)) and len(task_sizes) > 0
                 and all(isinstance(size, int) and not isinstance(size, bool) and size > 0
                         for size in task_sizes)
                 and task_sizes[0] in (6, 9) and sum(task_sizes) == 15,
                 'Houston NPY task_sizes must start with 6 or 9 and sum to 15')
        self.root = Path(data_root).expanduser().resolve()
        self.device = torch.device(device)
        self.task_sizes = tuple(task_sizes)
        self.bounds = (0, *np.cumsum(self.task_sizes).tolist())
        source_hashes = {name: _file_sha(self.root / name) for name in SOURCE_NAMES}
        self._patches, self.y = {}, {}
        observed_ranges, source_shapes = {}, {}
        for split, rows, expected_counts in (
                ('train', 2250, [150] * 15), ('test', 12779, list(TEST_CLASS_COUNTS))):
            patches = np.load(self.root / f'{split}_patches.npy', mmap_mode='r', allow_pickle=False)
            labels = np.load(self.root / f'{split}_labels.npy', mmap_mode='r', allow_pickle=False)
            _require(patches.dtype == np.dtype('float32') and patches.shape == (rows, 11, 11, 145),
                     'Expected float32 NHWC Houston ' + split + ' patches of shape '
                     + str((rows, 11, 11, 145)))
            _require(labels.shape == (rows,) and np.issubdtype(labels.dtype, np.integer)
                     and np.array_equal(np.unique(labels), np.arange(1, 16)),
                     'Expected one-based Houston ' + split + ' labels 1..15')
            targets = np.asarray(labels, dtype=np.int64).copy() - 1
            _require(np.bincount(targets, minlength=15).tolist() == expected_counts,
                     'Unexpected supplied Houston ' + split + ' NPY class counts')
            minimum, maximum = float('inf'), float('-inf')
            # Read small chunks; never materialize the complete patch dataset.
            for start in range(0, rows, 64):
                chunk = patches[start:start + 64]
                _require(np.isfinite(chunk).all(), 'Non-finite Houston ' + split + ' patches')
                minimum = min(minimum, float(chunk.min()))
                maximum = max(maximum, float(chunk.max()))
            _require(minimum >= -1e-6 and maximum <= 1. + 1e-6,
                     'Expected supplied Houston ' + split + ' values within [0,1] tolerance 1e-6')
            # Validation does not rescale or clip the supplied float32 values.
            patches.flags.writeable = False
            targets.flags.writeable = False
            self._patches[split], self.y[split] = patches, targets
            observed_ranges[split] = dict(min=minimum, max=maximum)
            source_shapes[split] = list(patches.shape)

        self.stage_ids = [np.concatenate([
            np.flatnonzero(self.y['train'] == label)[:150 if stage == 0 else 100]
            for label in range(self.bounds[stage], self.bounds[stage + 1])])
            for stage in range(len(self.task_sizes))]
        self.selected_ids = np.concatenate(self.stage_ids)
        self.train_counts = tuple(map(len, self.stage_ids))
        self.test_counts = tuple(int(np.count_nonzero(self.y['test'] < width))
                                 for width in self.bounds[1:])
        expected_train_counts = tuple(size * (150 if stage == 0 else 100)
                                      for stage, size in enumerate(self.task_sizes))
        _require(self.train_counts == expected_train_counts
                 and len(self.selected_ids) == sum(expected_train_counts)
                 and len(np.unique(self.selected_ids)) == len(self.selected_ids),
                 'Houston NPY task partitions must select unique 150/100 rows per class')
        for stage, ids in enumerate(self.stage_ids):
            lo, hi = self.bounds[stage:stage + 2]
            _require(np.all((self.y['train'][ids] >= lo) & (self.y['train'][ids] < hi)),
                     'A selected Houston NPY row belongs to another task')
            ids.flags.writeable = False
        self.selected_ids.flags.writeable = False

        self.meta = dict(
            dataset='houston', data_format='preprocessed_npy', source_root=str(self.root),
            source_sha256=source_hashes, source_patch_shapes=source_shapes,
            channels=dict(hsi=144, lidar=1), patch_size=11,
            source_layout='NHWC float32', observed_value_ranges=observed_ranges,
            normalization='Use supplied float32 patches unchanged; no normalization in this loader',
            preprocessing_source='Existing train_patches.npy and test_patches.npy; upstream processing not inferred',
            model_input='NCHW float32 145x11x11; no resize, recropping, clipping, or extra padding; patch1 stem',
            train_rows=2250, test_rows=12779, train_per_class=[150] * 15,
            test_per_class=list(TEST_CLASS_COUNTS), class_order=list(range(1, 16)),
            bounds_zero_based=list(self.bounds), train_counts=list(self.train_counts),
            test_counts=list(self.test_counts), selected_train_rows=len(self.selected_ids),
            sampling='All 150/class in base, first 100/class in increments; preserve supplied NPY row order within class',
            row_order='Supplied NPY row IDs; no spatial reordering', test_split_unchanged=True,
            test_rows_removed=0, coordinates_available=False,
            provided_train_test_overlap=None, selected_train_test_overlap=None,
            independent_heldout_test=None,
            evaluation_protocol='Retain every supplied test NPY row; evaluate all seen classes',
            overlap_assessment='Unknown from this loader: no train/test scene coordinates are provided',
            labels_zero_based_sha256={split: _array_sha(values) for split, values in self.y.items()},
            selected_row_ids_sha256={str(stage): _array_sha(ids) for stage, ids in enumerate(self.stage_ids)},
        )

    def raw(self, split, ids):
        _require(split in self.y, 'Expected Houston NPY split train or test')
        ids = np.asarray(ids)
        _require(ids.ndim == 1 and np.issubdtype(ids.dtype, np.integer),
                 'Expected one-dimensional integer NPY row IDs')
        _require(np.all((ids >= 0) & (ids < len(self.y[split]))),
                 'Houston NPY row ID outside supplied split')
        # Copy after NHWC->NCHW so CPU tensors cannot mutate the read-only mmap.
        # Values are not interpolated or converted to a different floating type.
        batch = np.array(self._patches[split][ids].transpose(0, 3, 1, 2),
                         dtype=np.float32, order='C', copy=True)
        return torch.as_tensor(batch, device=self.device)

    def selected_train_ids(self, stage):
        if not 0 <= stage < len(self.stage_ids):
            raise IndexError(f'Houston stage must be between 0 and {len(self.stage_ids) - 1}')
        return self.stage_ids[stage].copy()
