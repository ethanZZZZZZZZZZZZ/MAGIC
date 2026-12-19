"""Direct MUFFLE inputs shared with the existing RanPAC preprocessing protocol.

Only the normalized scene and sorted center coordinates are retained.
Read visible bands in NHWC format to match the observed-input pipeline.
"""
import hashlib
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch


TEST_CLASS_COUNTS = (269, 183, 1385, 6240, 2233, 466, 6687, 1826, 6882, 4270, 23246)
SOURCE_SHA256 = {
    'HSI_data.mat': '78fcf1e0925d7741143887723e09f2f7b8e6884cc6ffdb3afbbf3fd5123a88d6',
    'LiDAR_data.mat': '4fa81c0e22a5b35090db7fdfb5ab98608df790415ce79ac5b97652b1101ce546',
    'train_labels.mat': 'f93e6a8dab922cb66594f0314f8a60c7dacb41a43bb253dad7ad35f82408f00e',
    'test_labels.mat': '9b3810d6aadd67a12257f35aba8f7360cda00e6b6c4ab3f15f8f0f0c02dceb0b',
}


def _file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b''):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(values):
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


class MuffleInputs:
    """65 channels, 11x11 patches, natural class order and a five-class base."""

    def __init__(self, data_root, device, task_sizes=(5, 2, 2, 2)):
        _require(isinstance(task_sizes, (tuple, list)) and len(task_sizes) > 0 and
                 all(type(n) is int and n > 0 for n in task_sizes) and
                 task_sizes[0] == 5 and sum(task_sizes) == 11,
                 'MUFFLE requires a five-class base and 11 classes in total')
        self.task_sizes = tuple(task_sizes)
        self.bounds = (0, *np.cumsum(task_sizes).tolist())
        self.root = Path(data_root).expanduser().resolve()
        self.device = torch.device(device)
        source_hashes = {name: _file_sha(self.root / name) for name in SOURCE_SHA256}
        _require(source_hashes == SOURCE_SHA256, 'MUFFLE source MAT hashes differ from the audited dataset')
        hsi = loadmat(self.root / 'HSI_data.mat')['HSI_data']
        lidar = loadmat(self.root / 'LiDAR_data.mat')['LiDAR_data']
        _require(hsi.shape == (325, 220, 64) and lidar.shape == (325, 220),
                 'Expected aligned 325x220 scene with 64 HSI channels and one LiDAR channel')
        features = np.concatenate((hsi, lidar[..., None]), axis=2).astype(np.float32)
        _require(np.isfinite(features).all(), 'Non-finite MUFFLE sensor values')
        offset = features.min(axis=(0, 1), keepdims=True)
        features -= offset
        scale = features.max(axis=(0, 1), keepdims=True)
        np.divide(features, scale, out=features, where=scale > 0)
        _require(np.isfinite(features).all(), 'Non-finite normalized MUFFLE scene')
        normalized_sha = _array_sha(features)
        self.padded_scene = np.pad(features, ((5, 5), (5, 5), (0, 0)), mode='constant')
        self.padded_scene.flags.writeable = False
        # Shape: [scene row, scene column, channel, patch row, patch column].
        self._windows = np.lib.stride_tricks.sliding_window_view(
            self.padded_scene, (11, 11), axis=(0, 1))
        self.y, self.coords = {}, {}
        maps = {}
        for split in ('train', 'test'):
            labels = loadmat(self.root / (split + '_labels.mat'))[split + '_labels']
            _require(labels.shape == (325, 220) and
                     np.array_equal(np.unique(labels), np.arange(12)),
                     'Expected background 0 and supplied MUFFLE classes 1..11')
            maps[split] = labels
            coords = np.concatenate([np.argwhere(labels == c) for c in range(1, 12)]).astype(np.int64)
            targets = labels[coords[:, 0], coords[:, 1]].astype(np.int64) - 1
            expected = np.full(11, 150) if split == 'train' else np.asarray(TEST_CLASS_COUNTS)
            _require(np.array_equal(np.bincount(targets, minlength=11), expected),
                     'Unexpected MUFFLE ' + split + ' class counts')
            coords.flags.writeable = False
            targets.flags.writeable = False
            self.coords[split], self.y[split] = coords, targets
        overlap = (maps['train'] > 0) & (maps['test'] > 0)
        _require(int(overlap.sum()) == 1650 and
                 np.array_equal(maps['train'][overlap], maps['test'][overlap]),
                 'Supplied train/test overlap or its labels changed')
        self.stage_ids = [np.concatenate([
            np.flatnonzero(self.y['train'] == label)[:150 if stage == 0 else 100]
            for label in range(lo, hi)])
            for stage, (lo, hi) in enumerate(zip(self.bounds, self.bounds[1:]))]
        self.selected_ids = np.concatenate(self.stage_ids)
        self.train_counts = tuple(len(i) for i in self.stage_ids)
        self.test_counts = tuple(sum(TEST_CLASS_COUNTS[:width]) for width in self.bounds[1:])
        _require(len(self.selected_ids) == len(np.unique(self.selected_ids)) == 1350,
                 'Unexpected MUFFLE training selection')
        self.meta = dict(dataset='muffle', source_sha256=source_hashes,
            selected_row_ids_sha256={str(i): _array_sha(x) for i, x in enumerate(self.stage_ids)},
            normalized_scene_sha256=normalized_sha, channels=dict(hsi=64, lidar=1),
            patch_size=11, normalization='Full-scene per-channel float32 min-max, zero padding 5',
            test_per_class=list(TEST_CLASS_COUNTS), train_counts=self.train_counts, test_counts=self.test_counts,
            coordinate_sha256={split: _array_sha(coords) for split, coords in self.coords.items()},
            provided_train_test_overlap=int(overlap.sum()), selected_train_test_overlap=len(self.selected_ids),
            test_mask_unchanged=True, independent_heldout_test=False)

    def selected_train_ids(self, stage):
        return self.stage_ids[stage].copy()

    def sensor_patches(self, split, ids, bands):
        rows, cols = self.coords[split][ids].T
        return self._windows[rows, cols, bands].transpose(0, 2, 3, 1)
