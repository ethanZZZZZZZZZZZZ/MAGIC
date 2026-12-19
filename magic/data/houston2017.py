"""Houston 2017 acquisition (2018 DFC release), supplied 0-based train/test indices."""
from pathlib import Path

import numpy as np
from scipy.io import loadmat
import torch

from .houston_npy import _array_sha, _file_sha, _require


SOURCE_SHA256 = {
    'houston_hsi.mat': '35a4a9a2bad193740274c6388f18284fc586a2ef5bde579368796fbeec2a58ea',
    'houston_lidar.mat': 'a55fa2d99684078dd0d8039b2ca1349190d86766426a25e8dff7fbd5df036d9b',
    'houston_gt.mat': '93f268e576fcf149fab8cb71b4a79691b420e9a3f369f0cbc73e2029639f6286',
    'houston_index.mat': '2d513db197f105b6b82e7039909878862fbe48750a93184017f22ab8f288d0b3',
}


class Houston2017Inputs:
    """Full-scene min-max, zero-padded 11x11 patches, natural class order."""

    def __init__(self, data_root, device, task_sizes=(11, 3, 3, 3)):
        _require(tuple(task_sizes) == (11, 3, 3, 3), 'Houston2018 requires 11+3+3+3')
        self.root = Path(data_root).expanduser().resolve()
        self.device = torch.device(device)
        self.task_sizes = tuple(task_sizes)
        self.bounds = (0, *np.cumsum(task_sizes).tolist())
        hashes = {name: _file_sha(self.root/name) for name in SOURCE_SHA256}
        _require(hashes == SOURCE_SHA256, 'Houston2018 source files differ from the downloaded release')
        ground_truth = loadmat(self.root/'houston_gt.mat')['houston_gt']
        indices = loadmat(self.root/'houston_index.mat')
        _require(ground_truth.shape == (1202, 4768)
                 and np.array_equal(np.unique(ground_truth), np.arange(21)),
                 'Expected background 0 and all 20 Houston2018 classes')
        self.coords, self.y = {}, {}
        linear_ids = {}
        for split in ('train', 'test'):
            coordinates = indices['houston_'+split].astype(np.int64)
            _require(coordinates.ndim == 2 and coordinates.shape[1] == 2
                     and np.all(coordinates >= 0)
                     and np.all(coordinates < np.asarray(ground_truth.shape)),
                     'Invalid zero-based Houston2018 coordinates')
            linear_ids[split] = coordinates[:, 0]*ground_truth.shape[1]+coordinates[:, 1]
            _require(len(np.unique(linear_ids[split])) == len(coordinates), 'Repeated source coordinates')
            labels = ground_truth[coordinates[:, 0], coordinates[:, 1]].astype(np.int64)-1
            _require(np.array_equal(np.unique(labels), np.arange(20)), 'Missing classes or background in split')
            self.coords[split], self.y[split] = coordinates, labels
        overlap = len(np.intersect1d(linear_ids['train'], linear_ids['test']))
        _require(overlap == 0 and len(self.y['train']) == 18750 and len(self.y['test']) == 2000160,
                 'Unexpected Houston2018 supplied split or overlap')
        _require(sum(map(len, self.y.values())) == np.count_nonzero(ground_truth), 'Incomplete source split')

        # Preserve the provided shuffled index order when selecting each class.
        self.stage_ids = []
        for stage in range(len(task_sizes)):
            count = 150 if stage == 0 else 100
            selected = [np.flatnonzero(self.y['train'] == label)[:count]
                        for label in range(self.bounds[stage], self.bounds[stage+1])]
            _require(all(len(ids) == count for ids in selected), 'Insufficient training examples')
            self.stage_ids.append(np.concatenate(selected))
        self.selected_ids = np.concatenate(self.stage_ids)
        self.train_counts = tuple(map(len, self.stage_ids))
        self.test_counts = tuple(int(np.count_nonzero(self.y['test'] < width)) for width in self.bounds[1:])

        hsi = loadmat(self.root/'houston_hsi.mat')['houston_hsi']
        lidar = loadmat(self.root/'houston_lidar.mat')['houston_lidar']
        _require(hsi.shape == (1202, 4768, 50) and lidar.shape == ground_truth.shape,
                 'Expected aligned Houston2018 HSI50 and LiDAR1')
        common_dtype = np.result_type(hsi.dtype, lidar.dtype)
        features = np.empty((*ground_truth.shape, 51), dtype=np.float32)
        minima, scales = [], []
        for channel in range(51):
            band = (hsi[:, :, channel] if channel < 50 else lidar).astype(common_dtype, copy=False)
            _require(np.isfinite(band).all(), 'Nonfinite Houston2018 sensor values')
            minimum = band.min()
            features[:, :, channel] = band-minimum
            scale = features[:, :, channel].max()
            _require(np.isfinite(scale) and scale > 0, 'Invalid normalization scale')
            features[:, :, channel] /= scale
            minima.append(float(minimum)); scales.append(float(scale))
        normalized_sha = _array_sha(features)
        self.padded_scene = np.pad(features, ((5, 5), (5, 5), (0, 0)), mode='constant')
        self.padded_scene.flags.writeable = False
        self._windows = np.lib.stride_tricks.sliding_window_view(self.padded_scene, (11, 11), axis=(0, 1))
        for value in (*self.coords.values(), *self.y.values()):
            value.flags.writeable = False
        self.meta = dict(
            dataset='houston2017', release='2018 DFC MAT', source_root=str(self.root), source_sha256=hashes,
            scene_shape=[1202, 4768, 51], channels=dict(hsi=50, lidar=1), patch_size=11,
            normalization='Full-scene per-channel min-max: common dtype subtract, float32 store, float32 division',
            normalization_common_dtype=str(common_dtype), normalization_min=minima, normalization_scale=scales,
            normalized_scene_sha256=normalized_sha, scene_padding='Zero padding 5',
            model_input='NCHW float32 51x11x11; patch1 stem', class_order=list(range(1, 21)),
            bounds_zero_based=list(self.bounds), train_counts=list(self.train_counts), test_counts=list(self.test_counts),
            train_rows=len(self.y['train']), test_rows=len(self.y['test']),
            train_per_class=np.bincount(self.y['train'], minlength=20).tolist(),
            test_per_class=np.bincount(self.y['test'], minlength=20).tolist(),
            selected_train_per_class=np.bincount(self.y['train'][self.selected_ids], minlength=20).tolist(),
            sampling='First 150/class in supplied training-index order for base; first 100/class for increments',
            test_index_key='houston_test', test_mask_unchanged=True,
            provided_train_test_overlap=overlap, selected_train_test_overlap=0,
            evaluation_protocol='Entire supplied houston_test index; no spatial buffer between training/test patches',
            coordinate_sha256={split: _array_sha(coords) for split, coords in self.coords.items()},
            selected_row_ids_sha256={str(i): _array_sha(idx) for i, idx in enumerate(self.stage_ids)},
            selected_coordinate_summary={str(stage): dict(count=len(ids),
                classes_one_based=list(range(self.bounds[stage]+1, self.bounds[stage+1]+1)),
                row_ids_sha256=_array_sha(ids), coordinates_sha256=_array_sha(self.coords['train'][ids]))
                for stage, ids in enumerate(self.stage_ids)},
        )

    def selected_train_ids(self, stage):
        return self.stage_ids[stage].copy()

    def sensor_patches(self, split, ids, bands):
        """Read only the requested visible sensor windows, in NHWC order."""
        rows, cols = self.coords[split][ids].T
        return self._windows[rows, cols, bands].transpose(0, 2, 3, 1)
