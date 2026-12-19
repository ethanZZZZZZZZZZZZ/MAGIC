"""Check all paper cases without downloading data or initializing a GPU."""
import unittest

import numpy as np

from magic.method.observations import table_for_task
from magic.runner import load_config


class ProtocolTests(unittest.TestCase):
    def test_paper_cases(self):
        datasets = {'houston2013': [6, 3, 3, 3], 'houston2018': [11, 3, 3, 3], 'muufl': [5, 2, 2, 2]}
        for dataset, tasks in datasets.items():
            for pct in (50, 70, 90):
                for mode in ('both', 'missing_hsi', 'missing_lidar'):
                    key = f'{pct}_{mode}'
                    with self.subTest(dataset=dataset, case=key):
                        spec, policy, rate, condition = load_config(f'configs/{dataset}.json', key)
                        self.assertEqual(spec['task_sizes'], tasks)
                        self.assertEqual((rate, condition), (pct / 100, mode))
                        self.assertEqual(policy['both_ratio'], 0.5)
                        self.assertEqual(spec['replay_memory']['max_samples'], 20)
                        self.assertEqual(spec['missing_aware_history']['response_scope'], 'pool')
                        self.assertEqual(spec['prototype_readout']['type'], 'soft_two_center')

    def test_mask_semantics(self):
        # Codes are 0 for complete, 1 for HSI only and 2 for LiDAR only.
        cases = {'both': [30, 35, 35], 'missing_lidar': [30, 70, 0], 'missing_hsi': [30, 0, 70]}
        for condition, counts in cases.items():
            codes = table_for_task(100, 0.7, condition, 0.5, 1993)
            self.assertEqual(np.bincount(codes, minlength=3).tolist(), counts)

    def test_unlisted_case(self):
        with self.assertRaises(ValueError):
            load_config('configs/muufl.json', '70_unknown')


if __name__ == '__main__':
    unittest.main()

