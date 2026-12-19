"""Small checks for the Houston 2017 adapter and all-seen evaluation."""
import unittest
import numpy as np
from magic.data.houston2017 import Houston2017Inputs
from magic.method.trainer import accuracies


class Houston2017Tests(unittest.TestCase):
    def test_sensor_order_and_edges(self):
        data = Houston2017Inputs.__new__(Houston2017Inputs)
        scene = np.arange(4*5*51, dtype=np.float32).reshape(4,5,51)
        padded = np.pad(scene, ((5,5), (5,5), (0,0)))
        data._windows = np.lib.stride_tricks.sliding_window_view(padded, (11,11), axis=(0,1))
        data.coords = {'test': np.array([[0,0], [3,4]])}
        for sl in (slice(0,50), slice(50,51)):
            got = data.sensor_patches('test', np.array([1,0]), sl)
            np.testing.assert_array_equal(got[0], padded[3:14,4:15,sl])
            np.testing.assert_array_equal(got[1], padded[:11,:11,sl])

    def test_metrics(self):
        true = np.array([0,0,1,1,2,2])
        scores = np.eye(3)[[0,0,0,1,2,1]]
        all_rows = np.ones(6,dtype=bool)
        result = accuracies(scores,true,all_rows,2)
        self.assertAlmostEqual(result['kappa'], .5)
        self.assertAlmostEqual(result['old_oa'], 75.)
        self.assertAlmostEqual(result['new_oa'], 50.)
        self.assertAlmostEqual(result['h_mean'], 60.)
        self.assertIsNone(accuracies(scores,true,all_rows,0)['h_mean'])
        self.assertIsNone(accuracies(scores,true,true==0,2)['kappa'])
        self.assertIsNone(accuracies(scores,true,~all_rows,2)['kappa'])
        self.assertEqual(accuracies(np.eye(3)[(true+1)%3],true,all_rows,2)['h_mean'],0.)

    def test_unbalanced_marginals(self):
        true = np.array([0,0,0,1,2])
        pred = np.array([0,0,1,1,2])
        # Observed matches = 4/5. Expected matches = (3*2 + 1*2 + 1*1)/25.
        result = accuracies(np.eye(3)[pred],true,true>=0,1)
        self.assertAlmostEqual(result['kappa'],11/16)


if __name__ == '__main__':
    unittest.main()
