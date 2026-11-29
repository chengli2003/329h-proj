import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from check_linear_probe import fit_bt, metrics


class TestLinearProbe(unittest.TestCase):
    def test_bt_orientation_and_overfit(self):
        x = np.array([[1., 0.], [0., 1.], [1., 1.]])
        w = fit_bt(x)
        self.assertEqual(metrics(x, w)["accuracy"], 1.)
        self.assertEqual(metrics(-x, w)["accuracy"], 0.)
        self.assertLess(metrics(x, w)["nll"], np.log(2))

    def test_zero_features_are_score_ties(self):
        x = np.zeros((10, 2))
        m = metrics(x, fit_bt(x))
        self.assertEqual(m["score_ties"], 10)
        self.assertAlmostEqual(m["nll"], np.log(2))
