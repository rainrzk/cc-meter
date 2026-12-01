import unittest
import numpy as np
import torch
from cc_meter.model import CCMeter
from cc_meter.cc_calibration import fit_frozen_cc, effective_l2, axis_digest


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.model = CCMeter(width=16, latents=4, layers=1, heads=2, dropout=.5)
        self.rng = np.random.default_rng(8)

    def test_recovers_linear_targets_without_changing_axes(self):
        x = self.rng.uniform(0, 15, (100, 5))
        y = x @ np.array([.1, .2, .05, .3, .4]) + 1.7
        digest = axis_digest(self.model)
        result = fit_frozen_cc(self.model, x, y, l2=0)
        self.assertTrue(result['accepted'])
        self.assertEqual(digest, axis_digest(self.model))
        self.assertFalse(self.model.axes.training)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in self.model.axes.parameters()))
        self.assertLess(result['after']['mae'], 1e-5)
        self.assertLess(result['after']['objective'], result['before']['objective'])

    def test_nonnegative_fit_and_duplicate_weight_equivalence(self):
        x = self.rng.uniform(0, 10, (40, 5))
        y = -x[:, 0] + .5 * x[:, 1] + 3
        weights = self.rng.integers(1, 4, len(x))
        first = fit_frozen_cc(self.model, x, y, sample_weight=weights, l2=.01)
        second = fit_frozen_cc(self.model, np.repeat(x, weights, axis=0), np.repeat(y, weights), l2=.01)
        np.testing.assert_allclose(first['after']['weights'], second['after']['weights'], atol=1e-6)
        self.assertTrue(all(w >= 0 for w in first['after']['weights']))

    def test_joint_objective_scaling_is_preserved(self):
        n, batch, jobs, penalty = 79, 32, 17, .001
        x = self.rng.normal(5, 2, (n, 5))
        y = self.rng.normal(8, 1, n)
        w = np.array([.2, .1, .4, .3, .1])
        l2 = effective_l2(penalty, batch, jobs, n)
        sse = np.sum((x @ w - y) ** 2)
        joint = .5 * sse / batch / jobs + penalty * (w @ w)
        regression = sse / n + l2 * (w @ w)
        self.assertAlmostEqual(joint, regression * n / (2 * batch * jobs))

    def test_rank_deficient_features_are_valid(self):
        result = fit_frozen_cc(self.model, np.ones((10, 5)), np.arange(10), l2=.001)
        self.assertTrue(result['accepted'])
        self.assertEqual(result['feature_rank'], 1)

    def test_rejects_bad_inputs_before_model_changes(self):
        digest = axis_digest(self.model)
        x = np.ones((10, 5))
        for bad in [np.full(10, np.nan), np.zeros(9)]:
            with self.assertRaises(ValueError):
                fit_frozen_cc(self.model, x, bad)
        with self.assertRaises(ValueError):
            fit_frozen_cc(self.model, x, np.zeros(10), sample_weight=np.zeros(10))
        self.assertEqual(digest, axis_digest(self.model))


if __name__ == '__main__':
    unittest.main()

