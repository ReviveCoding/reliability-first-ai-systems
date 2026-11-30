import unittest
import numpy as np
from experiments import box_correction_v8 as v8


class TestBoxV8(unittest.TestCase):
    def test_generator_and_features(self):
        d = v8.generate(30, 1201, 'unit')
        self.assertEqual(d['gt'].shape, (30, 4, 4))
        models = v8.fit_heads(d)
        us = v8.predict_head(d, models, 'scalar')
        ue = v8.predict_head(d, models, 'per_edge')
        f = v8.object_features(d, us, ue, .6, .77)
        self.assertEqual(f.shape[0], 30 * 4)
        self.assertTrue(np.all(np.isfinite(f)))

    def test_incremental_failure_definition(self):
        d = v8.generate(50, 1201, 'unit2')
        models = v8.fit_heads(d)
        us = v8.predict_head(d, models, 'scalar')
        ue = v8.predict_head(d, models, 'per_edge')
        # A per-edge policy that is identical to scalar must have zero incremental failures.
        dummy = {'kind': 'per_edge'}
        ev_scalar = v8.evaluate_policy({'kind': 'scalar'}, d, us, us, .6, .6, None)
        ev_edge = v8.evaluate_policy(dummy, d, us, us, .6, .6, None)
        self.assertEqual(int(ev_edge['incremental'].sum()), 0)
        np.testing.assert_array_equal(ev_scalar['risk'], ev_edge['risk'])

    def test_probability_calibrator_bounds(self):
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression().fit(np.array([-2., -1., 0., 1., 2.])[:, None], np.array([0, 0, 0, 1, 1]))
        cal = v8.ProbabilityCalibrator('sigmoid', model)
        p = cal.predict(np.array([-10., 0., 10.]))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))


if __name__ == '__main__':
    unittest.main()
