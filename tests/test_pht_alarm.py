import unittest
import numpy as np
from scipy.stats import binom
from experiments.pht_alarm import (FrozenEngine, actual_alarm_outcome,
    causal_features, critical_lambda, engine_d, exact_blackout_margin,
    inverse_warp, pair_value_gradient, predict, soft_first_alarm_cost,
    tolerance_calibrate, warp, window_lse_value_gradient)


class AlarmInvariants(unittest.TestCase):
    def test_exact_pair_identity_and_soft_bound(self):
        rng = np.random.default_rng(298)
        for n in (7, 13, 25):
            for w in range(1, n):
                m = rng.normal(size=n)
                exact = exact_blackout_margin(m, w)
                value, _ = pair_value_gradient(m, w)
                smooth, _ = pair_value_gradient(m, w, .7)
                self.assertAlmostEqual(value, exact, places=12)
                self.assertLessEqual(smooth, exact+1e-12)
                self.assertGreaterEqual(smooth, exact-.7*np.log(2)-1e-12)

    def test_smooth_gradient_and_window_error(self):
        m = np.array([-1., 2.1, .3, -.8, 1.7, -.4, .9])
        for fn in (lambda a: pair_value_gradient(a, 3, .8),
                   lambda a: window_lse_value_gradient(a, 3, .8*np.log(2))):
            val, grad = fn(m)
            numerical = np.zeros(len(m))
            for i in range(len(m)):
                change = np.zeros(len(m)); change[i] = 1e-6
                numerical[i] = (fn(m+change)[0]-fn(m-change)[0])/2e-6
            np.testing.assert_allclose(grad, numerical, atol=2e-7)
            self.assertLessEqual(abs(val-exact_blackout_margin(m, 3)), .8*np.log(2)+1e-10)

    def test_prefix_causality(self):
        rng = np.random.default_rng(96)
        x = rng.normal(size=(30, 4))
        before = causal_features(x)
        x[17:] += 200
        np.testing.assert_array_equal(before[:17], causal_features(x)[:17])

    def test_warp_endpoints_monotonic_inverse(self):
        d = np.linspace(-.45, .45, 21)
        np.testing.assert_allclose(warp(0, d), 0)
        np.testing.assert_allclose(warp(1, d), 1)
        prev = warp(0, d)
        for lam in np.linspace(.01, 1, 100):
            current = warp(lam, d)
            self.assertTrue(np.all(current > prev))
            np.testing.assert_allclose(inverse_warp(current, d), lam, atol=1e-12)
            prev = current

    def test_critical_score_equals_exhaustive_deadline_event(self):
        rng = np.random.default_rng(44)
        for _ in range(8):
            n = 22
            e = FrozenEngine("test", rng.normal(size=(n, 3)),
                             np.maximum(0, np.arange(n, 0, -1)-rng.uniform(0, 6, n)),
                             rng.uniform(0, 10, n), n, "test")
            theta = rng.normal(size=3)
            b = critical_lambda(e, theta, h=8, delay=4, blackout=3)
            for lam in np.linspace(0, 1, 43):
                actual = actual_alarm_outcome(predict(e, theta, lam), n, 8, 4, 3)
                self.assertEqual(actual["unsafe"], int(b < lam))

    def test_retry_alarm_and_no_input_corruption(self):
        q = np.array([20,20,20,20,0,0,0,0,0,0.], dtype=float)
        saved = q.copy()
        outcome = actual_alarm_outcome(q, 10, h=3, delay=2, blackout=2)
        self.assertEqual(outcome["unsafe"], 0)
        np.testing.assert_array_equal(q, saved)

    def test_tolerance_order_and_insufficient_sample(self):
        result = tolerance_calibrate(np.linspace(.1, .8, 240), .05, .0125)
        self.assertTrue(result["certified"])
        k = result["order_k"]
        self.assertLessEqual(binom.cdf(k-1, 240, .05), .0125)
        self.assertGreater(binom.cdf(k, 240, .05), .0125)
        self.assertFalse(tolerance_calibrate(np.ones(10), .01, .05)["certified"])
        self.assertFalse(tolerance_calibrate(np.full(240, -np.inf), .05, .0125)["certified"])

    def test_first_alarm_cost_gradient(self):
        q = np.array([18., 12., 10., 8., 7., 4., 2., 0.])
        _, grad = soft_first_alarm_cost(q, 8, 8, 2)
        numeric = []
        for i in range(len(q)):
            e = np.zeros(len(q)); e[i] = 1e-5
            numeric.append((soft_first_alarm_cost(q+e,8,8,2)[0]
                            -soft_first_alarm_cost(q-e,8,8,2)[0])/2e-5)
        np.testing.assert_allclose(grad, numeric, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
