import unittest
import numpy as np
from experiments import pht_alarm as v1
from experiments import pht_alarm_v8 as v8


class TestPHTV8(unittest.TestCase):
    def engine(self, n=30):
        x = np.column_stack((np.linspace(0, 1, n), np.linspace(1, 0, n), np.arange(n) / n))
        y = np.arange(n - 1, -1, -1, dtype=float)
        return v1.Engine('e', x, y, n, 'synthetic')

    def test_causal_trigger_invariant_to_future_append(self):
        e1 = self.engine(30)
        pred1 = np.linspace(30, 0, 30)
        c1 = np.zeros(30)
        h1 = np.linspace(0, 2, 30)
        f1 = v8.causal_trigger_features(e1, pred1, c1, h1, 0.0, 0.0, 9.0)
        # Append future observations after the first trigger. Prefix values are unchanged.
        e2 = self.engine(40)
        e2.x[:30] = e1.x
        pred2 = np.r_[pred1, np.linspace(-1, -10, 10)]
        c2 = np.zeros(40)
        h2 = np.r_[h1, np.linspace(2, 3, 10)]
        f2 = v8.causal_trigger_features(e2, pred2, c2, h2, 0.0, 0.0, 9.0)
        np.testing.assert_allclose(f1, f2, atol=0, rtol=0)

    def test_gate_model_probability_bounds(self):
        x = np.arange(60, dtype=float).reshape(20, 3)
        unsafe = np.array([0, 1] * 10)
        waste = np.linspace(-.2, .2, 20)
        model = v8.GateModel().fit(x, unsafe, waste)
        risk, gain = model.predict(x)
        self.assertTrue(np.all((risk >= 0) & (risk <= 1)))
        self.assertEqual(gain.shape, (20,))

    def test_evaluate_branch_specific_shifts(self):
        e = self.engine(30)
        pred = [np.linspace(30, 0, 30)]
        shapes = [np.zeros(30)]
        a = v8.evaluate_engines([e], pred, shapes, [0.0], 9.0, 5, 4)[0]
        b = v8.evaluate_engines([e], pred, shapes, [10.0], 9.0, 5, 4)[0]
        self.assertLessEqual(b['mean_ack'], a['mean_ack'])


if __name__ == '__main__':
    unittest.main()
