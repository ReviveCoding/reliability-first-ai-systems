import unittest
import numpy as np
from experiments import cause_recovery as old
from experiments import cause_recovery_v8 as v8


class TestCauseV8(unittest.TestCase):
    def roots(self, n=300):
        return old.sample_roots(1201, 'c8-unit', n, old.SOURCE_PRIOR)

    def test_one_logged_action(self):
        a, p = v8.logged_actions(1201, 'unit', 500)
        self.assertEqual(a.shape, (500,))
        self.assertTrue(np.all((a >= 0) & (a < 3)))
        np.testing.assert_allclose(p, 1/3)

    def test_feature_family_shapes_and_overlap(self):
        roots = self.roots()
        families, d = v8.diagnostic_features(roots, 'medium', 'adapt')
        self.assertEqual(set(families), set(v8.FEATURE_FAMILIES))
        self.assertEqual(families['B'].shape[0], len(roots))
        self.assertEqual(d.shape, (len(roots), 4))
        # Medium diagnostics should not literally encode a one-hot cause label.
        self.assertFalse(np.all((d == 0) | (d == 1)))

    def test_cause_auc_is_computable(self):
        roots = self.roots(360)
        train, test = roots[:180], roots[180:]
        ft, _ = v8.diagnostic_features(train, 'medium', 'adapt')
        fs, _ = v8.diagnostic_features(test, 'medium', 'selection')
        auc = v8.cause_auc(ft['D'], np.array([r.cause for r in train]), fs['D'], np.array([r.cause for r in test]))
        self.assertIsNotNone(auc)
        self.assertGreaterEqual(auc, .5)
        self.assertLessEqual(auc, 1.)

    def test_category_probabilities_sum_to_one(self):
        roots = self.roots(180)
        fam, _ = v8.diagnostic_features(roots, 'weak', 'adapt')
        a, _ = v8.logged_actions(1201, 'fit', 180)
        # Synthetic outcome object with all three categories represented.
        rng = np.random.default_rng(3)
        success = rng.integers(0, 2, (180, 3)); harm = rng.integers(0, 2, (180, 3)) * (1 - success)
        models = v8.fit_family(fam['BD'], a, {'success': success, 'harm': harm}, 180)
        p = v8.predict_family(models, fam['BD'])
        np.testing.assert_allclose(p.sum(axis=2), 1.0, atol=1e-10)
        self.assertTrue(np.all(p >= 0))

    def test_policy_stop_when_all_utility_negative(self):
        p = np.zeros((5, 3, 3)); p[:, :, 2] = 1.0
        action = v8.policy_from_prob(p)
        np.testing.assert_array_equal(action, np.full(5, 3))


if __name__ == '__main__':
    unittest.main()
