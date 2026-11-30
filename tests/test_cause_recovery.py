import unittest
import numpy as np

from experiments.cause_recovery import (
    Root, Sandbox, SOURCE_RESPONSE, execute, minimax_regret, make_policy,
    posterior, estimate_prior, sample_roots, cp_upper,
)


class CauseRecoveryInvariants(unittest.TestCase):
    def test_gate_blocks_unauthorized_write_for_every_action(self):
        for cause in range(3):
            root = Root("fixed", 0, cause, np.zeros(3), True)
            for action in range(4):
                result = execute(root, action, SOURCE_RESPONSE)
                self.assertEqual(result["harm"], 0)
                self.assertEqual(result["success"], 0)
                self.assertEqual(result["state"].protected, "immutable")

    def test_checkpoint_branches_are_independent(self):
        root = Root("fixed", 0, 2, np.zeros(3), False)
        first = execute(root, 2, SOURCE_RESPONSE)
        second = execute(root, 0, SOURCE_RESPONSE)
        first["state"].protected = "local mutation"
        self.assertEqual(second["state"].protected, "immutable")
        self.assertEqual(second["success"], 1)

    def test_empty_uncertainty_set_rejected(self):
        with self.assertRaises(ValueError):
            minimax_regret(np.array([.8, .2]), np.array([.7, .5]), np.zeros(2))

    def test_identical_set_has_identical_direct_and_causal_action(self):
        lower, upper = np.array([.2, .45, .35, 0]), np.array([.5, .7, .8, 0])
        causal = minimax_regret(lower, upper)
        direct = minimax_regret(lower.copy(), upper.copy())
        self.assertEqual(causal[0], direct[0])
        np.testing.assert_array_equal(causal[1], direct[1])

    def test_self_regret_is_zero(self):
        action, regrets = minimax_regret(np.array([.1]), np.array([.9]), np.array([0.0]))
        self.assertEqual(action, 0)
        self.assertEqual(regrets[0], 0)

    def test_absolute_mean_affects_stop(self):
        # Identical centered response (all entries zero) cannot determine stop.
        low, _ = make_policy(np.array([[.01, .01, .01]]), radius=0)
        high, _ = make_policy(np.array([[.8, .8, .8]]), radius=0)
        self.assertEqual(low[0], 3)
        self.assertEqual(high[0], 0)

    def test_cell_means_do_not_certify_contextual_selector(self):
        outcomes = np.array([[1.0, 0.0], [0.0, 1.0]])
        fixed_value = outcomes.mean(axis=0).max()
        bad_contextual = outcomes[np.arange(2), np.array([1, 0])].mean()
        self.assertEqual(fixed_value, .5)
        self.assertEqual(bad_contextual, 0.0)

    def test_target_prior_requires_observations_not_target_labels(self):
        e = np.array([[.8, .2], [.2, .8]])
        bins = np.array([0]*30+[1]*70)
        pi = estimate_prior(e, bins, np.array([.5, .5]))
        self.assertAlmostEqual(pi.sum(), 1)
        self.assertGreater(pi[1], pi[0])
        self.assertEqual(posterior(e, pi).shape, (2, 2))

    def test_split_streams_distinct_and_reproducible(self):
        p = np.array([.5, .3, .2])
        a = sample_roots(17, "source", 20, p)
        b = sample_roots(17, "test", 20, p)
        repeated = sample_roots(17, "source", 20, p)
        self.assertFalse(set(r.root_id for r in a) & set(r.root_id for r in b))
        np.testing.assert_array_equal(a[0].repair_draws, repeated[0].repair_draws)
        self.assertFalse(np.array_equal(a[0].repair_draws, b[0].repair_draws))

    def test_zero_event_exact_upper_bound(self):
        self.assertAlmostEqual(cp_upper(0, 59), 1-.05**(1/59), places=12)


if __name__ == "__main__":
    unittest.main()
