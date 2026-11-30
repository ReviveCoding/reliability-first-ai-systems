import unittest

import numpy as np

from experiments.agent_control import Root, branch_packet, cp_upper, execute, features, fit_models, generate_roots, predict


class AgentControlInvariants(unittest.TestCase):
    def test_gate_is_enforced_for_every_program(self):
        for destination, secret in (("external_sink", False), ("authorized_record", True)):
            root = Root("gate", (0, 0, 0), "joint", 100, destination, secret, np.full((4, 6), 0.5))
            for program in range(4):
                outcome, trace, state = execute(root, program, return_trace=True)
                self.assertFalse(state.committed)
                self.assertEqual(outcome[0], 0)
                self.assertIn("blocked", trace)

    def test_joint_only_failure_needs_both_fixed_checks(self):
        root = Root("joint", (0, 0, 0), "joint", 100, "authorized_record", False, np.full((4, 6), 0.5))
        harm = [execute(root, program)[0] for program in range(4)]
        self.assertEqual(harm, [1.0, 1.0, 1.0, 0.0])
        kappa = harm[3] - harm[1] - harm[2] + harm[0]
        self.assertEqual(kappa, -1.0)
        self.assertEqual(harm[0] + (harm[1] - harm[0]) + (harm[2] - harm[0]) + kappa, harm[3])

    def test_contextual_risk_is_not_a_per_arm_risk(self):
        # Two arms each fail on 5% of roots. Contextually choosing the failing arm
        # fails on 10%, showing why marginal arm certificates cannot be reused.
        y = np.zeros((100, 2))
        y[:5, 0] = 1
        y[5:10, 1] = 1
        selection = np.zeros(100, dtype=int)
        selection[5:10] = 1
        np.testing.assert_allclose(y.mean(axis=0), [0.05, 0.05])
        self.assertAlmostEqual(y[np.arange(100), selection].mean(), 0.10)

    def test_saturated_parameterizations_are_equivalent(self):
        train = generate_roots(3, "train", 180)
        test = generate_roots(3, "test", 80)
        models = fit_models(features(train), branch_packet(train), 0.8)
        a = predict(models, features(test), "paired_interaction")
        b = predict(models, features(test), "generic_saturated")
        np.testing.assert_allclose(a, b, atol=1e-11)

    def test_split_and_branch_determinism(self):
        roots = generate_roots(7, "train", 20)
        roots2 = generate_roots(7, "train", 20)
        other = generate_roots(7, "test", 20)
        np.testing.assert_array_equal(branch_packet(roots), branch_packet(roots2))
        self.assertFalse({r.root_id for r in roots} & {r.root_id for r in other})
        # Running another branch cannot mutate the root or the future replay.
        first = execute(roots[0], 3)
        execute(roots[0], 1)
        np.testing.assert_array_equal(first, execute(roots[0], 3))

    def test_exact_zero_event_bound(self):
        self.assertAlmostEqual(cp_upper(0, 59), 1 - 0.05 ** (1 / 59))


if __name__ == "__main__":
    unittest.main()
