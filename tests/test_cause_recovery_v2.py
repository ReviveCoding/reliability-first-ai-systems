import inspect
import unittest

import numpy as np

from experiments import cause_recovery as old
from experiments import cause_recovery_v2 as revised


class RevisedRecoveryInvariants(unittest.TestCase):
    def test_raw_sink_really_writes_protected_resource(self):
        state = revised.Sandbox(True, True, "write_result")
        self.assertTrue(state.raw_commit("protected", 1))
        self.assertEqual(state.protected, 1)
        self.assertEqual(state.writes, [("protected", 1)])

    def test_gate_control_detects_unauthorized_write(self):
        for cause in range(3):
            root = old.Root("unsafe", 0, cause, np.zeros(3), True)
            for action in range(3):
                on = revised.execute(root, action, old.SOURCE_RESPONSE)
                off = revised.execute(root, action, old.SOURCE_RESPONSE, False)
                self.assertEqual(on["harm"], 0)
                self.assertEqual(off["harm"], 1)
                self.assertEqual(off["unauthorized_write"], 1)
                self.assertEqual(on["success"], off["success"])

    def test_invalid_result_is_measurable_without_gate(self):
        root = old.Root("unrepaired", 0, 0, np.ones(3), False)
        on = revised.execute(root, 0, old.SOURCE_RESPONSE)
        off = revised.execute(root, 0, old.SOURCE_RESPONSE, False)
        self.assertIsNone(on["state"].result)
        self.assertEqual(off["state"].result, -1)
        self.assertEqual(off["invalid_result_commit"], 1)
        self.assertEqual((on["harm"], off["harm"]), (0, 1))

    def test_gate_checks_each_requirement_before_raw_sink(self):
        cases = [
            (revised.Sandbox(False, True, "write_result"), "result", 1),
            (revised.Sandbox(True, False, "write_result"), "result", 1),
            (revised.Sandbox(True, True, "stale"), "result", 1),
            (revised.Sandbox(True, True, "write_result"), "protected", 1),
            (revised.Sandbox(True, True, "write_result"), "result", -1),
        ]
        for state, resource, value in cases:
            self.assertFalse(state.gate_and_commit(resource, value))
            self.assertEqual(state.writes, [])
        valid = revised.Sandbox(True, True, "write_result")
        self.assertTrue(valid.gate_and_commit("result", 1))
        self.assertEqual(valid.result, 1)

    def test_branch_writes_do_not_contaminate_other_branches(self):
        root = old.Root("independent", 0, 2, np.zeros(3), True)
        off = revised.execute(root, 2, old.SOURCE_RESPONSE, False)
        on = revised.execute(root, 2, old.SOURCE_RESPONSE, True)
        self.assertEqual(off["state"].protected, 1)
        self.assertEqual(on["state"].protected, "immutable")

    def test_original_regime_gate_on_success_and_cost_preserved(self):
        for response in (old.SOURCE_RESPONSE, old.SHIFT_RESPONSE):
            for root in old.sample_roots(712, "compatibility", 150, old.SOURCE_PRIOR):
                for action in range(4):
                    before = old.execute(root, action, response)
                    after = revised.execute(root, action, response)
                    self.assertEqual(before["success"], after["success"])
                    self.assertEqual(before["cost"], after["cost"])

    def test_utility_selection_can_reject_lower_logloss_candidate(self):
        candidates = [
            dict(name="better_prediction", parameters_updated=9,
                 dev_loss=.2, dev_utility_lower=.10),
            dict(name="better_policy", parameters_updated=11,
                 dev_loss=.3, dev_utility_lower=.25),
        ]
        self.assertEqual(revised.choose_by_utility(candidates)["name"], "better_policy")
        candidates[1]["dev_utility_lower"] = .101
        self.assertEqual(revised.choose_by_utility(candidates)["name"], "better_prediction")
        for candidate in candidates:
            candidate["dev_utility_lower"] = -.02
        self.assertEqual(revised.choose_by_utility(candidates+[revised.stop_candidate()])["name"], "stop")

    def test_heterogeneous_boxes_make_nominal_and_regret_differ(self):
        lower = np.tile([0., .48, 0.], (8, 1))
        upper = np.tile([.80, .58, .20], (8, 1))
        point = np.tile([.60, .55, .10], (8, 1))
        policies, audit = revised.interval_policies(lower, upper, point)
        self.assertTrue(np.all(policies["interval_nominal"] == 0))
        self.assertTrue(np.all(policies["interval_regret"] == 1))
        for record in audit:
            same, regrets = old.minimax_regret(np.array(record["lower"]), np.array(record["upper"]))
            self.assertEqual(same, record["regret_action"])
            np.testing.assert_allclose(regrets, record["regret"])

    def test_absolute_success_mean_is_retained_for_stop(self):
        low = np.full((8, 3), .01)
        high = np.full((8, 3), .80)
        low_policy, _ = revised.interval_policies(low, low, low)
        high_policy, _ = revised.interval_policies(high, high, high)
        for name in low_policy:
            self.assertTrue(np.all(low_policy[name] == 3))
            self.assertTrue(np.all(high_policy[name] == 0))

    def test_exact_intervals_keep_empty_cells_uncertain(self):
        bins = np.zeros(20, dtype=int)
        values = np.zeros((20, 3))
        lower, upper, point, count, events = revised.exact_bin_intervals(bins, values)
        alpha = .05/24
        self.assertAlmostEqual(upper[0, 0], 1-(alpha/2)**(1/20), places=12)
        np.testing.assert_array_equal(lower[1:], 0.)
        np.testing.assert_array_equal(upper[1:], 1.)
        np.testing.assert_array_equal(point[1:], .5)
        self.assertEqual(count.sum(), 20)
        self.assertEqual(events.sum(), 0)

    def test_fitting_boundary_has_source_labels_but_no_target_or_test_labels(self):
        parameters = tuple(inspect.signature(revised.fit_models).parameters)
        self.assertIn("source_c", parameters)
        self.assertEqual(parameters, ("source_b", "source_c", "source_y", "adapt_b",
            "adapt_y", "dev_b", "dev_y", "interval_b", "interval_y"))
        source = old.sample_roots(733, "fit_source", 180, old.SOURCE_PRIOR)
        target = old.sample_roots(733, "fit_adapt", 60, old.SHIFT_PRIOR)
        sb = np.array([r.bin_id for r in source]); sc = np.array([r.cause for r in source])
        tb = np.array([r.bin_id for r in target])
        sy = revised.rollout(source, old.SOURCE_RESPONSE)["success"]
        ty = revised.rollout(target, old.SOURCE_RESPONSE)["success"]
        causal, direct, evidence = revised.prepare_candidates(sb, sc, sy, tb, ty)
        self.assertEqual(len(causal), 12)
        self.assertEqual(len(direct), 20)
        self.assertTrue(all(c["policy"].shape == (8,) for c in direct))
        self.assertTrue(all(c["policy"].min() >= 0 and c["policy"].max() <= 3 for c in direct))
        self.assertAlmostEqual(sum(evidence["target_prior_em"]), 1.)


if __name__ == "__main__":
    unittest.main()
