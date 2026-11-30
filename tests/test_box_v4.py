import unittest

import numpy as np

from experiments import box_correction as old
from experiments import box_correction_v2 as v2
from experiments import box_correction_v3 as v3
from experiments import box_correction_v4 as v4


class BoxV4Tests(unittest.TestCase):
    def setUp(self):
        self.data = v2.generate_images(72, 984314, "v4:unit")
        self.theta = np.array([-.12, .006, .01, .02, -.03])

    def test_scalar_inverse_matches_independent_actual_geometry(self):
        d = v3.allocation(self.data, self.theta)
        limits = v4.object_limits(self.data)
        analytic = v4.analytic_critical(limits, d)
        actual = v3.critical_lambdas(self.data, d)
        np.testing.assert_array_equal(np.isfinite(analytic), np.isfinite(actual))
        mask = np.isfinite(actual)
        np.testing.assert_allclose(analytic[mask], actual[mask], atol=3e-15, rtol=0)
        for lam in (.3, .49, .5, .51, .6, .625, .9):
            np.testing.assert_array_equal(v3.metrics_for_d(self.data, lam, d)["risk"], analytic < lam)

    def test_inverse_keeps_infeasible_and_safe_endpoints(self):
        limits = np.array([[-np.inf, .7, .6], [1., 1., 1.], [.2, .8, .5]])
        d = np.array([[.1, -.1, 0.], [.45, -.45, 0.], [0., 0., 0.]])
        result = v4.analytic_critical(limits, d)
        self.assertEqual(result[0], -np.inf)
        self.assertEqual(result[1], 1.)
        self.assertEqual(result[2], .2)

    def test_inverse_rejects_invalid_projection_bounds(self):
        with self.assertRaises(ValueError):
            v4.analytic_critical(np.ones((1, 3)), np.array([[.46, 0., 0.]]))

    def test_reused_threshold_direct_fit_preserves_v3(self):
        ledger = v4.Ledger()
        limits = v4.object_limits(self.data)
        result, _ = v4.direct_fit(self.data, limits, self.theta, 6., 4, ledger, "direct")
        reference, _ = v3.fit_direct(self.data, self.theta, 6., 4)
        np.testing.assert_array_equal(result, reference)
        self.assertEqual(ledger.counts["direct"]["image_geometry_evaluations"], 4 * 4 * 72)

    def test_limit_ledger_counts_endpoint_calls(self):
        ledger = v4.Ledger()
        v4.object_limits(self.data, ledger, "limits", iterations=7)
        self.assertEqual(ledger.counts["limits"]["image_geometry_evaluations"], 9 * 72)

    def test_generation_endpoint_label_is_counted_without_changing_data(self):
        ledger = v4.Ledger()
        data = v4.generate_images(72, 984314, "v4:unit", ledger)
        for key in self.data:
            np.testing.assert_array_equal(data[key], self.data[key])
        self.assertEqual(ledger.counts["dataset_endpoint_labels"]["image_geometry_evaluations"], 72)

    def test_response_basis_responds_in_output_space(self):
        ledger = v4.Ledger()
        basis, report = v4.response_basis(self.data, self.theta, ledger)
        self.assertGreater(report["rank"], 0)
        self.assertEqual(ledger.counts["response_probe"]["projected_image_evaluations"], 10 * 72)
        self.assertEqual(ledger.counts["response_probe"]["image_geometry_evaluations"], 0)
        for j in range(basis.shape[1]):
            plus = v3.allocation(self.data, self.theta + .001 * basis[:, j])
            minus = v3.allocation(self.data, self.theta - .001 * basis[:, j])
            self.assertGreater(np.linalg.norm(plus - minus), 1e-7)

    def test_nonresponsive_probe_is_reported(self):
        data = {k: v.copy() for k, v in self.data.items()}
        data["x"][:] = 0.
        basis, report = v4.response_basis(data, self.theta)
        self.assertEqual(basis.shape, (5, 0))
        self.assertEqual(report["directionally_unresponsive_fraction"], 1.)

    def test_actual_geometry_pair_objective_accounting(self):
        ledger = v4.Ledger()
        limits = v4.object_limits(self.data)
        d = v3.allocation(self.data, self.theta)
        ids = np.arange(72)
        value, report = v4.paired_objective(self.data, limits, self.theta, d,
                                           (ids[:36], ids[36:]), ledger, "objective")
        self.assertTrue(np.isfinite(value))
        self.assertEqual(report["output_distance"], 0.)
        self.assertEqual(ledger.counts["objective"]["image_geometry_evaluations"], 72)
        self.assertEqual(ledger.counts["objective"]["analytic_object_thresholds"], 216)

    def test_geometry_no_ground_truth_in_inference(self):
        altered = {k: v.copy() for k, v in self.data.items()}
        altered["gt"] *= 3.
        np.testing.assert_array_equal(v4.allocation(self.data, self.theta),
                                      v4.allocation(altered, self.theta))

    def test_dense_teacher_budget_and_feasibility(self):
        ledger = v4.Ledger()
        target, report = v4.dense_teacher(self.data, .625, np.random.default_rng(14),
                                           120, ledger, "teacher")
        self.assertEqual(report["candidates_including_mean"], 120)
        self.assertEqual(ledger.counts["teacher"]["image_geometry_evaluations"], 120 * 72)
        self.assertLess(np.max(np.abs(np.sum(self.data["c"] * target, axis=1))), 1e-11)
        self.assertLessEqual(np.abs(target).max(), .45 + 1e-12)

    def test_actual_final_calibration_matches_v3(self):
        data = v2.generate_images(500, 984315, "v4:unit:cal")
        ledger = v4.Ledger()
        actual = v4.continuous_calibrate(data, self.theta, ledger, "cal", .00625)
        reference = v3.calibrate_continuous(data, v3.allocation(data, self.theta), .1, .00625)
        for key in ("certified", "lambda_value", "k", "calibration_failures", "float_guard_steps"):
            self.assertEqual(actual[key], reference[key])
        self.assertEqual(ledger.counts["cal"]["image_geometry_evaluations"],
                         (58 + actual["float_guard_steps"]) * 500)

    def test_repeated_threshold_final_calibration(self):
        data = v2.generate_images(1, 84134, "v4:unit:ties")
        data = {k: np.repeat(v, 300, axis=0) for k, v in data.items()}
        result = v4.continuous_calibrate(data, self.theta, v4.Ledger(), "cal", .00625)
        self.assertTrue(result["certified"])
        self.assertEqual(result["calibration_failures"], 0)

    def test_efficiency_bound_not_zero_at_zero_variation(self):
        upper = v4.empirical_bernstein_upper(np.zeros(500), -1., 1., .025)
        self.assertGreater(upper, 0.)
        with self.assertRaises(ValueError):
            v4.empirical_bernstein_upper(np.array([0., 2.]), -1., 1., .025)

    def test_exact_cost_support_under_generation_model(self):
        d = v3.allocation(self.data, self.theta)
        for lam in (0., .6, 1.):
            cost = v3.metrics_for_d(self.data, lam, d)["excess_area"]
            self.assertTrue(np.all(cost >= 0.))
            self.assertTrue(np.all(cost <= v4.EXCESS_BOUND))

    def test_predeclared_query_budgets_and_family(self):
        p = v4.protocol([701], False)
        n = p["counts"]["train"]
        direct = n * len(v3.TRAIN_LAMBDAS) * p["continuation_epochs"]
        imitation = n * len(v3.TRAIN_LAMBDAS) * p["dense_teacher_candidates"]
        search = n * 2 * p["gaussian_pairs"]
        self.assertEqual(direct, 336000)
        self.assertEqual(direct, imitation)
        self.assertEqual(direct, search)
        self.assertEqual(p["risk_family_size"], len(v4.METHODS))
        self.assertAlmostEqual(p["risk_delta"] + p["efficiency_delta"], .05)


if __name__ == "__main__":
    unittest.main()
