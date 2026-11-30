import unittest

import numpy as np

from experiments.box_correction import (
    BOUND, boxes_at, cp_upper, generate_images, project, projection_vjp,
    rectangle_metrics, teacher, warp,
)


class BoxCorrectionInvariants(unittest.TestCase):
    def test_weighted_projection_budget_and_zero_weights(self):
        z = np.array([[1.2, -0.2, 0.1], [3.0, 4.0, -8.0], [2.0, 0.1, 0.2]])
        c = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 3.0, 1.0]])
        d = project(z, c)
        self.assertLess(np.max(np.abs(np.sum(c * d, axis=1))), 1e-9)
        self.assertLessEqual(np.max(np.abs(d)), BOUND)
        self.assertTrue(np.all(d[c == 0] == 0))

    def test_projection_gradient_matches_perturbation_on_free_face(self):
        z = np.array([[0.1, -0.12, 0.03]])
        c = np.array([[1.0, 2.0, 3.0]])
        g = np.array([[0.2, 0.7, -0.1]])
        analytic = projection_vjp(project(z, c), c, g)
        numerical = np.zeros_like(z)
        for j in range(3):
            perturb = np.zeros_like(z)
            perturb[0, j] = 1e-5
            numerical[0, j] = np.sum(g * (project(z + perturb, c)
                                         - project(z - perturb, c))) / 2e-5
        np.testing.assert_allclose(analytic, numerical, atol=1e-7)

    def test_path_endpoints_and_nested_recall(self):
        data = generate_images(50, 191, "invariant")
        d = project(data["x"][..., 0] * -0.2, data["c"])
        np.testing.assert_allclose(boxes_at(data["outer"], data["inner"], 0, d), data["outer"])
        np.testing.assert_allclose(boxes_at(data["outer"], data["inner"], 1, d), data["inner"])
        recalls = [rectangle_metrics(boxes_at(data["outer"], data["inner"], lam, d), data["gt"])["recall"]
                   for lam in np.linspace(0, 1, 51)]
        self.assertTrue(np.all(np.diff(np.stack(recalls), axis=0) <= 1e-10))

    def test_single_lambda_direct_family_equivalence(self):
        c = np.array([[1.0, 2.0, 3.0]])
        d = project(np.array([[0.2, -0.1, 0.15]]), c)
        lam = 0.4
        direct = lam + 2 * min(lam, 1-lam) * d
        np.testing.assert_array_equal(warp(lam, d), direct)
        self.assertAlmostEqual(float(np.sum(c * direct)), lam * c.sum(), places=10)

    def test_region_metrics_are_area_fractions(self):
        gt = np.array([[0.0, 0.0, 2.0, 2.0]])
        box = np.array([[0.0, 0.0, 1.2, 2.0]])
        metrics = rectangle_metrics(box, gt)
        self.assertAlmostEqual(metrics["recall"][0], 0.6)
        self.assertAlmostEqual(metrics["precision"][0], 1.0)
        self.assertAlmostEqual(metrics["f1"][0], 0.75)
        # A 0.6 IoU match still misses 40% of the object's region.
        self.assertAlmostEqual(metrics["undercoverage"][0], 0.4)

    def test_teacher_budget_and_current_candidate(self):
        data = generate_images(30, 221, "teacher_invariant")
        bank, good, loss = teacher(data, 0.5)
        np.testing.assert_array_equal(bank[:, 0], np.zeros_like(data["c"]))
        self.assertTrue(np.all(np.any(good, axis=1)))
        self.assertTrue(np.all(np.min(loss, axis=1) <= loss[:, 0] + 1e-12))
        self.assertLess(np.max(np.abs(np.sum(data["c"][:, None] * bank, axis=-1))), 1e-12)

    def test_coordinate_budget_does_not_equal_area_budget(self):
        # Two square boxes with side length 4-2t have the same total t budget.
        a = np.sum((4 - 2*np.array([0.5, 0.5]))**2)
        b = np.sum((4 - 2*np.array([0.25, 0.75]))**2)
        self.assertAlmostEqual(a, 18)
        self.assertAlmostEqual(b, 18.5)

    def test_averaging_two_matching_modes_is_not_reliable(self):
        # This separate IoU threshold diagnostic permits a matching permutation;
        # the main experiment instead uses original region metrics and fixed matches.
        gt_sizes = np.array([4.0, 2.0])
        def best_tp(t):
            sizes = 4 - 2*np.asarray(t)
            return max(sum((min(sizes[j], gt_sizes[p[j]]) / max(sizes[j], gt_sizes[p[j]]))**2 >= 0.6
                           for j in range(2)) for p in ((0, 1), (1, 0)))
        self.assertEqual(best_tp([0.25, 0.75]), 2)
        self.assertEqual(best_tp([0.75, 0.25]), 2)
        self.assertEqual(best_tp([0.5, 0.5]), 0)

    def test_exact_zero_event_upper_bound(self):
        self.assertAlmostEqual(cp_upper(0, 59), 1 - 0.05**(1/59), places=12)


if __name__ == "__main__":
    unittest.main()
