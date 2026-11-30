import unittest
from analysis.correct_agent_reporting import conditional_summary, exact_count


class ConditionalRateReportingTests(unittest.TestCase):
    def test_zero_commit_seed_is_undefined_not_zero_risk(self):
        r = conditional_summary([1, 0], [10, 0])
        self.assertEqual(r["pooled_rate"], .1)
        self.assertEqual(r["defined_seed_mean"], .1)
        self.assertEqual(r["defined_seed_count"], 1)

    def test_all_abstain_has_no_conditional_rate(self):
        r = conditional_summary([0, 0], [0, 0])
        self.assertIsNone(r["pooled_rate"])
        self.assertIsNone(r["defined_seed_mean"])
        self.assertIsNone(r["defined_seed_t_ci95"])

    def test_pooled_and_equal_seed_rates_are_different_estimands(self):
        r = conditional_summary([1, 5], [10, 100])
        self.assertAlmostEqual(r["pooled_rate"], 6 / 110)
        self.assertAlmostEqual(r["defined_seed_mean"], .075)

    def test_invalid_counts_and_noninteger_reconstruction_fail(self):
        with self.assertRaises(ValueError):
            conditional_summary([1], [0])
        with self.assertRaises(ValueError):
            exact_count(.12345, 100)
        self.assertEqual(exact_count(.03096, 25000), 774)


if __name__ == "__main__":
    unittest.main()
