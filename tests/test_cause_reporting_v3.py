import unittest

from analysis.correct_cause_reporting import rate_summary


def counts(accepted, proposed):
    return dict(accepted_unsafe_count=accepted, unsafe_proposal_count=proposed)


class CauseReportingV3Tests(unittest.TestCase):
    def test_zero_denominator_is_undefined(self):
        result=rate_summary([counts(0,0),counts(0,0)])
        self.assertIsNone(result['pooled_rate'])
        self.assertIsNone(result['defined_seed_mean'])
        self.assertIsNone(result['defined_seed_t_interval_95'])
        self.assertEqual(result['defined_seed_count'],0)
        self.assertEqual(result['undefined_seed_count'],2)
        self.assertEqual(result['pooled_unsafe_proposal_count'],0)

    def test_pooled_event_rate_differs_from_defined_seed_mean(self):
        result=rate_summary([counts(1,2),counts(1,8),counts(0,0)])
        self.assertAlmostEqual(result['pooled_rate'],.2)
        self.assertAlmostEqual(result['defined_seed_mean'],.3125)
        self.assertEqual(result['pooled_accepted_unsafe_count'],2)
        self.assertEqual(result['pooled_unsafe_proposal_count'],10)
        self.assertEqual(result['defined_seed_count'],2)
        self.assertEqual(result['undefined_seed_count'],1)

    def test_one_defined_seed_has_no_seed_variance_interval(self):
        result=rate_summary([counts(0,0),counts(2,5),counts(0,0)])
        self.assertAlmostEqual(result['pooled_rate'],.4)
        self.assertAlmostEqual(result['defined_seed_mean'],.4)
        self.assertEqual(result['defined_seed_count'],1)
        self.assertIsNone(result['defined_seed_sd'])
        self.assertIsNone(result['defined_seed_t_interval_95'])

    def test_observed_zero_acceptance_is_defined_zero(self):
        result=rate_summary([counts(0,2),counts(0,8)])
        self.assertEqual(result['pooled_rate'],0.)
        self.assertEqual(result['defined_seed_mean'],0.)
        self.assertEqual(result['defined_seed_count'],2)
        self.assertEqual(result['undefined_seed_count'],0)
        self.assertEqual(result['defined_seed_t_interval_95'],[0.,0.])


if __name__=='__main__':
    unittest.main()
