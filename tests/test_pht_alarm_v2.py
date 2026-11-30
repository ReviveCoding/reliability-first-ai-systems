import itertools
import unittest
import numpy as np
from scipy.stats import hypergeom
from experiments.pht_alarm import actual_alarm_outcome, pair_value_gradient
from experiments.pht_alarm_v2 import required_margin,finite_order,finite_calibrate


class EngineMarginRevision(unittest.TestCase):
    def test_minimum_margin_matches_actual_blackout_deadline(self):
        rng=np.random.default_rng(427)
        for _ in range(40):
            prediction=np.arange(25,0,-1)+rng.normal(6,3,25)
            margin=required_margin(prediction,9,5,4)
            safe=actual_alarm_outcome(np.maximum(0,prediction-margin),25,9,5,4)
            self.assertEqual(safe['unsafe'],0)
            if margin>1e-6:
                unsafe=actual_alarm_outcome(np.maximum(0,prediction-margin+1e-6),25,9,5,4)
                self.assertEqual(unsafe['unsafe'],1)

    def test_exact_float_boundary_for_zero_fractional_and_experiment_thresholds(self):
        rng=np.random.default_rng(10987)
        guarded_cases=0
        for h in (0.0,4.2,9.0,20.0):
            for _ in range(250):
                prediction=rng.uniform(-10,200,25)
                theory=max(0.0,-pair_value_gradient(h-prediction[:20],4)[0])
                original=actual_alarm_outcome(np.maximum(0,prediction-theory),25,h,5,4)
                margin=required_margin(prediction,h,5,4)
                actual=actual_alarm_outcome(np.maximum(0,prediction-margin),25,h,5,4)
                self.assertEqual(actual['unsafe'],0)
                self.assertGreaterEqual(margin,theory)
                if original['unsafe']:
                    guarded_cases+=1
                    self.assertEqual(margin,float(np.nextafter(theory,np.inf)))
                else:
                    self.assertEqual(margin,theory)
        self.assertGreater(guarded_cases,0)

    def test_fractional_threshold_regression_uses_one_ulp_only_when_needed(self):
        prediction=np.full(12,100.0)
        prediction[[0,4]]=63.10759305042619
        h=4.2
        theory=max(0.0,-pair_value_gradient(h-prediction[:11],4)[0])
        self.assertEqual(actual_alarm_outcome(np.maximum(0,prediction-theory),12,h,1,4)['unsafe'],1)
        margin=required_margin(prediction,h,1,4)
        self.assertEqual(margin,float(np.nextafter(theory,np.inf)))
        self.assertEqual(actual_alarm_outcome(np.maximum(0,prediction-margin),12,h,1,4)['unsafe'],0)

    def test_shift_equivariance_before_nonnegative_cap(self):
        prediction=np.linspace(35,4,30)
        a=required_margin(prediction,6,5,4)
        b=required_margin(prediction+8,6,5,4)
        self.assertAlmostEqual(b-a,8)

    def test_finite_rank_bound_by_exhaustive_random_splits(self):
        pool=np.linspace(.01,.99,12)
        for epsilon,delta in [(0.25,.1),(.5,.1),(.5,.2),(.75,.05)]:
            violations=certified=0
            all_subsets=list(itertools.combinations(range(12),8))
            k,allowed,tail=finite_order(8,4,epsilon,delta)
            if k is None: continue
            for chosen in all_subsets:
                chosen=np.array(chosen)
                test=np.setdiff1d(np.arange(12),chosen)
                c=finite_calibrate(pool[chosen],len(test),epsilon,delta)
                self.assertTrue(c['certified']);certified+=1
                violations+=int(np.sum(pool[test]<c['lambda'])>allowed)
            self.assertLessEqual(violations/certified,delta+1e-12)
            self.assertAlmostEqual(violations/certified,tail,places=12)

    def test_ties_are_conservative(self):
        pool=np.array([.0,.0,.2,.2,.4,.4,.7,.7,1,1,1,1])
        bad=0;total=0
        for chosen in itertools.combinations(range(12),8):
            cal=np.array(chosen);test=np.setdiff1d(np.arange(12),cal)
            c=finite_calibrate(pool[cal],4,.5,.1)
            self.assertTrue(c['certified']);total+=1
            bad+=int(np.sum(pool[test]<c['lambda'])>2)
        self.assertLessEqual(bad/total,.1)

    def test_public_scope_and_insufficient_sample(self):
        c=finite_calibrate(np.linspace(.1,.9,80),40,.1,.005)
        self.assertTrue(c['certified']);self.assertEqual(c['order_k'],1)
        self.assertEqual(c['allowed_test_failures'],4)
        self.assertFalse(c['future_population_certificate'])
        self.assertAlmostEqual(c['exact_rank_tail'],hypergeom.cdf(0,120,5,80))
        c=finite_calibrate(np.ones(5),5,.01,.001)
        self.assertFalse(c['certified'])

    def test_infeasible_lower_endpoint_never_certified(self):
        c=finite_calibrate(np.full(80,-np.inf),40,.1,.005)
        self.assertFalse(c['certified']);self.assertEqual(c['lambda'],0.)


if __name__=='__main__':unittest.main()
