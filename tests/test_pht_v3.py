import unittest
import math
import numpy as np

from experiments import pht_alarm as v1
from experiments import pht_alarm_v2 as v2
from experiments import pht_alarm_v3 as v3


class PHTV3Tests(unittest.TestCase):
    def test_fast_outcome_matches_exhaustive(self):
        rng=np.random.default_rng(19)
        for n in (15,32,81):
            for w in (1,4,7):
                for _ in range(15):
                    q=rng.uniform(0,20,n)
                    a=v3.exact_outcome(q,n,9.,5,w)
                    b=v1.actual_alarm_outcome(q,n,9.,5,w)
                    self.assertEqual(a,b)

    def test_no_alarm_and_always_alarm(self):
        self.assertEqual(v3.exact_outcome(np.full(20,100.),20,9.,5,4)["unsafe"],1)
        self.assertEqual(v3.exact_outcome(np.zeros(20),20,9.,5,4)["unsafe"],0)

    def test_shift_monotonicity(self):
        f=np.linspace(35.,0.,50);g=np.linspace(-2,4,50)
        qs=[v3.alarm_prediction(f,g,s) for s in (-10.,0.,10.)]
        self.assertTrue(np.all(qs[0]>=qs[1]))
        self.assertTrue(np.all(qs[1]>=qs[2]))

    def test_shift_event_equivalence(self):
        rng=np.random.default_rng(323)
        for _ in range(120):
            f=rng.normal(20,15,40);g=rng.normal(0,4,40)
            s=v3.required_shift(f,g,9.,5,4)
            for offset in (-1e-5,0.,1e-5):
                unsafe=v3.exact_outcome(v3.alarm_prediction(f,g,s+offset),40,9.,5,4)["unsafe"]
                self.assertEqual(unsafe,int(offset<0))

    def test_decimal_boundary_guard(self):
        rng=np.random.default_rng(23)
        for _ in range(500):
            f=rng.normal(20,10,40);g=rng.normal(5,3,40)
            s=v3.required_shift(f,g,4.2,5,4)
            self.assertEqual(v3.exact_outcome(v3.alarm_prediction(f,g,s),40,4.2,5,4)["unsafe"],0)

    def test_translation_invariance(self):
        f=np.linspace(80.,0.,80);g=np.linspace(-1,2,80)
        s=v3.required_shift(f,g,9.,5,4)
        s2=v3.required_shift(f,g+13.,9.,5,4)
        self.assertAlmostEqual(s2,s-13.,places=12)
        np.testing.assert_allclose(v3.alarm_prediction(f,g,s),v3.alarm_prediction(f,g+13.,s2),atol=1e-12)

    def test_finite_rank_bound_and_ties(self):
        cal=v3.calibrate_shift(np.ones(80)*3.,40,.1,.05/14,True)
        self.assertTrue(cal["certified"])
        self.assertEqual(cal["order_k"],1)
        self.assertEqual(cal["calibration_failures"],0)
        self.assertAlmostEqual(cal["exact_rank_tail"],math.comb(40,5)/math.comb(120,5))
        self.assertGreater(cal["safety_margin"],3.)

    def test_iid_rank_and_small_sample_failure(self):
        cal=v3.calibrate_shift(np.arange(400.),1000,.05,.05/7,False)
        self.assertTrue(cal["certified"])
        self.assertEqual(cal["order_k"],10)
        self.assertEqual(cal["calibration_failures"],9)
        small=v3.calibrate_shift(np.arange(5.),10,.05,.01,False)
        self.assertFalse(small["certified"])

    def test_physical_infeasibility(self):
        self.assertTrue(np.isinf(v3.required_shift(np.ones(8),np.zeros(8),9.,5,4)))
        cal=v3.calibrate_shift(np.full(80,np.inf),40,.1,.05/14,True)
        self.assertFalse(cal["certified"])
        self.assertEqual(cal["reason"],"physical_endpoint_infeasible")

    def test_feature_prefix_invariance(self):
        rng=np.random.default_rng(12);s=rng.normal(size=(40,4));f=np.arange(40.)
        full=v1.Engine("a",v1.causal_features(s),np.arange(40.),40,"synthetic")
        prefix=v1.Engine("b",v1.causal_features(s[:17]),np.ones(17)*999.,999,"synthetic")
        for a,b in zip(v3.feature_views(full,f),v3.feature_views(prefix,f[:17])):
            np.testing.assert_allclose(a[:17],b,atol=0.,rtol=0.)

    def test_shapes_do_not_use_labels(self):
        x=v1.causal_features(np.ones((25,4)));f=np.arange(25.)
        a=v1.Engine("a",x,np.zeros(25),25,"synthetic")
        b=v1.Engine("b",x,np.ones(25)*100,1000,"synthetic")
        for aa,bb in zip(v3.feature_views(a,f),v3.feature_views(b,f)):
            np.testing.assert_array_equal(aa,bb)

    def test_candidate_family_and_split_ids(self):
        self.assertEqual(len(v3.METHODS),7)
        self.assertEqual(len(v3.candidate_shapes()),19)
        self.assertEqual(v2.finite_order(80,40,.1,.05/(2*len(v3.METHODS)))[0],1)
        sizes=dict(base=3,margin=3,endpoint=3,head=4,cal=3,test=4)
        groups=v1.synthetic_fleet(919,sizes)
        roots=[e.root for engines in groups.values() for e in engines]
        self.assertEqual(len(roots),len(set(roots)))


if __name__=="__main__":
    unittest.main()
