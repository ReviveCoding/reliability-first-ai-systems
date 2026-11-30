import itertools
import math
import unittest

import numpy as np

from experiments import pht_alarm as v1
from experiments import pht_alarm_v3 as v3
from experiments import pht_alarm_v4 as v4


class PHTV4Tests(unittest.TestCase):
    def test_finite_tail_matches_combinatorics_and_previous_order(self):
        expected = [.003452696098895432, .01546207383418389, .04042893807333621]
        for j, value in enumerate(expected):
            self.assertAlmostEqual(v4.finite_tail(80,40,4,j),value,places=14)
            self.assertAlmostEqual(v4.explicit_finite_tail(80,40,4,j),value,places=14)
        cal = v3.calibrate_shift(np.arange(80.),40,.1,.05/8,True)
        self.assertEqual(cal["order_k"],1)
        self.assertEqual(cal["calibration_failures"],0)

    def test_finite_tail_exhaustive_small_pools(self):
        for n,m in ((3,3),(4,3),(3,4)):
            for j in range(n):
                for b in range(m):
                    failure = 0; count = 0
                    for calibration in itertools.combinations(range(n+m),n):
                        boundary = sorted(calibration)[n-j-1]
                        test = set(range(n+m))-set(calibration)
                        failure += sum(s>boundary for s in test)>b
                        count += 1
                    self.assertAlmostEqual(failure/count,v4.finite_tail(n,m,b,j),places=14)

    def test_latched_prefix_matches_exhaustive_blackouts(self):
        rng = np.random.default_rng(607)
        for n,w,d in ((20,4,5),(35,2,3),(14,6,2)):
            for _ in range(20):
                f=rng.normal(20,8,n);g=rng.normal(0,3,n)
                score=v4.prefix_required_shift(f,g,4.2,n-d,v4.latched_ack_table(n,w))["score"]
                for offset in (-1e-6,0.,1e-6):
                    q=v3.alarm_prediction(f,g,score+offset)
                    self.assertEqual(v4.latched_outcome(q,n,4.2,d,w)["unsafe"],int(offset<0))

    def test_repeated_threshold_counterexample_is_preserved(self):
        f=np.full(20,100.);f[2]=0.;g=np.zeros(20)
        info=v4.prefix_required_shift(f,g,9.,15,v4.latched_ack_table(20,4))
        q=v3.alarm_prediction(f,g,info["score"])
        self.assertEqual(v4.latched_outcome(q,20,9.,5,4)["unsafe"],0)
        self.assertEqual(v3.exact_outcome(q,20,9.,5,4)["unsafe"],1)
        pair=v3.required_shift(f,g,9.,5,4)
        self.assertGreater(pair,info["score"])
        self.assertEqual(v3.exact_outcome(v3.alarm_prediction(f,g,pair),20,9.,5,4)["unsafe"],0)
        with self.assertRaisesRegex(ValueError,"latched"):
            v4.prefix_required_shift(f,g,9.,15,v4.latched_ack_table(20,4),protocol="repeated_threshold")

    def test_prefix_infinity_and_timing_bound_status(self):
        f=np.arange(10.);g=np.zeros(10);ack=v4.latched_ack_table(10,5)
        no=v4.prefix_required_shift(f,g,2.,4,ack)
        self.assertTrue(math.isinf(no["score"]))
        self.assertEqual(no["reason"],"no_safe_alarm_start")
        uncertain=v4.prefix_required_shift(f,g,2.,8,ack,e_ack=2.,e_deadline=2.)
        self.assertTrue(math.isinf(uncertain["score"]))
        self.assertEqual(uncertain["reason"],"not_certifiable_under_timing_bounds")
        nominal=v4.prefix_required_shift(f,g,2.,8,ack)
        self.assertTrue(np.isfinite(nominal["score"]))

    def test_prefix_rejects_nonmonotone_ack_and_negative_error(self):
        ack=np.array([[1.,3.,2.,4.]])
        with self.assertRaisesRegex(ValueError,"nondecreasing"):
            v4.prefix_required_shift(np.zeros(4),np.zeros(4),1.,3.,ack)
        with self.assertRaises(ValueError):
            v4.prefix_required_shift(np.zeros(4),np.zeros(4),1.,3.,np.arange(4.)[None,:],e_ack=-1.)

    def test_centered_head_equal_engine_mass_and_bound(self):
        rng=np.random.default_rng(79)
        arrays=[rng.normal(size=(7,3)),rng.normal(size=(41,3)),rng.normal(size=(13,3))]
        for theta in (np.zeros(3),np.ones(3),np.array([4.,-3.,2.])):
            result,center=v4.centered_values(arrays,theta,18.,arrays)
            self.assertAlmostEqual(float(v4.engine_mean(result)),0.,places=13)
            self.assertLessEqual(max(np.max(np.abs(x)) for x in result),18.)
            repeated=[np.repeat(arrays[0],4,axis=0),arrays[1],arrays[2]]
            _,center2=v4.centered_values(arrays,theta,18.,repeated)
            self.assertAlmostEqual(center,center2,places=14)

    def test_constant_shift_cancels_in_calibrated_actions(self):
        rng=np.random.default_rng(811)
        predictions=[rng.normal(20,8,40) for _ in range(80)]
        shapes=[rng.normal(1,2,40) for _ in range(80)]
        shift=13.
        scores=np.array([v3.required_shift(f,g,9.,5,4) for f,g in zip(predictions,shapes)])
        translated=np.array([v3.required_shift(f,g+shift,9.,5,4) for f,g in zip(predictions,shapes)])
        np.testing.assert_allclose(translated,scores-shift,rtol=0,atol=1e-12)
        c1=v3.calibrate_shift(scores,40,.1,.05/8,True)["safety_margin"]
        c2=v3.calibrate_shift(translated,40,.1,.05/8,True)["safety_margin"]
        for f,g in zip(predictions,shapes):
            np.testing.assert_allclose(v3.alarm_prediction(f,g,c1),v3.alarm_prediction(f,g+shift,c2),atol=1e-12)

    def test_basis_prefix_causality_and_label_independence(self):
        rng=np.random.default_rng(43);s=rng.normal(size=(35,4));f=rng.normal(size=35)
        x=v1.causal_features(s)
        a=v1.Engine("a",x,np.zeros(35),35,"synthetic")
        b=v1.Engine("b",v1.causal_features(s[:15]),np.full(15,999.),999,"synthetic")
        c={"prefix":np.arange(35.)};cp={"prefix":c["prefix"][:15]}
        fa=v4.basis_features(a,f,c,9.,.2,.3)
        fb=v4.basis_features(b,f[:15],cp,9.,.2,.3)
        np.testing.assert_array_equal(fa[:15],fb)
        a.y[:]=999.;a.failure=10000
        np.testing.assert_array_equal(fa,v4.basis_features(a,f,c,9.,.2,.3))

    def test_exact_objective_matches_direct_validation_replay(self):
        groups=v1.synthetic_fleet(593,dict(head=6))["head"]
        predictions=[e.y+2 for e in groups]
        shapes=[np.zeros(len(e.y)) for e in groups]
        record=v4.shape_objective(shapes,groups,predictions,9.,5,4)
        all_out=[]
        for fold in record["folds"]:
            for i,e in enumerate(groups):
                if e.root in fold["validation_ids"]:
                    all_out.append(v1.actual_alarm_outcome(v3.alarm_prediction(predictions[i],shapes[i],fold["temporary_shift"]),e.failure,9.,5,4))
        expected=np.mean([r["waste"]+2*r["mean_blackout_failure"] for r in all_out])
        self.assertAlmostEqual(record["objective"],expected,places=14)

    def test_cost_bound_scopes_and_insufficient_power(self):
        samples=np.full(20,-.01)
        iid=v4.cost_upper_bound(samples,.05,False,40)
        finite=v4.cost_upper_bound(samples,.05,True,40)
        self.assertGreater(iid["upper"],0.)
        self.assertGreater(finite["upper"],iid["upper"])
        self.assertEqual(finite["cost_and_risk_joint_confidence_at_least"],.9)
        with self.assertRaises(ValueError):v4.cost_upper_bound([], .05,False,40)

    def test_public_split_preserves_main_cal_and_test_counts(self):
        from pathlib import Path
        root=Path(v4.__file__).resolve().parents[1]
        groups=v4.public_groups(root/"baseline_v2"/"data","FD002",701)
        self.assertEqual(len(groups["cal"]),80)
        self.assertEqual(len(groups["test"]),40)
        self.assertEqual(len(groups["cost"]),20)
        roots=[e.root for es in groups.values() for e in es]
        self.assertEqual(len(roots),len(set(roots)))
        fd004=v4.public_groups(root/"baseline_v2"/"data","FD004",701)
        self.assertEqual(len(fd004["base"]),29)
        self.assertEqual(len(fd004["cost"]),20)


if __name__ == "__main__":unittest.main()
