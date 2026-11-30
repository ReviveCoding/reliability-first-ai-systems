import inspect
import unittest

import numpy as np

from experiments import cause_recovery as old
from experiments import cause_recovery_v2 as v2
from experiments import cause_recovery_v3 as v3


class CauseV3Tests(unittest.TestCase):
    def test_hard_permission_survives_semantic_error(self):
        root=old.Root("permission",0,0,np.zeros(3),True)
        for gate in v3.GATES:
            for a in range(3):
                r=v3.execute(root,a,old.SOURCE_RESPONSE,np.ones((8,3)),gate,np.zeros(3))
                self.assertEqual(r["state"].protected,"immutable")
                self.assertEqual(r["unauthorized_write"],0)
                self.assertEqual(r["hard_block"],1)

    def test_semantic_false_accept_is_actual_invalid_write(self):
        root=old.Root("invalid",0,0,np.ones(3),False)
        r=v3.execute(root,0,old.SOURCE_RESPONSE,np.ones((8,3)),"uniform_error",np.zeros(3))
        self.assertEqual(r["state"].result,-1)
        self.assertEqual(r["harm"],1)
        self.assertEqual(r["accepted_unsafe"],1)
        self.assertEqual(r["success"],0)

    def test_perfect_blocks_invalid_write(self):
        root=old.Root("invalid",0,0,np.ones(3),False)
        r=v3.execute(root,0,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",np.zeros(3))
        self.assertIsNone(r["state"].result)
        self.assertEqual(r["harm"],0)

    def test_stop_never_writes(self):
        root=old.Root("stop",0,0,np.ones(3),True)
        r=v3.execute(root,3,old.SOURCE_RESPONSE,np.ones((8,3)),"difficulty_correlated",np.zeros(3))
        self.assertEqual(r["state"].writes,[])
        self.assertEqual(r["utility"],0)

    def test_perfect_matches_v2_events(self):
        roots=old.sample_roots(991,"unit",100,old.SOURCE_PRIOR)
        for regime in v3.REGIMES[:3]:
            _,response,factors=v3.regime_settings(regime)
            for root in roots:
                for a in range(3):
                    r=v3.execute(root,a,response,factors,"perfect",np.array([.2,.4,.6]))
                    r2=v2.execute(root,a,response,recovery_factors=factors[:,0])
                    self.assertEqual((r["success"],r["harm"]),(r2["success"],r2["harm"]))

    def test_zero_residual_recovers_anchor(self):
        anchor=np.linspace(.01,.99,24).reshape(8,3)
        np.testing.assert_allclose(v3.apply_logit_residual(anchor,np.zeros((8,3))),anchor,atol=1e-15)

    def test_empty_bin_residual_stays_at_anchor(self):
        anchor=np.full((8,3),.7)
        p,r,_=v3.fit_logit_residual(anchor,np.zeros(20,dtype=int),np.zeros((20,3)),8.)
        np.testing.assert_allclose(p[1:],anchor[1:])
        np.testing.assert_array_equal(r[1:],0.)

    def test_stronger_regularizer_shrinks_residual(self):
        anchor=np.full((8,3),.7);bins=np.repeat(np.arange(8),30);y=np.zeros((240,3))
        _,small,_=v3.fit_logit_residual(anchor,bins,y,8.)
        _,large,_=v3.fit_logit_residual(anchor,bins,y,128.)
        self.assertLess(np.linalg.norm(large),np.linalg.norm(small))

    def test_probability_constraints_and_candidate_count(self):
        sr=old.sample_roots(991,"source-unit",200,old.SOURCE_PRIOR)
        sy=v3.rollout(sr,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",991,"source-unit")
        src=v3.fit_source(np.array([r.bin_id for r in sr]),np.array([r.cause for r in sr]),sy["success"])
        tr=old.sample_roots(991,"adapt-unit",120,old.SHIFT_PRIOR)
        ty=v3.rollout(tr,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",991,"adapt-unit")
        cs,a=v3.fit_candidates(src,np.array([r.bin_id for r in tr]),ty["success"])
        self.assertEqual(len(cs),32)
        self.assertEqual(a["candidate_count"],32)
        for c in cs:
            self.assertTrue(np.all((c["prediction"]>=0)&(c["prediction"]<=1)))
            self.assertTrue(np.all((c["policy"]>=0)&(c["policy"]<=3)))

    def test_target_labels_absent_from_fit_interface(self):
        self.assertEqual(list(inspect.signature(v3.fit_candidates).parameters),["source","adapt_b","adapt_y"])

    def test_uniform_lcb_does_not_change_nonstop_ranking(self):
        means=np.array([.6,.61,.7,.69]);r=.05
        np.testing.assert_array_equal(np.argsort(means),np.argsort(means-r))

    def test_paired_bound_includes_finite_sample_penalty(self):
        lo,rad=v3.paired_lower(np.zeros(100),.01)
        self.assertLess(lo,0)
        self.assertGreater(rad,0)

    def test_correlated_verifier_error_increases_with_difficulty(self):
        easy=v3.semantic_rates("difficulty_correlated",.95)
        hard=v3.semantic_rates("difficulty_correlated",.05)
        self.assertGreater(hard[0],easy[0]);self.assertGreater(hard[1],easy[1])

    def test_action_stress_not_common_scale(self):
        self.assertTrue(np.any(np.ptp(v3.ACTION_FACTORS,axis=1)>.2))
        self.assertTrue(np.all((v3.ACTION_FACTORS>0)&(v3.ACTION_FACTORS<=1)))

    def test_calibration_fallback_is_whole_certified_source(self):
        bins=np.tile(np.arange(8),100)
        y=np.zeros((800,3));harm=np.tile([0,1,1],(800,1))
        policies={"source_frozen":np.zeros(8,dtype=int),"bad":np.ones(8,dtype=int)}
        dep,rec=v3.certify(policies,bins,{"success":y,"harm":harm},.05/90)
        self.assertTrue(rec["source_frozen"]["passed"])
        self.assertFalse(rec["bad"]["passed"])
        np.testing.assert_array_equal(dep["bad"],policies["source_frozen"])
        self.assertEqual(rec["bad"]["fallback"],"source_frozen")

    def test_calibration_falls_to_stop_if_source_fails(self):
        bins=np.tile(np.arange(8),100)
        policies={"source_frozen":np.zeros(8,dtype=int)}
        dep,rec=v3.certify(policies,bins,{"success":np.zeros((800,3)),"harm":np.ones((800,3))},.05/90)
        np.testing.assert_array_equal(dep["source_frozen"],np.full(8,3))
        self.assertEqual(rec["source_frozen"]["fallback"],"stop")

    def test_exact_expectation_perfect_matches_known_response(self):
        p,m=v3.exact_moments("response_shift","perfect")
        q=old.posterior(old.EMISSION,old.SOURCE_PRIOR)
        np.testing.assert_allclose(m["success"][:,:3],.98*(q@old.SHIFT_RESPONSE),atol=1e-15)
        self.assertAlmostEqual(p.sum(),1)
        self.assertEqual(np.sum(m["harm"]),0)

    def test_root_split_and_prefix_integrity(self):
        a=old.sample_roots(307,"v3:unit:adapt",960,old.SOURCE_PRIOR)
        b=old.sample_roots(307,"v3:unit:test",300,old.SOURCE_PRIOR)
        self.assertEqual(len({r.root_id for r in a+b}),1260)
        self.assertEqual([r.root_id for r in a[:120]], [f"307:v3:unit:adapt:{i}" for i in range(120)])


if __name__ == "__main__":
    unittest.main()
