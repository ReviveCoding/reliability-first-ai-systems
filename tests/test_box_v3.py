import unittest
import numpy as np
from scipy.stats import binom

from experiments import box_correction as old
from experiments import box_correction_v2 as v2
from experiments import box_correction_v3 as v3


class BoxV3Tests(unittest.TestCase):
    def setUp(self):
        self.data=v2.generate_images(80,843928,'unit')
        self.theta=np.array([-.12,.006,.01,.02,-.03])

    def test_shared_path_monotonicity_and_budget(self):
        d=v3.allocation(self.data,self.theta)
        previous=np.full_like(d,-np.inf)
        for lam in np.linspace(0,1,101):
            u=old.warp(lam,d)
            self.assertTrue(np.all(u>=previous))
            self.assertLess(np.max(np.abs(np.sum(self.data['c']*u,axis=1)
                -lam*self.data['c'].sum(axis=1))),2e-12)
            previous=u
        self.assertTrue(np.all(1-2*np.abs(d)>=.1-1e-12))

    def test_risk_path_is_nested(self):
        previous=np.zeros(len(self.data['c']))
        for lam in np.linspace(0,1,51):
            current=v3.evaluate(self.data,lam,self.theta)['risk']
            self.assertTrue(np.all(current>=previous))
            previous=current

    def test_critical_scores_match_actual_event(self):
        d=v3.allocation(self.data,self.theta)
        scores=v3.critical_lambdas(self.data,d)
        for lam in [.1,.5,.6,.625,.7,.9]:
            np.testing.assert_array_equal(v3.metrics_for_d(self.data,lam,d)['risk'],scores<lam)

    def test_object_limits_are_safe_brackets(self):
        r=v3.object_limits(self.data)
        valid=np.isfinite(r)
        safe_r=np.where(valid,r,0.)
        recall=old.rectangle_metrics(v3.box_at_u(self.data,safe_r),self.data['gt'])['recall']
        self.assertTrue(np.all(recall[valid]>=.9))
        later=np.minimum(1.,safe_r+1e-8)
        after=old.rectangle_metrics(v3.box_at_u(self.data,later),self.data['gt'])['recall']
        self.assertTrue(np.all(after[valid&(r<1-1e-8)]<.9))

    def test_continuous_calibration_order_and_actual_count(self):
        data=v2.generate_images(1000,84129,'cal')
        d=v3.allocation(data,self.theta)
        result=v3.calibrate_continuous(data,d,.1,.001)
        self.assertTrue(result['certified'])
        self.assertLessEqual(result['binomial_tail'],.001)
        self.assertGreater(binom.cdf(result['k'],1000,.1),.001)
        self.assertLess(int(v3.metrics_for_d(data,result['lambda_value'],d)['risk'].sum()),result['k'])

    def test_repeated_thresholds_are_conservative(self):
        data=v2.generate_images(1,83941,'tie')
        data={k:np.repeat(v,300,axis=0) for k,v in data.items()}
        d=v3.allocation(data,self.theta)
        result=v3.calibrate_continuous(data,d,.1,.005)
        self.assertTrue(result['certified'])
        self.assertEqual(result['calibration_failures'],0)

    def test_unsafe_outer_never_certifies(self):
        data=v2.generate_images(300,477,'bad')
        center=(data['outer'][...,:2]+data['outer'][...,2:])/2
        data['gt']=np.concatenate((center-1.,center+1.),axis=-1)
        result=v3.calibrate_continuous(data,v3.allocation(data,self.theta),.1,.005)
        self.assertFalse(result['certified'])
        self.assertEqual(result['reason'],'outer_endpoint_infeasible')

    def test_insufficient_sample_fails(self):
        data=v2.generate_images(2,82,'small')
        result=v3.calibrate_continuous(data,v3.allocation(data,self.theta),.1,.005)
        self.assertFalse(result['certified'])
        self.assertEqual(result['reason'],'insufficient_samples')

    def test_features_and_policy_ignore_labels(self):
        changed={k:v.copy() for k,v in self.data.items()}
        changed['gt']*=2
        np.testing.assert_array_equal(v3.features(self.data,True),v3.features(changed,True))
        np.testing.assert_array_equal(v3.allocation(self.data,self.theta),v3.allocation(changed,self.theta))
        self.assertEqual(v3.features(self.data,True).shape[-1],16)

    def test_excess_derivative_matches_independent_finite_difference(self):
        u=np.full_like(self.data['c'],.61)
        _,analytic=v3.excess_and_derivative(self.data,u)
        step=1e-6
        plus=old.rectangle_metrics(v3.box_at_u(self.data,u+step),self.data['gt'])['excess']
        minus=old.rectangle_metrics(v3.box_at_u(self.data,u-step),self.data['gt'])['excess']
        np.testing.assert_allclose(analytic,(plus-minus)/(2*step),rtol=1e-7,atol=1e-8)

    def test_decision_gradient_matches_finite_difference(self):
        d=v3.allocation(self.data,self.theta)
        r=v3.object_limits(self.data)
        _,analytic=v3.decision_loss_gradient(self.data,d,r,6.)
        rng=np.random.default_rng(94);direction=rng.normal(size=d.shape)
        step=1e-7
        plus=v3.decision_loss_gradient(self.data,d+step*direction,r,6.)[0]
        minus=v3.decision_loss_gradient(self.data,d-step*direction,r,6.)[0]
        self.assertAlmostEqual(float(np.sum(analytic*direction)),(plus-minus)/(2*step),places=6)

    def test_gt_feasibility_witness_and_learned_failure(self):
        f=v3.feasibility(self.data,.625)
        result=v3.metrics_for_d(self.data,.625,f['witness'])
        self.assertTrue(f['feasible'].any())
        self.assertEqual(int(result['risk'][f['feasible']].sum()),0)
        self.assertLess(result['budget_error'][f['feasible']].max(),1e-12)
        self.assertTrue(np.all(np.abs(f['witness'][f['feasible']])<=.45+1e-12))

    def test_joint_teacher_query_budget_and_projection(self):
        cache=v3.joint_cache(self.data,.6)
        self.assertEqual(cache['diagnostics']['geometry_queries_per_image'],26)
        self.assertEqual(cache['diagnostics']['bank_size'],25)
        self.assertLess(np.max(np.abs(np.sum(self.data['c']*cache['checked'],axis=1))),1e-12)

    def test_family_count(self):
        self.assertEqual(1+(len(v3.GRID)-1)*len(v3.GRID_METHODS)+len(v3.CONTINUOUS_METHODS),90)


if __name__=='__main__':
    unittest.main()
