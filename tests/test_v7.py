from __future__ import annotations
import unittest
import numpy as np

from experiments import box_correction_v7 as b7
from experiments import box_correction_v6 as b6
from experiments import agent_control_v7 as a7
from experiments import agent_control_v3 as a3
from experiments import agent_control as a0
from experiments import pht_alarm_v7 as p7
from experiments import pht_alarm as p1
from experiments import cause_recovery_v7 as c7
from experiments import cause_recovery_v3 as c3
from experiments import cause_recovery as c0
from experiments import integration_v7 as i7

class TestV7(unittest.TestCase):
    def test_abc_router_endpoints(self):
        d=b6.generate(12,3,'test');target,_,_=b6.teacher_targets(d);m=b6.fit_models(d,target)
        us=b6.predict(d,m,'scalar_direct');ue=b6.predict(d,m,'per_edge_direct')
        es=b7.combine_eval_pair(d,us,ue,.6,.8,np.zeros(12,bool))
        ref=b6.evaluate(d,us,.6)
        self.assertTrue(np.allclose(es['excess'],ref['excess']))
        ee=b7.combine_eval_pair(d,us,ue,.6,.8,np.ones(12,bool))
        ref2=b6.evaluate(d,ue,.8)
        self.assertTrue(np.allclose(ee['risk'],ref2['risk']))

    def test_abc_features_do_not_need_gt(self):
        d=b6.generate(5,4,'x');target,_,_=b6.teacher_targets(d);m=b6.fit_models(d,target)
        us=b6.predict(d,m,'scalar_direct');ue=b6.predict(d,m,'per_edge_direct')
        gt=d.pop('gt')
        x=b7.image_features(d,us,ue,.6,.8)
        self.assertEqual(x.shape[0],5)
        d['gt']=gt

    def test_agent_programs(self):
        roots=a3.generate(5,'train',20);x=a0.features(roots)
        clf=a7.fit_type_classifier(roots,x)
        self.assertEqual(len(clf.predict(x)),20)
        for p in a7.PROGRAMS:
            e=a7.run_program(roots[0],p)
            self.assertEqual(e.values.shape,(3,))

    def test_pht_features_are_prefix_only_shape(self):
        groups=p1.synthetic_fleet(9,dict(base=2,margin=2,endpoint=2,head=2,cal=2,cost=2,test=2))
        e=groups['test'][0];pred=e.y+1
        x=p7.engine_features(e,pred,9.)
        self.assertTrue(np.all(np.isfinite(x)))
        self.assertGreater(len(x),6)


    def test_integration_evaluate_contract(self):
        roots=c0.sample_roots(13,'int-test',24,c0.SOURCE_PRIOR)
        response,factors=c3.regime_settings('mixture_shift')[1:]
        pre=np.full(len(roots),-1)
        rec=np.zeros(len(roots),dtype=int)
        m=i7.evaluate(roots,pre,rec,response,factors,'uniform_error')
        for key in ('utility','safe_completion','harm','cost','stop_fraction'):
            self.assertTrue(np.isfinite(m[key]))
        self.assertGreaterEqual(m['harm'],0.)
        self.assertLessEqual(m['harm'],1.)

    def test_c_features_and_actions(self):
        roots=c0.sample_roots(8,'x',30,c0.SOURCE_PRIOR);X=c7.observable_features(roots)
        self.assertEqual(X.shape[0],30)
        response,factors=c3.regime_settings('response_shift')[1:]
        out=c3.rollout(roots,response,factors,'uniform_error',8,'x')
        bins=np.array([r.bin_id for r in roots])
        bp=c7.baseline_prob(bins,out);models=c7.fit_feature_models(X,out);fp=c7.predict_feature(models,X)
        a,sw,_,_=c7.anchored_actions(bp,bins,fp,0.,.02)
        self.assertEqual(a.shape,(30,));self.assertTrue(np.all((a>=0)&(a<3)))

if __name__=='__main__':unittest.main()
