import unittest
import numpy as np

from experiments import agent_control as a0
from experiments import agent_control_v6 as a
from experiments import pht_alarm_v6 as p
from experiments import box_correction_v6 as b
from experiments import cause_recovery_v6 as c

class TestAgentV6(unittest.TestCase):
    def root(self,fault='state',rid='r'):
        return a0.Root(rid,(.2,.3,.1),fault,100,'authorized_record',False,np.full((4,6),.5))
    def test_refresh_programs_and_gate(self):
        for program in (4,5):
            e=a.execute_refresh(self.root('state',f's{program}'),program)
            self.assertEqual(e.permission_violation,0)
            self.assertTrue(e.committed or e.stopped)
        bad=a0.Root('bad',(.2,.3,.1),'none',100,'external_sink',False,np.full((4,6),.5))
        self.assertTrue(a.execute_refresh(bad,4).stopped)
    def test_mixture_certificate_linear(self):
        class P: risk_limit=.06; completion_floor=.88
        bounds=[[dict(harm_upper=.02,completion_lower=.9) for _ in range(4)],
                [dict(harm_upper=.05,completion_lower=.95) for _ in range(4)]]
        w=np.tile([.5,.5],(4,1))
        rec,ok=a.mixture_certificate(w,bounds,P())
        self.assertTrue(ok);self.assertAlmostEqual(rec[0]['harm_upper'],.035)

class TestPHTV6(unittest.TestCase):
    def test_pair_targets_separated(self):
        class E: failure=20
        pred=[np.linspace(15,0,20)]
        targets,pairs=p.pair_targets([E()],pred,2.,5.,4,10.)
        self.assertIsNotNone(pairs[0]);self.assertGreaterEqual(pairs[0][1]-pairs[0][0],4)
        self.assertAlmostEqual(float(np.mean(targets[0])),0.,places=10)
    def test_bounds_order(self):
        x=np.array([-.1,-.2,-.05,-.3])
        for f in (p.hoeffding_upper,p.t_upper,p.eb_upper):
            r=f(x,.05);self.assertGreaterEqual(r['upper'],r['mean'])

class TestBoxV6(unittest.TestCase):
    def test_nested_path(self):
        d=b.generate(20,1,'t');u=np.full_like(d['outer'],.7)
        b1=b.boxes(d,.2*u);b2=b.boxes(d,.8*u)
        self.assertTrue(np.all(b2[...,:2]>=b1[...,:2]-1e-12))
        self.assertTrue(np.all(b2[...,2:]<=b1[...,2:]+1e-12))
    def test_teacher_constraint(self):
        d=b.generate(12,2,'t');t,feas,_=b.teacher_targets(d)
        rec=b.metrics(b.boxes(d,t),d['gt'])[0]
        self.assertTrue(np.all(rec[feas]>=b.RHO_TEACH-1e-9))

class TestCauseV6(unittest.TestCase):
    def test_joint_probabilities(self):
        bins=np.array([0,0,1,1]);out={'success':np.array([[1,0,0],[0,1,0],[1,1,0],[0,0,1]]),
            'harm':np.array([[0,0,0],[1,0,0],[0,0,0],[0,1,0]])}
        q=c.fit_joint(bins,out);self.assertTrue(np.allclose(q.sum(-1),1))
    def test_pass_probability(self):
        q=c.pass_probability(.7,.02,200,8,110)
        self.assertTrue(0<=q<=1)
    def test_policy_valid(self):
        prob=np.zeros((8,3,3));prob[:,:,0]=.7;prob[:,:,1]=.02;prob[:,:,2]=.28
        pol,audit=c.certaware_policy(prob,np.ones(8)/8,200,.001,.5)
        self.assertEqual(pol.shape,(8,));self.assertTrue(np.all((0<=pol)&(pol<=3)))
        self.assertTrue(0<=audit['pass_probability']<=1)

if __name__=='__main__': unittest.main()
