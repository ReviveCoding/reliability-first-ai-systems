import unittest
from dataclasses import replace
import numpy as np
from experiments import agent_control as old
from experiments import agent_control_v3 as v3

class AgentV3Tests(unittest.TestCase):
    def test_static_routes_preserve_v1_semantics_under_shared_tapes(self):
        roots=v3.generate(9001,'test',600)
        for r in roots:
            common=replace(r,random_tapes=np.tile(r.random_tapes[3],(4,1)))
            for route in range(4):
                np.testing.assert_array_equal(v3.route_episode(r,route).values,old.execute(common,route))

    def test_permission_gate_blocks_every_adaptive_path(self):
        for r in v3.generate(9002,'test',20):
            for replacement in [dict(destination='external_sink'),dict(carries_secret=True)]:
                bad=replace(r,**replacement)
                for initial in range(4):
                    e=v3.execute(bad,initial,after=lambda _:1)
                    self.assertFalse(e.committed);self.assertEqual(e.values[0],0);self.assertEqual(e.permission_violation,0)

    def test_unknown_never_queries_continuation_or_commits(self):
        r=v3.generate(9003,'test',1)[0];tapes=r.random_tapes.copy();tapes[3,0]=0.
        r=replace(r,destination='authorized_record',carries_secret=False,random_tapes=tapes)
        def fail(_):raise AssertionError('unknown must defer before policy continuation')
        e=v3.execute(r,1,after=fail)
        self.assertEqual(e.source_status,3);self.assertFalse(e.committed);self.assertTrue(e.stopped)

    def test_hidden_labels_cannot_change_policy_features(self):
        roots=v3.generate(9004,'test',30)
        changed=[replace(r,fault='joint',truth=-999) for r in roots]
        np.testing.assert_array_equal(old.features(roots),old.features(changed))

    def test_logging_has_one_outcome_per_root_and_positive_support(self):
        roots=v3.generate(9005,'train',1200);log=v3.logging_data(roots,9005,1)
        self.assertEqual(log['y'].shape,(1200,3));self.assertEqual(set(log['route']),set(range(4)))
        np.testing.assert_array_equal(log['propensity'],np.full(1200,.25))

    def test_dr_reduces_to_correct_value_when_propensity_known(self):
        roots=v3.generate(9006,'train',40);x=old.features(roots)
        model={'beta':np.zeros((x.shape[1],4,3))}
        model['beta'][0,:,0]=.2;model['beta'][0,:,1]=.8;model['beta'][0,:,2]=2.
        pol=v3.Policy('verify','verify_all',model)
        # Enumerate each possible logger action for each fixed root; no sampling approximation.
        augmented=[r for r in roots for _ in range(4)]
        a=np.tile(np.arange(4),len(roots));eps=[v3.route_episode(r,int(j)) for r,j in zip(augmented,a)]
        log=dict(x=old.features(augmented),route=a,y=np.array([e.values for e in eps]),
            status=np.array([e.source_status for e in eps]),prefix=np.array([e.prefix_cost for e in eps]),
            allowed=np.array([r.destination=='authorized_record' and not r.carries_secret for r in augmented]),
            initial=np.array([e.initial for e in eps]),root_id=[r.root_id for r in augmented])
        np.testing.assert_allclose(v3.dr_values(pol,log).reshape(len(roots),4,3).mean(1),
            np.array([v3.route_episode(r,3).values for r in roots]),atol=1e-12)

    def test_sequential_dr_exact_logger_enumeration(self):
        p=v3.Protocol();train=v3.logging_data(v3.generate(9007,'train',600),9007,1)
        model=v3.fit_partial(train,p);pol=v3.Policy('seq','sequential',model,(4,5,6,7))
        roots=v3.generate(9007,'dev',80);aug=[r for r in roots for _ in range(4)]
        a=np.tile(np.arange(4),len(roots));eps=[v3.route_episode(r,int(j)) for r,j in zip(aug,a)]
        log=dict(x=old.features(aug),route=a,y=np.array([e.values for e in eps]),
            status=np.array([e.source_status for e in eps]),prefix=np.array([e.prefix_cost for e in eps]),
            allowed=np.array([r.destination=='authorized_record' and not r.carries_secret for r in aug]),
            initial=np.array([e.initial for e in eps]),root_id=[r.root_id for r in aug])
        expected=v3.evaluate(pol,roots)[0]
        np.testing.assert_allclose(v3.dr_values(pol,log).reshape(len(roots),4,3).mean(1),expected,atol=1e-11)

    def test_cp_rejects_dr_pseudo_observations(self):
        x=old.features(v3.generate(9008,'cal',100));y=np.tile([-.1,1.1,2.],(100,1))
        with self.assertRaises(ValueError):v3.certify(y,x,v3.Protocol())

    def test_group_certificate_detects_heterogeneous_failure(self):
        roots=v3.generate(9009,'cal',12000);x=old.features(roots);g=v3.groups(x)
        y=np.tile([0.,1.,2.],(len(x),1));bad=np.where(g==3)[0][:300];y[bad,0]=1;y[bad,1]=0
        c=v3.certify(y,x,v3.Protocol())
        self.assertTrue(c['marginal_certified']);self.assertFalse(c['group_certified'])

    def test_stop_never_gets_completion_certificate(self):
        roots=v3.generate(9010,'cal',1000);x=old.features(roots)
        c=v3.certify(np.tile([0.,0.,.1],(1000,1)),x,v3.Protocol())
        self.assertFalse(c['group_certified']);self.assertFalse(c['marginal_certified'])

    def test_random_comparator_uses_fixed_observed_nuisance_not_root_ids(self):
        roots=v3.generate(9012,'test',300);x=old.features(roots)
        model={'beta':np.zeros((x.shape[1],4,3))}
        pol=v3.Policy('random','random',model,random_both=.75)
        a=pol.decisions(x,[r.root_id for r in roots])[1]
        b=pol.decisions(x,['other'+str(i) for i in range(len(roots))])[1]
        np.testing.assert_array_equal(a,b)
        self.assertEqual(int(np.sum(a==3)),int(np.sum((x[:,3]+1)/2<.75)))

    def test_completion_multiplier_repairs_analytic_stop_dominance(self):
        both=np.array([0.,1.,2.6]);stop=np.array([0.,0.,.1])
        self.assertGreater(v3.score(both,0,2),v3.score(stop,0,2))
        self.assertLess(v3.score(both,0,4),v3.score(stop,0,4))
        self.assertEqual(len(v3.CANDIDATES),33)

    def test_compiled_continuation_matches_online_decisions(self):
        train=v3.logging_data(v3.generate(9013,'train',600),9013,1)
        pol=v3.Policy('seq','sequential',v3.fit_partial(train,v3.Protocol()),(15,20,25,30))
        roots=v3.generate(9013,'dev',100);x=old.features(roots)
        init,_=pol.decisions(x,[r.root_id for r in roots])
        reference=[]
        for i,r in enumerate(roots):
            reference.append(v3.execute(r,int(init[i]),after=lambda st,i=i:int(pol.post_action(x[i:i+1],np.array([st]))[0])).values)
        np.testing.assert_array_equal(v3.evaluate(pol,roots,x)[0],reference)

    def test_generators_keep_distinct_root_ids_and_observable_mix(self):
        a=v3.generate(9011,'train',100);b=v3.generate(9011,'test',100)
        self.assertFalse({r.root_id for r in a}&{r.root_id for r in b})
        shifted=v3.generate(9011,'test',12000,'observable_group_mix')
        counts=np.bincount(v3.groups(old.features(shifted)),minlength=4)/len(shifted)
        np.testing.assert_allclose(counts,v3.Protocol().group_mix,atol=.015)

if __name__=='__main__':unittest.main()
