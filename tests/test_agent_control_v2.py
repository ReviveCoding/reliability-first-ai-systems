import copy
import unittest
import numpy as np
from experiments import agent_control as v1
from experiments.agent_control_v2 import (Protocol, bound_record, certify,
    deployment_source, freeze_candidate, packet_with_audit, policy_actions,
    predictions)


class RevisedAgentControlTests(unittest.TestCase):
    def test_small_empirical_risk_does_not_imply_confident_feasibility(self):
        protocol=Protocol()
        values=np.zeros((1000,3));values[:,1]=1;values[:,2]=2
        values[:40,0]=1;values[:40,1]=0
        bound=bound_record(values,protocol.dev_family_alpha/(2*protocol.dev_candidate_count))
        self.assertLess(bound["risk"],protocol.development_risk_target)
        self.assertGreater(bound["risk_upper"],protocol.development_risk_target)

    def test_fallback_certifies_whole_source_and_stop_is_not_completion_certified(self):
        record={"bounded_paired":{"certified":False},"verify_all":{"certified":True}}
        self.assertEqual(deployment_source("bounded_paired",record),("verify_all",True))
        record["verify_all"]["certified"]=False
        self.assertEqual(deployment_source("bounded_paired",record),("stop",False))
        record["bounded_paired"]["certified"]=True
        self.assertEqual(deployment_source("bounded_paired",record),("bounded_paired",True))

    def test_stop_is_rejected_by_joint_completion_certificate(self):
        values=np.zeros((4000,3))
        result=certify(values,Protocol())
        self.assertFalse(result["certified"])
        self.assertLess(result["risk_upper"],.06)
        self.assertEqual(result["completion_lower"],0)

    def test_shrinkage_endpoints_and_saturated_identity(self):
        roots=v1.generate_roots(913,"train",150)
        model=v1.fit_models(v1.features(roots),v1.branch_packet(roots),.8)
        x=v1.features(v1.generate_roots(913,"dev",60))
        np.testing.assert_allclose(predictions(model,x,0),v1.predict(model,x,"additive_pair"),atol=1e-11)
        np.testing.assert_allclose(predictions(model,x,1),predictions(model,x,1,"contrast"),atol=1e-11)

    def test_calibration_cannot_mutate_development_selection(self):
        protocol=Protocol()
        train=v1.generate_roots(914,"train",100);dev=v1.generate_roots(914,"dev",100)
        model=v1.fit_models(v1.features(train),v1.branch_packet(train),.8)
        frozen=freeze_candidate(model,v1.features(dev),v1.branch_packet(dev),"bounded_paired",protocol)
        original=copy.deepcopy(frozen)
        for nbad in (0,100):
            outcomes=np.ones((100,3));outcomes[:,0]=0;outcomes[:nbad,0]=1
            certify(outcomes,protocol)
        self.assertEqual(frozen,original)
        self.assertEqual(protocol.dev_candidate_count,34)

    def test_legacy_selection_matches_preserved_algorithm(self):
        protocol=Protocol()
        old=v1.Protocol(dev_risk_limit=protocol.development_risk_target,
                        completion_floor=protocol.completion_floor,
                        penalties=protocol.penalties)
        train=v1.generate_roots(916,"train",200)
        dev=v1.generate_roots(916,"dev",300)
        model=v1.fit_models(v1.features(train),v1.branch_packet(train),.8)
        x=v1.features(dev);packet=v1.branch_packet(dev)
        for revised,baseline in (("legacy_additive","additive_pair"),
                                 ("legacy_paired","paired_interaction")):
            old_choice=v1.freeze_policy(v1.predict(model,x,baseline),packet,baseline,old)
            new_choice=freeze_candidate(model,x,packet,revised,protocol)
            self.assertEqual(old_choice["penalty"],new_choice["penalty"])
            self.assertEqual(old_choice["dev_feasible"],new_choice["dev_feasible"])
            for metric in ("risk","completion","cost"):
                self.assertAlmostEqual(old_choice[metric],new_choice["chosen"][metric])

    def test_independent_calibration_changes_deployment_not_candidate(self):
        protocol=Protocol()
        train=v1.generate_roots(917,"train",150);dev=v1.generate_roots(917,"dev",150)
        model=v1.fit_models(v1.features(train),v1.branch_packet(train),.8)
        frozen=freeze_candidate(model,v1.features(dev),v1.branch_packet(dev),
                                "bounded_paired",protocol)
        original=copy.deepcopy(frozen)
        good=np.zeros((4000,3));good[:,1]=1;good[:,2]=3
        bad=good.copy();bad[:800,0]=1;bad[:800,1]=0
        self.assertTrue(certify(good,protocol)["certified"])
        self.assertFalse(certify(bad,protocol)["certified"])
        certs={"bounded_paired":certify(bad,protocol),"verify_all":certify(good,protocol)}
        self.assertEqual(deployment_source("bounded_paired",certs),("verify_all",True))
        certs["bounded_paired"]=certify(good,protocol)
        self.assertEqual(deployment_source("bounded_paired",certs),("bounded_paired",True))
        self.assertEqual(frozen,original)

    def test_permission_audit_preserves_original_execution(self):
        roots=v1.generate_roots(915,"test",100)
        values,violations=packet_with_audit(roots)
        np.testing.assert_array_equal(values,v1.branch_packet(roots))
        self.assertEqual(int(violations.sum()),0)


if __name__ == "__main__":
    unittest.main()
