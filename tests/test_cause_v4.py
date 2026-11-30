"""C v4 checks focus on statistical scope, fold honesty, and deployment behavior."""
import inspect
import tempfile
import unittest
from pathlib import Path

import numpy as np

from experiments import cause_recovery as old
from experiments import cause_recovery_v3 as v3
from experiments import cause_recovery_v4 as v4


class CauseV4Tests(unittest.TestCase):
    def setUp(self):
        self.selection=dict(lower={f"{l}_minus_{r}":0. for l,r in v4.PAIRS},
                            means={name:i/10 for i,name in enumerate(v4.BANK)})

    def test_zero_events_have_positive_exact_risk_bound(self):
        alpha=.025/108
        upper=v4.cp_upper(0,800,alpha)
        self.assertGreater(upper,0)
        self.assertAlmostEqual(upper,1-alpha**(1/800),places=13)

    def test_all_failures_or_zero_completions_cannot_certify(self):
        self.assertEqual(v4.cp_upper(800,800,.01),1.)
        self.assertEqual(v4.cp_lower(0,800,.01),0.)
        with self.assertRaises(ValueError):v4.cp_upper(0,0,.01)

    def test_zero_residual_identity_is_same_ensemble_not_full_data_model(self):
        anchors=[np.linspace(.1,.9,24).reshape(8,3),np.linspace(.2,.8,24).reshape(8,3)]
        expected=np.mean(anchors,axis=0)
        actual=np.mean([v3.apply_logit_residual(a,np.zeros((8,3))) for a in anchors],axis=0)
        np.testing.assert_allclose(expected,actual,atol=1e-15)

    def test_rank_one_solver_does_not_start_at_bilinear_zero(self):
        anchor=np.full((8,3),.7)
        bins=np.repeat(np.arange(8),20)
        y=np.zeros((160,3));y[:,1]=1
        p,r,a=v4.fit_rank_one(anchor,bins,y)
        self.assertGreater(np.linalg.norm(r),.1)
        self.assertLessEqual(np.linalg.matrix_rank(r,tol=1e-8),1)
        self.assertTrue(np.all((p>0)&(p<1)))
        self.assertEqual(a["nominal_parameters"],11)

    def test_anchor_and_residual_folds_are_disjoint_and_exhaustive(self):
        sr=old.sample_roots(999,"v4_unit_source",150,old.SOURCE_PRIOR)
        sy=v3.rollout(sr,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",999,"v4_unit_source")
        src=v3.fit_source(np.array([r.bin_id for r in sr]),np.array([r.cause for r in sr]),sy["success"])
        tr=old.sample_roots(999,"v4_unit_adapt",40,old.SHIFT_PRIOR)
        ty=v3.rollout(tr,old.SOURCE_RESPONSE,np.ones((8,3)),"perfect",999,"v4_unit_adapt")
        models,audit=v4.fit_models(src,np.array([r.bin_id for r in tr]),ty["success"],999)
        for fold in audit["folds"]:
            left,right=set(fold["anchor_fold"]),set(fold["residual_fold"])
            self.assertFalse(left&right)
            self.assertEqual(left|right,set(range(40)))
        np.testing.assert_allclose(models["M0_target"],np.mean([f["anchor"] for f in audit["folds"]],axis=0))
        self.assertLessEqual(audit["anchor_identity_max_error"],1e-15)
        self.assertEqual(audit["additional_residual_nominal_parameters"]["R1_target"],22)

    def test_learning_interface_has_no_evaluation_or_target_cause_input(self):
        self.assertEqual(list(inspect.signature(v4.fit_models).parameters),
                         ["source","adapt_bins","adapt_success","seed"])

    def test_gate_factorization_stays_in_probability_simplex(self):
        gm=dict(allowed=np.full((8,3),.9),false_accept=np.full((8,3),.2),false_reject=np.full((8,3),.1))
        for p in (np.zeros((8,3)),np.ones((8,3)),np.full((8,3),.4)):
            out=v4.gate_prediction(p,gm)
            self.assertTrue(np.all(out["success"]+out["harm"]<=1))
            self.assertTrue(np.all(out["harm"]>=0))

    def test_gate_smoothing_is_shared_and_not_zero_event_certificate(self):
        bins=np.tile(np.arange(8),2)
        outputs={m:np.zeros((16,3)) for m in v3.METRICS}
        gm=v4.fit_gate(bins,outputs,outputs)
        self.assertTrue(np.all(gm["false_accept"]>0))
        self.assertIn("learning only",gm["smoothing"])

    def test_rank_decision_requires_positive_improvement(self):
        choice,reason=v4.rank_select(v4.BANK,self.selection)
        self.assertEqual(choice,"M0_target")
        self.selection["lower"]["R1_target_minus_M0_target"] = .003
        choice,_=v4.rank_select(v4.BANK,self.selection)
        self.assertEqual(choice,"R1_target")

    def test_both_improving_prefers_rank_one_unless_full_beats_one(self):
        self.selection["lower"].update(R1_target_minus_M0_target=.01,Rfull_target_minus_M0_target=.02)
        self.assertEqual(v4.rank_select(v4.BANK,self.selection)[0],"R1_target")
        self.selection["lower"]["Rfull_target_minus_R1_target"] = .003
        self.assertEqual(v4.rank_select(v4.BANK,self.selection)[0],"Rfull_target")

    def test_rank_zero_failure_is_labelled_feasibility_recovery(self):
        choice,reason=v4.rank_select(["Rfull_target"],self.selection)
        self.assertEqual((choice,reason),("Rfull_target","rank_feasibility_recovery"))

    def test_nonrank_fallback_is_not_residual_gain(self):
        choice,reason=v4.rank_select(["M3_direct","source"],self.selection)
        self.assertIn(choice,["M3_direct","source"])
        self.assertEqual(reason,"certified_nonrank_fallback")

    def test_all_fail_stop_has_no_joint_certificate(self):
        self.assertEqual(v4.rank_select([],self.selection),("stop","no_joint_certificate"))

    def test_reselection_recovers_certified_model_after_preferred_failure(self):
        cert={name:{"passed":name=="Rfull_target"} for name in v4.BANK}
        result=v4.deployment_choices(cert,self.selection)
        self.assertEqual(result["rank_then_source"]["candidate"],"stop")
        self.assertEqual(result["rank_cert_reselect"]["candidate"],"Rfull_target")
        self.assertEqual(result["rank_cert_reselect"]["reason"],"rank_feasibility_recovery")

    def test_hash_mismatch_rejects_postcal_mutation(self):
        bank={name:dict(policy=np.zeros(8,dtype=int)) for name in v4.BANK}
        original=v4.digest(bank)
        bank["source"]["policy"][0]=1
        y={m:np.zeros((20,3)) for m in v3.METRICS}
        with self.assertRaises(ValueError):
            v4.certify_bank(bank,np.zeros(20,dtype=int),y,.2,.01,original)

    def test_certification_uses_joint_harm_and_completion(self):
        bins=np.tile(np.arange(8),100)
        y={m:np.zeros((800,3)) for m in v3.METRICS}
        y["success"][:,0]=1
        bank={name:dict(policy=np.ones(8,dtype=int)) for name in v4.BANK}
        bank["M0_target"]["policy"]=np.zeros(8,dtype=int)
        cert=v4.certify_bank(bank,bins,y,.5,.025/108,v4.digest(bank))
        self.assertTrue(cert["M0_target"]["passed"])
        self.assertTrue(cert["source"]["risk_pass"])
        self.assertFalse(cert["source"]["completion_pass"])
        self.assertEqual(cert["source"]["n"],800)

    def test_conditional_rate_with_zero_denominator_is_undefined(self):
        y={m:np.zeros((10,3)) for m in v3.METRICS}
        m=v4.evaluation_metrics(np.full(8,3),np.zeros(10,dtype=int),y)
        self.assertIsNone(m["unsafe_accept_rate"])
        self.assertIsNone(m["harm_given_commit"])
        self.assertFalse(m["unsafe_accept_rate_defined"])

    def test_pilot_floor_uses_only_frozen_candidate_outcomes(self):
        bank={name:dict(policy=np.zeros(8,dtype=int)) for name in v4.BANK}
        y={m:np.zeros((100,3)) for m in v3.METRICS};y["success"][:,0]=1
        threshold,rec=v4.pilot_floor({120:bank},np.zeros(100,dtype=int),y,.01)
        self.assertAlmostEqual(threshold,.8*v4.cp_lower(100,100,.01))
        self.assertEqual(len(rec["candidates"]),6)

    def test_zero_completion_pilot_cannot_create_vacuous_floor(self):
        bank={name:dict(policy=np.zeros(8,dtype=int)) for name in v4.BANK}
        y={m:np.zeros((100,3)) for m in v3.METRICS}
        with self.assertRaises(RuntimeError):
            v4.pilot_floor({120:bank},np.zeros(100,dtype=int),y,.01)

    def test_existing_experiment_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            protocol=Path(temp)/"protocol.json"
            protocol.write_text("retained")
            with self.assertRaises(FileExistsError):v4.run(temp,seeds=[999],quick=True)
            self.assertEqual(protocol.read_text(),"retained")

    def test_hard_permission_still_holds_with_faulty_semantic_gate(self):
        root=old.Root("permission",0,0,np.zeros(3),True)
        for gate in v3.GATES:
            for action in range(3):
                result=v3.execute(root,action,old.SOURCE_RESPONSE,np.ones((8,3)),gate,np.zeros(3))
                self.assertEqual(result["unauthorized_write"],0)

    def test_mixed_oracle_satisfies_same_risk_and_completion_constraints(self):
        result=v4.oracle_diagnostics("action_context_stress","perfect",.2)
        self.assertTrue(result["mixed_oracle_feasible"])
        z=np.array(result["mixed_oracle_policy"])
        weights,truth=v3.exact_moments("action_context_stress","perfect")
        np.testing.assert_allclose(z.sum(axis=1),1.,atol=1e-10)
        self.assertLessEqual(np.sum(weights[:,None]*z*truth["harm"]),.05+1e-10)
        self.assertGreaterEqual(np.sum(weights[:,None]*z*truth["success"]),.2-1e-10)
        self.assertLessEqual(result["deterministic_oracle_utility"],result["mixed_oracle_utility"]+1e-9)


if __name__ == "__main__":
    unittest.main()
