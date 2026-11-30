import unittest
import numpy as np
from experiments import box_correction as v1
from experiments.box_correction_v2 import (endpoint_infeasible,generate_images,
    build_teacher_cache,evaluate_target_loss,predict_allocations,select_candidate,
    unique_candidate_count,LAMBDA_GRID)


class BoxRevisionInvariants(unittest.TestCase):
    def test_injection_is_not_infeasibility(self):
        outer=np.array([[[0.,0.,1.,1.]],[[0.,0.,1.,1.]]])
        gt=np.array([[[-.025,-.025,1.025,1.025]],[[-.1,-.1,1.1,1.1]]])
        np.testing.assert_array_equal(endpoint_infeasible(outer,gt),[False,True])
        data=generate_images(2000,13003,"independent_label_test")
        self.assertNotIn("unreachable",data)
        np.testing.assert_array_equal(data["endpoint_infeasible"],endpoint_infeasible(data["outer"],data["gt"]))

    def test_checked_target_dominates_available_mean_and_bank(self):
        data=generate_images(80,490,"teacher_invariant")
        cache=build_teacher_cache(data,.6)
        actual=evaluate_target_loss(data,.6,cache["checked"])
        mean=evaluate_target_loss(data,.6,cache["mean"])
        self.assertTrue(np.all(actual<=mean+1e-10))
        self.assertTrue(np.all(actual<=cache["losses"].min(axis=1)+1e-10))
        self.assertEqual(cache["diagnostics"]["geometry_queries_per_image"],26)

    def test_enriched_targets_preserve_budget_and_bounds(self):
        data=generate_images(80,491,"teacher_budget")
        cache=build_teacher_cache(data,.625)
        self.assertEqual(cache["enriched_bank"].shape,(80,26,3))
        self.assertTrue(np.all(cache["enriched_good"].any(axis=1)))
        self.assertLess(np.max(np.abs(np.sum(data["c"][:,None]*cache["enriched_bank"],axis=-1))),1e-10)
        self.assertLessEqual(np.max(np.abs(cache["enriched_bank"])),.45+1e-12)

    def test_head_inference_needs_no_ground_truth(self):
        data=generate_images(10,492,"inference")
        theta=np.array([.2,-.1,.03,.4,-.2])
        expected=predict_allocations(data["x"],data["c"],theta)
        data["gt"]*=200
        data["endpoint_infeasible"][:]=True
        np.testing.assert_array_equal(expected,predict_allocations(data["x"],data["c"],theta))

    def test_finite_family_count_and_selection(self):
        self.assertEqual(unique_candidate_count(),1+(len(LAMBDA_GRID)-1)*5)
        candidates=[dict(lambda_value=0.,certified=True,development_excess_area=1.),
                    dict(lambda_value=.6,certified=True,development_excess_area=.2),
                    dict(lambda_value=.625,certified=False,development_excess_area=.1)]
        self.assertEqual(select_candidate(candidates)["lambda_value"],.6)
        self.assertEqual(select_candidate(candidates,(0.,))["lambda_value"],0.)
        candidates[0]["certified"]=False;candidates[1]["certified"]=False
        result=select_candidate(candidates)
        self.assertFalse(result["certified"])
        self.assertEqual(result["deployment_status"],"uncertified_diagnostic_only")


if __name__=="__main__":
    unittest.main()
