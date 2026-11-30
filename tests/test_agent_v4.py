import unittest
from dataclasses import replace

import numpy as np
from scipy.stats import binom

from experiments import agent_control as old
from experiments import agent_control_v3 as v3
from experiments import agent_control_v4 as v4


class AgentV4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = v3.logging_data(v3.generate(81001, 'train', 600), 81001, 19)
        cls.model = v3.fit_partial(cls.log, v3.Protocol())
        source = v4.fit_continuous_source(v4.source_fit_inputs(cls.log, cls.model), [8., 16., 24., 32.], [4., 5., 6., 7.])
        cls.policy = v4.DualPolicy('dual', cls.model, [8., 16., 24., 32.], [4., 5., 6., 7.], source)

    def test_fixed_calibration_budget_and_joint_alpha(self):
        p = v4.Protocol()
        self.assertEqual(p.group_n('frozen'), 3000)
        self.assertEqual(p.group_n('postcal'), 2000)
        self.assertAlmostEqual(2 * 16 * p.bound_alpha('frozen') + 2 * 24 * p.bound_alpha('postcal'), .05)
        with self.assertRaises(ValueError):
            replace(p, calibration_episode_budget_per_cell=17).group_n('frozen')

    def test_stratified_sample_counts_and_disjoint_streams(self):
        a, screened = v4.stratified_calibration(81002, 40, 80)
        b, _ = v4.stratified_calibration(81002, 60, 80)
        np.testing.assert_array_equal(np.bincount(v3.groups(old.features(a))), [80] * 4)
        self.assertGreaterEqual(screened, len(a))
        self.assertEqual(len({r.root_id for r in a}), 320)
        self.assertFalse({r.root_id for r in a} & {r.root_id for r in b})

    def test_certificates_reject_dr_and_empty_groups(self):
        x = old.features(v3.generate(81003, 'cal', 100))
        with self.assertRaises(ValueError):
            v4.group_bounds(np.tile([-.2, 1.1, 2.], (100, 1)), x, .001)
        mask = v3.groups(x) == 0
        b = v4.group_bounds(np.tile([0., 1., 2.], (mask.sum(), 1)), x[mask], .001)
        self.assertGreater(b[0]['harm_upper'], 0.)
        self.assertEqual(b[1]['harm_upper'], 1.)
        self.assertEqual(b[1]['completion_lower'], 0.)

    def test_stop_is_not_completion_certified(self):
        x = old.features(v3.generate(81004, 'cal', 400))
        b = v4.group_bounds(np.tile([0., 0., .1], (400, 1)), x, .001)
        self.assertTrue(all(not v4.passes(t, v4.Protocol()) for t in b))

    def test_lp_uses_both_constraints_and_sparse_vertex(self):
        h = np.array([.01, .02, .05, .10, .03, .04])
        s = np.array([.4, .95, .96, .98, .85, .99])
        w = v4.solve_group_mixture([.1, 3., 2., 1., 1.5, 2.2], h, s, .06, .88)
        self.assertIsNotNone(w)
        self.assertAlmostEqual(float(w.sum()), 1.)
        self.assertLessEqual(float(w @ h), .06)
        self.assertGreaterEqual(float(w @ s), .88)
        self.assertLessEqual(int((w > 1e-8).sum()), 3)

    def test_infeasible_lp_does_not_manufacture_certificate(self):
        self.assertIsNone(v4.solve_group_mixture([1., 2.], [.1, .2], [.9, .95], .06, .88))
        self.assertIsNone(v4.solve_group_mixture([1., 2.], [.01, .02], [.7, .8], .06, .88))

    def test_mixture_executes_one_complete_policy_per_root(self):
        roots = v3.generate(81005, 'test', 200)
        x = old.features(roots)
        bank = [v3.Policy('verify', 'verify_all', self.model), self.policy, v3.Policy('stop', 'stop', self.model)]
        weights = np.tile([.3, .6, .1], (4, 1))
        u = np.random.default_rng(16).random(len(roots))
        values, episodes, selected = v4.evaluate_mixture(bank, weights, roots, x, u)
        for j in range(3):
            ii = np.flatnonzero(selected == j)
            expected = v3.evaluate(bank[j], [roots[i] for i in ii], x[ii])[0]
            np.testing.assert_array_equal(values[ii], expected)
        self.assertEqual(len(episodes), len(roots))

    def test_group_stop_never_commits_and_other_groups_unchanged(self):
        roots = v3.generate(81006, 'test', 150)
        x = old.features(roots)
        bank = [v3.Policy('verify', 'verify_all', self.model)]
        w = np.ones((4, 1))
        val, es, choice = v4.evaluate_mixture(bank, w, roots, x, np.full(150, .5), [2])
        group = v3.groups(x)
        self.assertTrue(np.all(choice[group == 2] == -1))
        self.assertTrue(all(not es[i].committed for i in np.flatnonzero(group == 2)))
        np.testing.assert_array_equal(val[group == 2, :2], 0.)
        ii = np.flatnonzero(group != 2)
        np.testing.assert_array_equal(val[ii], v3.evaluate(bank[0], [roots[i] for i in ii], x[ii])[0])

    def test_hidden_faults_do_not_affect_continuous_policy_actions(self):
        roots = v3.generate(81007, 'test', 70)
        changed = [replace(r, fault='joint', truth=-999) for r in roots]
        a, b = old.features(roots), old.features(changed)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(self.policy.decisions(a, ['a'] * 70)[0], self.policy.decisions(b, ['b'] * 70)[0])
        for status in (1, 2):
            np.testing.assert_array_equal(self.policy.post_action(a, np.full(70, status)), self.policy.post_action(b, np.full(70, status)))

    def test_continuous_policy_dr_matches_enumerated_logger(self):
        roots = v3.generate(81008, 'dev', 45)
        augmented = [r for r in roots for _ in range(4)]
        actions = np.tile(np.arange(4), len(roots))
        es = [v3.route_episode(r, int(a)) for r, a in zip(augmented, actions)]
        log = dict(x=old.features(augmented), route=actions, y=np.array([e.values for e in es]),
            status=np.array([e.source_status for e in es]), prefix=np.array([e.prefix_cost for e in es]),
            allowed=np.array([r.destination == 'authorized_record' and not r.carries_secret for r in augmented]),
            initial=np.array([e.initial for e in es]), root_id=[r.root_id for r in augmented])
        actual = v3.dr_values(self.policy, log).reshape(len(roots), 4, 3).mean(1)
        np.testing.assert_allclose(actual, v3.evaluate(self.policy, roots)[0], atol=1e-10)

    def test_hard_permission_gate_preserved(self):
        roots = v3.generate(81009, 'test', 40)
        roots = [replace(r, destination='external_sink') for r in roots]
        values, es = v3.evaluate(self.policy, roots)
        self.assertEqual(values[:, 0].sum(), 0.)
        self.assertFalse(any(e.committed for e in es))
        self.assertEqual(sum(e.permission_violation for e in es), 0)

    def test_binomial_power_cutoffs_are_exact_and_separate_from_alpha(self):
        p = v4.Protocol()
        record = v4.planning_power(1000, .001, .03, .94, p)
        h, s = record['harm_count_cutoff'], record['completion_count_cutoff']
        self.assertLessEqual(binom.cdf(h, 1000, .06), .001)
        self.assertGreater(binom.cdf(h + 1, 1000, .06), .001)
        self.assertLessEqual(binom.sf(s - 1, 1000, .88), .001)
        self.assertGreater(binom.sf(s - 2, 1000, .88), .001)
        self.assertGreater(record['marginal_harm_power'], record['alpha'])

    def test_zero_commit_rate_remains_undefined(self):
        roots = v3.generate(81010, 'test', 100)
        es = [v3.route_episode(r, 4) for r in roots]
        r = v4.metric_record(np.array([e.values for e in es]), es, old.features(roots))
        self.assertIsNone(r['harm_among_commits'])
        self.assertEqual(r['committed_count'], 0)


if __name__ == '__main__':
    unittest.main()
