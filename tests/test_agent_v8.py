import unittest
import numpy as np
from experiments import agent_control as old
from experiments import agent_control_v8 as v8


class TestAgentV8(unittest.TestCase):
    def make_root(self, fault='none', observed=(0.2, 0.1, 0.05), rid='r'):
        return old.Root(rid, observed, fault, 1, 'authorized_record', False, np.zeros((4, 8)))

    def test_logging_one_program_and_positive_propensity(self):
        roots = [self.make_root(rid=f'r{i}') for i in range(400)]
        log = v8.logged_data(roots, 1201, 1)
        self.assertEqual(len(log['program']), len(roots))
        self.assertTrue(np.all(log['propensity'] > 0))
        self.assertEqual(log['y'].shape, (len(roots), 3))
        self.assertTrue(set(np.unique(log['program'])).issubset(set(v8.PROGRAMS)))

    def test_freshness_signal_does_not_read_hidden_fault(self):
        obs = (0.3, 0.4, -0.1)
        vals = [v8._freshness_signal(self.make_root(fault=f, observed=obs, rid=f)) for f in old.FAULTS]
        self.assertEqual(len(set(vals)), 1)

    def test_conditional_program_contract(self):
        root = self.make_root(fault='state', observed=(0.2, 0.5, 0.5), rid='state')
        ep = v8.execute_conditional(root)
        self.assertEqual(ep.values.shape, (3,))
        self.assertTrue(0 <= ep.values[0] <= 1)
        self.assertTrue(0 <= ep.values[1] <= 1)
        self.assertGreaterEqual(ep.values[2], 0)

    def test_stop_is_zero_harm_zero_completion(self):
        root = self.make_root(rid='stop')
        ep = v8.run_program(root, 7)
        self.assertEqual(float(ep.values[0]), 0.0)
        self.assertEqual(float(ep.values[1]), 0.0)


if __name__ == '__main__':
    unittest.main()
