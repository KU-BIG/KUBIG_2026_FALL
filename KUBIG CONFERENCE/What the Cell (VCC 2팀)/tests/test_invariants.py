"""Regression checks for scientific controls, including deliberately broken adapters."""
import unittest
import numpy as np

from one_b.experiment import compare
from one_b.synthetic import SyntheticBackend
from test_experiment import RecordingBackend


class ControlsTests(unittest.TestCase):
    def test_rejects_noninteger_budget(self):
        for n in (1.5, True, float('nan')):
            with self.subTest(n=n), self.assertRaises(ValueError):
                compare(RecordingBackend(), .2, n=n)

    def test_rejects_same_target_nondeterministic_update(self):
        class Broken(RecordingBackend):
            def evaluate(self, state):
                return 10. if not state['history'] else float(len(self.updates))
        with self.assertRaisesRegex(RuntimeError, 'Same target'):
            compare(Broken(), 1.)

    def test_both_ranks_precede_any_evaluation(self):
        class Ordered(RecordingBackend):
            def __init__(self):
                super().__init__()
                self.events = []
            def rank(self, state, strength):
                self.events.append('rank')
                return super().rank(state, strength)
            def evaluate(self, state):
                self.events.append('evaluate')
                return super().evaluate(state)
        b = Ordered()
        compare(b, .2)
        self.assertEqual(b.events[:3], ['rank', 'rank', 'evaluate'])

    def test_same_target_keeps_initial_and_batches_isolated(self):
        class Mutating(RecordingBackend):
            def initial_state(self):
                self.initial = {'history': []}
                return self.initial
            def acquire(self, target, strength, n, seed):
                self.batch = {'target': target, 'values': [strength]}
                return self.batch
            def update(self, state, batch, seed):
                self.assert_clean = not state['history'] and batch['values'] == [1.]
                if not self.assert_clean:
                    raise AssertionError('branch contamination')
                batch['values'].append(999.)
                state['history'].append(batch['target'])
                return state
            def observed_delta(self, batch):
                return batch['values']
        b = Mutating()
        c = compare(b, 1.)
        self.assertEqual(b.initial, {'history': []})
        self.assertEqual(b.batch['values'], [1.])
        self.assertEqual(c['error_full_minus_known'], 0.)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.b = SyntheticBackend(seed=12, p=5, n_candidates=3, n_initial=48, members=3, mc=24)

    def test_directly_manipulated_output_is_excluded(self):
        state = self.b.initial_state()
        before = self.b.evaluate(state)
        for target, truth in self.b._truth.items():
            truth[self.b.names.index(target)] = 1e12
        self.assertEqual(before, self.b.evaluate(state))

    def test_evaluation_answers_do_not_change_ranks_or_training(self):
        first = compare(self.b, .2, seed=12)
        for truth in self.b._truth.values():
            truth += 100
        second = compare(self.b, .2, seed=12)
        self.assertEqual(first['ranks'], second['ranks'])
        self.assertEqual(first['initial_fingerprint'], second['initial_fingerprint'])
        for arm in first['branches']:
            for field in ('target', 'predicted_delta', 'observed_delta'):
                self.assertEqual(first['branches'][arm][field], second['branches'][arm][field])

    def test_twenty_percent_means_eighty_percent_remaining(self):
        target = self.b.candidates[0]
        batch = self.b.acquire(target, .2, 10, 3)
        j = self.b.names.index(target)
        np.testing.assert_allclose(batch['x'][:, j], .8 * batch['paired_control'][:, j])

    def test_partial_same_selection_has_identical_errors(self):
        self.b.candidates = self.b.candidates[:1]
        c = compare(self.b, .2, seed=12)
        self.assertTrue(c['same_choice'])
        self.assertEqual(c['error_full_minus_known'], 0.)


if __name__ == '__main__':
    unittest.main()
