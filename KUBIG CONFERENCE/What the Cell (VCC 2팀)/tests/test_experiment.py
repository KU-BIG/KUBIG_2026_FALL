import unittest
import numpy as np

from one_b.experiment import Candidate, compare
from one_b.synthetic import SyntheticBackend


class RecordingBackend:
    candidates = ["A", "B"]
    evaluation_targets = ["C"]

    def __init__(self):
        self.acquisitions, self.updates = [], []

    def initial_state(self):
        return {"history": []}

    def fingerprint(self, state):
        return repr(state)

    def rank(self, state, assumed_strength):
        return [Candidate("A", assumed_strength, [assumed_strength]),
                Candidate("B", .5, [.5])]

    def acquire(self, target, actual_strength, n, seed):
        batch = (target, actual_strength, n, seed)
        self.acquisitions.append(batch)
        return batch

    def update(self, state, batch, seed):
        self.updates.append((list(state["history"]), batch, seed))
        state["history"].append(batch[0])
        return state

    def evaluate(self, state):
        return 10.0 if not state["history"] else {"A": 8., "B": 5.}[state["history"][0]]

    def observed_delta(self, batch):
        return [batch[1]]


class ProtocolTests(unittest.TestCase):
    def test_counterfactual_branches_use_same_start_actual_and_budget(self):
        b = RecordingBackend()
        c = compare(b, .2, n=32, seed=7)
        self.assertFalse(c["same_choice"])
        self.assertEqual([u[0] for u in b.updates], [[], []])
        self.assertEqual([a[1:] for a in b.acquisitions], [(.2, 32, 7), (.2, 32, 7)])
        self.assertEqual(c["error_full_minus_known"], 3.)
        self.assertEqual(c["branches"]["known_actual"]["improvement"], 5.)

    def test_same_target_reuses_identical_batch(self):
        b = RecordingBackend()
        c = compare(b, 1.0)
        self.assertTrue(c["same_choice"])
        self.assertEqual(len(b.acquisitions), 1)
        self.assertEqual(c["error_full_minus_known"], 0.)

    def test_rejects_target_leakage(self):
        b = RecordingBackend()
        b.evaluation_targets = ["A"]
        with self.assertRaises(ValueError):
            compare(b, .2)

    def test_rejects_invalid_strength(self):
        for r in (0, -.2, 1.2, float("nan")):
            with self.assertRaises(ValueError):
                compare(RecordingBackend(), r)

    def test_rejects_missing_rank_candidates(self):
        b = RecordingBackend()
        b.rank = lambda *args: [Candidate("A", 1., [1.])]
        with self.assertRaises(ValueError):
            compare(b, .2)


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.b = SyntheticBackend(seed=12, p=5, n_candidates=3, n_initial=48, members=3, mc=24)

    def test_full_inhibition_sets_target_to_zero(self):
        for target in self.b.candidates:
            batch = self.b.acquire(target, 1., 10, 3)
            np.testing.assert_array_equal(batch["x"][:, self.b.names.index(target)], np.zeros(10))

    def test_evaluation_targets_cannot_be_acquired(self):
        with self.assertRaises(ValueError):
            self.b.acquire(self.b.evaluation_targets[0], .2, 10, 3)

    def test_full_assumption_control_and_reproducibility(self):
        before = self.b.fingerprint(self.b.initial_state())
        first = compare(self.b, 1., seed=12)
        self.assertEqual(first, compare(self.b, 1., seed=12))
        self.assertEqual(first["error_full_minus_known"], 0.)
        self.assertEqual(before, self.b.fingerprint(self.b.initial_state()))


if __name__ == "__main__":
    unittest.main()
