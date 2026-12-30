"""Opt-in tests exercise the actual team BayesDAG, never a substitute predictor."""
import copy
import os
from pathlib import Path
import tempfile
import shutil
import unittest
import numpy as np


@unittest.skipUnless(os.environ.get('ONE_B_TEST_TEAM') == '1', 'set ONE_B_TEST_TEAM=1 in team environment')
class TeamAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from one_b.team_one_a import TeamBackend
        cls.tmp = tempfile.TemporaryDirectory()
        cls.b = TeamBackend(seed=20261119, work_dir=Path(cls.tmp.name), epochs=1,
                            initial_dir=Path('1A_bayesdag_extension/results/main_seed20261119/initial'))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ranks_match_original_team_code_and_snapshot_is_isolated(self):
        b = self.b
        original = b.initial_state()
        baseline = b.fingerprint(original)
        cloned = copy.deepcopy(original)
        cloned.snapshot['noise'].fill_(999)
        self.assertEqual(b.fingerprint(original), baseline)
        for strength in (.2, .5, .8, 1.):
            reference = b.api.rank_candidates(original.model, original.snapshot, b.candidates, strength)
            scores = {r.target: r.score for r in b.rank(original, strength)}
            for row in reference.to_dict('records'):
                self.assertEqual(scores[row['target']], row['project_response_disagreement'])

    def test_saved_initial_rejects_intervention_or_evaluation_rows(self):
        from one_b.team_one_a import TeamBackend
        with tempfile.TemporaryDirectory() as tmp:
            initial = Path(tmp) / 'initial'
            initial.mkdir()
            source = Path('1A_bayesdag_extension/results/main_seed20261119/initial')
            for name in ('fit.json', 'training.csv', 'intervention_mask.csv', 'predictive_snapshot.pt'):
                shutil.copy2(source / name, initial / name)
            mask = np.loadtxt(initial / 'intervention_mask.csv', delimiter=',', skiprows=1)
            mask[0, 1] = 1
            np.savetxt(initial / 'intervention_mask.csv', mask, delimiter=',', header='A,B,C,D', comments='')
            with self.assertRaisesRegex(ValueError, 'observational'):
                TeamBackend(seed=20261119, work_dir=Path(tmp) / 'backend', initial_dir=initial)

    def test_evaluation_excludes_B_and_does_not_enter_ranking(self):
        b = self.b
        state = b.initial_state()
        rank = b.rank(state, .2)
        error = b.evaluate(state)
        b._truth[:, 1] += 1e6
        self.assertEqual(b.evaluate(state), error)
        b._truth[:, [0, 2, 3]] += 100
        self.assertEqual(b.rank(state, .2), rank)
        b._truth = None

    def test_actual_partial_samples_and_masked_retraining(self):
        from one_b.experiment import compare
        b = self.b
        state = b.initial_state()
        batch = b.acquire('A', .2, 32, 20261119)
        np.testing.assert_allclose(batch['x'][:, 0], .8 * batch['paired_control'][:, 0])
        self.assertEqual(batch['mask'][:, 0].sum(), 32)
        self.assertEqual(batch['mask'][:, 1:].sum(), 0)
        before = b.fingerprint(state)
        case = compare(b, 1., n=32, seed=20261119)
        self.assertTrue(case['same_choice'])
        self.assertEqual(case['error_full_minus_known'], 0.)
        self.assertEqual(b.fingerprint(state), before)
        self.assertEqual(len(b.update_records), 2)
        self.assertEqual([r['n_rows'] for r in b.update_records], [160, 160])
        self.assertEqual([r['likelihood_mode'] for r in b.update_records], ['masked', 'masked'])
        self.assertEqual(b.update_records[0]['state_fingerprint'], b.update_records[1]['state_fingerprint'])


if __name__ == '__main__':
    unittest.main()
