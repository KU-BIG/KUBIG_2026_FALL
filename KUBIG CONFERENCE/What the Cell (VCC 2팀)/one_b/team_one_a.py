"""Adapter to the team's existing BayesDAG project extension (7bd139f).

No model, SCM, or acquisition implementation is substituted. This is a small
team-model diagnostic, not a reproduction of BALD/ECES/EBALD or a GNW result.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np

from .experiment import Candidate


@dataclass
class TeamState:
    model: object
    snapshot: dict
    x: np.ndarray
    mask: np.ndarray


class TeamBackend:
    candidates = ['A', 'C', 'D']
    evaluation_targets = ['B']

    def __init__(self, seed, work_dir, epochs=16, initial_dir=None):
        # On this Windows installation torch must initialize before setuptools.
        import torch
        self.torch = torch
        scripts = Path(__file__).resolve().parents[1] / '1A_bayesdag_extension/scripts'
        sys.path.insert(0, str(scripts))
        self.api = importlib.import_module('bayesdag_extension')
        self.seed, self.epochs = seed, epochs
        if not isinstance(epochs, int) or epochs < 1:
            raise ValueError('epochs must be a positive integer')
        self.work_dir = Path(work_dir)
        self.work_dir.mkdir(parents=True, exist_ok=True)
        if any(self.work_dir.iterdir()):
            raise ValueError('Team backend work_dir must be empty')
        self.laboratory = self.api.load_scm()
        self._truth = None  # generated only after both recommendations are fixed
        self.update_records = []
        self.evaluation_calls = 0
        initial_hashes = {}
        if initial_dir is None:
            x = self.laboratory(n_cells=128, seed=seed).values
            mask = np.zeros_like(x)
            model = self.api.fit_model(x, mask, self.work_dir / 'initial', seed, epochs=epochs)
            snapshot = self.api.freeze_posterior(model, seed + 100)
            torch.save(snapshot, self.work_dir / 'initial/predictive_snapshot.pt')
        else:
            initial_dir = Path(initial_dir).resolve()
            info = json.loads((initial_dir / 'fit.json').read_text(encoding='utf-8'))
            if info['seed'] != seed:
                raise ValueError('seed must match the saved initial fit seed')
            x = np.loadtxt(initial_dir / 'training.csv', delimiter=',', skiprows=1)
            mask = np.loadtxt(initial_dir / 'intervention_mask.csv', delimiter=',', skiprows=1)
            if (x.shape != (128, 4) or mask.shape != x.shape or info['n_rows'] != 128
                    or not np.isfinite(x).all() or not np.isfinite(mask).all() or np.any(mask != 0)):
                raise ValueError('Saved initial must contain 128x4 finite observational rows with zero intervention masks')
            from inspect_initial import restore_predictor
            model, snapshot = restore_predictor(initial_dir)
            if (snapshot['weighted'].shape != (8, 4, 4) or snapshot['noise'].shape != (8, 128, 4)
                    or info['chains'] != 4):
                raise ValueError('Saved snapshot dimensions must match team 4-chain/8-graph/128-MC protocol')
            tensors = [snapshot['weighted'], snapshot['noise'], *snapshot['params'], *snapshot['buffers']]
            if not all(torch.isfinite(t).all() for t in tensors):
                raise ValueError('Saved snapshot must contain finite tensors')
            initial_hashes = {name: hashlib.sha256((initial_dir / name).read_bytes()).hexdigest()
                              for name in ('fit.json', 'training.csv', 'intervention_mask.csv', 'predictive_snapshot.pt')}
        self._initial = TeamState(model, snapshot, x.copy(), mask.copy())
        self.metadata = {
            'development_only': False, 'team_model_diagnostic': True,
            'model': '1A ConditionalInterventionBayesDAG (BayesDAGNonLinear subclass)',
            'score': 'project_response_disagreement; non-target posterior response variance, ddof=0',
            'paper_acquisition': False, 'gnw': False,
            'evaluation': 'Held-out B at alpha=.5/1; unstandardized non-target response RMSE',
            'genes': list(self.api.GENES), 'candidates': self.candidates,
            'evaluation_targets': self.evaluation_targets, 'evaluation_strengths': [.5, 1.],
            'n_initial': len(x), 'epochs': epochs, 'chains': model.num_particles,
            'graphs': int(snapshot['weighted'].shape[0]),
            'samples_per_graph': int(snapshot['noise'].shape[1]),
            'learning': 'Refit from scratch on initial+batch with masked target likelihood; no alpha label',
            'initial_dir': str(initial_dir) if initial_dir is not None else None,
            'initial_artifact_sha256': initial_hashes,
            'work_dir': str(self.work_dir), 'torch': torch.__version__,
        }
        (self.work_dir / 'backend.json').write_text(json.dumps(self.metadata, indent=2), encoding='utf-8')

    def initial_state(self):
        return copy.deepcopy(self._initial)

    def fingerprint(self, state):
        h = hashlib.sha256(self.api.model_digest(state.model).encode())
        values = [state.x, state.mask]
        for key in ('weighted', 'noise', 'params', 'buffers'):
            v = state.snapshot[key]
            values.extend(v if isinstance(v, (tuple, list)) else [v])
        for value in values:
            if isinstance(value, self.torch.Tensor):
                value = value.detach().cpu().numpy()
            h.update(str((value.shape, value.dtype)).encode())
            h.update(value.tobytes())
        return h.hexdigest()

    def rank(self, state, assumed_strength):
        table = self.api.rank_candidates(state.model, state.snapshot, self.candidates, assumed_strength)
        control = self.api.predict_samples(state.model, state.snapshot).mean((0, 1))
        rows = []
        for row in table.to_dict('records'):
            target = row['target']
            delta = self.api.predict_samples(state.model, state.snapshot, target, assumed_strength).mean((0, 1)) - control
            rows.append(Candidate(target, row['project_response_disagreement'], delta.tolist()))
        return rows

    def acquire(self, target, actual_strength, n, seed):
        if target not in self.candidates:
            raise ValueError('Cannot acquire held-out evaluation target')
        # Same exogenous draws across targets as well as across arms.
        x = self.laboratory(n_cells=n, seed=seed + 3000, target=target, alpha=actual_strength).values
        mask = np.zeros_like(x)
        mask[:, self.api.GENES.index(target)] = 1
        return {'x': x, 'mask': mask,
                'paired_control': self.laboratory(n_cells=n, seed=seed + 3000).values,
                'target': target, 'actual_strength': actual_strength}

    def update(self, state, batch, seed):
        x = np.concatenate([state.x, batch['x']])
        mask = np.concatenate([state.mask, batch['mask']])
        out = self.work_dir / f'update_{len(self.update_records):03d}'
        model = self.api.fit_model(x, mask, out, seed, epochs=self.epochs,
                                   likelihood_mode='masked')
        snapshot = self.api.freeze_posterior(model, seed + 101)
        updated = TeamState(model, snapshot, x, mask)
        self.torch.save(snapshot, out / 'predictive_snapshot.pt')
        self.api.pd.DataFrame(batch['x'], columns=self.api.GENES).to_csv(out / 'added_data.csv', index=False)
        record = {'n_rows': len(x), 'n_new': len(batch['x']), 'target': batch['target'],
                  'actual_strength': batch['actual_strength'], 'seed': seed,
                  'likelihood_mode': 'masked', 'state_fingerprint': self.fingerprint(updated)}
        self.update_records.append(record)
        (out / 'one_b_update.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        return updated

    def observed_delta(self, batch):
        return (batch['x'] - batch['paired_control']).mean(0).tolist()

    def evaluate(self, state):
        if self._truth is None:
            control = self.laboratory(n_cells=4096, seed=self.seed + 9000).values.mean(0)
            self._truth = np.array([
                self.laboratory(n_cells=4096, seed=self.seed + 9000, target='B', alpha=a).values.mean(0) - control
                for a in (.5, 1.)])
        control = self.api.predict_samples(state.model, state.snapshot).mean((0, 1))
        predictions = np.array([
            self.api.predict_samples(state.model, state.snapshot, 'B', a).mean((0, 1)) - control
            for a in (.5, 1.)])
        # Identical evaluation definition to run_extension.evaluation.
        error = float(np.sqrt(np.mean((predictions[:, [0, 2, 3]] - self._truth[:, [0, 2, 3]]) ** 2)))
        rows = [{'evaluation_target': 'B', 'alpha': a, 'gene': gene,
                 'predicted_change': float(predictions[i, j]), 'true_change': float(self._truth[i, j]),
                 'included_in_rmse': j != 1}
                for i, a in enumerate((.5, 1.)) for j, gene in enumerate(self.api.GENES)]
        self.api.pd.DataFrame(rows).to_csv(self.work_dir / f'evaluation_{self.evaluation_calls:03d}.csv', index=False)
        self.evaluation_calls += 1
        return error


def make_backend(seed, work_dir, **kwargs):
    return TeamBackend(seed=seed, work_dir=work_dir, **kwargs)
