"""Development-only nonlinear acyclic simulator and bootstrap DAG regressions.

This is neither BayesDAG nor GeneNetWeaver, and is not an implementation of
the paper's BALD/ECES/EBALD criteria. It exercises the 1B experimental contract.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import numpy as np

from .experiment import Candidate


@dataclass
class State:
    x: np.ndarray
    targets: np.ndarray
    coefficients: np.ndarray
    residual_sd: np.ndarray


class SyntheticBackend:
    def __init__(self, seed=42, p=12, n_initial=256, n_candidates=8, members=8, mc=256, ridge=1.0):
        if not 1 <= n_candidates < p or n_initial < 8 or members < 2 or mc < 2 or ridge <= 0:
            raise ValueError("Invalid simulator/ensemble configuration")
        self.seed, self.p, self.members, self.mc, self.ridge = seed, p, members, mc, ridge
        rng = np.random.default_rng(seed)
        self.names = [f"G{i:02d}" for i in range(p)]
        self.weights = np.triu(rng.uniform(-1.5, 1.5, (p, p)) * (rng.random((p, p)) < .3), 1)
        self.bias = rng.uniform(.5, 1.5, p)
        self.noise_sd = .15
        split = rng.permutation(p)
        self.candidates = [self.names[i] for i in split[:n_candidates]]
        self.evaluation_targets = [self.names[i] for i in split[n_candidates:]]
        self.orders = np.array([rng.permutation(p) for _ in range(members)])
        initial = self._simulate(rng.normal(size=(n_initial, p)))
        self.initial_control = initial.mean(axis=0)
        self.scale = np.maximum(initial.std(axis=0), .05)
        self.center = self.initial_control.copy()
        self._initial = self._fit(initial, np.full(n_initial, -1), seed)
        # Frozen common random draws; independent of acquired data and training.
        self.model_noise = np.random.default_rng(seed + 100_000).normal(size=(members, mc, p))
        truth_noise = np.random.default_rng(seed + 200_000).normal(size=(2048, p))
        control = self._simulate(truth_noise).mean(axis=0)
        self._truth = {name: self._simulate(truth_noise, self.names.index(name), 1.0).mean(axis=0) - control
                       for name in self.evaluation_targets}

    def _simulate(self, noise, target=-1, strength=0.0):
        x = np.zeros_like(noise)
        for node in range(self.p):
            x[:, node] = self.bias[node] + np.tanh(x @ self.weights[:, node]) + self.noise_sd * noise[:, node]
            if node == target:
                x[:, node] *= 1.0 - strength
        return x

    def _fit(self, x, targets, seed):
        rng = np.random.default_rng(seed + 300_000)
        coefficients = np.zeros((self.members, self.p, 1 + 2 * self.p))
        residual_sd = np.zeros((self.members, self.p))
        for member, order in enumerate(self.orders):
            draw = rng.integers(0, len(x), len(x))
            for pos, node in enumerate(order):
                # Intervention rows are excluded only for their manipulated equation.
                rows = draw[targets[draw] != node]
                if len(rows) < 2:
                    raise ValueError("Insufficient unmanipulated observations for node")
                parents = order[:pos]
                z = (x[rows][:, parents] - self.center[parents]) / self.scale[parents]
                features = np.column_stack((np.ones(len(rows)), z, np.tanh(z)))
                penalty = np.eye(features.shape[1]) * self.ridge
                penalty[0, 0] = 0
                beta = np.linalg.solve(features.T @ features + penalty, features.T @ x[rows, node])
                columns = np.r_[0, 1 + parents, 1 + self.p + parents]
                coefficients[member, node, columns] = beta
                residual_sd[member, node] = max(np.std(x[rows, node] - features @ beta), .01)
        return State(x.copy(), targets.copy(), coefficients, residual_sd)

    def initial_state(self):
        import copy
        return copy.deepcopy(self._initial)

    def fingerprint(self, state):
        h = hashlib.sha256()
        for a in (state.x, state.targets, state.coefficients, state.residual_sd):
            h.update(str(a.shape).encode())
            h.update(a.tobytes())
        return h.hexdigest()

    def _predict(self, state, target=-1, strength=0.0):
        means = []
        for member, order in enumerate(self.orders):
            x = np.zeros((self.mc, self.p))
            for pos, node in enumerate(order):
                parents = order[:pos]
                z = (x[:, parents] - self.center[parents]) / self.scale[parents]
                features = np.column_stack((np.ones(self.mc), z, np.tanh(z)))
                columns = np.r_[0, 1 + parents, 1 + self.p + parents]
                x[:, node] = features @ state.coefficients[member, node, columns] + state.residual_sd[member, node] * self.model_noise[member, :, node]
                if node == target:
                    x[:, node] *= 1.0 - strength
            means.append(x.mean(axis=0))
        return np.array(means)

    def rank(self, state, assumed_strength):
        control = self._predict(state)
        rows = []
        for name in self.candidates:
            node = self.names.index(name)
            delta = self._predict(state, node, assumed_strength) - control
            mask = np.arange(self.p) != node
            score = np.mean(np.var(delta[:, mask] / self.scale[mask], axis=0, ddof=1))
            rows.append(Candidate(name, float(score), delta.mean(axis=0).tolist()))
        return rows

    def acquire(self, target, actual_strength, n, seed):
        if target not in self.candidates:
            raise ValueError("Cannot acquire held-out evaluation targets")
        node = self.names.index(target)
        # Same noise realization across alternative targets within a comparison.
        noise = np.random.default_rng(seed + 400_000).normal(size=(n, self.p))
        x = self._simulate(noise, node, actual_strength)
        return {"x": x, "targets": np.full(n, node),
                "paired_control": self._simulate(noise)}

    def update(self, state, batch, seed):
        return self._fit(np.vstack((state.x, batch["x"])), np.r_[state.targets, batch["targets"]], seed)

    def observed_delta(self, batch):
        # Paired simulated control removes MC noise from the illustrative response.
        return (batch["x"] - batch["paired_control"]).mean(axis=0).tolist()

    def evaluate(self, state):
        control = self._predict(state)
        errors = []
        for name, truth in self._truth.items():
            node = self.names.index(name)
            prediction = (self._predict(state, node, 1.0) - control).mean(axis=0)
            mask = np.arange(self.p) != node
            errors.append(np.mean(((prediction[mask] - truth[mask]) / self.scale[mask]) ** 2))
        return float(np.mean(errors))

    def save_snapshot(self, path):
        s = self._initial
        np.savez_compressed(path, x=s.x, targets=s.targets, coefficients=s.coefficients,
                            residual_sd=s.residual_sd, orders=self.orders, center=self.center,
                            scale=self.scale, weights=self.weights, bias=self.bias,
                            candidates=np.array(self.candidates), evaluation_targets=np.array(self.evaluation_targets))
