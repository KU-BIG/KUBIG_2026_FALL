"""Backend-independent 1B comparison. Evaluation never informs selection."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from numbers import Integral
from typing import Any, Protocol


@dataclass(frozen=True)
class Candidate:
    target: str
    score: float
    predicted_delta: list[float]


class Backend(Protocol):
    """1A adapter contract; see docs/HANDOFF_1A.md for isolation requirements."""

    candidates: list[str]
    evaluation_targets: list[str]

    def initial_state(self) -> Any: ...
    def fingerprint(self, state: Any) -> str: ...
    def rank(self, state: Any, assumed_strength: float) -> list[Candidate]: ...
    def acquire(self, target: str, actual_strength: float, n: int, seed: int) -> Any: ...
    def update(self, state: Any, batch: Any, seed: int) -> Any: ...
    def evaluate(self, state: Any) -> float: ...
    def observed_delta(self, batch: Any) -> list[float]: ...


def _rank(backend: Backend, state: Any, strength: float) -> list[Candidate]:
    rows = backend.rank(state, strength)
    if len(rows) != len(backend.candidates) or {r.target for r in rows} != set(backend.candidates):
        raise ValueError("Rank must return exactly one row per candidate")
    if any(not math.isfinite(r.score) or not all(math.isfinite(v) for v in r.predicted_delta) for r in rows):
        raise ValueError("Non-finite candidate score or prediction")
    # Stable, prespecified tie rule. No evaluation labels are used here.
    return sorted(rows, key=lambda r: (-r.score, r.target))


def compare(backend: Backend, actual_strength: float, n: int = 32, seed: int = 0) -> dict:
    if not 0 < actual_strength <= 1 or isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("Strength must be in (0, 1]; n must be a positive integer")
    if not backend.candidates or len(set(backend.candidates)) != len(backend.candidates):
        raise ValueError("Candidate IDs must be nonempty and unique")
    if not backend.evaluation_targets or set(backend.candidates) & set(backend.evaluation_targets):
        raise ValueError("Evaluation targets must be nonempty and disjoint from candidates")
    initial = backend.initial_state()
    fingerprint = backend.fingerprint(initial)
    ranks = {"assumed_full": _rank(backend, copy.deepcopy(initial), 1.0),
             "known_actual": _rank(backend, copy.deepcopy(initial), actual_strength)}
    if actual_strength == 1.0 and ranks["assumed_full"] != ranks["known_actual"]:
        raise RuntimeError("Full inhibition control must have identical rankings")
    # Freeze both choices before evaluation or acquisition.
    selected = {arm: rows[0] for arm, rows in ranks.items()}
    before = float(backend.evaluate(copy.deepcopy(initial)))
    if not math.isfinite(before):
        raise ValueError("Non-finite baseline evaluation")
    branches = {}
    batches = {}
    # A repeated target gets the identical acquired dataset, not a second draw.
    for arm, choice in selected.items():
        if choice.target not in batches:
            batches[choice.target] = backend.acquire(choice.target, actual_strength, n, seed)
        state = backend.update(copy.deepcopy(initial), copy.deepcopy(batches[choice.target]), seed)
        after = float(backend.evaluate(state))
        if not math.isfinite(after):
            raise ValueError("Non-finite post-update evaluation")
        branches[arm] = {"target": choice.target, "assumed_strength": 1.0 if arm == "assumed_full" else actual_strength,
                         "actual_strength": actual_strength, "score": choice.score,
                         "predicted_delta": choice.predicted_delta,
                         "observed_delta": backend.observed_delta(batches[choice.target]),
                         "error_before": before, "error_after": after,
                         "improvement": before - after}
    if backend.fingerprint(initial) != fingerprint:
        raise RuntimeError("Initial state was mutated during comparison")
    if selected["assumed_full"].target == selected["known_actual"].target:
        if branches["assumed_full"]["error_after"] != branches["known_actual"]["error_after"]:
            raise RuntimeError("Same target must have identical post-update errors; check backend randomness")
    rank_rows = [{"arm": arm, "rank": i + 1, "target": r.target, "score": r.score,
                  "predicted_delta": r.predicted_delta}
                 for arm, rows in ranks.items() for i, r in enumerate(rows)]
    return {"actual_strength": actual_strength, "n_new": n, "seed": seed,
            "initial_fingerprint": fingerprint, "same_choice": selected["assumed_full"].target == selected["known_actual"].target,
            "ranks": rank_rows, "branches": branches,
            # Positive means knowing the actual strength improved prediction more.
            "error_full_minus_known": branches["assumed_full"]["error_after"] - branches["known_actual"]["error_after"]}
