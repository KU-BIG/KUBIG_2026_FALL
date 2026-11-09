"""Shared statistics: landmark-level bootstrap, paired comparisons, group aggregation.

Analyses use these functions instead of re-implementing statistics.

Spec: repo guide §2-4; protocol A3.
"""
from __future__ import annotations

from typing import Any


def landmark_bootstrap(values: Any, landmark_ids: Any, n_boot: int, seed: int) -> dict[str, float]:
    """Bootstrap 95% interval resampling whole landmarks (official ``query_id`` = landmark id).

    Spec: protocol A3 (auxiliary interval).
    """
    raise NotImplementedError


def paired_delta(a_by_seed: dict[int, float], b_by_seed: dict[int, float], sigma_e0: float) -> dict[str, Any]:
    """Seed-wise paired deltas, mean, sigma and the exploratory decision rule.

    Rule: all deltas share a sign AND |mean| > max(sigma, 1.0pp),
    sigma = max(E0 3-seed sample std, delta sample std), ddof=1.

    Spec: protocol A3.
    """
    raise NotImplementedError


def group_aggregate(df: Any, by: list[str], metric: str) -> Any:
    """Aggregate a per-query metric by group columns (e.g. category)."""
    raise NotImplementedError
