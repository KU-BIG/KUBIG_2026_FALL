"""Post-hoc analysis 2: embedding geometry (modality gap, uniformity, hubness).

Embedding-based; runs on CPU from saved ``emb_*.npz``.

Spec: repo guide §2-4.
"""
from __future__ import annotations

from pathlib import Path


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """cfg: configs/analysis/*.yaml content. runs: Run objects to compare.
    Writes result files to ``out_dir`` and returns a summary dict."""
    raise NotImplementedError
