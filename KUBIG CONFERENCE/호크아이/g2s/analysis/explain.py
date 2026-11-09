"""Post-hoc analysis 3: retrieval-conditioned patch explanations.

Sets ``model.trunk.allow_input_grad = True`` to get input gradients; uses
``run.load_model()`` and the val Dataset.

Spec: repo guide §2-4; exp2 design §7-2 (allow_input_grad).
"""
from __future__ import annotations

from pathlib import Path


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """cfg: configs/analysis/*.yaml content. runs: Run objects to compare.
    Writes result files to ``out_dir`` and returns a summary dict."""
    raise NotImplementedError
