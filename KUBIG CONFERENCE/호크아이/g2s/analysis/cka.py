"""Post-hoc analysis 2: layer-wise debiased linear CKA (analysis A4).

Uses unbiased HSIC so that random feature pairs give ~0 at n=1024, d=768.
Needs per-block CLS states, so it uses ``run.load_model()`` and the val Dataset.

Spec: exp2 design §12 A4; repo guide §2-4.
"""
from __future__ import annotations

from pathlib import Path

import torch


def cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Debiased linear CKA. X: [n, d1], Y: [n, d2], rows in the same order. Spec: exp2 design §12 A4."""
    raise NotImplementedError


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """cfg: configs/analysis/*.yaml content. runs: Run objects to compare.
    Writes result files to ``out_dir`` and returns a summary dict."""
    raise NotImplementedError
