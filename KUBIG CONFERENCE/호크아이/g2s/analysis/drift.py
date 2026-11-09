"""Parameter drift relative to pretrained CLIP (analysis A1).

Per trained block (and ``out`` = post_layernorm): relative drift ||θ-θ0||/||θ0||,
G-S distance and update-direction cosine (separate only). Uses ``ckpt_last.pt``.

Spec: exp2 design §12 A1.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


def block_drift(run: Any) -> Any:
    """Return a DataFrame (run, block, metric, value) for one run."""
    raise NotImplementedError


def run(cfg: dict, runs: list, out_dir: Path) -> dict:
    """Write ``drift.csv`` and figures to ``out_dir``; return a summary dict."""
    raise NotImplementedError
