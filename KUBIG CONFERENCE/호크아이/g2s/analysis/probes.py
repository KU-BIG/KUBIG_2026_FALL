"""Training-time probes passed to ``g2s.train.train`` as step callbacks.

Probes only read values; they must not change ``.grad``, parameters or RNG,
and must not run extra forward passes (AGENTS 4-4, exp2 test T15).

Spec: exp2 design §10-3 (analysis A2).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class GradConflictProbe:
    """Per-block cosine between Ground-path and Satellite-path gradients of a shared branch.

    Active only when ``tower == "shared"``, ``g_depth > 0`` and ``step % every == 0``
    (``every = grad_probe_every``; 0 disables). G-path gradient via ``torch.autograd.grad``
    before backward; S-path = full gradient - G-path after backward (before clipping).
    Writes ``probe_gradconflict.csv`` rows: step, block, cos, norm_g, norm_s.

    Spec: exp2 design §10-3.
    """

    def __init__(self, every: int, out_path: str | Path) -> None:
        raise NotImplementedError

    def before_backward(self, ctx: Any) -> None:
        raise NotImplementedError

    def after_backward(self, ctx: Any) -> None:
        raise NotImplementedError
