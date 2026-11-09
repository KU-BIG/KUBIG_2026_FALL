"""Save trainable parameters + metadata, and reload with strict key checks.

Never use the official evaluation script's ``strict=False`` load path (protocol A5).

Spec: exp2 design §9; 04_repo_and_collaboration §2-5.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch.nn as nn


def save_checkpoint(path: str | Path, model: nn.Module, cfg: Any, epoch: int, extra: dict[str, Any]) -> None:
    """Save ``{"meta": ..., "state": trainable params on CPU}``.

    meta: tower, g_depth, s_depth, backbone, backbone_revision, train_projection,
    temperature, output_dim, trainable_shapes, transformers/torch versions,
    git_commit, manifest_sha256, seed, config (``dict(cfg)``), epoch,
    trainable_keys, plus ``extra``.

    Spec: exp2 design §9.
    """
    raise NotImplementedError


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the model from ``meta["config"]`` and load trainable params.

    Raises ``RuntimeError`` if the trainable key set differs from the checkpoint
    (e.g. a shared checkpoint loaded with a separate config). Missing keys may only
    be frozen params and buffers.

    Spec: exp2 design §9.
    """
    raise NotImplementedError
