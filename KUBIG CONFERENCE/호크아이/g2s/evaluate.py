"""Val evaluation, official test evaluation adapter, embedding/rank saving.

Official metrics (``mmlandmarks.metrics.evaluate_retrieval``) are used as-is (H2).
Auxiliary metrics are separate functions.

Spec: exp2 design §11.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


def evaluate_val(model: nn.Module, loader: Any, device: torch.device) -> dict[str, float]:
    """Val loss, ``val_r1``, ``val_mrr`` on the val manifest (1,024 G -> 1,024 S, one positive each).

    Embeddings = L2-normalized head outputs under bf16 autocast (autocast follows ``device.type``).
    The same function computes ``trainprobe_*`` on the train-probe manifest.

    Spec: exp2 design §11-1; protocol T11.
    """
    raise NotImplementedError


class OfficialEvalAdapter(nn.Module):
    """Wrap ``G2SModel`` for the official ``extract_features``.

    The official code calls ``model(img, None, None, None)`` and reads ``out[0]`` or
    ``out[1]``; ``forward(ground, satellite, text, gps)`` returns ``(g, s, None, None)``.
    autocast는 device.type에 맞춘다 (AGENTS 4-2): bf16 autocast on the input's
    ``device.type`` inside forward, overriding the official fp16 autocast. Do not hard-code "cuda".

    Spec: exp2 design §11-2.
    """

    def __init__(self, model: nn.Module) -> None:
        raise NotImplementedError

    def forward(
        self,
        ground: torch.Tensor | None = None,
        satellite: torch.Tensor | None = None,
        text: Any = None,
        gps: Any = None,
    ) -> tuple[Any, Any, None, None]:
        raise NotImplementedError


def evaluate_test(run_dir: str | Path, cfg: Any, device: torch.device) -> dict[str, float]:
    """Official G2S test (query 18,688 -> gallery 100,539, topk 1000) for a run in ``test_targets.yaml``.

    Refuses runs not listed in ``configs/test_targets.yaml`` (protocol A4, H8).
    Writes ``test/metrics_official.json``, ``retrieval_official.csv``, ``ranks.csv``,
    ``emb_query_ground.npz``, ``emb_gallery_satellite.npz`` (repo guide §2).

    Spec: exp2 design §11-2.
    """
    raise NotImplementedError


def full_gallery_recall(rank_full: Any, ks: tuple[int, ...] = (1, 10)) -> dict[str, float]:
    """Auxiliary ``full_R@k = mean(rank_full <= k)`` using distractor-inclusive ranks
    (official ``rank_of_first_correct``). Does not replace official metrics.

    Spec: exp2 design §11-3; protocol A1, A2.
    """
    raise NotImplementedError
