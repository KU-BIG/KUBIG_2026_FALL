"""Data contract between data preparation and the training/eval core.

This module docstring is the in-repo copy of the data contract. Function names
and return formats are called as-is by ``train.py`` and ``evaluate.py``; change
them only after agreeing with the training-core owner.

Paths (read only from ``configs/paths.yaml``, H10):
    data_root      preprocessed 336x336 lossless PNG + official CSVs
    manifest_dir   fixed manifests

Image path rule (same as official code)::

    <root>/<modality>/<id[0]>/<id[1]>/<id[2]>/<id><ext>
    ext = ".jpg" for ground (content is PNG, name kept), ".png" for satellite

``root`` is ``{data_root}/train`` for train, val and train-probe.

Manifests (``manifest_dir``):
    train_seed{seed}_{lastsat|randsat}.parquet
        epoch int16 (1-20), pos int32, landmark_id int64, ground_id str,
        sat_id str, aug_seed int64; sorted by (epoch, pos)
    val.parquet          landmark_id, ground_id, sat_id (1,024 rows)
    train_probe.parquet  landmark_id, ground_id, sat_id (1,024 rows)
    SHA256SUMS, manifest_report.json

Augmentation uses only the official ``mmlandmarks.data.get_transforms`` with
``set_random_seed(aug_seed)`` (ground) and ``set_random_seed(aug_seed + 1)``
(satellite). No global ``random``. Output tensors must not depend on the number
of DataLoader workers.

Spec: guide_data §1, §2, §5, §6; exp2 design §6 Step 2-3.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch.utils.data import Dataset

Row = tuple[int, str, str, Optional[int]]
"""(landmark_id, ground_id, sat_id, aug_seed). aug_seed is None for val/train-probe."""


def img_path(root: str, modality: str, img_id: str) -> str:
    """Official image path for ``modality`` in {"ground", "satellite"}. Spec: guide_data §6."""
    raise NotImplementedError


def load_train_manifest(manifest_dir: str, seed: int, sat_mode: str = "lastsat") -> dict[int, list[Row]]:
    """Read ``train_seed{seed}_{sat_mode}.parquet``. Returns epoch (1..20) -> rows in ``pos`` order.

    Spec: guide_data §5, §6.
    """
    raise NotImplementedError


def load_eval_manifest(manifest_dir: str, name: str) -> list[Row]:
    """``name`` in {"val", "train_probe"}. Rows in file order, ``aug_seed`` is None. Spec: guide_data §6."""
    raise NotImplementedError


def manifest_sha256(path: str) -> str:
    """Hex sha256 of a manifest file (stored in the run's meta.json). Spec: guide_data §6."""
    raise NotImplementedError


class ManifestPairDataset(Dataset):
    """Ground/Satellite pairs from manifest rows with deterministic per-sample augmentation.

    ``__getitem__(i)`` returns ``(ground [3,336,336] float32, satellite [3,336,336] float32, landmark_id)``.
    ``train=True`` uses the official train transform, otherwise the val transform.

    Spec: guide_data §6; exp2 design §6 Step 3.
    """

    def __init__(self, root: str, rows: list[Row], train: bool, backbone: str, img_size: int = 336) -> None:
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        raise NotImplementedError
