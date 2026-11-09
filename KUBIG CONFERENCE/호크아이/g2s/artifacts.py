"""Run result folder format: the only input interface for analysis.

Every run writes the same folder shape, so analyses apply to any run of
experiments 1-3. Do not change file names or formats without a team-wide
``artifacts.py`` PR (AGENTS 4-1).

Folder tree::

    <output_dir>/<run_name>/         # Pod: /workspace/runs/<run_name>/
    ├── config.yaml                  # resolved final config
    ├── meta.json                    # git commit, lib versions, manifest hash, #trainable params, time, VRAM
    ├── log_step.csv                 # per step: loss, lr, grad norm, clipped
    ├── log_epoch.csv                # per epoch: train loss, val loss, val_mrr, trainprobe_mrr
    ├── probe_gradconflict.csv       # shared runs only: per-block G/S gradient cosine
    ├── ckpt_best.pt                 # best val_mrr epoch
    ├── ckpt_last.pt                 # last epoch (drift analysis)
    ├── val/
    │   ├── emb_ground.npz           # val Ground 1,024
    │   ├── emb_satellite.npz        # val Satellite 1,024
    │   └── ranks.csv
    ├── test/                        # only runs in test_targets.yaml
    │   ├── metrics_official.json    # official R@1/5/10, mAP@1k, medR
    │   ├── retrieval_official.csv   # official evaluate_retrieval results as-is
    │   ├── ranks.csv
    │   ├── emb_query_ground.npz     # 18,688
    │   └── emb_gallery_satellite.npz  # 100,539
    └── test_korea/                  # Korea zero-shot eval (same format as test/)

Embedding file ``emb_*.npz``:

    key          shape / dtype        meaning
    feat_head    [N, 512] float16     head output before L2 norm (retrieval embedding)
    feat_clip    [N, 768] float16     CLIP-space output before head (visual_projection output)
    landmark_id  [N] int64            ground-truth landmark; gallery distractors are -1
    image_id     [N] str              original image id

Rank file ``ranks.csv`` columns:

    query_image_id, landmark_id   query
    rank_official                 official rank (distractors excluded)
    rank_full                     rank in the full gallery incl. distractors (= official rank_of_first_correct)
    top10_gallery_ids             top-10 gallery image ids, space separated

Usage::

    run = load_run("exp2_separate_g4s4_seed427")   # found under paths.yaml output_dir
    q = run.embeddings("test", "query_ground")
    ranks = run.ranks("test")
    cfg = run.config

Spec: repo guide §2, §2-1 to §2-3.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class Embeddings:
    """Contents of one ``emb_*.npz``: ``feat_head``, ``feat_clip``, ``landmark_id``, ``image_id``.

    Spec: repo guide §2-1.
    """

    def __init__(self, feat_head: Any, feat_clip: Any, landmark_id: Any, image_id: Any) -> None:
        raise NotImplementedError


class Run:
    """Read access to one run folder.

    ``config`` (dict from config.yaml), ``meta`` (meta.json),
    ``embeddings(split, name)``, ``ranks(split)``, ``load_model(which)``.

    Spec: repo guide §2-3.
    """

    def __init__(self, run_dir: str | Path) -> None:
        raise NotImplementedError

    def embeddings(self, split: str, name: str) -> Embeddings:
        """``split`` in {"val", "test", "test_korea"}; ``name`` e.g. "ground", "query_ground", "gallery_satellite"."""
        raise NotImplementedError

    def ranks(self, split: str) -> Any:
        """``<split>/ranks.csv`` as a pandas DataFrame."""
        raise NotImplementedError

    def load_model(self, which: str = "best") -> Any:
        """Load ``ckpt_best.pt`` or ``ckpt_last.pt`` via ``g2s.checkpoint.load_checkpoint``
        (used only by cka.py and explain.py)."""
        raise NotImplementedError


def load_run(run_name: str, paths: str | Path | dict | None = None) -> Run:
    """Find ``<output_dir>/<run_name>/`` using ``output_dir`` from ``configs/paths.yaml``
    (or the given ``paths`` file/dict) and return a ``Run``.

    Spec: repo guide §2-3.
    """
    raise NotImplementedError
