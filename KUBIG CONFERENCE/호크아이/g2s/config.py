"""Merge ``configs/base.yaml`` + a run config + ``configs/paths.yaml`` and validate.

Spec: exp2 design §5-1, repo guide §1-3 (path keys), §3-3 (run names).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any


class Config:
    """Resolved run configuration (base recipe + run axes + paths + seed).

    Attribute access (``cfg.backbone``) and ``dict(cfg)`` must both work, because
    ``save_checkpoint`` stores ``dict(cfg)`` and ``load_checkpoint`` rebuilds
    ``Config(meta["config"])``.

    Spec: exp2 design §5-1, §9.
    """

    def __init__(self, values: dict[str, Any]) -> None:
        raise NotImplementedError


def load_config(
    run_config_path: str | Path,
    paths_path: str | Path,
    seed: int,
    debug: bool = False,
) -> Config:
    """Load base.yaml, overlay the run config, attach paths and seed, then validate.

    - base.yaml is read from ``configs/base.yaml`` next to the run config tree.
    - Path keys come only from ``paths_path`` (H10): data_root, manifest_dir,
      output_dir, analysis_dir, korea_data_root, hf_cache, raw_tmp.
    - Run name = ``<run config file stem>_seed<seed>``; ``debug_`` prefix if ``debug``.

    Spec: exp2 design §5-1, repo guide §1-3, §3-3, §4-3.
    """
    raise NotImplementedError


def validate(cfg: Config) -> None:
    """Raise ``ValueError`` if ``cfg`` breaks a recipe rule.

    Rules (exp2 design §5-1):
    - the run config re-defines a base.yaml key not in ``allow_override``
    - ``tower == "shared"`` and ``g_depth != s_depth``
    - ``g_depth`` or ``s_depth`` not in {0, 2, 4, 8}
    - ``backbone_lr is None`` while ``max(g_depth, s_depth) > 0``
    - epoch/batch limits are relaxed only when ``debug`` is set

    Spec: exp2 design §5-1, AGENTS H3.
    """
    raise NotImplementedError
