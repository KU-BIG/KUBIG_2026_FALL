"""Run result folder format: the only input interface for analysis.

Every run writes the same folder shape, so analyses apply to any run of
experiments 1-3. Do not change file names or formats without a team-wide
``artifacts.py`` PR (AGENTS 4-1). All format constants live at the top of this module.

This module does not import torch, so analyses can run on CPU-only machines.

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
    image_id     [N] str              original image id (fixed-width unicode, no object arrays)

Rank file ``ranks.csv`` columns:

    query_image_id, landmark_id   query
    rank_official                 official rank (distractors excluded)
    rank_full                     rank in the full gallery incl. distractors (= official rank_of_first_correct)
    top10_gallery_ids             top-10 gallery image ids, space separated

On val there are no distractors, so ``rank_official == rank_full``.

Usage::

    run = load_run("exp2_separate_g4s4_seed427")   # found under paths.yaml output_dir
    q = run.embeddings("test", "query_ground")
    ranks = run.ranks("test")
    cfg = run.config

Spec: repo guide §2, §2-1 to §2-3, §3-3; protocol §8.
"""
from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# ---------------------------------------------------------------- format constants
CONFIG_FILE = "config.yaml"
META_FILE = "meta.json"
LOG_STEP_FILE = "log_step.csv"
LOG_EPOCH_FILE = "log_epoch.csv"
PROBE_FILE = "probe_gradconflict.csv"
CKPT_FILES = {"best": "ckpt_best.pt", "last": "ckpt_last.pt"}
RANKS_FILE = "ranks.csv"
METRICS_OFFICIAL_FILE = "metrics_official.json"
RETRIEVAL_OFFICIAL_FILE = "retrieval_official.csv"

# split -> allowed embedding kinds; file name is emb_<kind>.npz
EMB_KINDS: dict[str, tuple[str, ...]] = {
    "val": ("ground", "satellite"),
    "test": ("query_ground", "gallery_satellite"),
    "test_korea": ("query_ground", "gallery_satellite"),
}
SPLITS = tuple(EMB_KINDS)
OFFICIAL_SPLITS = ("test", "test_korea")    # only these have official metrics/retrieval files

LOG_STEP_COLUMNS = (
    "step", "epoch", "loss", "lr_head", "lr_bb", "gn_total",
    "gn_branch_shared", "gn_branch_ground", "gn_branch_satellite",
    "gn_head_ground", "gn_head_satellite", "clipped",
)
LOG_EPOCH_COLUMNS = (
    "epoch", "train_loss", "val_loss", "val_r1", "val_mrr",
    "trainprobe_r1", "trainprobe_mrr", "peak_vram_gb", "epoch_time_s",
)
PROBE_COLUMNS = ("step", "block", "cos", "norm_g", "norm_s")
RANKS_COLUMNS = ("query_image_id", "landmark_id", "rank_official", "rank_full", "top10_gallery_ids")

META_REQUIRED_KEYS = (
    "git_commit", "versions", "backbone", "backbone_revision", "manifest_sha256",
    "seed", "trainable_params", "peak_vram_gb", "epoch_time_s",
)
META_VERSION_KEYS = ("python", "torch", "transformers", "numpy", "albumentations", "mmlandmarks")

HEAD_DIM = 512   # feat_head width
CLIP_DIM = 768   # feat_clip width (visual_projection output of ViT-L/14-336)

_REPO = Path(__file__).resolve().parents[1]
_DEFAULT_PATHS = _REPO / "configs" / "paths.yaml"


# ---------------------------------------------------------------- helpers
def _check_split(split: str) -> None:
    if split not in EMB_KINDS:
        raise ValueError(f"unknown split {split!r}; allowed: {list(SPLITS)}")


def _check_split_kind(split: str, kind: str) -> None:
    _check_split(split)
    if kind not in EMB_KINDS[split]:
        raise ValueError(f"unknown embedding kind {kind!r} for split {split!r}; allowed: {list(EMB_KINDS[split])}")


def _check_official_split(split: str) -> None:
    _check_split(split)
    if split not in OFFICIAL_SPLITS:
        raise ValueError(f"official metrics/retrieval files exist only for {list(OFFICIAL_SPLITS)}, got {split!r}")


def emb_filename(kind: str) -> str:
    """``emb_<kind>.npz``."""
    return f"emb_{kind}.npz"


def _atomic_path(path: Path) -> Path:
    return path.with_name(path.name + ".tmp")


def _atomic_write_text(path: Path, text: str) -> None:
    """Write to ``<name>.tmp`` then rename, so an interrupted Pod leaves no half-written file."""
    tmp = _atomic_path(path)
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_write_csv(path: Path, df: pd.DataFrame) -> None:
    tmp = _atomic_path(path)
    df.to_csv(tmp, index=False, lineterminator="\n")
    os.replace(tmp, path)


# ---------------------------------------------------------------- embeddings
@dataclass
class Embeddings:
    """Contents of one ``emb_*.npz``.

    feat_head [N, head_dim] float16, feat_clip [N, clip_dim] float16,
    landmark_id [N] int64 (gallery distractors are -1), image_id [N] fixed-width unicode.
    ``head_dim`` / ``clip_dim`` default to 512 / 768 and can be changed for tiny-model tests.
    Raises ``ValueError`` on wrong shape, dtype or length.

    Spec: repo guide §2-1.
    """

    feat_head: np.ndarray
    feat_clip: np.ndarray
    landmark_id: np.ndarray
    image_id: np.ndarray
    head_dim: int = HEAD_DIM
    clip_dim: int = CLIP_DIM

    def __post_init__(self) -> None:
        for name, width in (("feat_head", self.head_dim), ("feat_clip", self.clip_dim)):
            a = getattr(self, name)
            if not isinstance(a, np.ndarray) or a.ndim != 2:
                raise ValueError(f"{name} must be a 2-D numpy array")
            if a.shape[1] != width:
                raise ValueError(f"{name} must have {width} columns, got {a.shape[1]}")
            if a.dtype != np.float16:
                raise ValueError(f"{name} must be float16, got {a.dtype}")
        lid = self.landmark_id
        if not isinstance(lid, np.ndarray) or lid.ndim != 1 or lid.dtype != np.int64:
            raise ValueError("landmark_id must be a 1-D int64 numpy array")
        iid = self.image_id
        if not isinstance(iid, np.ndarray) or iid.ndim != 1 or iid.dtype.kind != "U":
            raise ValueError("image_id must be a 1-D fixed-width unicode array (np.str_), not object")
        n = {len(self.feat_head), len(self.feat_clip), len(lid), len(iid)}
        if len(n) != 1:
            raise ValueError(f"all arrays must have the same N, got lengths {sorted(n)}")

    def __len__(self) -> int:
        return len(self.landmark_id)

    def save(self, path: str | Path) -> None:
        """Uncompressed ``np.savez`` via a temp file + rename."""
        path = Path(path)
        tmp = _atomic_path(path)
        with tmp.open("wb") as f:   # file object: np.savez must not append its own ".npz"
            np.savez(f, feat_head=self.feat_head, feat_clip=self.feat_clip,
                     landmark_id=self.landmark_id, image_id=self.image_id)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path, head_dim: int = HEAD_DIM, clip_dim: int = CLIP_DIM) -> Embeddings:
        """Load with ``allow_pickle=False`` and validate."""
        with np.load(path, allow_pickle=False) as z:
            return cls(z["feat_head"], z["feat_clip"], z["landmark_id"], z["image_id"],
                       head_dim=head_dim, clip_dim=clip_dim)


# ---------------------------------------------------------------- writing
def create_run_dir(run_name: str, output_dir: str | Path) -> Path:
    """Create ``<output_dir>/<run_name>/``. Raises ``FileExistsError`` if it exists (no overwrite).

    Spec: repo guide §3-3.
    """
    run_dir = Path(output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


class RunWriter:
    """Write files of one run folder (used by train.py and run_eval.py).

    Logs are appended row by row (header on the first row); unknown keys raise
    ``ValueError`` and missing keys are written as empty values. JSON, YAML, npz,
    ranks and retrieval files are written to a temp file and renamed.

    Spec: repo guide §2; exp2 design §10.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.dir = Path(run_dir)
        if not self.dir.is_dir():
            raise FileNotFoundError(f"run folder does not exist: {self.dir}")

    def _split_dir(self, split: str) -> Path:
        d = self.dir / split
        d.mkdir(exist_ok=True)
        return d

    def write_config(self, config: dict) -> None:
        """Resolved final config -> ``config.yaml``."""
        _atomic_write_text(self.dir / CONFIG_FILE, yaml.safe_dump(dict(config), sort_keys=False, allow_unicode=True))

    def write_meta(self, meta: dict) -> None:
        """``meta.json``. Required keys: ``META_REQUIRED_KEYS``; ``versions`` needs ``META_VERSION_KEYS``.
        Extra keys are allowed. Spec: protocol §8."""
        missing = [k for k in META_REQUIRED_KEYS if k not in meta]
        if missing:
            raise ValueError(f"meta.json missing required keys: {missing}")
        versions = meta["versions"]
        if not isinstance(versions, dict):
            raise ValueError("meta['versions'] must be a dict")
        missing_v = [k for k in META_VERSION_KEYS if k not in versions]
        if missing_v:
            raise ValueError(f"meta['versions'] missing keys: {missing_v}")
        _atomic_write_text(self.dir / META_FILE, json.dumps(meta, indent=2, ensure_ascii=False))

    def _append(self, filename: str, columns: tuple[str, ...], row: dict) -> None:
        unknown = sorted(set(row) - set(columns))
        if unknown:
            raise ValueError(f"unknown columns for {filename}: {unknown}; allowed: {list(columns)}")
        path = self.dir / filename
        new = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            if new:
                w.writerow(columns)
            w.writerow(["" if row.get(c) is None else row[c] for c in columns])

    def log_step(self, row: dict) -> None:
        """Append to ``log_step.csv`` (gn columns that do not apply to the tower stay empty)."""
        self._append(LOG_STEP_FILE, LOG_STEP_COLUMNS, row)

    def log_epoch(self, row: dict) -> None:
        """Append to ``log_epoch.csv``."""
        self._append(LOG_EPOCH_FILE, LOG_EPOCH_COLUMNS, row)

    def log_probe(self, row: dict) -> None:
        """Append to ``probe_gradconflict.csv`` (shared runs only)."""
        self._append(PROBE_FILE, PROBE_COLUMNS, row)

    def write_embeddings(self, split: str, kind: str, emb: Embeddings) -> None:
        """``<split>/emb_<kind>.npz``."""
        _check_split_kind(split, kind)
        if not isinstance(emb, Embeddings):
            raise ValueError("emb must be an Embeddings instance")
        emb.save(self._split_dir(split) / emb_filename(kind))

    def write_ranks(self, split: str, df: pd.DataFrame) -> None:
        """``<split>/ranks.csv`` with exactly ``RANKS_COLUMNS`` in order.
        On val ``rank_official`` must equal ``rank_full`` (no distractors)."""
        _check_split(split)
        if tuple(df.columns) != RANKS_COLUMNS:
            raise ValueError(f"ranks columns must be {list(RANKS_COLUMNS)}, got {list(df.columns)}")
        if split == "val" and not (df["rank_official"] == df["rank_full"]).all():
            raise ValueError("on val rank_official must equal rank_full (no distractors)")
        _atomic_write_csv(self._split_dir(split) / RANKS_FILE, df)

    def write_metrics_official(self, split: str, metrics: dict) -> None:
        """``<split>/metrics_official.json`` (test / test_korea only)."""
        _check_official_split(split)
        _atomic_write_text(self._split_dir(split) / METRICS_OFFICIAL_FILE, json.dumps(metrics, indent=2))

    def write_retrieval_official(self, split: str, df: pd.DataFrame) -> None:
        """Official ``evaluate_retrieval`` results as-is -> ``<split>/retrieval_official.csv`` (test / test_korea only)."""
        _check_official_split(split)
        _atomic_write_csv(self._split_dir(split) / RETRIEVAL_OFFICIAL_FILE, df)


# ---------------------------------------------------------------- reading
class Run:
    """Read access to one run folder.

    ``name``, ``dir``, ``config`` (config.yaml, lazy), ``meta`` (meta.json, lazy),
    ``log_step()``, ``log_epoch()``, ``probe_gradconflict()``, ``embeddings(split, kind)``,
    ``ranks(split)``, ``metrics_official(split)``, ``retrieval_official(split)``,
    ``has(split)``, ``ckpt_path(which)``, ``load_model(which)``.

    Spec: repo guide §2-3.
    """

    def __init__(self, run_dir: str | Path) -> None:
        self.dir = Path(run_dir)
        self.name = self.dir.name
        self._config: dict | None = None
        self._meta: dict | None = None

    def __repr__(self) -> str:
        return f"Run({self.name!r}, dir={str(self.dir)!r})"

    @property
    def config(self) -> dict:
        if self._config is None:
            with (self.dir / CONFIG_FILE).open(encoding="utf-8") as f:
                self._config = yaml.safe_load(f)
        return self._config

    @property
    def meta(self) -> dict:
        if self._meta is None:
            with (self.dir / META_FILE).open(encoding="utf-8") as f:
                self._meta = json.load(f)
        return self._meta

    def log_step(self) -> pd.DataFrame:
        return pd.read_csv(self.dir / LOG_STEP_FILE)

    def log_epoch(self) -> pd.DataFrame:
        return pd.read_csv(self.dir / LOG_EPOCH_FILE)

    def probe_gradconflict(self) -> pd.DataFrame | None:
        """None when the file does not exist (separate runs, or shared runs with the probe off)."""
        path = self.dir / PROBE_FILE
        return pd.read_csv(path, dtype={"block": str}) if path.exists() else None

    def has(self, split: str) -> bool:
        _check_split(split)
        return (self.dir / split).is_dir()

    def _split_dir(self, split: str) -> Path:
        _check_split(split)
        d = self.dir / split
        if not d.is_dir():
            if split in OFFICIAL_SPLITS:
                raise FileNotFoundError(
                    f"{d} not found: test_targets.yaml에 있는 run만 {split}/가 생긴다 (protocol A4)")
            raise FileNotFoundError(f"{d} not found")
        return d

    def embeddings(self, split: str, kind: str, head_dim: int = HEAD_DIM, clip_dim: int = CLIP_DIM) -> Embeddings:
        """``split`` in val / test / test_korea; ``kind`` per ``EMB_KINDS``."""
        _check_split_kind(split, kind)
        return Embeddings.load(self._split_dir(split) / emb_filename(kind), head_dim=head_dim, clip_dim=clip_dim)

    def ranks(self, split: str) -> pd.DataFrame:
        """``<split>/ranks.csv``; id columns are read as str."""
        return pd.read_csv(self._split_dir(split) / RANKS_FILE,
                           dtype={"query_image_id": str, "top10_gallery_ids": str}, keep_default_na=False)

    def metrics_official(self, split: str) -> dict:
        _check_official_split(split)
        with (self._split_dir(split) / METRICS_OFFICIAL_FILE).open(encoding="utf-8") as f:
            return json.load(f)

    def retrieval_official(self, split: str) -> pd.DataFrame:
        _check_official_split(split)
        return pd.read_csv(self._split_dir(split) / RETRIEVAL_OFFICIAL_FILE)

    def ckpt_path(self, which: str = "best") -> Path:
        """Path of ``ckpt_best.pt`` (``"best"``) or ``ckpt_last.pt`` (``"last"``)."""
        if which not in CKPT_FILES:
            raise ValueError(f"which must be one of {list(CKPT_FILES)}, got {which!r}")
        return self.dir / CKPT_FILES[which]

    def load_model(self, which: str = "best", **kwargs: Any) -> Any:
        """Return ``g2s.checkpoint.load_checkpoint(ckpt_path(which), **kwargs)`` = ``(model, meta)``.

        ``kwargs`` (build_fn, hf_cache, map_location) are passed through unchanged.
        Imports checkpoint lazily so this module stays torch-free. Only cka.py and
        explain.py should need this.
        """
        from g2s.checkpoint import load_checkpoint
        return load_checkpoint(self.ckpt_path(which), **kwargs)


def load_run(run_name: str, paths: str | Path | dict | None = None, output_dir: str | Path | None = None) -> Run:
    """Find ``<output_dir>/<run_name>/`` and return a ``Run``.

    ``output_dir`` wins if given; otherwise ``output_dir`` is read from ``paths``
    (a dict or a YAML file; default ``configs/paths.yaml``). Raises ``FileNotFoundError``
    with the searched path if the folder is missing.

    Spec: repo guide §1-3, §2-3.
    """
    if output_dir is None:
        if isinstance(paths, dict):
            values = paths
        else:
            paths_file = Path(paths) if paths is not None else _DEFAULT_PATHS
            if not paths_file.exists():
                raise FileNotFoundError(f"paths file not found: {paths_file} (copy configs/paths.example.yaml)")
            with paths_file.open(encoding="utf-8") as f:
                values = yaml.safe_load(f)
        output_dir = values["output_dir"]
    run_dir = Path(output_dir) / run_name
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run folder not found: {run_dir}")
    return Run(run_dir)
