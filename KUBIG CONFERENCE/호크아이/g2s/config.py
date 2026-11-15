"""Merge ``configs/base.yaml`` + a run config + ``configs/paths.yaml`` and validate.

Merge order: base.yaml -> run config (tower, g_depth, s_depth, allow_override keys)
-> the 7 path keys of paths.yaml -> seed, run_name, debug, mode.

Modes (``mode`` key): ``run`` (main runs), ``debug`` (``--debug``: short end-to-end check
with ``DEBUG_OVERRIDES``), ``pilot`` (``--pilot``: base batch/epochs, a few steps to measure
memory and time). debug and pilot runs are never used for result comparison and are not
recorded in results.csv.

Rules checked on the run file (``load_config`` only, because they need base and run
config separately): a base key may be re-defined only if it is in ``allow_override``
(H3); a key that is neither a base key nor an axis key is an error.

Rules checked on every ``Config`` (also when rebuilt from a checkpoint's config dict):
tower, depths, ``backbone_lr`` vs depth, path keys, plain YAML/JSON value types.

Path values are kept exactly as in paths.yaml (H10). This module does not import torch.

Spec: exp2 design §5-1, repo guide §1-3 (path keys), §3-3 (run names).
"""
from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import yaml

AXIS_KEYS = ("tower", "g_depth", "s_depth")
PATH_KEYS = ("data_root", "manifest_dir", "output_dir", "analysis_dir", "korea_data_root", "hf_cache", "raw_tmp")
RUN_KEYS = ("seed", "run_name", "debug", "mode")
MODES = ("run", "debug", "pilot")
TOWERS = ("shared", "separate")
DEPTHS = (0, 2, 4, 8)
RUNTIME_KEYS = ("manifest_sha256", "git_commit")   # the only keys with_runtime() may add

DEBUG_OVERRIDES: dict[str, Any] = {"epochs": 2, "batch_size": 32, "batch_size_val": 32, "num_workers": 0}
"""Debug only (``--debug``): short end-to-end check. Never used for result comparison."""

DEBUG_BACKBONE_LR = 1.0e-5
"""Debug and pilot only: fills ``backbone_lr`` when it is still null. Middle value of the
LR sweep. Never used for result comparison."""

DEFAULT_BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"

_PLAIN_SCALARS = (type(None), bool, int, float, str)


def check_plain(value: Any, where: str = "value") -> None:
    """Raise ``ValueError`` unless ``value`` is made of None/bool/int/float/str, lists and str-keyed dicts.

    Keeps configs and checkpoint metadata YAML/JSON-serializable and loadable with
    ``torch.load(weights_only=True)``. Exact types are required: subclasses such as
    ``np.float64`` or ``torch.TorchVersion`` would be pickled as their own class.
    """
    if type(value) in _PLAIN_SCALARS:
        return
    if type(value) is list:
        for i, v in enumerate(value):
            check_plain(v, f"{where}[{i}]")
        return
    if type(value) is dict:
        for k, v in value.items():
            if type(k) is not str:
                raise ValueError(f"{where}: dict keys must be str, got {type(k).__name__}")
            check_plain(v, f"{where}.{k}")
        return
    raise ValueError(f"{where}: unsupported type {type(value).__name__} (plain YAML/JSON types only)")


def _read_yaml(path: str | Path, what: str) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{what} not found: {path}")
    with path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be a YAML mapping: {path}")
    return data


def validate(cfg: Mapping) -> None:
    """Raise ``ValueError`` if a merged config breaks a recipe rule.

    - ``tower`` in {shared, separate}; shared requires ``g_depth == s_depth``
    - ``g_depth``, ``s_depth`` in {0, 2, 4, 8}
    - ``backbone_lr`` null while ``max(g_depth, s_depth) > 0`` (no main run before the LR sweep)
    - all 7 path keys present
    - values are plain YAML/JSON types
    - ``mode`` (if present) in {run, debug, pilot} and consistent with ``debug``
      (absent in configs of older checkpoints, which stay loadable)

    Spec: exp2 design §5-1, AGENTS H3.
    """
    for key in AXIS_KEYS:
        if key not in cfg:
            raise ValueError(f"{key}: missing (required experiment axis)")
    tower, g, s = cfg["tower"], cfg["g_depth"], cfg["s_depth"]
    if tower not in TOWERS:
        raise ValueError(f"tower: {tower!r} is not one of {list(TOWERS)}")
    for key, d in (("g_depth", g), ("s_depth", s)):
        if isinstance(d, bool) or d not in DEPTHS:
            raise ValueError(f"{key}: {d!r} is not one of {list(DEPTHS)}")
    if tower == "shared" and g != s:
        raise ValueError(f"g_depth/s_depth: shared tower requires g_depth == s_depth, got {g} and {s}")
    if cfg.get("backbone_lr") is None and max(g, s) > 0:
        raise ValueError("backbone_lr: null while depth > 0 (fix backbone_lr in base.yaml after the LR sweep, "
                         "or use an lrsweep config)")
    missing = [k for k in PATH_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"paths: missing keys {missing} (see configs/paths.example.yaml)")
    if "mode" in cfg:
        mode = cfg["mode"]
        if mode not in MODES:
            raise ValueError(f"mode: {mode!r} is not one of {list(MODES)}")
        if bool(cfg.get("debug")) != (mode == "debug"):
            raise ValueError(f"mode/debug: mode={mode!r} contradicts debug={cfg.get('debug')!r}")
    for k, v in cfg.items():
        check_plain(v, k)


class Config(Mapping):
    """Resolved, read-only run configuration.

    Supports ``cfg.backbone``, ``cfg["backbone"]``, ``dict(cfg)`` and ``cfg.to_dict()``.
    Assignment raises ``TypeError``. ``Config(d)`` re-runs ``validate`` (used by
    ``load_checkpoint``). List/dict values are returned as copies.

    Spec: exp2 design §5-1, §9.
    """

    def __init__(self, values: Mapping[str, Any]) -> None:
        data = copy.deepcopy(dict(values))
        validate(data)
        object.__setattr__(self, "_data", data)

    # read access
    def __getitem__(self, key: str) -> Any:
        v = self._data[key]
        return copy.deepcopy(v) if isinstance(v, (list, dict)) else v

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"Config has no key {name!r}") from None

    def __repr__(self) -> str:
        return f"Config({self._data!r})"

    # immutability
    def __setattr__(self, name: str, value: Any) -> None:
        raise TypeError("Config is read-only; use with_runtime() or build a new Config")

    def __delattr__(self, name: str) -> None:
        raise TypeError("Config is read-only")

    def __setitem__(self, key: str, value: Any) -> None:
        raise TypeError("Config is read-only; use with_runtime() or build a new Config")

    def __delitem__(self, key: str) -> None:
        raise TypeError("Config is read-only")

    def to_dict(self) -> dict[str, Any]:
        """Deep copy as a plain dict (saved as config.yaml and in checkpoint meta)."""
        return copy.deepcopy(self._data)

    def with_runtime(self, **kw: Any) -> Config:
        """New Config with runtime values added. Only ``manifest_sha256`` and ``git_commit`` are allowed."""
        bad = sorted(set(kw) - set(RUNTIME_KEYS))
        if bad:
            raise ValueError(f"with_runtime: keys {bad} not allowed; allowed: {list(RUNTIME_KEYS)}")
        return Config({**self._data, **kw})


def load_config(
    run_config_path: str | Path,
    paths_path: str | Path,
    seed: int,
    debug: bool = False,
    base_path: str | Path | None = None,
    pilot: bool = False,
) -> Config:
    """Load base.yaml, overlay the run config, attach paths and seed, then validate.

    - ``base_path`` defaults to the repo's ``configs/base.yaml``.
    - Run name = ``<run config file stem>_seed<seed>``; ``debug_`` / ``pilot_`` prefix.
    - With ``debug``: ``DEBUG_OVERRIDES`` are applied and a null ``backbone_lr`` becomes
      ``DEBUG_BACKBONE_LR``.
    - With ``pilot``: base values (batch, epochs, ...) kept as-is; only a null
      ``backbone_lr`` becomes ``DEBUG_BACKBONE_LR``. Not recorded in results.csv.
    - Otherwise the base values are used as-is. ``debug`` and ``pilot`` together raise ``ValueError``.
    - ``mode`` is ``"debug"``, ``"pilot"`` or ``"run"``.

    Spec: exp2 design §5-1, repo guide §1-3, §3-3, §4-3.
    """
    if debug and pilot:
        raise ValueError("debug and pilot cannot both be set")
    run_path = Path(run_config_path)
    base = _read_yaml(base_path if base_path is not None else DEFAULT_BASE, "base config")
    run = _read_yaml(run_path, "run config")
    paths = _read_yaml(paths_path, "paths file")

    allow = set(base.get("allow_override") or [])
    for key in run:
        if key in base and key not in allow:
            raise ValueError(f"{key}: run config may not override base.yaml (allow_override = {sorted(allow)}, H3)")
        if key not in base and key not in AXIS_KEYS:
            raise ValueError(f"{key}: unknown key in run config {run_path.name} "
                             f"(allowed: {list(AXIS_KEYS)} + {sorted(allow)})")
    missing_axes = [k for k in AXIS_KEYS if k not in run]
    if missing_axes:
        raise ValueError(f"{missing_axes}: missing in run config {run_path.name}")
    missing_paths = [k for k in PATH_KEYS if k not in paths]
    if missing_paths:
        raise ValueError(f"paths: missing keys {missing_paths} in {paths_path}")

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed: must be int, got {seed!r}")
    merged: dict[str, Any] = dict(base)
    merged.update(run)
    merged.update({k: paths[k] for k in PATH_KEYS})
    run_name = f"{run_path.stem}_seed{seed}"
    mode = "debug" if debug else ("pilot" if pilot else "run")
    prefix = "" if mode == "run" else f"{mode}_"
    merged.update(seed=seed, run_name=f"{prefix}{run_name}", debug=bool(debug), mode=mode)
    if debug:
        merged.update(DEBUG_OVERRIDES)
    if mode != "run" and merged.get("backbone_lr") is None:
        merged["backbone_lr"] = DEBUG_BACKBONE_LR
    return Config(merged)
