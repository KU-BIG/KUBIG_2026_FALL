"""Run a post-hoc analysis: python scripts/run_analysis.py --config configs/analysis/<analysis>_<tag>.yaml.

Dispatches to g2s.analysis.<analysis>.run(cfg, runs, out_dir) and writes the results to
<analysis_dir>/<analysis>/<tag>/ (plus summary.json and run_info.json).

Order (nothing is read or deleted before the checks before it pass):
config check -> test gate (split: test, every run must be in configs/test_targets.yaml)
-> paths -> load every run -> prepare the output folder (--force deletes only this tag
folder) -> analysis.

Spec: repo guide §2-4, §4-5; protocol A4; AGENTS H8, H10."""
from __future__ import annotations

import argparse
import copy
import importlib
import json
import logging
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import yaml  # noqa: E402

from g2s import evaluate  # noqa: E402
from g2s.artifacts import SPLITS, load_run  # noqa: E402
from g2s.checkpoint import git_dirty, git_hash  # noqa: E402
from g2s.config import PATH_KEYS  # noqa: E402

logger = logging.getLogger("run_analysis")

ALLOWED_KEYS = ("analysis", "tag", "split", "runs", "options")
REQUIRED_KEYS = ("analysis", "tag", "split", "runs")
ANALYSES = ("stats", "drift", "gradconflict", "overfit", "cka", "complementarity", "geometry", "explain")
GATED_SPLITS = ("test",)          # test_korea: decided when the Korea evaluation is implemented
TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")   # no "..", "/", "\" (tag is a folder name)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/analysis/<analysis>_<tag>.yaml")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda if available else cpu")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    parser.add_argument("--force", action="store_true",
                        help="delete <analysis_dir>/<analysis>/<tag>/ and write it again")
    return parser.parse_args(argv)


def load_analysis_config(path: str | Path) -> dict[str, Any]:
    """Read and check an analysis config. ``ValueError`` on unknown / missing keys, an empty
    or duplicated run list, an unknown analysis or split, a bad tag, or a file name that is
    not ``<analysis>_<tag>.yaml``."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"analysis config not found: {path}")
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"{path.name}: must be a YAML mapping")
    unknown = sorted(set(cfg) - set(ALLOWED_KEYS))
    missing = [k for k in REQUIRED_KEYS if k not in cfg]
    if unknown or missing:
        raise ValueError(f"{path.name}: unknown keys {unknown}, missing keys {missing} (allowed {list(ALLOWED_KEYS)})")
    if cfg["analysis"] not in ANALYSES:
        raise ValueError(f"{path.name}: analysis {cfg['analysis']!r} is not one of {list(ANALYSES)}")
    tag = cfg["tag"]
    if not isinstance(tag, str) or not TAG_RE.match(tag):
        raise ValueError(f"{path.name}: tag {tag!r} must match {TAG_RE.pattern} (it becomes a folder name)")
    if path.stem != f"{cfg['analysis']}_{tag}":
        raise ValueError(f"{path.name}: file name must be {cfg['analysis']}_{tag}.yaml (repo guide §3-2)")
    if cfg["split"] not in SPLITS:
        raise ValueError(f"{path.name}: split {cfg['split']!r} is not one of {list(SPLITS)}")
    runs = cfg["runs"]
    if not isinstance(runs, list) or not runs or not all(isinstance(r, str) and r for r in runs):
        raise ValueError(f"{path.name}: runs must be a non-empty list of run names")
    dup = sorted({r for r in runs if runs.count(r) > 1})
    if dup:
        raise ValueError(f"{path.name}: runs listed twice: {dup}")
    cfg.setdefault("options", {})
    if not isinstance(cfg["options"], dict):
        raise ValueError(f"{path.name}: options must be a mapping")
    return cfg


def check_test_targets(run_names: list[str], split: str, targets_path: str | Path) -> None:
    """For a gated split, ``ValueError`` listing every run that is not in ``test_targets.yaml``
    (``g2s.evaluate._listed_targets``). Called before any result is read (protocol A4, H8)."""
    if split not in GATED_SPLITS:
        return
    absent = []
    for name in run_names:
        try:
            evaluate._listed_targets(name, targets_path)
        except ValueError:
            absent.append(name)
    if absent:
        raise ValueError(f"split {split!r}: runs not in {targets_path}: {absent}; "
                         "analysis refused (protocol A4, H8)")


def read_paths(path: str | Path) -> dict[str, Any]:
    """The 7 path keys of ``paths.yaml`` (same check as ``scripts/run_eval.py``)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"paths file not found: {p} (copy configs/paths.example.yaml)")
    with p.open(encoding="utf-8") as f:
        paths = yaml.safe_load(f) or {}
    missing = [k for k in PATH_KEYS if k not in paths]
    if missing:
        raise ValueError(f"paths: missing keys {missing} in {p}")
    return {k: paths[k] for k in PATH_KEYS}


def resolve_device(name: str) -> str:
    """``"cpu"`` / ``"cuda"``; ``auto`` = cuda if available. Imports torch only for auto."""
    if name != "auto":
        return name
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def prepare_out_dir(analysis_dir: str | Path, analysis: str, tag: str, force: bool) -> Path:
    """Create ``<analysis_dir>/<analysis>/<tag>/``. A non-empty folder is refused unless
    ``force``, which deletes only that folder after checking it lies inside ``analysis_dir``."""
    root = Path(analysis_dir).resolve()
    out = (root / analysis / tag).resolve()
    if out == root or root not in out.parents:
        raise ValueError(f"output folder {out} is not inside analysis_dir {root}")
    if out.exists() and any(out.iterdir()):
        if not force:
            raise FileExistsError(f"{out} is not empty; use --force to delete and rewrite it")
        logger.warning("--force: deleting %s", out)
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    return out


def _now() -> str:
    return datetime.now().astimezone().isoformat()


def _run_commit(run: Any) -> str | None:
    try:
        return run.meta.get("git_commit")
    except FileNotFoundError:          # e.g. R0_official has no meta.json
        return None


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None, targets_path: str | Path = evaluate.TEST_TARGETS) -> dict[str, Any]:
    """Run one analysis and return its summary dict.

    ``targets_path`` is not a CLI option on purpose (the gate must use the repo's
    ``configs/test_targets.yaml``); tests pass a temporary file.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    started = _now()
    cfg = load_analysis_config(args.config)
    check_test_targets(cfg["runs"], cfg["split"], targets_path)
    paths = read_paths(args.paths)
    runs = [load_run(name, paths) for name in cfg["runs"]]
    out_dir = prepare_out_dir(paths["analysis_dir"], cfg["analysis"], cfg["tag"], args.force)

    module = importlib.import_module(f"g2s.analysis.{cfg['analysis']}")
    module_cfg = copy.deepcopy(cfg)
    module_cfg["runtime"] = {"device": resolve_device(args.device), "paths": dict(paths)}
    logger.info("%s/%s: %d runs, split %s -> %s", cfg["analysis"], cfg["tag"], len(runs), cfg["split"], out_dir)
    summary = module.run(module_cfg, runs, out_dir)

    _write_json(out_dir / "summary.json", summary)
    _write_json(out_dir / "run_info.json", {
        "git_commit": git_hash(),
        "git_dirty": git_dirty(),
        "config": cfg,
        "runs": {r.name: {"git_commit": _run_commit(r)} for r in runs},
        "device": module_cfg["runtime"]["device"],
        "started_at": started,
        "finished_at": _now(),
    })
    logger.info("done: %s", out_dir)
    return summary


if __name__ == "__main__":
    main()
