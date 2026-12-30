"""Evaluate a run: python scripts/run_eval.py --run <run_name> --split {val,test,korea} | --split {r0,korea} --checkpoint <file>.

- val:  rebuild val/ (embeddings, ranks) from ckpt_best.pt; existing val/ is overwritten with a warning
- test: official G2S test for runs in configs/test_targets.yaml (protocol A4, H8); refused if
        test/metrics_official.json already exists
- r0:   official pretrained checkpoint (R0) -> <output_dir>/R0_official/test/; needs R0_official in
        test_targets.yaml; refused if results already exist
- korea: Korea zero-shot eval on paths.yaml korea_data_root (official layout) -> <run_dir>/test_korea/
        with --run (ckpt_best.pt) or <output_dir>/R0_official/test_korea/ with --checkpoint (official
        weights); exactly one of the two. Data is checked first; refused if results already exist.
        Not restricted by test_targets.yaml (team decision pending; a warning is logged).
        --batch-size / --num-workers (korea only) default small for a laptop CPU.

Every run writes a log file to <run_dir>/logs/ (R0: <output_dir>/R0_official/logs/).
There is no option to overwrite test / R0 / korea results. Logic lives in g2s.evaluate.
Spec: repo guide §4-4; exp2 design §11; decision_log 2026-11-17."""
from __future__ import annotations

import argparse
import json
import logging
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # run without installing g2s

import torch  # noqa: E402
import yaml  # noqa: E402

from g2s import evaluate  # noqa: E402
from g2s import train as train_lib  # noqa: E402
from g2s.artifacts import METRICS_OFFICIAL_FILE  # noqa: E402
from g2s.checkpoint import git_dirty, git_hash  # noqa: E402
from g2s.config import DEFAULT_BASE, PATH_KEYS, Config  # noqa: E402

logger = logging.getLogger("run_eval")
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"     # same as g2s.train.setup_logging
KOREA_BATCH_DEFAULT = 16        # laptop CPU; test / r0 keep the fixed TEST_BATCH
KOREA_WORKERS_DEFAULT = 0       # no worker processes (Windows spawn cost, low RAM)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", required=True, choices=["val", "test", "r0", "korea"])
    parser.add_argument("--run", default=None, help="run name, e.g. exp2_separate_g4s4_seed427 (val / test / korea)")
    parser.add_argument("--checkpoint", default=None, help="official pretrained checkpoint file (r0 / korea)")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda if available else cpu")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"DataLoader batch (korea only, default {KOREA_BATCH_DEFAULT})")
    parser.add_argument("--num-workers", type=int, default=None,
                        help=f"DataLoader workers (korea only, default {KOREA_WORKERS_DEFAULT})")
    args = parser.parse_args(argv)
    if args.split != "korea":
        if args.batch_size is not None or args.num_workers is not None:
            parser.error("--batch-size / --num-workers are only for --split korea")
    else:
        if (args.run is None) == (args.checkpoint is None):
            parser.error("--split korea needs exactly one of --run (ckpt_best.pt) or --checkpoint (official weights)")
        args.batch_size = KOREA_BATCH_DEFAULT if args.batch_size is None else args.batch_size
        args.num_workers = KOREA_WORKERS_DEFAULT if args.num_workers is None else args.num_workers
        if args.batch_size < 1 or args.num_workers < 0:
            parser.error("--batch-size must be >= 1 and --num-workers >= 0")
        return args
    if args.split in ("val", "test"):
        if not args.run:
            parser.error(f"--run is required for --split {args.split}")
        if args.checkpoint is not None:
            parser.error("--checkpoint is only for --split r0 (val / test always use ckpt_best.pt)")
    else:
        if args.run is not None:
            parser.error(f"--run is not used with --split r0 (the run name is fixed: {evaluate.R0_TARGET_RUN})")
        if not args.checkpoint:
            parser.error("--checkpoint is required for --split r0")
    return args


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def read_paths(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"paths file not found: {p} (copy configs/paths.example.yaml)")
    with p.open(encoding="utf-8") as f:
        paths = yaml.safe_load(f) or {}
    missing = [k for k in PATH_KEYS if k not in paths]
    if missing:
        raise ValueError(f"paths: missing keys {missing} in {p}")
    return paths


def run_config(run_dir: Path, paths: dict[str, Any]) -> Config:
    """The run's config.yaml with the path keys replaced by this machine's ``--paths`` values."""
    with (run_dir / "config.yaml").open(encoding="utf-8") as f:
        saved = yaml.safe_load(f)
    return Config({**saved, **{k: paths[k] for k in PATH_KEYS}})


def r0_config(paths: dict[str, Any], base_path: str | Path = DEFAULT_BASE) -> SimpleNamespace:
    """R0 has no run config: path keys + backbone_revision / num_workers from base.yaml."""
    with Path(base_path).open(encoding="utf-8") as f:
        base = yaml.safe_load(f)
    return SimpleNamespace(**{k: paths[k] for k in PATH_KEYS}, backbone=evaluate.OFFICIAL_BACKBONE,
                           backbone_revision=base.get("backbone_revision"),
                           num_workers=int(base.get("num_workers", 8)))


def refuse_if_evaluated(test_dir: Path) -> None:
    """test / R0 / test_korea is evaluated once: refuse when ``metrics_official.json`` already exists."""
    done = test_dir / METRICS_OFFICIAL_FILE
    if done.exists():
        raise FileExistsError(
            f"{test_dir.name} results already exist, refusing to evaluate again (test is evaluated once; "
            f"protocol A4, H8). Existing result: {done}. 다시 평가하려면 팀과 상의 후 기존 폴더({test_dir})를 "
            f"직접 다른 곳으로 옮기세요.")


@contextmanager
def log_to_file(log_dir: Path, split: str) -> Iterator[Path]:
    """Also write all log records to ``<log_dir>/run_eval_<split>_<YYYYmmdd-HHMMSS>[_n].log``."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stem = f"run_eval_{split}_{datetime.now():%Y%m%d-%H%M%S}"
    path, n = log_dir / f"{stem}.log", 1
    while path.exists():
        n += 1
        path = log_dir / f"{stem}_{n}.log"
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(LOG_FORMAT))
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    if old_level > logging.INFO or old_level == logging.NOTSET:
        root.setLevel(logging.INFO)
    try:
        yield path
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
        handler.close()


def _log_start(args: argparse.Namespace, device: torch.device, argv: list[str] | None) -> None:
    import transformers
    logger.info("run_eval start: argv=%s", json.dumps(sys.argv[1:] if argv is None else list(argv)))
    logger.info("split=%s run=%s checkpoint=%s paths=%s", args.split, args.run, args.checkpoint, args.paths)
    logger.info("git commit %s (dirty=%s), device %s, torch %s, transformers %s",
                git_hash(), git_dirty(), device, torch.__version__, transformers.__version__)


def _run_val(run_dir: Path, paths: dict[str, Any], device: torch.device) -> dict[str, Any]:
    cfg = run_config(run_dir, paths)
    val_dir = run_dir / "val"
    if val_dir.is_dir() and any(val_dir.iterdir()):
        logger.warning("val results already exist and will be overwritten: %s", val_dir)
    data = train_lib.make_train_data(cfg, device)
    if not train_lib.finalize_val_artifacts(run_dir, data, device, cfg.precision, evaluate.save_val_artifacts,
                                            hf_cache=cfg.hf_cache):
        raise RuntimeError("save_val_artifacts is not implemented; val results were not written")
    return {"val_dir": str(val_dir), "n_val": len(data.val_ids)}


def _run_r0(ckpt: Path, paths: dict[str, Any], device: torch.device) -> dict[str, Any]:
    res = dict(evaluate.evaluate_r0(ckpt, r0_config(paths), device, targets_path=evaluate.TEST_TARGETS))
    meta = res.pop("r0_load_meta", None)
    logger.info("R0 load meta: %s", json.dumps(meta, sort_keys=True, default=str))
    return res


def _warn_korea_targets(run_name: str) -> None:
    try:
        evaluate._listed_targets(run_name, evaluate.TEST_TARGETS)
        listed = "listed"
    except ValueError:
        listed = "not listed"
    logger.warning("test_korea is not restricted by %s (team decision pending); run %s is %s there",
                   evaluate.TEST_TARGETS.name, run_name, listed)


def _run_korea(args: argparse.Namespace, run_dir: Path, paths: dict[str, Any], device: torch.device) -> dict[str, Any]:
    _warn_korea_targets(run_dir.name)
    logger.info("korea_data_root=%s batch_size=%d num_workers=%d",
                paths["korea_data_root"], args.batch_size, args.num_workers)
    if args.run is not None:
        return evaluate.evaluate_korea_run(run_dir, run_config(run_dir, paths), device, paths["korea_data_root"],
                                           args.batch_size, args.num_workers)
    res = dict(evaluate.evaluate_korea_official(Path(args.checkpoint), r0_config(paths), device,
                                                paths["korea_data_root"], args.batch_size, args.num_workers))
    logger.info("R0 load meta: %s", json.dumps(res.pop("r0_load_meta", None), sort_keys=True, default=str))
    return res


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    train_lib.setup_logging()
    device = resolve_device(args.device)
    paths = read_paths(args.paths)
    output_dir = Path(paths["output_dir"])
    if args.checkpoint is not None:                    # r0, or korea with the official weights
        run_dir = output_dir / evaluate.R0_TARGET_RUN
        ckpt = Path(args.checkpoint)
        if not ckpt.is_file():
            raise FileNotFoundError(f"official checkpoint not found: {ckpt}")
    else:
        run_dir = output_dir / args.run
        if not run_dir.is_dir():
            raise FileNotFoundError(f"run folder not found: {run_dir}")

    with log_to_file(run_dir / "logs", args.split) as log_path:
        try:
            _log_start(args, device, argv)
            logger.info("log file: %s", log_path)
            if args.split == "val":
                res = _run_val(run_dir, paths, device)
            elif args.split == "test":
                refuse_if_evaluated(run_dir / "test")
                res = evaluate.evaluate_test(run_dir, run_config(run_dir, paths), device,
                                             targets_path=evaluate.TEST_TARGETS)
            elif args.split == "r0":
                refuse_if_evaluated(run_dir / "test")
                res = _run_r0(ckpt, paths, device)
            else:
                refuse_if_evaluated(run_dir / evaluate.KOREA_SPLIT)
                res = _run_korea(args, run_dir, paths, device)
            logger.info("run_eval result: %s", json.dumps(res, sort_keys=True, default=str))
        except Exception:
            logger.exception("run_eval failed (split=%s)", args.split)
            raise
    return res


if __name__ == "__main__":
    main()
