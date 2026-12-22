"""Add or complete one run in results.csv: python scripts/add_result.py --run <run_name> --owner <name>.

Values are read from the run folder only (H9). test_*/full_* columns are filled only for
runs in configs/test_targets.yaml that have a test/ folder. Run it once after training
and again after the test evaluation: the second call only fills empty cells, and any
cell whose value would change is an error (the file is left untouched).

Spec: repo guide §4-4; 04_repo_and_collaboration §3-4; protocol A4; pending M1."""
from __future__ import annotations

import argparse
import csv
import io
import logging
import math
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from g2s import evaluate  # noqa: E402
from g2s.artifacts import Run, load_run  # noqa: E402
from g2s.config import PATH_KEYS  # noqa: E402

logger = logging.getLogger("add_result")

RESULTS_COLUMNS = (
    "run", "date", "owner", "config", "seed", "git_commit", "backbone_lr", "best_epoch", "val_mrr",
    "test_R@1", "test_R@5", "test_R@10", "test_mAP@1k", "test_medR", "full_R@1", "full_R@10",
    "trainable_params", "peak_vram_gb", "gpu_hours", "clip_ratio", "wandb_url",
)
TEST_COLUMNS = {"test_R@1": "Recall@1", "test_R@5": "Recall@5", "test_R@10": "Recall@10",
                "test_mAP@1k": "mAP", "test_medR": "Median Rank"}
FULL_COLUMNS = ("full_R@1", "full_R@10")
KEEP_EXISTING = ("date", "owner")          # set when the row is created, never compared
KST = timezone(timedelta(hours=9))         # fixed UTC+9, no DST
CLIP_SPREAD_WARN = 3.0                     # pending M1 / decision_log 2026-12-19: p90/p10 > 3 -> discuss
VAL_MRR_ABS_TOL = 1e-9                     # log_epoch.csv parsed by pandas is not bit-exact with repr
REFUSED_PREFIXES = ("debug_", "pilot_")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run name, e.g. exp2_separate_g4s4_seed427")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    parser.add_argument("--owner", default=None, help="who ran it (required for a new row)")
    parser.add_argument("--wandb-url", default=None, help="wandb run URL (optional)")
    parser.add_argument("--results", default=str(REPO / "results.csv"), help="results file to update")
    return parser.parse_args(argv)


def _fmt(v: Any) -> str:
    """Value read from a file -> shortest round-trip text (repr for floats); None -> ''."""
    if v is None:
        return ""
    if isinstance(v, bool):
        raise ValueError(f"unexpected bool value {v!r}")
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return str(v)


def _round(v: float, digits: int) -> str:
    """Derived value -> fixed decimals, so the same input always gives the same text."""
    return f"{float(v):.{digits}f}"


def _listed(run_name: str, targets_path: str | Path) -> bool:
    try:
        evaluate._listed_targets(run_name, targets_path)
    except ValueError:
        return False
    return True


def clip_spread(log_step: Any) -> float:
    """p90 / p10 of ``gn_total`` (before clipping) from epoch 2 on (pending M1).
    ``inf`` if p10 is 0; ``nan`` if there are no such steps."""
    gn = log_step.loc[log_step["epoch"] >= 2, "gn_total"].to_numpy(dtype=np.float64)
    if gn.size == 0:
        return math.nan
    p10, p90 = np.percentile(gn, [10, 90])
    return math.inf if p10 == 0 else float(p90 / p10)


def build_row(run: Run, targets_path: str | Path, owner: str | None, wandb_url: str | None) -> dict[str, str]:
    """One results.csv row (all strings) from the run folder.

    - ``date``: modification time of ``meta.json`` as a KST date. meta.json has no time
      stamp, so this is a stand-in for the end of training
    - ``config``: run name without ``_seed<seed>`` (seed from ``config.yaml``)
    - ``backbone_lr``: empty when g_depth and s_depth are both 0 (E0 may store null)
    - ``best_epoch`` / ``val_mrr``: first maximum of ``log_epoch.csv`` ``val_mrr``, checked
      against meta (epoch exact, val_mrr within 1e-9); the value written is meta's
      ``best_val_mrr``
    - ``gpu_hours``: sum of ``epoch_time_s`` / 3600 = training time only (val, start-up and
      test are not included)
    - ``clip_ratio``: mean of ``log_step.csv`` ``clipped``
    - ``test_*`` / ``full_*``: only for runs in ``test_targets.yaml`` with a ``test/`` folder
      (official ``metrics_official.json`` as-is; full-gallery R@k from
      ``retrieval_official.csv`` ``rank_of_first_correct``)

    ``ValueError`` for R0, debug / pilot runs, mode != run, a seed / name mismatch, a
    best-epoch mismatch, or a ``test/`` folder on a run that is not a test target.
    """
    name = run.name
    if name == evaluate.R0_TARGET_RUN:
        raise ValueError(f"{name} is the official pretrained checkpoint, not a training run; "
                         "it is not recorded in results.csv")
    if name.startswith(REFUSED_PREFIXES):
        raise ValueError(f"{name}: debug / pilot runs are not recorded in results.csv")
    cfg = run.config
    if cfg.get("mode") != "run":
        raise ValueError(f"{name}: config.yaml mode is {cfg.get('mode')!r}, only mode 'run' is recorded")
    seed = int(cfg["seed"])
    suffix = f"_seed{seed}"
    if not name.endswith(suffix):
        raise ValueError(f"{name}: run name does not end with {suffix} (config.yaml seed {seed})")
    meta = run.meta

    log_epoch = run.log_epoch()
    if log_epoch.empty:
        raise ValueError(f"{name}: log_epoch.csv has no rows")
    i_best = int(log_epoch["val_mrr"].to_numpy().argmax())        # first maximum = earlier epoch on ties
    best_epoch = int(log_epoch["epoch"].iloc[i_best])
    best_mrr = float(log_epoch["val_mrr"].iloc[i_best])
    if meta.get("best_epoch") != best_epoch:
        raise ValueError(f"{name}: best epoch {best_epoch} from log_epoch.csv != meta.json {meta.get('best_epoch')}")
    meta_mrr = meta.get("best_val_mrr")
    if meta_mrr is None or not math.isclose(best_mrr, float(meta_mrr), rel_tol=0, abs_tol=VAL_MRR_ABS_TOL):
        raise ValueError(f"{name}: best val_mrr {best_mrr!r} from log_epoch.csv != meta.json {meta_mrr!r}")

    log_step = run.log_step()
    spread = clip_spread(log_step)
    if not math.isfinite(spread) or spread > CLIP_SPREAD_WARN:
        logger.warning("%s: gn_total p90/p10 (epoch >= 2) = %s > %.1f; discuss on Slack (pending M1)",
                       name, spread, CLIP_SPREAD_WARN)
    else:
        logger.info("%s: gn_total p90/p10 (epoch >= 2) = %.3f", name, spread)

    depth0 = int(cfg["g_depth"]) == 0 and int(cfg["s_depth"]) == 0
    mtime = datetime.fromtimestamp((run.dir / "meta.json").stat().st_mtime, tz=KST)
    row = {c: "" for c in RESULTS_COLUMNS}
    row.update({
        "run": name,
        "date": mtime.date().isoformat(),
        "owner": owner or "",
        "config": name[:-len(suffix)],
        "seed": str(seed),
        "git_commit": _fmt(meta.get("git_commit")),
        "backbone_lr": "" if depth0 else _fmt(cfg.get("backbone_lr")),
        "best_epoch": str(best_epoch),
        "val_mrr": _fmt(float(meta_mrr)),
        "trainable_params": _fmt(meta.get("trainable_params")),
        "peak_vram_gb": _fmt(meta.get("peak_vram_gb")),
        "gpu_hours": _round(float(log_epoch["epoch_time_s"].sum()) / 3600.0, 3),
        "clip_ratio": _round(float(log_step["clipped"].mean()), 4),
        "wandb_url": wandb_url or "",
    })

    listed, has_test = _listed(name, targets_path), run.has("test")
    if has_test and not listed:
        raise ValueError(f"{name}: test/ exists but the run is not in {targets_path} (protocol A4, H8)")
    if listed and has_test:
        metrics = run.metrics_official("test")
        for col, key in TEST_COLUMNS.items():
            row[col] = _fmt(metrics[key])
        full = evaluate.full_gallery_recall(run.retrieval_official("test")["rank_of_first_correct"].to_numpy(), (1, 10))
        for col in FULL_COLUMNS:
            row[col] = _round(full[col], 4)
    return row


def _parse_line(line: str, lineno: int) -> list[str]:
    cells = next(csv.reader([line]))
    if len(cells) != len(RESULTS_COLUMNS):
        raise ValueError(f"results line {lineno}: {len(cells)} cells, expected {len(RESULTS_COLUMNS)}")
    return cells


def _format_line(row: dict[str, str]) -> str:
    buf = io.StringIO()
    csv.writer(buf, lineterminator="").writerow([row[c] for c in RESULTS_COLUMNS])
    return buf.getvalue()


def merge_row(lines: list[str], new: dict[str, str], owner_given: bool) -> list[str]:
    """Return the new list of lines (header first). Other lines are kept as they are.

    New run: appended (``owner`` required). Existing run: ``date`` / ``owner`` kept; empty
    cells are filled; a filled cell must keep the same text (an empty new value also
    conflicts, except ``wandb_url`` when not given). ``ValueError`` listing every conflict.
    """
    if not lines or tuple(_parse_line(lines[0], 1)) != RESULTS_COLUMNS:
        raise ValueError(f"results header differs from add_result.RESULTS_COLUMNS: {lines[:1]}")
    hits = [i for i, ln in enumerate(lines[1:], start=1) if ln.strip() and _parse_line(ln, i + 1)[0] == new["run"]]
    if len(hits) > 1:
        raise ValueError(f"run {new['run']} appears {len(hits)} times in the results file")
    if not hits:
        if not owner_given:
            raise ValueError(f"{new['run']} is a new row: --owner is required (not guessed from names)")
        return lines + [_format_line(new)]
    i = hits[0]
    old = dict(zip(RESULTS_COLUMNS, _parse_line(lines[i], i + 1)))
    merged, conflicts = dict(old), []
    for c in RESULTS_COLUMNS:
        if c in KEEP_EXISTING:
            continue
        o, n = old[c], new[c]
        if c == "wandb_url" and n == "":
            continue
        if o == "":
            merged[c] = n
        elif o != n:
            conflicts.append(f"{c}: existing {o!r} vs new {n!r}")
    if conflicts:
        raise ValueError(f"{new['run']}: values differ from the existing row, file not changed: "
                         + "; ".join(conflicts))
    return lines[:i] + [_format_line(merged)] + lines[i + 1:]


def _read_paths(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"paths file not found: {p} (copy configs/paths.example.yaml)")
    with p.open(encoding="utf-8") as f:
        paths = yaml.safe_load(f) or {}
    missing = [k for k in PATH_KEYS if k not in paths]
    if missing:
        raise ValueError(f"paths: missing keys {missing} in {p}")
    return paths


def main(argv: list[str] | None = None, targets_path: str | Path = evaluate.TEST_TARGETS) -> dict[str, str]:
    """Update the results file and return the row written.

    ``targets_path`` is not a CLI option (the repo's ``configs/test_targets.yaml`` decides
    which runs get test columns); tests pass a temporary file.
    """
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.run == evaluate.R0_TARGET_RUN:      # refuse before touching the folder
        raise ValueError(f"{args.run} is the official pretrained checkpoint, not a training run; "
                         "it is not recorded in results.csv")
    run = load_run(args.run, _read_paths(args.paths))
    row = build_row(run, targets_path, args.owner, args.wandb_url)

    results = Path(args.results)
    text = results.read_text(encoding="utf-8")
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    out = merge_row(lines, row, owner_given=bool(args.owner))
    tmp = results.with_name(results.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(out) + "\n")
    os.replace(tmp, results)
    logger.info("%s: row written to %s", args.run, results)
    return row


if __name__ == "__main__":
    main()
