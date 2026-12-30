"""Preprocess raw images to 336x336 lossless PNG: python scripts/prepare_data.py [--verify].

--verify runs the B4 check (official transform tensors equal on raw vs preprocessed).
Spec: guide_data §2-4; exp2 design §6 Step 1; protocol B4."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g2s.data import prepare_pilot, prepare_full, verify_full_b4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="run the B4 equality check (writes verify_b4.json)")
    parser.add_argument("--full", action="store_true", help="stream complete shards, with persistent resume journal")
    parser.add_argument("--verify-only", action="store_true", help="with --full: check retained B4 samples without downloading")
    parser.add_argument("--reserve-gib", type=float, default=5, help="full mode minimum free space reserve")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    parser.add_argument("--split", choices=["train", "query", "index"], default="train")
    parser.add_argument("--modality", choices=["ground", "satellite"], default="ground")
    parser.add_argument("--limit", type=int, default=None, help="pilot size including skipped images, 1..1000")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-tars", type=int, default=None, help="pilot: first N (default 3); full: at most N NEW shards this invocation")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--fetch-only", action="store_true", help="download CSVs and first tar, verify MD5 and layout")
    parser.add_argument("--check-source", action="store_true", help="check URLs and read MD5 without downloading the tar")
    args = parser.parse_args(argv)
    if args.full and (args.limit is not None or args.fetch_only or args.check_source):
        parser.error("--full cannot be combined with --limit, --fetch-only or --check-source")
    if args.verify_only and not args.full:
        parser.error("--verify-only requires --full")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        if args.full:
            if not args.verify_only:
                report = prepare_full(args.paths, args.split, args.modality, args.workers,
                                      args.max_tars, args.offline, args.reserve_gib)
            if args.verify or args.verify_only:
                report = verify_full_b4(args.paths)
        else:
            report = prepare_pilot(args.paths, args.split, args.modality, args.limit if args.limit is not None else 1000,
                                   args.workers, args.max_tars if args.max_tars is not None else 3,
                                   args.offline, args.fetch_only, args.verify, args.check_source)
    except Exception:
        logging.exception("Data preparation stopped; inspect the report before retrying")
        raise SystemExit(1)
    logging.info("Result: %s", report["status"])
    if report["status"] not in ("fetched", "pilot_complete", "source_accessible_not_downloaded",
                               "limited_complete", "group_complete", "passed"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
