"""Build fixed train/val/train-probe manifests: python scripts/build_manifests.py --seeds 427 428 429.

Spec: guide_data §5; exp2 design §6 Step 2; protocol B3."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g2s.data import build_manifests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="train manifest seeds")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        build_manifests(args.paths, args.seeds)
    except (OSError, ValueError) as exc:
        logging.error("Manifest generation stopped: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
