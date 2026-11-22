"""Compare manifest dataset tensors with 0 and 4 workers on CPU."""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from g2s.data import verify_manifest_workers


def main(argv: list[str] | None = None) -> None:
    """Read existing manifests and compare a fixed sample of rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths", default="configs/paths.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, default=[427, 428, 429])
    parser.add_argument("--samples-per-manifest", type=int, default=16)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        verify_manifest_workers(args.paths, args.seeds, args.samples_per_manifest)
    except (OSError, ValueError, RuntimeError) as exc:
        logging.error("T17 worker check failed: %s", exc)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
