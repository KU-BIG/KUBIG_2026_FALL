"""Append one run to results.csv: python scripts/add_result.py --run <run_name>.

Values are read from the run folder only (H9). test_*/full_* columns stay empty
unless the run is a fixed test target. Spec: repo guide §4-4; 04_repo_and_collaboration §3-4."""
from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run name, e.g. exp2_separate_g4s4_seed427")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError


if __name__ == "__main__":
    main()
