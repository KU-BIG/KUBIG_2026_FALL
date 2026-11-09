"""Run a post-hoc analysis: python scripts/run_analysis.py --config configs/analysis/<analysis>_<tag>.yaml.

Dispatches to g2s.analysis.<analysis>.run(cfg, runs, out_dir). Spec: repo guide §2-4, §4-5."""
from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/analysis/<analysis>_<tag>.yaml")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda if available else cpu")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError


if __name__ == "__main__":
    main()
