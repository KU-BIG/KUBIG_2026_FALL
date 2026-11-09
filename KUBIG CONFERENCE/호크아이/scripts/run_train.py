"""Train one run: python scripts/run_train.py --config configs/train/<name>.yaml --seed 427 [--debug].

Logic lives in g2s.train. Run name = <config stem>_seed<seed> (debug_ prefix with --debug).
Spec: repo guide §3-3, §4-3."""
from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="configs/train/<name>.yaml")
    parser.add_argument("--seed", type=int, required=True, help="427 / 428 / 429 (protocol T15)")
    parser.add_argument("--debug", action="store_true",
                        help="small data, 2 epochs, small batch; debug_ prefix, not recorded in results.csv")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda if available else cpu")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError


if __name__ == "__main__":
    main()
