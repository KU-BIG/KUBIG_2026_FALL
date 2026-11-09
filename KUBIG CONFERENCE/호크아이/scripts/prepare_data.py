"""Preprocess raw images to 336x336 lossless PNG: python scripts/prepare_data.py [--verify].

--verify runs the B4 check (official transform tensors equal on raw vs preprocessed).
Spec: guide_data §2-4; exp2 design §6 Step 1; protocol B4."""
from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--verify", action="store_true", help="run the B4 equality check (writes verify_b4.json)")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError


if __name__ == "__main__":
    main()
