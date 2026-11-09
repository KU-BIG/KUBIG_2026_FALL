"""Evaluate a run: python scripts/run_eval.py --run <run_name> --split {val,test,korea}.

test runs only for runs listed in configs/test_targets.yaml (protocol A4, H8).
Logic lives in g2s.evaluate. Spec: repo guide §4-4; exp2 design §11."""
from __future__ import annotations

import argparse


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", required=True, help="run name, e.g. exp2_separate_g4s4_seed427")
    parser.add_argument("--split", required=True, choices=["val", "test", "korea"])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                        help="auto = cuda if available else cpu")
    parser.add_argument("--paths", default="configs/paths.yaml", help="path keys file (H10)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    raise NotImplementedError


if __name__ == "__main__":
    main()
