"""Build the Experiment 1 L4/L8 blinded retrieval review."""

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # Support direct invocation without installing g2s.
from g2s.analysis.blind_review import build_blind_review


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/analysis/blind_review_exp1.yaml"
    )
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    bundle = build_blind_review(args.runs_dir, args.data_dir, args.output_dir, settings)
    print(f"결과 폴더: {args.output_dir.resolve()}")
    print(f"다운로드할 ZIP: {bundle}")


if __name__ == "__main__":
    main()
