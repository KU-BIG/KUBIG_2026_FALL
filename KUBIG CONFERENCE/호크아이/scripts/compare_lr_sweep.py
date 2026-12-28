"""Verify Experiment 1 LR sweep results."""

import argparse
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # Support direct invocation without installing g2s.
from g2s.analysis.lr_sweep import compare_lr_sweep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/analysis/lr_sweep_exp1.yaml"
    )
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    summary, curves = compare_lr_sweep(args.runs_dir, settings)

    print(f"PASS: {len(summary)}개 실행의 완료 기록·결과 파일·비교 조건 확인")
    print("\n=== 최고 validation MRR 순위 ===")
    print(summary.to_string(
        index=False, float_format=lambda x: f"{x:.6f}"
    ))

    print("\n=== Epoch별 validation MRR ===")
    print(curves.to_string(
        float_format=lambda x: f"{x:.6f}"
    ))

    top = summary.iloc[0]
    gap = float(top["best_val_MRR"] - summary.iloc[1]["best_val_MRR"])
    print(f"\n1위 LR: {top['LR']}")
    print(f"Best epoch: {int(top['best_epoch'])}")
    print(f"Best validation MRR: {top['best_val_MRR']:.6f}")
    print(f"2위 대비 MRR 차이: {gap:.6f}")

    if gap == 0:
        print("동점: LR 간 동률 처리 기준을 팀과 확인해야 합니다.")
    else:
        print(f"위 LR이 이번 seed {settings['seed']} sweep의 선정 후보입니다.")

if __name__ == "__main__":
    main()
