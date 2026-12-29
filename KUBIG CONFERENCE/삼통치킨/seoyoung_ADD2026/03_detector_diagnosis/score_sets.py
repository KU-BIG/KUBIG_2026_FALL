#!/usr/bin/env python3
"""스트레스 세트별 real/fake recall과 fake 예측 비율을 한 번에 계산해요.

예측은 팀 판정기 패키지로: python predict.py --model models/D006/model.pt --audio-dir <세트> --out pred_<세트>.jsonl --mode multi
    python score_sets.py --labels ../data/labels/dev_labels.jsonl --pred-dir . --names v3_chain v3_concat v3_hardnoise ab_reverb
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl, read_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--pred-dir", type=Path, required=True)
    ap.add_argument("--names", nargs="+", required=True)
    a = ap.parse_args()
    gt = read_labels(a.labels)
    print(f"{'세트':<14}{'real':>7}{'fake':>7}{'fake예측비율':>12}")
    for nm in a.names:
        R = read_jsonl(a.pred_dir / f"pred_{nm}.jsonl")
        g = np.array([gt[r["file_id"]] for r in R])
        p = np.array([r["label"] for r in R])
        rec = {c: float((p[g == c] == c).mean()) for c in ("real", "fake")}
        print(f"{nm:<14}{rec['real']:>7.3f}{rec['fake']:>7.3f}{float((p == 'fake').mean()):>12.3f}")


if __name__ == "__main__":
    main()
