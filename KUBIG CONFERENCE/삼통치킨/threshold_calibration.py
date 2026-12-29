#!/usr/bin/env python3
"""임계값 보정: 여러 스트레스 세트를 섞은 검증 데이터에서 '최악 조건 균형정확도'가 최대가 되는 임계값을 찾기.

왜: 잡음에서 무너지는 쪽은 항상 real recall이라 원본 dev의 EER 임계값(2.817)은 real을 너무 많이 fake로 보냄.
dev만 사용 (eval 점수 미사용). hardval_threshold_check.py의 일반화 버전이에요.
    python threshold_calibration.py --labels ../data/labels/dev_labels.jsonl --sets dev=pred_dev.jsonl chain=pred_chain.jsonl \
        hardnoise=pred_hardnoise.jsonl --candidates 0.19 2.817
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
    ap.add_argument("--sets", nargs="+", required=True, help="이름=예측jsonl(score 포함)")
    ap.add_argument("--candidates", nargs="*", type=float, default=[])
    ap.add_argument("--grid", type=int, default=121)
    a = ap.parse_args()
    lab = read_labels(a.labels)
    data = {}
    for it in a.sets:
        n, p = it.split("=", 1)
        R = read_jsonl(p)
        data[n] = (np.array([r["score"] for r in R]), np.array([lab[r["file_id"]] == "real" for r in R]))
    allsc = np.concatenate([v[0] for v in data.values()])
    grid = np.unique(np.concatenate([np.quantile(allsc, np.linspace(0.001, 0.999, a.grid)), a.candidates]))

    def ba(s, y, t):
        p = s >= t
        return 0.5 * (p[y].mean() + (~p[~y]).mean())

    table = [(t, min(ba(s, y, t) for s, y in data.values()), np.mean([ba(s, y, t) for s, y in data.values()])) for t in grid]
    best = max(table, key=lambda r: (round(r[1], 4), r[2]))
    print(f"최악 BA 최대 임계값: {best[0]:.3f} (최악 {best[1]:.4f}, 평균 {best[2]:.4f})")
    for t in a.candidates:
        print(f"후보 {t:7.3f}: " + " | ".join(f"{n} {ba(s, y, t):.3f}" for n, (s, y) in data.items()))


if __name__ == "__main__":
    main()
