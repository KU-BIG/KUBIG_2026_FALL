#!/usr/bin/env python3
"""DC 오프셋이 real/fake를 가르는 지름길인지 확인 (dev만 사용).

앞뒤 0 패딩을 뺀 구간의 평균(DC)으로 real/fake를 구분하는 AUC를 계산해요 (0.5면 구분 못 함).
    python dc_probe.py --data-root ../data
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_labels  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    a = ap.parse_args()
    lab = read_labels(a.data_root / "labels" / "dev_labels.jsonl")
    rows = []
    for f in sorted((a.data_root / "dev").glob("*.wav")):
        y, _ = sf.read(f, dtype="float32")
        nz = np.flatnonzero(y != 0)
        yt = y[nz[0]:nz[-1] + 1] if len(nz) else y
        rows.append(dict(file_id=f.stem, label=lab[f.stem], dc=float(yt.mean())))
    D = pd.DataFrame(rows)
    print(D.groupby("label").dc.describe(percentiles=[.05, .25, .5, .75, .95]).round(5))
    print("DC로 real/fake 구분 AUC:", round(roc_auc_score(D.label == "fake", D.dc), 3))
    D["adc"] = D.dc.abs()
    print("|DC|로 구분 AUC:", round(roc_auc_score(D.label == "fake", D.adc), 3))
    for t in (1e-4, 5e-4, 1e-3, 3e-3):
        big = D.adc > t
        print(f"|DC| > {t}: 전체 {int(big.sum())}개, 그중 fake 비율",
              round(float((D.label[big] == 'fake').mean()), 3) if big.sum() else "-")


if __name__ == "__main__":
    main()
