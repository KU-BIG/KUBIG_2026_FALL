#!/usr/bin/env python3
"""가우시안 잡음 dev (dev_aug) 만들기.

원본 dev 2,000개 각각에 SNR을 20/10/5 dB 중 하나로 무작위 지정해 백색 가우시안 잡음을 더해요.
(시드 2026, peak가 1을 넘으면 정규화, 원본과 같은 샘플레이트와 bit depth로 저장)
팀이 '정확도 99.9%인 판정기가 잡음에는 약하다'는 것을 확인하는 데 쓴 평가 도구예요.

    python make_dev_aug_gaussian.py --data-root ../data --out ../data/dev_aug
"""
import argparse
import csv
import random
from pathlib import Path

import numpy as np
import soundfile as sf

SEED, SNR_CHOICES = 2026, [20, 10, 5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="dev/ 폴더가 들어 있는 곳")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    src, dst = a.data_root / "dev", a.out
    dst.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    random.seed(SEED)
    rows = []
    for wav in sorted(src.glob("*.wav")):
        y, sr = sf.read(wav, dtype="float32")
        subtype = sf.info(wav).subtype
        snr = random.choice(SNR_CHOICES)
        p_noise = (np.mean(y ** 2) + 1e-12) / (10 ** (snr / 10))
        y_aug = y + rng.normal(0.0, np.sqrt(p_noise), size=y.shape).astype("float32")
        peak = np.max(np.abs(y_aug))
        if peak > 1.0:
            y_aug = y_aug / peak
        sf.write(dst / wav.name, y_aug, sr, subtype=subtype)
        rows.append({"file_id": wav.stem, "noise": "gaussian", "snr_db": snr, "sr": sr})

    with open(a.data_root / "dev_aug_config.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "files written to", dst)


if __name__ == "__main__":
    main()
