#!/usr/bin/env python3
"""판정기 예측 결과(jsonl)로 변형 dev(잡음/MP3/Opus/전화)별 real·fake recall을 계산해요.

예측은 팀 판정기 패키지의 predict.py로 만들어요:
    python predict.py --model models/D006/model.pt --audio-dir data/dev_codec_mp3 --out pred_dev_codec_mp3.jsonl

    python eval_dev_variants.py --labels ../data/labels/dev_labels.jsonl \
        --pred dev_codec_mp3=pred_dev_codec_mp3.jsonl dev_codec_opus=pred_dev_codec_opus.jsonl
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
    ap.add_argument("--pred", nargs="+", required=True, help="이름=예측파일.jsonl")
    a = ap.parse_args()
    gt = read_labels(a.labels)
    ids = sorted(gt)
    g = np.array([gt[i] for i in ids])
    for item in a.pred:
        name, path = item.split("=", 1)
        P = {r["file_id"]: r["label"] for r in read_jsonl(path)}
        p = np.array([P[i] for i in ids])
        rec = {k: round(float((p[g == k] == k).mean()), 4) for k in ("real", "fake")}
        print(name, "n =", len(P), rec, "balanced:", round(sum(rec.values()) / 2, 4))


if __name__ == "__main__":
    main()
