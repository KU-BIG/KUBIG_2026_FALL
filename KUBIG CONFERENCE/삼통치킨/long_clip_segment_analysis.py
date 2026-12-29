#!/usr/bin/env python3
"""긴 클립(>5초)을 3초 조각으로 잘라 조각별 점수를 모으고, 집계 방식(평균/최솟값/하위2개 평균)별 AUC를 비교해요.
기존 판정기는 긴 클립에서 5개 크롭 평균을 쓰는데, 긴 클립에서 real이 fake로 쏠리는 현상(길이 편향)을 진단하려던 분석이에요.
기준 라벨은 DF-Arena 가짜 라벨(오프라인 참고용)이라 절대 정확도가 아니고, 팀 확인 없이 선택에 쓰면 안 돼요.

    # 1) 조각 만들기: python long_clip_segment_analysis.py cut --audio-dir <긴 클립 폴더> --out seg --n 600
    # 2) (팀 패키지) python predict.py --model <model.pt> --audio-dir seg --out seg_pred.jsonl
    # 3) python long_clip_segment_analysis.py auc --seg-pred seg_pred.jsonl --df-arena df.jsonl
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def cut(a):
    files = sorted(Path(a.audio_dir).glob("*.wav"))
    rs = np.random.default_rng(0)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    k = 0
    for i in rs.permutation(len(files)):
        y, sr = sf.read(files[i], dtype="int16")
        n = 3 * sr
        if len(y) <= 5 * sr:
            continue
        for j in range(min(8, len(y) // n)):
            sf.write(out / f"{files[i].stem}__{j}.wav", y[j * n:(j + 1) * n], sr, subtype="PCM_16")
        k += 1
        if k >= a.n:
            break
    print("긴 클립 수:", k, "| 구간 수:", len(list(out.glob('*.wav'))))


def auc(a):
    from sklearn.metrics import roc_auc_score
    gt = {}
    for l in open(a.df_arena, encoding="utf-8-sig"):
        if l.strip():
            r = json.loads(l)
            gt[r["file_id"]] = r["label"]
    S = {}
    for l in open(a.seg_pred, encoding="utf-8-sig"):
        if l.strip():
            r = json.loads(l)
            i, _ = r["file_id"].split("__")
            S.setdefault(i, []).append(r["score"])
    res = {"mean": [], "min": [], "low2mean": []}
    y = []
    for i, v in S.items():
        v = np.sort(v)
        res["mean"].append(v.mean()); res["min"].append(v[0]); res["low2mean"].append(v[:2].mean())
        y.append(gt[i] == "real")
    for k, v in res.items():
        print(k, "AUC(DF 기준):", round(roc_auc_score(y, v), 3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("cut"); c.add_argument("--audio-dir", required=True); c.add_argument("--out", required=True); c.add_argument("--n", type=int, default=600)
    u = sp.add_parser("auc"); u.add_argument("--seg-pred", required=True); u.add_argument("--df-arena", required=True)
    a = ap.parse_args()
    cut(a) if a.cmd == "cut" else auc(a)
