#!/usr/bin/env python3
"""같은 fake 판정 비율에서 'real 유지율' 비교 (오프라인 참고 지표, 모델 선택/제출에 쓰지 않음).

배경: 후보 모델들은 임계값이 달라 fake로 판정하는 비율이 제각각이라 그대로 비교하면 불공평해요.
각 모델의 점수 분포에서 fake 비율이 기준 모델(D006w)과 같아지도록 임계값을 다시 잡고(하위 rate 분위수),
공개 모델 DF-Arena-1B가 real이라고 본 클립에서 후보가 real로 유지하는 비율을 비교해요.
  * DF-Arena는 '해를 끼쳤는지 확인하는 오프라인 필터(real recall 저하 여부)'로만 썼고, 학습, 모델 선택, 임계값, 제출에는 쓰지 않았어요.
  * 정답이 아니라 가짜 라벨이라 절대 점수가 아닌 모델 간 상대 비교로만 읽어야 해요.
  * 이 지표를 후보 선택에 쓰는 것은 운영진/팀 확인이 필요해요 (그래서 최종 선택에는 사용하지 않음).
결과 요약: D006w .925 vs SAM/SAMO/L6/C6/D007_B .909~.916 (fake 비율 0.218) -> 개선 확인 못 함 (단일 시드, 에폭 수 다름, real 쪽만 봄)

    python matched_rate_retention.py --df-arena DF_Arena_1B_V_1_evaluation.jsonl \
        --ref D006w=pred_eval_D006w_multi.jsonl --cand B_sam=pred_eval_B_sam_multi.jsonl B_samo=pred_eval_B_samo_multi.jsonl \
        --rates 0.218 0.183
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load(path):
    return pd.read_json(path, lines=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--df-arena", required=True, help="file_id,label(real/fake) 가짜 라벨 jsonl")
    ap.add_argument("--ref", required=True, help="이름=예측jsonl (score, label 포함)")
    ap.add_argument("--cand", nargs="*", default=[], help="이름=예측jsonl ...")
    ap.add_argument("--rates", nargs="+", type=float, default=None, help="비교할 fake 비율 (기본: 기준 모델의 자체 비율)")
    a = ap.parse_args()

    real_ids = set(load(a.df_arena).query("label == 'real'").file_id)
    items = [a.ref] + list(a.cand)
    P = {}
    for it in items:
        k, v = it.split("=", 1)
        P[k] = load(v)
    ref_name = a.ref.split("=")[0]
    rates = a.rates or [float((P[ref_name].label == "fake").mean())]
    for rate in rates:
        print(f"--- fake 판정 비율 {rate}")
        for k, p in P.items():
            thr = np.quantile(p["score"], rate)
            m = p["file_id"].isin(real_ids)
            print(f"{k:10s} 자체 fake 비율 {(p.label == 'fake').mean():.3f} | DF-real 유지율 {(p.loc[m, 'score'] >= thr).mean():.3f}")


if __name__ == "__main__":
    main()
