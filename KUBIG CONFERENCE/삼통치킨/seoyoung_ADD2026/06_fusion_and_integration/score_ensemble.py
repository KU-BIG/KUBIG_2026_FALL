#!/usr/bin/env python3
"""여러 판정기의 점수를 '각자 임계값을 0으로 맞춘 뒤' 평균하는 앙상블 (D006w + C6 + D007_B 비교에 사용).

이 앙상블이 같은 fake 판정 비율에서 real 유지율을 올리는지(matched-rate) 보는 오프라인 비교용이에요.
    python score_ensemble.py --model D006w=pred_D006w.jsonl:2.817 C6=pred_C6.jsonl:1.423 B=pred_B.jsonl:-1.75 \
        --ref D006w --df-arena df.jsonl
`이름=예측.jsonl:모델임계값`. df-arena는 오프라인 참고용(선택/제출에 쓰지 않음).
"""
import argparse
import itertools

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--df-arena", default=None)
    a = ap.parse_args()
    S = {}
    for it in a.model:
        name, rest = it.split("=", 1)
        path, thr = rest.rsplit(":", 1)
        p = pd.read_json(path, lines=True).set_index("file_id")
        S[name] = p["score"] - float(thr)
    df = pd.DataFrame(S).dropna()
    rate = float((df[a.ref] < 0).mean())
    print(f"기준({a.ref}) fake 비율 {rate:.3f}")
    real_ids = None
    if a.df_arena:
        d = pd.read_json(a.df_arena, lines=True)
        real_ids = set(d.loc[d.label == "real", "file_id"])
    cols = list(S)
    combos = [(c,) for c in cols] + [c for r in range(2, len(cols) + 1) for c in itertools.combinations(cols, r)]
    for c in combos:
        s = df[list(c)].mean(axis=1)
        thr = np.quantile(s, rate)
        line = f"{'+'.join(c):24s} fake 비율(자체 0 기준) {(s < 0).mean():.3f}"
        if real_ids is not None:
            m = s.index.isin(real_ids)
            line += f" | DF-real 유지율(매칭 비율) {(s[m] >= thr).mean():.3f}"
        print(line)


if __name__ == "__main__":
    main()
