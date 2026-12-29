#!/usr/bin/env python3
"""dev와 eval의 '통계량만' 비교 (대회 규정상 eval을 학습/모델 선택/임계값에 쓰지 않기 위해 통계 비교만 해요).

각 클립에서 길이, 0 패딩 비율, 클리핑 비율, 대역별 에너지(24밴드), crest, zcr, 다이내믹 레인지를 뽑아
dev와 eval 분포를 KS 통계량과 '출처 구분 AUC'로 비교해요.
이 결과는 학습 증강 설계(어떤 열화를 넣을지)를 정하는 참고용이고, 개별 eval 파일의 라벨 추정이나 모델 선택에는 쓰지 않았어요.
eval 오디오는 레포에 없어요. 직접 받은 폴더 경로를 --eval-dir로 주세요.

    python dev_vs_eval_stats.py --dev-dir ../data/dev --eval-dir /path/to/eval/test --n 1000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
from scipy import signal, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict


def feats(path):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    x = y.mean(1).astype(np.float64)
    n = len(x)
    f, P = signal.welch(x, sr, nperseg=1024)
    tot = P.sum() + 1e-20
    e = np.geomspace(50, 8000, 25)
    d = {"dur": n / sr, "zero_frac": float((x == 0).mean()), "clip": float((np.abs(x) > 0.89).mean())}
    d.update({f"band{k:02d}": 10 * np.log10(P[(f >= e[k]) & (f < e[k + 1])].sum() / tot + 1e-12) for k in range(24)})
    fr = x[: n // 320 * 320].reshape(-1, 320)
    en = 10 * np.log10((fr ** 2).mean(1) + 1e-12)
    d.update(crest=20 * np.log10(np.abs(x).max() / (x.std() + 1e-9)),
             zcr=float((np.diff(np.sign(x)) != 0).mean()),
             dyn=float(np.percentile(en, 90) - np.percentile(en, 10)))
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-dir", type=Path, required=True)
    ap.add_argument("--eval-dir", type=Path, required=True)
    ap.add_argument("--n", type=int, default=1000)
    a = ap.parse_args()
    rs = np.random.default_rng(0)
    dv, ev = sorted(a.dev_dir.glob("*.wav")), sorted(a.eval_dir.glob("*.wav"))
    Fd = pd.DataFrame([feats(dv[i]) for i in rs.choice(len(dv), min(a.n, len(dv)), replace=False)])
    Fe = pd.DataFrame([feats(ev[i]) for i in rs.choice(len(ev), min(a.n, len(ev)), replace=False)])
    ks = pd.Series({c: stats.ks_2samp(Fd[c], Fe[c]).statistic for c in Fd.columns}).sort_values(ascending=False)
    print("KS(dev, eval) 상위 10:\n", ks.head(10).round(3))
    X = pd.concat([Fd, Fe]).values
    y = np.r_[np.zeros(len(Fd)), np.ones(len(Fe))]
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=150), X, y, cv=5, method="predict_proba")[:, 1]
    print("dev vs eval 구분 AUC:", round(roc_auc_score(y, p), 3), "(0.5면 구분 못 함)")
    print("\n길이 중앙값 dev / eval:", round(Fd.dur.median(), 2), "/", round(Fe.dur.median(), 2))
    print("0 샘플 비율 평균 dev / eval:", round(Fd.zero_frac.mean(), 4), "/", round(Fe.zero_frac.mean(), 4))


if __name__ == "__main__":
    main()
