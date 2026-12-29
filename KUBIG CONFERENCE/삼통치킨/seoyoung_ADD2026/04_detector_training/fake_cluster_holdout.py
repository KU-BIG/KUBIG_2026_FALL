#!/usr/bin/env python3
"""fake 학습 샘플을 D006 임베딩으로 KMeans(K=5) 군집화해 {file_id: 군집번호} 저장.

train_d007.py --clusters <이 파일> --hold <군집번호> 로 한 군집을 학습에서 빼고, 처음 보는 fake 군집에서의
recall을 보는 '합성 도메인 이동' 시험용이에요 (D006이 fake로 판정한 학습 샘플 기준).

    python fake_cluster_holdout.py --emb emb/D006_train_emb.npz --out data/fake_clusters.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="extract_emb.py가 만든 D006_train_emb.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=5)
    a = ap.parse_args()
    z = np.load(a.emb, allow_pickle=True)
    ids, emb, score, label, thr = z["ids"], z["emb"], z["score"], z["label"], float(z["threshold"])
    fk = label == "fake"
    X = StandardScaler().fit_transform(emb[fk])
    km = KMeans(n_clusters=a.k, n_init=10, random_state=0).fit(X)
    Path(a.out).write_text(json.dumps({str(i): int(c) for i, c in zip(ids[fk], km.labels_)}))
    for c in range(a.k):
        m = km.labels_ == c
        print(f"군집 {c}: {m.sum():4d}개 | D006 점수 중앙값 {np.median(score[fk][m]):6.2f} | "
              f"D006이 fake로 맞힌 비율 {(score[fk][m] <= thr).mean():.3f}")


if __name__ == "__main__":
    main()
