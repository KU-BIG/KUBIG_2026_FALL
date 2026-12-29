#!/usr/bin/env python3
"""오디오를 보지 않고 '클래스 대표 문장 하나(medoid)'만 쓰는 Evidence 기준선.

medoid = 같은 클래스 train 근거문들 중 다른 문장들과의 평균 BERTScore가 가장 높은 문장.
train만으로 고르고 dev는 평가에만 써요(dev를 보고 고른 값이 아님).

    python evidence_medoid.py --labels-dir ../data/labels
결과(보고서 기록): 같은 클래스 무작위 89.00, 클래스 medoid 90.00 (500+재선택 방식)
"""
import argparse
import random

import numpy as np

from evidence_common import EvidenceData


def quick_medoid(E, n=200, seed=0):
    """(1) train에서 200개를 뽑아 쌍별 BERTScore 행렬의 행합이 최대인 문장."""
    rng = random.Random(seed)
    medoid, pool = {}, {}
    for c in ("real", "fake"):
        idx = [i for i, l in enumerate(E.tr_lab) if l == c]
        sub = rng.sample(idx, n)
        pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
        s = E.f1([E.tr_txt[sub[a]] for a, b in pairs], [E.tr_txt[sub[b]] for a, b in pairs])
        M = np.zeros((n, n))
        for (a, b), v in zip(pairs, s):
            M[a, b] = M[b, a] = v
        medoid[c] = E.tr_txt[sub[int(M.sum(1).argmax())]]
        pool[c] = idx
    return medoid, pool, rng


def best_medoid(E, c, n1=500, n2=500, top=20, seed=1):
    """(2) 500개로 상위 20후보를 고른 뒤, 겹치지 않는 다른 500개로 다시 평가해 최종 선택."""
    idx = [i for i, l in enumerate(E.tr_lab) if l == c]
    r = random.Random(seed)
    r.shuffle(idx)
    S1, S2 = idx[:n1], idx[n1:n1 + n2]
    pairs = [(a, b) for a in range(n1) for b in range(a + 1, n1)]
    s = E.f1([E.tr_txt[S1[a]] for a, b in pairs], [E.tr_txt[S1[b]] for a, b in pairs])
    M = np.zeros((n1, n1))
    for (a, b), v in zip(pairs, s):
        M[a, b] = M[b, a] = v
    cands = [S1[i] for i in np.argsort(-M.sum(1))[:top]]
    refs = [E.tr_txt[j] for j in S2]
    scores = [E.f1([E.tr_txt[i]] * n2, refs).mean() for i in cands]
    return E.tr_txt[cands[int(np.argmax(scores))]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    E = EvidenceData(a.labels_dir, a.device)
    medoid, pool, rng = quick_medoid(E)
    print("클래스 medoid(200):", E.final_score([medoid[l] for l in E.dv_lab]))
    print("무작위(같은 클래스):", E.final_score([E.tr_txt[rng.choice(pool[l])] for l in E.dv_lab]))
    medoid2 = {c: best_medoid(E, c) for c in ("real", "fake")}
    print("medoid(500+재선택):", E.final_score([medoid2[l] for l in E.dv_lab]))


if __name__ == "__main__":
    main()
