#!/usr/bin/env python3
"""KNN으로 Evidence 고르기 (학습 없음, 새 문장 생성 없음).

흐름: 판정(정답 라벨 또는 판정기 결과)으로 클래스를 정하고 -> 오디오 임베딩(D006, 160차원)으로
같은 클래스 train 안에서 코사인 유사도 상위 k개를 찾고 -> 그 k개의 정답 근거문 중 하나를 그대로 제출.
  A. 복사 : 가장 가까운 1개의 근거문
  B. MBR  : 상위 k개 근거문끼리 BERTScore 평균이 가장 높은 문장 (k>=3)
  medoid  : 오디오를 안 보는 클래스 대표 문장 (evidence_medoid.best_medoid)
'통합 점수'는 판정이 틀린 샘플을 0점으로 처리한 값(대회 점수식과 같은 게이트).

    python knn_evidence.py --labels-dir ../data/labels --emb-dir emb --dev-pred dev.jsonl
(이 분석은 판정기 임베딩 npz와 팀의 dev 판정 jsonl이 필요해요. 파일 형식은 extract_emb.py 참고)
결과 기록: A 89.03, MBR(k=10) 89.62, medoid 90.00 -> KNN은 medoid를 못 넘었어요.
"""
import argparse
import time

import numpy as np

from evidence_common import read_jsonl
from evidence_common import EvidenceData
from evidence_medoid import best_medoid


def align(npz, recs):
    pos = {k: i for i, k in enumerate(npz["ids"])}
    E = npz["emb"][[pos[r["file_id"]] for r in recs]].astype("float32")
    return E / np.linalg.norm(E, axis=1, keepdims=True)      # 정규화 -> 내적이 코사인 유사도


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels-dir", required=True)
    ap.add_argument("--emb-dir", required=True, help="D006_train_emb.npz, D006_dev_emb.npz가 있는 폴더")
    ap.add_argument("--dev-pred", required=True, help="판정기의 dev 예측 jsonl (file_id,label)")
    ap.add_argument("--dup-train-id", default="train_006865", help="dev와 같은 파일인 train 샘플 (검색에서 제외)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    E = EvidenceData(a.labels_dir, a.device)
    d_tr = np.load(f"{a.emb_dir}/D006_train_emb.npz")
    d_dv = np.load(f"{a.emb_dir}/D006_dev_emb.npz")
    E_tr, E_dv = align(d_tr, E.train), align(d_dv, E.dev)
    DUP = next((i for i, r in enumerate(E.train) if r["file_id"] == a.dup_train_id), None)

    def topk(qE, qlab, K=20):
        out = {}
        for c in ("real", "fake"):
            pool = np.array([i for i in np.where(E.tr_lab == c)[0] if i != DUP])
            qi = [i for i, l in enumerate(qlab) if l == c]
            S = qE[qi] @ E_tr[pool].T
            top = np.argsort(-S, axis=1)[:, :K]
            for k, i in enumerate(qi):
                out[i] = pool[top[k]]
        return out

    cache = {}

    def method_B(nbrs):
        need = set()
        for nb in nbrs.values():
            nb = sorted(nb)
            need |= {(x, y) for n, x in enumerate(nb) for y in nb[n + 1:]}
        need = [p for p in need if p not in cache]
        if need:
            s = E.f1([E.tr_txt[x] for x, y in need], [E.tr_txt[y] for x, y in need])
            cache.update(zip(need, s))
        chosen = {}
        for i, nb in nbrs.items():
            nb = list(nb)
            sc = [np.mean([cache[(min(x, y), max(x, y))] for y in nb if y != x]) for x in nb]
            chosen[i] = E.tr_txt[nb[int(np.argmax(sc))]]
        return chosen

    N = len(E.dev)
    # 1) 정답 라벨로 클래스를 고정했을 때: 순수하게 검색 방식만 비교
    nb_all = topk(E_dv, E.dv_lab, 20)
    for K in (1, 5, 10):
        t = time.time()
        nb = {i: v[:K] for i, v in nb_all.items()}
        res = {"A": round(E.final_score([E.tr_txt[nb[i][0]] for i in range(N)]), 2)}
        if K >= 3:
            B = method_B(nb)
            res["B"] = round(E.final_score([B[i] for i in range(N)]), 2)
        print("k =", K, res, f"{time.time() - t:.0f}s", flush=True)

    # 2) 판정기(D006)의 판정으로 클래스를 정했을 때 + 판정이 틀리면 0점인 통합 점수
    pred = {r["file_id"]: r["label"] for r in read_jsonl(a.dev_pred)}
    pl = [pred[r["file_id"]] for r in E.dev]
    p, g = np.array(pl), np.array(E.dv_lab)
    medoid2 = {c: best_medoid(E, c) for c in ("real", "fake")}

    def integrated(chosen):
        e = E.f1(chosen, E.dv_txt)
        q = (p == g) * e
        return round(100 * np.mean([q[g == c].mean() for c in ("real", "fake")]), 2)

    K = 10
    nbK = {i: v[:K] for i, v in topk(E_dv, pl, 10).items()}
    print("통합 A     :", integrated([E.tr_txt[nbK[i][0]] for i in range(N)]))
    B = method_B(nbK)
    print("통합 B     :", integrated([B[i] for i in range(N)]))
    print("통합 medoid:", integrated([medoid2[l] for l in pl]))


if __name__ == "__main__":
    main()
