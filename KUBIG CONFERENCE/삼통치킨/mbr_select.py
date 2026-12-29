#!/usr/bin/env python3
"""MBR 선택: 한 클립에 대한 여러 후보 Evidence(LALM 샘플링 N개 등) 중, 서로 BERTScore 평균이 가장 높은 것을 고른다.

입력 jsonl: {"file_id", "candidates": ["...", ...]}  (후보는 라벨 조건부로 생성된 것만)
출력 jsonl: {"file_id", "explanation"}
파일마다 독립적으로 처리해요. 02_evidence_knn의 방식 B와 같은 아이디어를 '생성된 후보'에 적용한 거예요.
    python mbr_select.py --cand cand.jsonl --out mbr.jsonl [--device cuda]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl  # noqa: E402


def mbr_index(cands, scorer):
    n = len(cands)
    if n == 1:
        return 0
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    s = scorer([cands[i] for i, _ in pairs], [cands[j] for _, j in pairs])
    M = np.zeros((n, n))
    for (i, j), v in zip(pairs, s):
        M[i, j] = v
    return int(M.sum(1).argmax())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from bert_score import BERTScorer
    sc = BERTScorer(lang="en", device=a.device, batch_size=64)
    f1 = lambda c, r: sc.score(c, r)[2].cpu().numpy()   # noqa: E731
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in read_jsonl(a.cand):
            k = mbr_index(r["candidates"], f1)
            f.write(json.dumps({"file_id": r["file_id"], "explanation": r["candidates"][k]}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
