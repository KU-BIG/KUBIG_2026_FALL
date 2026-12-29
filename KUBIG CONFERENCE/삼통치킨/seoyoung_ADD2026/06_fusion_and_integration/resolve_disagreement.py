#!/usr/bin/env python3
"""[구현만, 실험 검증 전] 방식 C: 두 판정기(A, B)가 일치하면 확정, 다르면 TTA 변형에서 더 일관된 쪽을 따름.

각 모델에 대해 <model>/orig.jsonl, <model>/noise.jsonl, <model>/mp3.jsonl, <model>/resample.jsonl (file_id, score, label)이 필요해요.
불일치 클립에서 '변형 사이에 판정이 덜 흔들리는 모델'의 원본 판정을 채택 (동률이면 점수 마진(임계값에서 떨어진 정도)이 큰 쪽).
한계: 둘 다 일관되게 틀리는 경우는 못 잡아요.
    python resolve_disagreement.py --a-dir scores/D006w --b-dir scores/LALM --out merged.jsonl
"""
import argparse
from pathlib import Path

from importlib import import_module  # noqa: F401
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl  # noqa: E402

VARS = ("noise", "mp3", "resample")


def load(d):
    out = {}
    for v in ("orig",) + VARS:
        out[v] = {r["file_id"]: r for r in read_jsonl(Path(d) / f"{v}.jsonl")}
    return out


def instability(M, i):
    base = M["orig"][i]["label"]
    return sum(M[v][i]["label"] != base for v in VARS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-dir", required=True)
    ap.add_argument("--b-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    A, B = load(a.a_dir), load(a.b_dir)
    n_dis = n_a = n_b = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        import json
        for i in sorted(A["orig"]):
            la, lb = A["orig"][i]["label"], B["orig"][i]["label"]
            if la == lb:
                lab, who = la, "agree"
            else:
                n_dis += 1
                ia, ib = instability(A, i), instability(B, i)
                if ia < ib or (ia == ib and abs(A["orig"][i].get("score", 0)) >= abs(B["orig"][i].get("score", 0))):
                    lab, who = la, "A"; n_a += 1
                else:
                    lab, who = lb, "B"; n_b += 1
            f.write(json.dumps({"file_id": i, "label": lab, "decided_by": who}, ensure_ascii=False) + "\n")
    print(f"불일치 {n_dis}개 (A 채택 {n_a}, B 채택 {n_b})")


if __name__ == "__main__":
    main()
