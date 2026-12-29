#!/usr/bin/env python3
"""[구현만, 실험 검증 전] 방식 B: 두 모델의 점수를 보정(temperature scaling)한 뒤 가중합하고,
'최악 조건 균형정확도'가 최대가 되는 가중치를 stress 세트들에서 고르기.

원칙 (docs/add2026_ideation.md 4~5절):
  - 가중치는 원본 dev가 아니라 stress 세트들(+dev_aug)로 정한다 (원본 dev는 둘 다 100%라 변별력이 없음)
  - 코덱/전화 대역 홀드아웃은 맞추는 데 쓰지 않고 마지막 검증에만 쓴다 (--holdout)
  - eval은 쓰지 않는다

입력: 세트별 점수 파일. 각 모델 m, 세트 s마다  <dir>/<m>/<s>.jsonl  (file_id, score), 라벨은 dev 라벨.
    python fuse_scores.py --labels ../data/labels/dev_labels.jsonl --a-dir scores/D006 --b-dir scores/LALM \
        --fit-sets dev_aug v3_chain v3_hardnoise ab_reverb --holdout dev_codec_opus dev_telephone
점수 방향: 클수록 real. (LALM은 Decision 토큰의 real-fake 로짓 차이를 쓰면 됨)
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl, read_labels  # noqa: E402


def load_scores(path, ids):
    d = {r["file_id"]: r["score"] for r in read_jsonl(path)}
    return np.array([d[i] for i in ids], dtype=float)


def fit_temperature(s, y, grid=np.geomspace(0.05, 20, 80)):
    """점수를 s/T로 바꿨을 때 로지스틱 손실(y=1이 real)이 최소인 T."""
    best, bt = np.inf, 1.0
    for T in grid:
        z = s / T
        loss = np.mean(np.logaddexp(0, -np.where(y == 1, z, -z)))
        if loss < best:
            best, bt = loss, T
    return bt


def ba(score, y, thr=0.0):
    p = score >= thr
    return 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--a-dir", type=Path, required=True)
    ap.add_argument("--b-dir", type=Path, required=True)
    ap.add_argument("--a-thr", type=float, default=0.0, help="A 모델의 자체 임계값 (점수에서 빼 0으로 맞춤)")
    ap.add_argument("--b-thr", type=float, default=0.0)
    ap.add_argument("--fit-sets", nargs="+", required=True)
    ap.add_argument("--holdout", nargs="*", default=[])
    a = ap.parse_args()
    lab = read_labels(a.labels)

    def get(model_dir, thr, sets):
        out = {}
        for s in sets:
            ids = sorted(k["file_id"] for k in read_jsonl(model_dir / f"{s}.jsonl"))
            y = np.array([lab[i] == "real" for i in ids]).astype(int)
            out[s] = (ids, load_scores(model_dir / f"{s}.jsonl", ids) - thr, y)
        return out

    A, B = get(a.a_dir, a.a_thr, a.fit_sets), get(a.b_dir, a.b_thr, a.fit_sets)
    sa = np.concatenate([A[s][1] for s in a.fit_sets]); sb = np.concatenate([B[s][1] for s in a.fit_sets])
    y = np.concatenate([A[s][2] for s in a.fit_sets])
    Ta, Tb = fit_temperature(sa, y), fit_temperature(sb, y)
    print(f"temperature  A={Ta:.3f}  B={Tb:.3f}")

    rows = []
    for w in np.linspace(0, 1, 21):
        worst = min(ba(w * A[s][1] / Ta + (1 - w) * B[s][1] / Tb, A[s][2]) for s in a.fit_sets)
        mean = np.mean([ba(w * A[s][1] / Ta + (1 - w) * B[s][1] / Tb, A[s][2]) for s in a.fit_sets])
        rows.append((w, worst, mean))
        print(f"w_A={w:.2f}  최악 BA {worst:.4f}  평균 BA {mean:.4f}")
    w_best = max(rows, key=lambda r: (r[1], r[2]))[0]
    print("선택된 가중치 w_A =", round(w_best, 2), "(최악 조건 BA 최대, 동률이면 평균 BA)")

    if a.holdout:                                                  # 마지막 검증에만 사용
        H_A, H_B = get(a.a_dir, a.a_thr, a.holdout), get(a.b_dir, a.b_thr, a.holdout)
        for s in a.holdout:
            f = w_best * H_A[s][1] / Ta + (1 - w_best) * H_B[s][1] / Tb
            print(f"[holdout] {s}: A단독 {ba(H_A[s][1], H_A[s][2]):.4f} | B단독 {ba(H_B[s][1], H_B[s][2]):.4f} | 융합 {ba(f, H_A[s][2]):.4f}")


if __name__ == "__main__":
    main()
