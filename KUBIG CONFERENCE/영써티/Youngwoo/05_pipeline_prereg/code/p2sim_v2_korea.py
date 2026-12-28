"""[P2sim v2 Part 4] 한국 점추정치 (비교용). 이번 작업 지시의 허용 범위 안에서만 계산한다.
- 새로 만드는 조합 (점추정치만, t·기각 없음): η_M − η_y, b_R(PC6~44 풀링, 순위별 절편, 예상치 M), b_D − b_R.
- 이미 본 값의 재계산: η_S, η_M, η_T, η_y, η_T − η_S, η_M − η_S, b_D(= PC1-5 그룹 b), R 위험 몫(k = 5).
- 표준오차 계산 함수를 쓰지 않는다 (기울기만 직접 계산).
사양: CA(주), A, B. 시드 0. 기간: 전체(88), pre(78).

사용: python work/code/p2sim_v2_korea.py
출력: work/results/p2sim_v2/korea_points.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.config import ROOT  # noqa: E402
from pipeline.diagnostics import coords, period_masks  # noqa: E402
from pipeline.estimators import month_fe, rank_fe  # noqa: E402
from pipeline.portfolio import risk_share_R  # noqa: E402

RUNS = {"CA": ROOT / "work/results/p1b/runs/CA_s0", "A": ROOT / "work/results/p1/runs/A_s0", "B": ROOT / "work/results/p1/runs/B_s0"}


def slope(x, y):
    """평균을 뺀 x, y 의 풀링 OLS 기울기 (점추정치만)."""
    x, y = x.ravel(), y.ravel()
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / (x @ x))


rows = []
for spec, path in RUNS.items():
    D = dict(np.load(path / "oos_dump.npz", allow_pickle=True))
    E = coords(D)
    ll = np.log(D["lam_e"])
    L = {k: np.log(v ** 2) for k, v in E.items()}
    for p, mk in period_masks(D["t_next"]).items():
        r = {"spec": spec, "period": p}
        xc = month_fe(ll[mk])
        for a in ("S", "M", "T", "y"):
            r[f"eta.{a}"] = slope(xc, month_fe(L[a][mk]))
        for a, b in (("T", "S"), ("M", "S"), ("M", "y")):
            r[f"eta.{a}-{b}"] = slope(xc, month_fe(L[a][mk] - L[b][mk]))
        f, y = E["M"][mk], E["y"][mk]
        r["H1.b_D"] = slope(rank_fe(f[:, :5]), rank_fe(y[:, :5]))
        r["H1.b_R"] = slope(rank_fe(f[:, 5:]), rank_fe(y[:, 5:]))
        r["H1.diff"] = r["H1.b_D"] - r["H1.b_R"]
        for a in ("S", "M", "T"):
            r[f"Rshare5.{a}"] = float(risk_share_R(E[a][mk], D["lam_e"][mk], 5).mean())
        rows.append(r)
K = pd.DataFrame(rows)
out = ROOT / "work/results/p2sim_v2"; out.mkdir(parents=True, exist_ok=True)
K.to_csv(out / "korea_points.csv", index=False)
pd.set_option("display.width", 250)
print(K.round(3).to_string(index=False))
