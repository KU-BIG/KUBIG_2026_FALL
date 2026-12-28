"""[P2sim v3 Part D] 한국 점추정치, 후보 2개(ncand 2)와 10개(ncand 10) 나란히. t 값·기각 없음.
- ncand 10 = 덤프의 v (1·1b단계 주 결과). ncand 2 = 덤프의 v2 (같은 실행 안에서 앞 2개 후보 중 최선).
  jm_best 에서 ncand 10 의 앞 두 후보는 random_state 10·S, 10·S+1 이고, ncand 2 는 2·S, 2·S+1 이다. 시드 S = 0 이면 둘 다 0, 1 이고
  빈 국면 대체 난수도 default_rng(0) 에서 같은 순서로 쓰이므로 v2 는 ncand 2 실행의 v 와 같아야 한다 (--verify 로 CA 에서 확인).
- 통계: η_S, η_M, η_T, η_y, 차이 T−S, M−S, M−y; b_D, b_R, b_D − b_R (예상치 M, 순위별 절편); R 위험 몫 (M, S, T; k = 5);
  그리고 Part C 그림 가로선용 M 의 D_k5 SR (CA 만).
사양 CA(주), A, B. 기간 전체(88), pre(78).

사용: python work/code/p2sim_v3_korea.py [--verify]
출력: work/results/p2sim_v3/korea_points_v3.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.config import ROOT, SPEC_CA  # noqa: E402
from pipeline.diagnostics import coords, period_masks  # noqa: E402
from pipeline.estimators import month_fe, rank_fe  # noqa: E402
from pipeline.portfolio import build, risk_share_R, sr_stats  # noqa: E402

RUNS = {"CA": ROOT / "work/results/p1b/runs/CA_s0", "A": ROOT / "work/results/p1/runs/A_s0", "B": ROOT / "work/results/p1/runs/B_s0"}
OUT = ROOT / "work/results/p2sim_v3"


def slope(x, y):
    x, y = x.ravel(), y.ravel()
    x, y = x - x.mean(), y - y.mean()
    return float(x @ y / (x @ x))


def points(D, spec, nc):
    E = coords(D)
    ll = np.log(D["lam_e"])
    L = {k: np.log(v ** 2) for k, v in E.items()}
    rows = []
    for p, mk in period_masks(D["t_next"]).items():
        r = {"spec": spec, "ncand": nc, "period": p}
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
        if spec == "CA":
            r["SR.M.D_k5"] = sr_stats(build(E["M"], D["lam_e"], D["Q"], D["y"], "D", 5)["r"][mk])["SR"]
        rows.append(r)
    return rows


def verify():
    """CA 를 ncand 2 로 다시 돌려 v 가 덤프의 v2 와 같은지 확인 (결과는 저장하지 않음)."""
    from pipeline.data import load_korea
    from pipeline.run import run
    spec = SPEC_CA.with_(ncand=2, do_is=False)
    out = run(spec, load_korea(spec), save=False, verbose=True)
    D = dict(np.load(RUNS["CA"] / "oos_dump.npz", allow_pickle=True))
    v_new, v2 = out["dump"]["v"], D["v2"]
    print(f"verify CA: ncand-2 rerun v vs dump v2: max|diff| = {np.nanmax(np.abs(v_new - v2)):.3e}, "
          f"exactly equal = {np.array_equal(v_new, v2)}; mu equal = {np.array_equal(out['dump']['mu'], D['mu'])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        verify()
    rows = []
    for spec, path in RUNS.items():
        D = dict(np.load(path / "oos_dump.npz", allow_pickle=True))
        rows += points(D, spec, 10)
        D2 = dict(D); D2["v"] = D["v2"]
        rows += points(D2, spec, 2)
    K = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    K.to_csv(OUT / "korea_points_v3.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(K.round(3).to_string(index=False))
