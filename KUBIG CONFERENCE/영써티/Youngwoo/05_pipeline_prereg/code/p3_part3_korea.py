r"""[P3 Part 3] 한국 점추정치 재계산 (탐색). 가중 4종 × ncand {2, 10} × 시드 0. 시뮬레이션 분포와 비교하지 않는다.
기간: full (88개월, 2019-07~2026-10), pre2026 (78개월, 2019-07~2025-12), y2026 (10개월, 기술통계)
1. 결합 통계 묶음 (프로토콜 6.1): b_D − b_R, b_R, ΔR 몫 = R 몫(M) − R 몫(S) (k = 5), M D_k5 SR
2. 기술통계 (6.3): η_S, η_M, η_T, η_y, 차이 T − S, M − S, M − y, SJY 진단, 실시간–사후 κ
3. 성과표: {S, M, T} × {full, D_k5, R_k5, D_k10} 의 SR, 실현 sd(목표 1), 회전율(z)
4. 보정 목표 (4.2): capw 의 η_S, η_y, S 의 R 몫 (k = 5)
5. 2026 집중도: 팩터 일별 롱숏을 삼성전자·SK하이닉스 일별 수익에 회귀한 R²
덧붙임: 고유벡터 부호 규약(eigh 그대로 대 SJY 의 달마다 최대 절댓값 양수 고정)에 따른 b_D, b_R 차이
입력: work/results/baseline_v4/{capw,base}_nc{2,10}, work/results/p3/runs/{ex2,capshare}_nc{2,10}, daily_panel.npz(읽기만)
출력: work/results/p3/part3/*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import PERIODS, SPEC_BY_SCHEME  # noqa: E402
from pipeline.data import load_data  # noqa: E402
from pipeline.diagnostics import coords, compute_stats, period_masks  # noqa: E402
from pipeline.estimators import mz_interaction  # noqa: E402
from pipeline.portfolio import build, pc_coords, turnover_z  # noqa: E402

OUT = ROOT / "work/results/p3/part3"
SCHEMES = ("capw", "base", "ex2", "capshare")
PER = ("full", "pre2026", "y2026")
COLS = [f"{s}_nc{n}" for n in (2, 10) for s in SCHEMES]          # capw_nc2 가 맨 앞


def run_dir(name):
    s = name.split("_")[0]
    return ROOT / ("work/results/baseline_v4" if s in ("capw", "base") else "work/results/p3/runs") / name


def load_out(name):
    d = run_dir(name)
    D = np.load(d / "oos_dump.npz", allow_pickle=True)
    IS = np.load(d / "is_dump.npz", allow_pickle=True)
    return dict(dump={k: D[k] for k in D.files}, is_={k: IS[k] for k in IS.files})


def sjy_signfix(Q):
    """SJY run_mvp.py: 달마다 각 열의 최대 절댓값 원소가 양수가 되게."""
    N = Q.shape[1]
    idx = np.abs(Q).argmax(1)                                        # (T, N)
    sg = np.sign(np.take_along_axis(Q, idx[:, None, :], 1))[:, 0, :]
    return Q * sg[:, None, :]


def perf(D, mk):
    """{S, M, T} × {full, D_k5, R_k5, D_k10}: SR, 실현 sd, 평균 회전율(z, 기간 안 달; 첫 달 0 제외)."""
    E = coords(D)
    rows = {}
    for x in ("S", "M", "T"):
        for proj, k in (("full", None), ("D", 5), ("R", 5), ("D", 10)):
            b = build(E[x], D["lam_e"], D["Q"], D["y"], proj, k)
            r = b["r"][mk]
            to = turnover_z(b["w"])
            tom = to.copy(); tom[0] = np.nan
            nm = f"{x}.{proj if proj == 'full' else f'{proj}_k{k}'}"
            rows[f"SR.{nm}"] = r.mean() / r.std(ddof=1) * np.sqrt(12)
            rows[f"sd.{nm}"] = r.std(ddof=1)
            rows[f"TO.{nm}"] = np.nanmean(tom[mk])
    return rows


def sign_sensitivity(D, mk):
    E = coords(D)
    Qf = sjy_signfix(D["Q"])
    eM, ey = pc_coords(Qf, D["v"]), pc_coords(Qf, D["y"])
    raw = mz_interaction(E["M"][mk], E["y"][mk], range(5), range(5, 44), 0)
    fix = mz_interaction(eM[mk], ey[mk], range(5), range(5, 44), 0)
    # 달 사이 부호 뒤집힘: q_{i,t}′ q_{i,t−1} < 0 인 비율 (상위 5축, 나머지)
    dots = np.einsum("tij,tij->tj", D["Q"][1:], D["Q"][:-1])
    dots_f = np.einsum("tij,tij->tj", Qf[1:], Qf[:-1])
    return {"raw.b_D": raw["b_D"], "raw.b_R": raw["b_R"], "raw.diff": raw["diff"],
            "sjyfix.b_D": fix["b_D"], "sjyfix.b_R": fix["b_R"], "sjyfix.diff": fix["diff"],
            "flip_rate.raw.PC1-5": float((dots[:, :5] < 0).mean()), "flip_rate.raw.PC6-44": float((dots[:, 5:] < 0).mean()),
            "flip_rate.sjyfix.PC1-5": float((dots_f[:, :5] < 0).mean()), "flip_rate.sjyfix.PC6-44": float((dots_f[:, 5:] < 0).mean())}


def korea_stats():
    long_rows = []
    for name in COLS:
        out = load_out(name)
        st = compute_stats(out, periods=PER)
        D = out["dump"]
        masks = period_masks(D["t_next"], PER)
        for p, mk in masks.items():
            st[f"{p}.dR5"] = st[f"{p}.Rshare5.M"] - st[f"{p}.Rshare5.S"]
            for k, v in perf(D, mk).items():
                st[f"{p}.perf.{k}"] = v
            for k, v in sign_sensitivity(D, mk).items():
                st[f"{p}.sign.{k}"] = v
            st[f"{p}.months"] = int(mk.sum())
        for k, v in st.items():
            long_rows.append(dict(run=name, stat=k, value=v))
        print("done", name, flush=True)
    L = pd.DataFrame(long_rows)
    W = L.pivot(index="stat", columns="run", values="value")[COLS]
    return L, W


# ---------------- 5. 2026 집중도 ----------------
def r2(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    b = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    e = y[ok] - X[ok] @ b
    return 1 - e.var() / y[ok].var(), int(ok.sum())


def concentration():
    z = np.load(ROOT / "daily_panel.npz", allow_pickle=True)
    dates = pd.to_datetime(z["dates"]); codes = list(z["codes"]); RET = z["ret"]
    rS = pd.Series(RET[:, codes.index("005930")], index=dates)
    rK = pd.Series(RET[:, codes.index("000660")], index=dates)
    windows = {"pre (2019-07~2025-12)": ("2019-07-01", "2025-12-31"), "pre_long (2016-07~2025-12)": ("2016-07-01", "2025-12-31"),
               "2026 (01~10)": ("2026-01-01", "2026-10-31")}
    rows = []
    for s in SCHEMES:
        d = load_data(SPEC_BY_SCHEME[s])
        ls = d.ls_d
        a, b = rS.reindex(ls.index), rK.reindex(ls.index)
        miss = int(a.isna().sum() + b.isna().sum())
        for wname, (lo, hi) in windows.items():
            mk = (ls.index >= lo) & (ls.index <= hi)
            for f in ls.columns:
                v, n = r2(ls[f].values[mk], [a.values[mk], b.values[mk]])
                rows.append(dict(scheme=s, window=wname, factor=f, R2=v, n=n, missing_stock_days=miss))
    R = pd.DataFrame(rows)
    S = R.groupby(["window", "scheme"]).R2.describe(percentiles=[0.25, 0.5, 0.75, 0.9])
    S["n_R2_gt_0.3"] = R.groupby(["window", "scheme"]).R2.apply(lambda x: int((x > 0.3).sum()))
    return R, S


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 20)
    L, W = korea_stats()
    L.to_csv(OUT / "korea_stats_long.csv", index=False)
    W.to_csv(OUT / "korea_stats_wide.csv")
    R, S = concentration()
    R.to_csv(OUT / "concentration_r2_by_factor.csv", index=False)
    S.to_csv(OUT / "concentration_r2_summary.csv")
    print(S.round(3).to_string())
    keys = [k for k in W.index if any(k.startswith(p + ".") for p in PER) and
            any(t in k for t in (".H1.b_R", ".H1.diff", ".dR5", ".SR.M.D_k5", ".eta.", ".Rshare5."))]
    print(W.loc[[k for k in keys if ".t" not in k.split(".")[-1]]].round(3).to_string())
    print(W.loc[[k for k in W.index if k.startswith("kappa") or k.startswith("bull")]].round(3).to_string())


if __name__ == "__main__":
    main()
