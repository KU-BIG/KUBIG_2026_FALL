r"""[P3 2-5.3] SPEC_MAIN_NC10 (capw, base) 의 전략 월수익을 SJY 04_결과\{capw,base}\strategy_returns.csv 와 대조.
- 전략별: 최대 절대 차이, 상관, SR(우리), SR(SJY), 차이
- 원인 분리: SJY factor_panel(v, mu, y)·pc_panel(lam) 과 우리 덤프의 v, mu, y, lam_e 를 팩터 × 월로 비교
  (v 가 다른 칸 = jump model 결과가 다른 칸)
- 우리 덤프 두 가지: bm 지연 있음(SPEC_MAIN_NC10, baseline_v4) / 없음(nobmlag, SJY 와 같은 V 정의)
출력: work/results/p3/part2/sjy_compare_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("compute.use_numexpr", False)
ROOT = Path(__file__).resolve().parents[2]
SJY = ROOT / "team/SJY/SJY_작업결과_2026-12-10/04_결과"
OUT = ROOT / "work/results/p3/part2"
RUNS = {"capw": {"bmlag": ROOT / "work/results/baseline_v4/capw_nc10", "nobmlag": ROOT / "work/results/p3/runs/capw_nc10_nobmlag"},
        "base": {"bmlag": ROOT / "work/results/baseline_v4/base_nc10", "nobmlag": ROOT / "work/results/p3/runs/base_nc10_nobmlag"}}


def sr(x):
    x = np.asarray(x, float)
    return x.mean() / x.std(ddof=1) * np.sqrt(12)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    strat_rows, cell_rows, fac_rows = [], [], []
    for s, vars_ in RUNS.items():
        Rs = pd.read_csv(SJY / s / "strategy_returns.csv", index_col=0, parse_dates=True)
        FP = pd.read_csv(SJY / s / "factor_panel.csv", parse_dates=["month"])
        G = pd.read_csv(SJY / s / "pc_panel.csv", index_col="month", parse_dates=True)
        for var, d in vars_.items():
            if not (d / "strategy_returns.csv").exists():
                print("missing", d); continue
            R = pd.read_csv(d / "strategy_returns.csv", index_col=0, parse_dates=True)
            assert R.index.equals(Rs.index), "월 인덱스가 다름"
            for c in [c for c in Rs.columns if not c.startswith("to_")]:
                a, b = R[c].values, Rs[c].values
                ta, tb = R[f"to_{c}"].values[1:], Rs[f"to_{c}"].values[1:]
                strat_rows.append(dict(scheme=s, ours=var, strategy=c, max_abs_diff=float(np.abs(a - b).max()),
                                       corr=float(np.corrcoef(a, b)[0, 1]), SR_ours=sr(a), SR_sjy=sr(b), SR_diff=sr(a) - sr(b),
                                       SR_pre_ours=sr(R[c].loc[:"2025-12"]), SR_pre_sjy=sr(Rs[c].loc[:"2025-12"]),
                                       turnover_ours=float(ta.mean()), turnover_sjy=float(tb.mean()),
                                       months_diff_gt_1e9=int((np.abs(a - b) > 1e-9).sum())))
            D = np.load(d / "oos_dump.npz", allow_pickle=True)
            fac = list(D["factors"])
            tn = pd.to_datetime(D["t_next"])
            P = {c: FP.pivot(index="month", columns="factor", values=c).reindex(index=tn, columns=fac).values for c in ("v", "mu", "y")}
            lam_s = G[[f"lam{j}" for j in range(len(fac))]].reindex(tn).values
            dv = np.abs(D["v"] - P["v"])
            row = dict(scheme=s, ours=var, cells=dv.size,
                       max_abs_diff_mu=float(np.abs(D["mu"] - P["mu"]).max()), max_abs_diff_y=float(np.abs(D["y"] - P["y"]).max()),
                       max_rel_diff_lam=float((np.abs(D["lam_e"] - lam_s) / lam_s).max()),
                       max_abs_diff_v=float(dv.max()), cells_v_diff_gt_1e9=int((dv > 1e-9).sum()),
                       months_with_v_diff=int((dv > 1e-9).any(1).sum()), factors_with_v_diff=int((dv > 1e-9).any(0).sum()))
            cell_rows.append(row)
            if var == "bmlag":
                bad = np.argwhere(dv > 1e-9)
                for i, j in bad:
                    fac_rows.append(dict(scheme=s, month=tn[i].strftime("%Y-%m"), factor=fac[j], v_ours=D["v"][i, j], v_sjy=P["v"][i, j],
                                         bull_ours=bool(D["bull"][i, j]), obj_ours=D["obj"][i, j]))
    S, C, F = pd.DataFrame(strat_rows), pd.DataFrame(cell_rows), pd.DataFrame(fac_rows)
    S.to_csv(OUT / "sjy_compare_strategies.csv", index=False)
    C.to_csv(OUT / "sjy_compare_cells.csv", index=False)
    F.to_csv(OUT / "sjy_compare_v_cells.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200)
    print(C.to_string())
    print(S.round(4).to_string())
    print(F.head(40).to_string())


if __name__ == "__main__":
    main()
