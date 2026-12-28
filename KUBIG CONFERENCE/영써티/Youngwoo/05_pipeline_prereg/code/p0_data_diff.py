"""[P0] D-3 원인 찾기: SJY 결과의 사후 국면 라벨로 지금 자료의 z 국면 평균을 다시 계산해, SJY regime_stats 와 팩터별로 대조.
z_j 는 그 팩터 자기 일별 롱숏과 시장수익만으로 정해지므로, 평균이 (반올림 3자리까지) 같으면 그 팩터의 일별 자료가 같다고 본다."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from run_mvp import ROOT, adjust, load
SJY = ROOT / "SJY" / "국면탐색_분석" / "results"
d = load("daily"); ls, mkt = d["ls"], d["mkt"]
beta, sd = adjust(ls, mkt, ls.index)
Z = (ls - np.outer(mkt, beta)) / sd
rows = []
for tag in ("regimes_lam10", "regimes_lam10_vs", "regimes_lam50"):
    S = pd.read_csv(SJY / tag / "regimes_insample.csv", index_col=0, parse_dates=True)
    st = pd.read_csv(SJY / tag / "regime_stats.csv", index_col=0)
    assert (S.index == Z.index).all(), "date mismatch"
    for c in S.columns:
        bull = Z[c][S[c] == 1].mean() * np.sqrt(21); bear = Z[c][S[c] == 0].mean() * np.sqrt(21)
        rows.append({"run": tag, "factor": c, "bull_SJY": st.loc[c, "bull_mean_mo"], "bull_now": round(bull, 3),
                     "bear_SJY": st.loc[c, "bear_mean_mo"], "bear_now": round(bear, 3)})
D = pd.DataFrame(rows)
D["match"] = (np.abs(D.bull_SJY - D.bull_now) <= 0.0015) & (np.abs(D.bear_SJY - D.bear_now) <= 0.0015)
D.to_csv(ROOT / "work" / "results" / "p0_data_diff.csv", index=False)
p = D.pivot(index="factor", columns="run", values="match")
print("SJY column order:", list(pd.read_csv(SJY / "regimes_lam10" / "regimes_insample.csv", nrows=0).columns[1:]))
print("days", len(Z), "factors matching in all 3 runs:", int(p.all(1).sum()), "/", len(p))
print("mismatching factors:\n", D[~D.match].sort_values(["factor", "run"]).to_string())
src = pd.read_csv(ROOT / "korea_data_factor.csv", usecols=["factor", "factor_source"]).drop_duplicates().set_index("factor").factor_source
print("\nsource of mismatching:", src.reindex(sorted(set(D[~D.match].factor))).to_dict())
print("SJY_v3_new6 factors:", sorted(src[src == "SJY_v3_new6"].index))
