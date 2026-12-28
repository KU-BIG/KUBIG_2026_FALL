"""[P0] B-1 가중 방식 점검: 팩터마다 10분위 수익을 totalme(분위 시가총액)로 가중 평균하면 VW 시장과 같아야 한다(분위 내부가 VW 이면).
같은 분위들의 단순 평균(EW across deciles)과 패널 VW/EW 시장과도 비교."""
import numpy as np, pandas as pd
f = pd.read_csv("korea_data_factor.csv")
f = f[(f.frequency == "D") & (f.date >= "2016-07-01")]
z = np.load("daily_panel.npz", allow_pickle=True)
dates = pd.to_datetime(z["dates"]); R = z["ret"]; ME = z["mktcap"]
MEl = np.vstack([np.full(ME.shape[1], np.nan), ME[:-1]]); ok = ~np.isnan(R) & ~np.isnan(MEl)
with np.errstate(invalid="ignore"):
    vw = pd.Series(np.where(ok, R * MEl, 0).sum(1) / np.where(ok, MEl, 0).sum(1), index=dates)
ew = pd.Series(np.nanmean(R, 1), index=dates)
rows = []
for fac, g in f.groupby("factor"):
    g = g.set_index(pd.to_datetime(g.date)).sort_index()
    r = g[[f"ret_p{i}" for i in range(1, 11)]].values; me = g[[f"totalme_p{i}" for i in range(1, 11)]].values
    agg = pd.Series((r * me).sum(1) / me.sum(1), index=g.index)
    j = agg.index
    rows.append({"factor": fac, "corr_capwavg_vs_panelVW": agg.corr(vw[j]), "mad_capwavg_vs_panelVW": (agg - vw[j]).abs().mean(),
                 "corr_capwavg_vs_panelEW": agg.corr(ew[j]), "mean_n_stocks": g[[f"n_p{i}" for i in range(1, 11)]].sum(1).mean()})
T = pd.DataFrame(rows).set_index("factor")
T.to_csv("work/results/p0_inspect_vw.csv")
print(T.describe().round(4).to_string()); print(T.sort_values("corr_capwavg_vs_panelVW").head(6).round(4).to_string())
