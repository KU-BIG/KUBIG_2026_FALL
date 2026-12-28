"""B. 자료 점검 2: bm 단위, totalme 시점, 시장수익률 대조. 사용: 루트에서 실행"""
import numpy as np, pandas as pd
f = pd.read_csv("korea_data_factor.csv", dtype={"month": str})
M = f[f.frequency == "M"]
print("bm_p1 describe\n", M[["bm_p1", "bm_p10", "bm_spread_p10_minus_p1", "bm_signal_lag1_month"]].describe().round(3).to_string())
print("bm<=0 count", (M[[f"bm_p{i}" for i in range(1, 11)]] <= 0).sum().sum())
x = M[M.factor == "value"][["month", "bm_spread_p10_minus_p1", "bm_signal_lag1_month", "bm_signal_lag2_month"]].head(5); print(x.to_string())
# totalme timing: compare totalme_{t+1}/totalme_t with 1+ret_t vs 1+ret_{t+1}, within size p5 daily
s = f[(f.frequency == "D") & (f.factor == "size")].set_index("date").sort_index()
for p in (1, 5, 10):
    g = s[f"totalme_p{p}"].pct_change().shift(-1)
    print(f"size p{p}: corr(dME_next, ret_t)={g.corr(s[f'ret_p{p}']):.3f}  corr(dME_next, ret_t+1)={g.corr(s[f'ret_p{p}'].shift(-1)):.3f}")
# market as in code: sum(r*me)/sum(me) over size deciles
r = s[[f"ret_p{i}" for i in range(1, 11)]].values; me = s[[f"totalme_p{i}" for i in range(1, 11)]].values
mkt = pd.Series((r * me).sum(1) / me.sum(1), index=pd.to_datetime(s.index))
z = np.load("daily_panel.npz", allow_pickle=True)
dates = pd.to_datetime(z["dates"]); R = z["ret"]; ME = z["mktcap"]; A = z["adj"]
print("panel ret NaN share", np.isnan(R).mean().round(3), "mktcap NaN share", np.isnan(ME).mean().round(3), "adj sample", np.nanpercentile(A, [1, 50, 99]))
print("panel dates", dates.min().date(), dates.max().date())
MEl = np.vstack([np.full(ME.shape[1], np.nan), ME[:-1]])
ok = ~np.isnan(R) & ~np.isnan(MEl)
vw = pd.Series(np.where(ok, R * MEl, 0).sum(1) / np.where(ok, MEl, 0).sum(1), index=dates)
vw_same = pd.Series(np.where(~np.isnan(R) & ~np.isnan(ME), R * ME, 0).sum(1) / np.where(~np.isnan(R) & ~np.isnan(ME), ME, 0).sum(1), index=dates)
ew = pd.Series(np.nanmean(R, 1), index=dates)
j = mkt.index.intersection(dates)
j = j[j >= "2016-07-01"]
for nm, sr in [("VW lagged cap", vw), ("VW same-day cap", vw_same), ("EW", ew)]:
    print(f"mkt(size deciles) vs panel {nm}: corr={mkt[j].corr(sr[j]):.4f}  mean|diff|={np.abs(mkt[j]-sr[j]).mean():.5f}")
# halts: zero/NaN return with cap present
halt = np.isnan(R) & ~np.isnan(ME)
print("cap present but ret NaN (share of cap-present cells)", round(halt.sum() / (~np.isnan(ME)).sum(), 4))
zero = (R == 0)
print("ret==0 share", round(zero.sum() / (~np.isnan(R)).sum(), 4))
ms = pd.read_csv("monthly_stock.csv", dtype={"isu": str})
print(ms[["ret", "mktcap", "n_days"]].describe().round(3).to_string())
print("months", ms.ym.nunique())
