"""B. 자료 점검 (읽기만). 사용: python work/code/p0_inspect_data.py  (루트에서)"""
import numpy as np, pandas as pd
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 200)
f = pd.read_csv("korea_data_factor.csv", dtype={"month": str})
print(f.shape); print(f.dtypes.to_string())
for c in ["factor_source", "frequency", "baseline_split", "bm_signal_status"]:
    print(c, f[c].value_counts(dropna=False).to_dict())
print("n factors", f.factor.nunique())
g = f.groupby(["frequency", "factor"]).agg(start=("date", "min"), end=("date", "max"), n=("date", "size"),
        na_ls=("ls_return_p10_minus_p1", lambda s: s.isna().sum()), na_bm=("bm_spread_p10_minus_p1", lambda s: s.isna().sum()),
        src=("factor_source", "first"))
print(g.to_string())
# ls = p10-p1 check
d = f.ls_return_p10_minus_p1 - (f.ret_p10 - f.ret_p1)
print("max|ls-(p10-p1)|", np.nanmax(np.abs(d)), "rows with ls na", f.ls_return_p10_minus_p1.isna().sum())
b = f.bm_spread_p10_minus_p1 - (np.log(f.bm_p10) - np.log(f.bm_p1)); b2 = f.bm_spread_p10_minus_p1 - (f.bm_p10 - f.bm_p1)
print("bm_spread vs log diff", np.nanmax(np.abs(b)), "vs raw diff", np.nanmax(np.abs(b2)))
# balanced panel check
for fr in ["D", "M"]:
    x = f[(f.frequency == fr) & (f.factor != "sue")]
    x = x[(x.date >= "2016-07-01") & (x.date <= "2026-10-31")]
    p = x.pivot(index="date", columns="factor", values="ls_return_p10_minus_p1")
    print(fr, "panel", p.shape, "any NA", p.isna().sum().sum(), "dates", p.index.min(), p.index.max())
print(f[f.frequency=="M"].date.head(3).tolist(), f[f.frequency=="M"].month.head(3).tolist())
# size factor: totalme by decile -> market
s = f[(f.factor == "size")]
print(s[["frequency","date","month","ret_p1","ret_p10","totalme_p1","totalme_p10"]].head(3))
print("bm_signal lag cols nonnull", f[["bm_signal_lag1_month","bm_signal_lag2_month"]].notna().sum().to_dict())
m = pd.read_csv("monthly_stock.csv", dtype={"isu": str})
print(m.shape, m.columns.tolist()); print(m.ym.min(), m.ym.max(), "stocks", m.isu.nunique(), "market", m.market.value_counts().to_dict())
print(m.isna().sum().to_string())
z = np.load("daily_panel.npz", allow_pickle=True)
for k in z.files:
    a = z[k]; print(k, a.shape, a.dtype, a[:3] if a.ndim == 1 else "")
