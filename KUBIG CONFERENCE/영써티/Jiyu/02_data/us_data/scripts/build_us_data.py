"""US data check (no performance statistics: no means, SR, regimes, PCA).

Run from project root:  python3 us_data/scripts/build_us_data.py
(a) HKS: daily p1..p10 compounded to months vs monthly original -> tables/hks_daily_vs_monthly.csv
         55 files vs HKS (2020) 50 anomalies                     -> tables/hks_anomaly_map.csv
(b) JKP usa vw_cap daily: long format                             -> jkp/usa_jkp_vw_cap_daily_long.csv.gz
         coverage per factor                                      -> tables/jkp_coverage.csv
"""
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

U = Path("us_data")
T = U / "tables"; T.mkdir(exist_ok=True)
names = (U / "scripts/hks_names.txt").read_text().split()
assert len(names) == 55

# ---------- (a) HKS ----------
rows = []
for f in names:
    m = pd.read_csv(U / f"hks/monthly/ret10_{f}.csv")
    m.index = pd.PeriodIndex(pd.to_datetime(m.pop("date"), format="%m/%Y"), freq="M")
    d = pd.read_csv(U / f"hks/daily/ret10_{f}.csv")
    d.index = pd.to_datetime(d.pop("date"), format="%m/%d/%Y")
    # min_count=1: a month with no daily data stays NaN instead of 0
    dm = (1 + d).groupby(d.index.to_period("M")).prod(min_count=1) - 1
    dm[d.isna().groupby(d.index.to_period("M")).all()] = np.nan
    a, b = m.align(dm, join="outer")
    both = a.notna() & b.notna()
    x, y = a[both].stack(), b[both].stack()
    diff = (x - y).abs()
    rows.append({"file": f, "monthly_start": str(m.index[0]), "monthly_end": str(m.index[-1]),
                 "daily_start": d.index[0].date(), "daily_end": d.index[-1].date(),
                 "months_compared": int(both.any(axis=1).sum()),
                 "months_monthly_only": int((a.notna().any(axis=1) & ~b.notna().any(axis=1)).sum()),
                 "months_daily_only": int((b.notna().any(axis=1) & ~a.notna().any(axis=1)).sum()),
                 "cells_compared": len(x), "corr": x.corr(y),
                 "mean_abs_diff": diff.mean(), "max_abs_diff": diff.max(),
                 "max_diff_month": str(diff.idxmax()[0]) if len(diff) else "",
                 "months_maxdiff_gt_1e-4": int(((a - b).abs() > 1e-4).any(axis=1).sum())})
cmp_ = pd.DataFrame(rows)
cmp_.to_csv(T / "hks_daily_vs_monthly.csv", index=False)

nm = pd.read_csv("data/reference/name_map_us50.csv")
mp = pd.DataFrame({"file_key": names}).merge(nm.rename(columns={"short_name": "file_key", "name": "paper_name",
                                                                "index": "paper_index"}), how="left")
mp["in_hks2020_50"] = mp.paper_index.notna()
mp["files"] = mp.file_key.map(lambda k: f"ret10_{k}.csv; n10_{k}.csv; totalme10_{k}.csv; bmc10_{k}.csv (monthly only)")
mp.sort_values(["in_hks2020_50", "paper_index"], ascending=[False, True]).to_csv(T / "hks_anomaly_map.csv", index=False)
assert mp.in_hks2020_50.sum() == 50

# ---------- (b) JKP ----------
def read_zip(p):
    with zipfile.ZipFile(p) as z:
        (n,) = z.namelist()
        return pd.read_csv(z.open(n), na_values=["na"], parse_dates=["date"])

fac = read_zip(U / "jkp/raw/usa_all_factors_daily_vw_cap.zip")
mkt = read_zip(U / "jkp/raw/usa_mkt_daily_vw_cap.zip")
assert set(fac.columns) == {"location", "name", "freq", "weighting", "direction", "n_stocks", "n_stocks_min", "date", "ret"}
assert not fac.duplicated(["name", "date"]).any()

KR_COLS = pd.read_csv("data/04_factors_long/korea_data_factor_base.csv", nrows=0, encoding="utf-8-sig").columns


def to_long(x, src):
    o = pd.DataFrame(index=x.index, columns=KR_COLS, dtype=float)  # empty columns stay blank
    o["factor_source"] = src
    o["frequency"] = "D"
    o["date"] = x.date.dt.strftime("%Y-%m-%d")
    o["month"] = x.date.dt.strftime("%Y-%m")
    o["factor"] = x.name
    o["ls_return_p10_minus_p1"] = x.ret  # JKP: top tercile minus bottom tercile, already signed by direction
    o["weight_scheme"] = "vw_cap"
    o["jkp_direction"] = x.direction
    o["jkp_n_stocks"] = x.n_stocks
    o["jkp_n_stocks_min"] = x.n_stocks_min
    return o


import gzip  # noqa: E402
nrow = 0
with gzip.GzipFile(U / "jkp/usa_jkp_vw_cap_daily_long.csv.gz", "wb", mtime=0) as gz:  # one factor at a time to bound memory
    for i, (n, g) in enumerate(pd.concat([fac, mkt]).sort_values(["name", "date"]).groupby("name", sort=True)):
        o = to_long(g, "JKP_usa_mkt" if n == "mkt" else "JKP_usa")
        gz.write(o.to_csv(index=False, header=i == 0).encode())
        nrow += len(o)
assert nrow == len(fac) + len(mkt)

days = pd.DatetimeIndex(mkt.date.sort_values().unique())  # calendar = market file trading days
cov = []
for n, g in pd.concat([fac, mkt]).groupby("name"):
    s, e = g.date.min(), g.date.max()
    cal = days[(days >= s) & (days <= e)]
    cov.append({"factor": n, "start": s.date(), "end": e.date(), "rows": len(g),
                "days_missing_vs_mkt_calendar": int((~cal.isin(g.date)).sum()),
                "ret_nan": int(g.ret.isna().sum()),
                "n_stocks_min": g.n_stocks.min(), "n_stocks_min_leg_min": g.n_stocks_min.min(),
                "direction": g.direction.iloc[0]})
pd.DataFrame(cov).to_csv(T / "jkp_coverage.csv", index=False)
print(cmp_[["corr", "mean_abs_diff", "max_abs_diff"]].describe().to_string())
print(len(cov), "JKP series;", nrow, "long rows")
