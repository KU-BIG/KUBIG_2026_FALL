"""JKP 한국(vw_cap) 장기 표본 현황: 팩터별 시작일과 빈 달, 연도별 최소·중앙 n_stocks, 일간 시장 자료의 결측과 이상치.

n_stocks, n_stocks_min 은 JKP 파일의 열 그대로다.
"""
import pandas as pd

R = lambda what, freq: pd.read_csv(f"data_raw/[kor]_[{what}]_[{freq}]_[vw_cap].csv", parse_dates=["date"])
fm, fd, mm, md = R("all_factors", "monthly"), R("all_factors", "daily"), R("mkt", "monthly"), R("mkt", "daily")
mapped = pd.read_csv("mapping_table.csv", encoding="utf-8-sig").dropna(subset=["jkp_name"])
ours = mapped.groupby("jkp_name").factor.apply(lambda s: " ".join(s))

# 1) 팩터별 시작일, 빈 달/빈 날, 1994~2025 요약
rows = []
for name, g in fm.groupby("name"):
    d = fd[fd["name"] == name]
    p = g[g.date >= "1994-01-01"]
    gm = pd.period_range(g.date.min(), g.date.max(), freq="M").difference(g.date.dt.to_period("M"))
    days = md.date[(md.date >= d.date.min()) & (md.date <= d.date.max())]
    rows.append({"jkp_name": name, "우리 팩터": ours.get(name, ""), "월간 시작": g.date.min().date(), "일간 시작": d.date.min().date(),
                 "끝": g.date.max().date(), "빈 달": len(gm), "빈 거래일": int((~days.isin(d.date)).sum()),
                 "1994~ 월수(384 중)": len(p), "n_stocks 최소": p.n_stocks.min(), "n_stocks 중앙": p.n_stocks.median(),
                 "n_stocks_min 최소": p.n_stocks_min.min(), "n_stocks_min 중앙": p.n_stocks_min.median(),
                 "월간 |ret| 최대": round(p.ret.abs().max(), 3)})
s = pd.DataFrame(rows)
s.to_csv("status_by_factor.csv", index=False, encoding="utf-8-sig")

# 2) 팩터 x 연도
y = fm[fm.date.dt.year.between(1994, 2025)].assign(year=lambda x: x.date.dt.year)
y = y.groupby(["name", "year"]).agg(months=("ret", "size"), n_stocks_min_of_year=("n_stocks", "min"),
                                    n_stocks_median=("n_stocks", "median"), n_leg_min=("n_stocks_min", "min"),
                                    n_leg_median=("n_stocks_min", "median")).reset_index()
y.to_csv("n_stocks_by_year.csv", index=False, encoding="utf-8-sig")

# 3) 일간 시장 자료: 연도별
k = md[md.date.dt.year.between(1994, 2025)].sort_values("date").assign(year=lambda x: x.date.dt.year)
a = k.groupby("year").agg(거래일=("ret", "size"), 결측=("ret", lambda x: int(x.isna().sum())), 토요일=("date", lambda x: int((x.dt.dayofweek == 5).sum())),
                          수익0=("ret", lambda x: int((x == 0).sum())), 최저=("ret", "min"), 최고=("ret", "max"),
                          절대값10pct초과=("ret", lambda x: int((x.abs() > 0.10).sum())), n_stocks_최소=("n_stocks", "min"))
a["연변동성"] = k.groupby("year").ret.std() * 252 ** 0.5
a["최장 공백(일)"] = k.date.diff().dt.days.groupby(k.year).max()
comp = (1 + k.set_index("date").ret).groupby(lambda t: t.to_period("M")).prod() - 1
mret = mm.set_index(mm.date.dt.to_period("M")).ret.reindex(comp.index)
a["일간복리-월간 최대차"] = (comp - mret).abs().groupby(comp.index.year).max()
a.round(4).to_csv("market_daily_by_year.csv", encoding="utf-8-sig")

pd.set_option("display.width", 220)
print("중복 행", fd.duplicated(["name", "date"]).sum(), fm.duplicated(["name", "date"]).sum(), "| ret 결측", fd.ret.isna().sum(), fm.ret.isna().sum())
print(a.round(3).to_string())
print("\n시장 일간 상하위 8일\n", pd.concat([k.nsmallest(8, "ret"), k.nlargest(8, "ret")])[["date", "ret", "n_stocks"]].to_string(index=False))
print("\n시작 연도 분포(153개)", pd.to_datetime(s["월간 시작"]).dt.year.value_counts().sort_index().to_dict())
s2 = s[s["우리 팩터"] != ""]
print("\n대응 팩터", len(s2)); print(s2.drop(columns=["일간 시작", "끝"]).sort_values("월간 시작").to_string(index=False))
ym = y[y["name"].isin(s2.jkp_name)]
print("\n대응 팩터의 연도별: 다리 최소 종목수(n_stocks_min)", ym.groupby("year").agg(팩터수=("name", "size"), 최소=("n_leg_min", "min"), 중앙=("n_leg_median", "median"), 총종목_최소=("n_stocks_min_of_year", "min"), 총종목_중앙=("n_stocks_median", "median"), 다리10미만_팩터=("n_leg_min", lambda x: int((x < 10).sum()))).to_string())
big = fd[(fd.date >= "1994-01-01") & (fd.ret.abs() > 0.15)]
print("\n일간 |ret|>15% 건수", len(big), big.date.dt.year.value_counts().sort_index().to_dict(), "\n", big.reindex(big.ret.abs().sort_values(ascending=False).index).head(10)[["name", "date", "ret", "n_stocks", "n_stocks_min"]].to_string(index=False))
