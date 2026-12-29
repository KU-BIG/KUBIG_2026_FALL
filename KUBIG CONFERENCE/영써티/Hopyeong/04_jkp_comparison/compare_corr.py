"""대응 팩터의 롱숏 수익률 상관: 우리(capw, base) vs JKP vw_cap, 2016-07 ~ 2025-12, 월간과 일간.

상관만 본다. JKP 는 3분위·달러·초과수익률, 우리는 10분위·원화라 평균은 비교하지 않는다.
우리 롱숏 = p10 - p1 (p10 = 문헌상 사는 쪽). JKP ret = 원논문 방향의 롱숏.
"""
import pandas as pd

OURS = "../C_2종목영향_재구축"
FILES = {"capw": f"{OURS}/결과/korea_data_factor_capw_44.csv", "base": f"{OURS}/v4/korea_data_factor_v4.csv"}
START, END = "2016-07-01", "2025-12-31"
FREQ = {"M": "monthly", "D": "daily"}


def key(s, f):
    s = pd.to_datetime(s)
    return s.dt.to_period("M") if f == "M" else s


def window(x, f):
    lo, hi = (pd.Period(START, "M"), pd.Period(END, "M")) if f == "M" else (pd.Timestamp(START), pd.Timestamp(END))
    return x[(x.index >= lo) & (x.index <= hi)]


jkp, ours = {}, {}
for f, name in FREQ.items():
    j = pd.read_csv(f"data_raw/[kor]_[all_factors]_[{name}]_[vw_cap].csv")
    j["k"] = key(j.date, f)
    jkp[f] = window(j.pivot(index="k", columns="name", values="ret"), f)
    for w, path in FILES.items():
        d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
        d = d[d.frequency == f].copy()
        d["k"] = key(d.date, f)
        ours[w, f] = window(d.pivot(index="k", columns="factor", values="ls_return_p10_minus_p1"), f)

# 날짜 정렬 검사: 팩터 상관이 같은 날(같은 달)에서 가장 커야 한다
for f in FREQ:
    for factor, name in [("mom12", "ret_12_1"), ("strev", "ret_1_0"), ("value", "be_me")]:
        a, b = ours["base", f][factor], jkp[f][name]
        c = {lag: a.corr(b.shift(lag)) for lag in (-1, 0, 1)}
        print("정렬검사", f, factor, {k: round(v, 3) for k, v in c.items()})
        assert max(c, key=lambda k: c[k]) == 0, ("날짜가 밀림", f, factor, c)

m = pd.read_csv("mapping_table.csv", encoding="utf-8-sig")
rows = []
for r in m[m.jkp_name.notna()].itertuples():
    row = {"factor": r.factor, "jkp_name": r.jkp_name, "판정": r.판정, "방향": r.방향}
    for f, fname in [("M", "월간"), ("D", "일간")]:
        for w in ("capw", "base"):
            if r.factor not in ours[w, f]:
                row[f"{fname}_{w}"], row[f"{fname}_{w}_n"] = None, 0
                continue
            p = pd.concat([ours[w, f][r.factor], jkp[f][r.jkp_name]], axis=1, join="inner").dropna()
            row[f"{fname}_{w}"] = round(p.iloc[:, 0].corr(p.iloc[:, 1]), 3)
            row[f"{fname}_{w}_n"] = len(p)
    rows.append(row)
t = pd.DataFrame(rows)
t.to_csv("correlation_table.csv", index=False, encoding="utf-8-sig")

pd.set_option("display.width", 200)
print(t.sort_values("월간_capw", ascending=False, na_position="last").to_string(index=False))
same = t[t.방향 == "같음"]
cols = ["월간_capw", "월간_base", "일간_capw", "일간_base"]
print("\n방향 같은 팩터의 중앙값\n", same[cols].median().round(3).to_string())
print("\n판정별 중앙값\n", same.groupby("판정")[cols].median().round(3).to_string())
print("\n월간 capw 있는 것 중 구간 수:", {x: int(v) for x, v in pd.cut(same.월간_capw.dropna(), [-1, .3, .5, .7, .9, 1]).value_counts(sort=False).items().__iter__()} if False else pd.cut(same.월간_capw.dropna(), [-1, .3, .5, .7, .9, 1]).value_counts(sort=False).to_dict())
