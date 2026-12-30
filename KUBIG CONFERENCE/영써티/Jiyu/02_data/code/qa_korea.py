"""팀원이 만든 한국 팩터 포트폴리오(data/korea_ft, korea_ft_daily) 검수. 읽기 전용."""
import glob, os
import numpy as np
import pandas as pd

D = "data"
US = "data/reference/us_ft_monthly/FT-17APR19-monthly"
P = [f"p{i}" for i in range(1, 11)]


def load(path, daily=False):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y" if daily else "%m/%Y")
    return df.set_index("date")


def factors(folder):
    return sorted({os.path.basename(f).split("_", 1)[1][:-4] for f in glob.glob(f"{folder}/*.csv")})


names = pd.read_csv(f"{D}/04_factors/name_map.csv")
orig = pd.read_csv("data/reference/factor_specs/original_50_factors.csv")["Short Name"]
kr, krd, us = factors(f"{D}/04_factors/monthly"), factors(f"{D}/04_factors/daily"), factors(US)
print("## 커버리지")
print("korea_ft 팩터:", len(kr), "| daily:", len(krd), "| US:", len(us))
print("name_map에 있는데 파일 없음:", sorted(set(names.short_name) - set(kr)))
print("파일 있는데 name_map에 없음:", sorted(set(kr) - set(names.short_name)))
print("monthly↔daily 불일치:", sorted(set(kr) ^ set(krd)))
print("50개 중 빠진 팩터:", sorted(set(orig) - set(kr)))
print("daily bmc10 파일 수:", len(glob.glob(f"{D}/04_factors/daily/bmc10_*")))

print("\n## 파일별 이상치 (문제 있는 것만 출력)")
issues = []
for folder, daily in [(f"{D}/04_factors/monthly", False), (f"{D}/04_factors/daily", True)]:
    for f in sorted(glob.glob(f"{folder}/*.csv")):
        kind = os.path.basename(f).split("_")[0]
        df = load(f, daily)
        x = df[P]
        msg = []
        if list(df.columns) != P: msg.append(f"컬럼 {list(df.columns)}")
        if df.index.duplicated().any(): msg.append(f"중복날짜 {df.index.duplicated().sum()}")
        if not df.index.is_monotonic_increasing: msg.append("날짜 정렬 안됨")
        if not daily:
            gaps = pd.period_range(df.index.min(), df.index.max(), freq="M").difference(df.index.to_period("M"))
            if len(gaps): msg.append(f"빠진 월 {len(gaps)}")
        nan = int(x.isna().sum().sum())
        if nan: msg.append(f"NaN {nan}")
        if np.isinf(x.values).any(): msg.append("inf")
        if kind == "ret10":
            if (x.abs() > (0.3 if daily else 1.0)).any().any(): msg.append(f"극단수익률 max|r|={x.abs().max().max():.2f}")
        if kind == "n10":
            if (x < 10).any().any(): msg.append(f"종목수<10 셀 {(x < 10).sum().sum()} (min {int(x.min().min())})")
        if kind in ("totalme10", "bmc10") and (x <= 0).any().any(): msg.append("0 이하 값")
        if kind == "bmc10" and (x > 20).any().any(): msg.append(f"BM>20 max={x.max().max():.1f}")
        if msg: issues.append((f, msg))
        if len(x.drop_duplicates()) < len(x) * 0.9 and kind == "ret10": issues.append((f, ["같은 행 반복 다수"]))
for f, m in issues: print(f.replace(D + "/", ""), "→", "; ".join(m))
if not issues: print("없음")

print("\n## 기간")
r = load(f"{D}/04_factors/monthly/ret10_size.csv")
rd = load(f"{D}/04_factors/daily/ret10_size.csv", True)
print("monthly:", r.index.min().date(), "~", r.index.max().date(), len(r), "개월")
print("daily:", rd.index.min().date(), "~", rd.index.max().date(), len(rd), "일")
spans = {fac: (load(f"{D}/04_factors/monthly/ret10_{fac}.csv").index.min(), load(f"{D}/04_factors/monthly/ret10_{fac}.csv").index.max()) for fac in kr}
print("팩터별 시작/끝이 다른 경우:", {k: (a.date(), b.date()) for k, (a, b) in spans.items() if (a, b) != (r.index.min(), r.index.max())} or "없음")

print("\n## daily 복리 ↔ monthly 수익률 일치 (ret10, p1~p10 평균 절대오차)")
bad = []
for fac in sorted(set(kr) & set(krd)):
    m = load(f"{D}/04_factors/monthly/ret10_{fac}.csv")
    d = load(f"{D}/04_factors/daily/ret10_{fac}.csv", True)
    comp = (1 + d[P]).groupby(d.index.to_period("M")).prod() - 1
    m.index = m.index.to_period("M")
    j = m[P].join(comp, rsuffix="_d", how="inner")
    err = np.mean([np.abs(j[p] - j[p + "_d"]).mean() for p in P])
    if err > 0.005: bad.append((fac, round(err, 4)))
print("오차 0.5%p 초과:", bad or "없음")

print("\n## 팩터 간 중복 (ret10이 사실상 같은 파일)")
R = {fac: load(f"{D}/04_factors/monthly/ret10_{fac}.csv")[P] for fac in kr}
ls = pd.DataFrame({k: v.p10 - v.p1 for k, v in R.items()})
c = ls.corr().where(np.triu(np.ones((len(kr),) * 2), 1).astype(bool)).stack()
print(c[c.abs() > 0.97].round(3).to_string() if (c.abs() > 0.97).any() else "없음")

print("\n## long-short(p10-p1) 연환산 평균 / 샤프 vs 미국 (같은 기간 아님, 부호만 참고)")
rows = []
for fac in kr:
    k = ls[fac]
    u = load(f"{US}/ret10_{fac}.csv") if fac in us else None
    um = (u.p10 - u.p1).mean() * 12 if u is not None else np.nan
    rows.append((fac, k.mean() * 12, k.mean() / k.std() * np.sqrt(12), um))
t = pd.DataFrame(rows, columns=["factor", "KR_mean", "KR_SR", "US_mean"]).set_index("factor").round(3)
t["부호반대"] = np.sign(t.KR_mean) != np.sign(t.US_mean)
print(t.sort_values("KR_SR").to_string())

print("\n## 미국 파일과 형식 비교")
u = pd.read_csv(f"{US}/ret10_size.csv", nrows=2)
k = pd.read_csv(f"{D}/04_factors/monthly/ret10_size.csv", nrows=2)
print("컬럼 동일:", list(u.columns) == list(k.columns), "| 날짜 예시 US", u.date[0], "KR", k.date[0])

print("\n## ECOS")
for f in sorted(glob.glob(f"{D}/05_macro/*.csv")):
    if "name_map" in f: continue
    e = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
    col = e.columns[0]
    print(os.path.basename(f), e.index.min().date(), "~", e.index.max().date(), len(e), "행",
          "| NaN", int(e[col].isna().sum()), "| 범위", e[col].min(), "~", e[col].max(),
          "| 중복날짜", int(e.index.duplicated().sum()))
