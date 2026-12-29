"""월간 상관이 2016-07~2025-12 안에서 한 기간에 치우쳤는지 본다. 114개월을 앞 57개월(2016-07~2021-03)과 뒤 57개월(2021-04~2025-12)로 나눠
각각의 상관을 구하고, 두 상관이 같다는 가정을 Fisher z 로 검정한다(독립 표본으로 간주, 유의수준 5%).
결과: split_stability.csv (capw 와 base). 읽는 자료는 compare_corr.py 와 같다.
"""
import numpy as np
import pandas as pd

OURS = "../C_2종목영향_재구축"
FILES = {"capw": f"{OURS}/결과/korea_data_factor_capw_44.csv", "base": f"{OURS}/v4/korea_data_factor_v4.csv"}
j = pd.read_csv("data_raw/[kor]_[all_factors]_[monthly]_[vw_cap].csv")
j["k"] = pd.to_datetime(j.date).dt.to_period("M")
J = j.pivot(index="k", columns="name", values="ret")
m = pd.read_csv("mapping_table.csv", encoding="utf-8-sig")
m = m[m.jkp_name.notna()]
lo, mid, hi = pd.Period("2016-07", "M"), pd.Period("2021-03", "M"), pd.Period("2025-12", "M")
rows = []
for w, path in FILES.items():
    d = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)
    d = d[d.frequency == "M"].copy()
    d["k"] = pd.to_datetime(d.date).dt.to_period("M")
    O = d.pivot(index="k", columns="factor", values="ls_return_p10_minus_p1")
    for r in m.itertuples():
        if r.factor not in O:
            continue
        p = pd.concat([O[r.factor], J[r.jkp_name]], axis=1, join="inner").dropna()
        p = p[(p.index >= lo) & (p.index <= hi)]
        a, b = p[p.index <= mid], p[p.index > mid]
        ra, rb, rf = a.iloc[:, 0].corr(a.iloc[:, 1]), b.iloc[:, 0].corr(b.iloc[:, 1]), p.iloc[:, 0].corr(p.iloc[:, 1])
        z = (np.arctanh(ra) - np.arctanh(rb)) / np.sqrt(1 / (len(a) - 3) + 1 / (len(b) - 3))
        rows.append(dict(가중=w, factor=r.factor, jkp_name=r.jkp_name, 방향=r.방향, 전체=round(rf, 3), 앞절반=round(ra, 3), 뒤절반=round(rb, 3),
                         차이=round(rb - ra, 3), 월수_앞=len(a), 월수_뒤=len(b), z=round(z, 2), 유의=abs(z) > 1.96))
t = pd.DataFrame(rows)
t.to_csv("split_stability.csv", index=False, encoding="utf-8-sig")
pd.set_option("display.width", 220)
for w in FILES:
    s = t[(t.가중 == w) & (t.방향 == "같음")]
    print(f"\n[{w}] 방향 같은 {len(s)}쌍: 앞절반 중앙값 {s.앞절반.median():.2f}, 뒤절반 중앙값 {s.뒤절반.median():.2f}, 유의한 차이 {int(s.유의.sum())}쌍,",
          f"|차이| 중앙값 {s.차이.abs().median():.2f}, 최대 {s.차이.abs().max():.2f}")
    print("  유의한 쌍:", s[s.유의][["factor", "앞절반", "뒤절반"]].to_dict("records"))
s = t[(t.가중 == "capw") & (t.전체 >= 0.7) & (t.방향 == "같음")]
print("\ncapw 전체 0.7 이상 쌍의 절반별 상관:"); print(s[["factor", "jkp_name", "전체", "앞절반", "뒤절반", "유의"]].to_string(index=False))
