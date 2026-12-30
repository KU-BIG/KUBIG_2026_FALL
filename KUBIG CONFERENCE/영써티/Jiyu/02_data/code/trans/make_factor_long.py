"""JHP 39개(가중 방식별 long csv)와 SJY 5개(age, roa, roe, rome, valuem; build_korea_ft_data.py WEIGHT=... 결과)를 합쳐
팩터 44개 long 파일을 만든다. 형식은 JHP korea_data_factor_{방식}.csv 와 같다.

입력: 조호평 작업 1-3/결과/korea_data_factor_{W}.csv (JHP 39개), 조호평 작업 1-3/v4/korea_data_factor_v4.csv (SJY 5개 행의 틀),
      data/04_factors{,_ex2,_capw,_capshare}/ (SJY 5개 wide)
출력: data/04_factors_long/korea_data_factor_{W}.csv
SJY 5개 행: v4 의 행(메타 열, bm 열)을 그대로 두고 ret, n, totalme, ls 와 weight_scheme 만 바꾼다.
(bm 은 가중 방식과 무관한 원래 계산이라는 JHP 규약을 따른다)
사용: python3 code/trans/make_factor_long.py   (프로젝트 루트)
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JHP = ROOT / "조호평 작업 1-3"
OUT = ROOT / "data" / "04_factors_long"
OUT.mkdir(exist_ok=True)
SJY5 = ["age", "roa", "roe", "rome", "valuem"]
SRC = {"base": "04_factors", "ex2": "04_factors_ex2", "capw": "04_factors_capw", "capshare": "04_factors_capshare"}

v4 = pd.read_csv(JHP / "v4" / "korea_data_factor_v4.csv")
tmpl = v4[v4.factor.isin(SJY5)].reset_index(drop=True)


def wide(d, freq, kind, f):
    fmt = "%m/%d/%Y" if freq == "D" else "%m/%Y"
    x = pd.read_csv(ROOT / "data" / d / ("daily" if freq == "D" else "monthly") / f"{kind}10_{f}.csv", index_col="date")
    x.index = pd.to_datetime(x.index, format=fmt).strftime("%Y-%m-%d")
    return x


for W, d in SRC.items():
    j = pd.read_csv(JHP / "결과" / f"korea_data_factor_{W}.csv")
    s = tmpl.copy()
    for (f, freq), g in s.groupby(["factor", "frequency"]):
        for kind, pre in (("ret", "ret_p"), ("n", "n_p"), ("totalme", "totalme_p")):
            x = wide(d, freq, kind, f).reindex(g.date)
            assert x.notna().any(axis=1).sum() >= 0.99 * len(g), (W, f, freq, kind, "날짜가 안 맞음")
            s.loc[g.index, [f"{pre}{i}" for i in range(1, 11)]] = x.values
    s["ls_return_p10_minus_p1"] = s.ret_p10 - s.ret_p1
    s["weight_scheme"] = W
    out = pd.concat([j, s[j.columns]], ignore_index=True)
    assert out.factor.nunique() == 44 and not out.duplicated(["factor", "frequency", "date"]).any()
    if W == "base":     # base 의 SJY 5개는 v4 와 같아야 한다 (로컬 data/04_factors = v4)
        assert np.allclose(s.ret_p10.values, tmpl.ret_p10.values, equal_nan=True)
    out.to_csv(OUT / f"korea_data_factor_{W}.csv", index=False, encoding="utf-8-sig")
    print(W, out.shape, "팩터", out.factor.nunique())
