"""nissa, nissm 이 JKP chcsho_12m 과 상관이 0 근처인 이유를 가려내는 시험.
1) 우리 KRX 주식수(분할 조정)로 JKP 방식 팩터를 다시 만든다: 월말 12개월 주식수 변화(변화 없는 기업 포함), 소형주(KOSPI 하위 20%) 제외 3분위 경계,
   시총을 KOSPI 80번째 백분위로 상한한 가중, 낮은 발행을 사고 높은 발행을 판다(JKP direction = -1), 월 t 수익은 t-1 말 주식수 변화 사용.
2) 그 팩터와 우리 nissm, nissa, JKP chcsho_12m, JKP의 다른 발행 팩터(eqnpo_12m, netis_at, eqnetis_at)의 상관을 2016-07~2025-12에서 비교한다.
결과: niss_check.csv. 이 폴더 밖의 우리 작업 파일(data_raw/derived, C_2종목영향_재구축/결과)을 읽는다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
P = pd.read_csv(BASE / "data_raw" / "derived" / "monthly_stock.csv", dtype={"isu": str})
P["ym"] = pd.PeriodIndex(P["ym"], freq="M")
P.loc[P["vol"].fillna(0) <= 0, "ret"] = np.nan
P = P.rename(columns={"isu": "code"})
months = pd.period_range(P.ym.min(), P.ym.max(), freq="M")
wide = lambda c: P.pivot(index="ym", columns="code", values=c).reindex(months)
R, MC, SH, MK = wide("ret"), wide("mktcap"), wide("shares"), wide("market")
# 주식수 분할 조정 (build_ft_weighted.py 와 같은 코드)
zp = np.load(BASE / "data_raw" / "derived" / "daily_panel.npz", allow_pickle=True)
pdx = pd.DatetimeIndex(zp["dates"])
adj = pd.DataFrame(zp["adj"], pdx, zp["codes"]).reindex(columns=R.columns)
am = adj.groupby(pdx.to_period("M")).prod(min_count=1).reindex(months).values
sh = SH.values
with np.errstate(all="ignore"):
    r = sh / np.vstack([np.full((1, sh.shape[1]), np.nan), sh[:-1]])
    s1 = (np.abs(r / am - 1) < 0.08) & (np.abs(am - 1) > 0.2)
    s2 = ((r < 0.4) | (r > 2.5)) & (np.abs(am - 1) > 0.2) & (np.sign(np.log(r)) == np.sign(np.log(am)))
split = np.where(np.isnan(r) | np.isnan(am), False, s1 | s2)
f = np.where(split, r, 1.0)
SHA = pd.DataFrame(sh / np.cumprod(np.nan_to_num(f, nan=1.0), axis=0), index=months, columns=R.columns)


def jkp_style(exclude_zero=False):
    out = {}
    for m in R.index[14:]:
        a = m - 1
        if (a - 12) not in SHA.index:
            continue
        ch = SHA.loc[a] / SHA.loc[a - 12] - 1
        if exclude_zero:
            ch = ch.where(ch.abs() > 1e-9)
        me = MC.loc[a]
        ok = R.loc[m].notna() & (me > 0) & ch.notna()
        ref = me[(MK.loc[a] == "kospi") & ok]
        if ok.sum() < 50 or len(ref) < 50:
            continue
        nm = ok & (me >= ref.quantile(0.2))
        lo, hi = ch[nm].quantile(1 / 3), ch[nm].quantile(2 / 3)
        w = me.clip(upper=ref.quantile(0.8))
        g1 = nm & (ch <= lo)
        g3 = nm & (ch > hi) if lo == hi else nm & (ch >= hi)
        if g1.sum() < 3 or g3.sum() < 3:
            continue
        out[m] = np.average(R.loc[m][g1], weights=w[g1]) - np.average(R.loc[m][g3], weights=w[g3])
    return pd.Series(out)


J = pd.read_csv(HERE / "data_raw" / "[kor]_[all_factors]_[monthly]_[vw_cap].csv", parse_dates=["date"])
def jk(n):
    s = J[J["name"] == n].set_index("date")["ret"]
    s.index = s.index.to_period("M")
    return s
ours = pd.read_csv(BASE / "C_2종목영향_재구축" / "결과" / "korea_data_factor_capw_44.csv", low_memory=False)
ours = ours[ours.frequency == "M"]
def o(n):
    s = ours[ours.factor == n].set_index("date")["ls_return_p10_minus_p1"]
    s.index = pd.to_datetime(s.index).to_period("M")
    return s
cols = {"our_jkp_style": jkp_style(), "our_jkp_style_no_zero": jkp_style(True), "our_nissm": o("nissm"), "our_nissa": o("nissa"), "our_ciss": o("ciss"),
        "jkp_chcsho_12m": jk("chcsho_12m"), "jkp_eqnpo_12m": jk("eqnpo_12m"), "jkp_netis_at": jk("netis_at"), "jkp_eqnetis_at": jk("eqnetis_at")}
X = pd.DataFrame(cols).loc["2016-07":"2025-12"].dropna()
C = X.corr().round(3)
C.insert(0, "n_months", len(X))
C.to_csv(HERE / "niss_check.csv", encoding="utf-8-sig")
print(C.to_string())
x = (SHA / SHA.shift(12) - 1).loc["2016-07":"2025-12"].stack()
print("12개월 주식수 변화 없음 비율", round((x.abs() <= 1e-9).mean(), 3), "증가", round((x > 1e-9).mean(), 3), "감소", round((x < -1e-9).mean(), 3))
