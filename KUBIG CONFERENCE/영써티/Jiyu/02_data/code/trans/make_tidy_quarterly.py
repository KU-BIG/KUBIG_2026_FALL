"""DART 분기 원자료(data_raw/dart_q)와 연간 원자료(data_raw/dart_full)를 '기업 x 회계연도 x 분기' 표로 만든다.
분기 팩터(roe, roa, rome, valuem, sue)용. 출력: tidy/accounts_quarterly.csv

규칙
1. 계정: 순이익(ni)은 IS 우선, 없으면 CIS. 표준 ID(ifrs-full_ProfitLoss)가 없으면 이름(당기/분기/반기순이익)으로 찾는다.
   지배주주 순이익(ni_o)·지배지분 자본(be)이 있으면 쓰고 없으면 전체 값. 자산(at)은 자산총계.
2. 분기 손익(ni_q): Q1~Q3 은 그 보고서에 적힌 3개월 값(공시 당시 값). 3개월 칸에 누적이 적혀 있으면(약 1%) 누적 차분으로 대신한다.
   Q4 = 연간 - 3분기 누적. 차분하는 두 보고서의 연결/별도(fs_div)가 다르면 비운다. 재무상태표(be, at)는 그 시점 값 그대로.
   (누적 차분만 쓰면 약 7%가 보고서 3개월 값과 다르다. 앞 분기가 나중에 재작성된 경우라서 공시 당시 값인 3개월 값을 쓴다.)
3. 공시일(rcept_date): 분기·반기는 그 보고서의 접수번호 날짜(정정공시면 늦어져서 보수적), 4분기(연간)는 공시검색 최초 공시일
   (tidy/filings_annual.csv, make_tidy_accounts.py 와 같은 규칙), 없으면 접수번호 날짜.
4. 통화가 KRW 가 아니면 뺀다.
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data_raw"
OUT = BASE / "데이터" / "tidy"
RC_Q = {"11013": 1, "11012": 2, "11014": 3}


def amt(x):
    if x in (None, "", "-"):
        return np.nan
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return np.nan


def pick(L, sj, ids, name_re, col="thstrm_amount"):
    """sj 순서대로 표준 ID, 그다음 이름으로 찾은 첫 값"""
    for s in sj:
        for x in L:
            if x["sj_div"] == s and x["account_id"] in ids:
                return amt(x.get(col))
    for s in sj:
        for x in L:
            if x["sj_div"] == s and re.search(name_re, x["account_nm"].replace(" ", "")):
                return amt(x.get(col))
    return np.nan


NI = (("ifrs-full_ProfitLoss",), r"^(당기|분기|반기)순이익(\(손실\))?$")
NI_O = (("ifrs-full_ProfitLossAttributableToOwnersOfParent",), r"지배기업.*(소유주|지분).*순이익|^지배기업소유지분$")
BE_T = (("ifrs-full_Equity",), r"^자본총계$")
BE_O = (("ifrs-full_EquityAttributableToOwnersOfParent",), r"^지배기업.*(소유주|지분).*자본$|^지배기업소유주지분$")
AT = (("ifrs-full_Assets",), r"^자산총계$")


def parse(d, cum):
    L = d["list"]
    if not L or L[0].get("currency", "KRW") != "KRW":
        return None
    col = "thstrm_add_amount" if cum else "thstrm_amount"
    ni_t, ni_o = pick(L, ("IS", "CIS"), *NI, col=col), pick(L, ("IS", "CIS"), *NI_O, col=col)
    be_t, be_o = pick(L, ("BS",), *BE_T), pick(L, ("BS",), *BE_O)
    n3_t, n3_o = pick(L, ("IS", "CIS"), *NI), pick(L, ("IS", "CIS"), *NI_O)   # 보고서에 적힌 3개월 값(점검용)
    return {"fs_div": d["fs_div"], "rcept_no": L[0]["rcept_no"], "ni_3m": n3_o if ni_o == ni_o else n3_t,
            "ni_cum": ni_o if ni_o == ni_o else ni_t, "be": be_o if be_o == be_o else be_t, "at": pick(L, ("BS",), *AT)}


rows = []
for f in RAW.glob("dart_q/*/*.json.gz"):
    fy, rc = f.parent.name.split("_")
    d = json.load(gzip.open(f, "rt", encoding="utf-8"))
    if d["status"] != "000":
        continue
    r = parse(d, cum=rc != "11013")
    if r:
        rows.append({"corp_code": f.stem.split(".")[0], "fiscal_year": int(fy), "q": RC_Q[rc], **r})
for f in RAW.glob("dart_full/*/*.json.gz"):
    d = json.load(gzip.open(f, "rt", encoding="utf-8"))
    if d.get("status", "000") != "000" or not d.get("list"):
        continue
    r = parse(d, cum=False)
    if r:
        rows.append({"corp_code": f.stem.split(".")[0], "fiscal_year": int(f.parent.name), "q": 4, **r})

Q = pd.DataFrame(rows).sort_values(["corp_code", "fiscal_year", "q"]).reset_index(drop=True)
Q["rcept_date"] = pd.to_datetime(Q["rcept_no"].str[:8], format="%Y%m%d")
fl = pd.read_csv(OUT / "filings_annual.csv", dtype={"corp_code": str, "rcept_dt": str})
fl = fl[~fl["report_nm"].str.contains("연장신고서")]
first = pd.to_datetime(fl.groupby(["corp_code", "fiscal_year"])["rcept_dt"].min(), format="%Y%m%d").rename("first")
Q = Q.join(first, on=["corp_code", "fiscal_year"])
q4 = Q["q"] == 4
Q.loc[q4, "rcept_date"] = Q.loc[q4, "first"].fillna(Q.loc[q4, "rcept_date"])

# 누적 -> 분기 (같은 해 직전 분기 누적값을 뺀다, 연결/별도가 같을 때만)
prev = Q.groupby(["corp_code", "fiscal_year"])[["q", "ni_cum", "fs_div"]].shift(1)
ok = (prev["q"] == Q["q"] - 1) & (prev["fs_div"] == Q["fs_div"])
diff = pd.Series(np.where(ok, Q["ni_cum"] - prev["ni_cum"], np.nan), index=Q.index)
use_3m = Q["q"].isin([2, 3]) & Q["ni_3m"].notna() & (Q["ni_3m"] != Q["ni_cum"])
Q["ni_q"] = np.where(Q["q"] == 1, Q["ni_cum"], np.where(use_3m, Q["ni_3m"], diff))
Q.drop(columns=["first", "ni_3m"]).to_csv(OUT / "accounts_quarterly.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 점검
assert not Q.duplicated(["corp_code", "fiscal_year", "q"]).any(), "기업x연도x분기 중복"
print("저장:", OUT / "accounts_quarterly.csv", "| 행:", len(Q), "| 기업:", Q.corp_code.nunique())
print(Q.groupby("q")[["ni_q", "be", "at"]].apply(lambda x: x.notna().mean().round(3)).to_string())
s = Q[(Q.corp_code == "00126380") & (Q.fiscal_year == 2022)]
print("삼성전자 2022 분기 순이익(조):", (s.set_index("q").ni_q / 1e12).round(2).to_dict())
# 독립 점검: 누적 차분과 보고서 3개월 값이 크게(20% 넘게) 다른 비율. 재작성만이라면 작아야 한다.
c = pd.DataFrame({"d": diff, "r": Q["ni_3m"]})[use_3m].dropna()
big = (c.d - c.r).abs() > 0.2 * c.r.abs() + 1e8
print(f"2·3분기 누적 차분 vs 보고서 3개월 값: 20%·1억 넘게 다름 {big.mean():.1%} ({len(c)}건)")
assert big.mean() < 0.05, "누적 차분과 3개월 값이 크게 다른 경우가 많다. 계정 선택을 점검할 것"
