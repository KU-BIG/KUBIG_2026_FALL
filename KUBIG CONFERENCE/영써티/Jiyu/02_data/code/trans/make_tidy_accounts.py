"""DART 다중회사 주요계정 원자료(data_raw/dart_multi)를 '기업 x 회계연도' 한 행짜리 표로 만든다.

규칙
1. 계정 이름을 영어 표준 이름으로 바꾼다.
2. 같은 (기업, 보고서연도, 연결/별도, 계정)이 둘이면 하나만 남긴다
   (당기순이익은 손익계산서와 포괄손익 부분에 한 번씩 나오는데 금액이 같다).
3. 연결(CFS)에 자본총계가 있으면 그 보고서는 연결 전체를 쓰고, 없으면 별도(OFS)를 쓴다.
4. 한 보고서에서 당기/전기/전전기 금액을 각각 회계연도 FY, FY-1, FY-2 값으로 푼다.
5. 같은 회계연도 값이 여러 보고서에 있으면 '그 해 보고서의 당기값'(처음 공시된 값)을 우선하고,
   없으면 다음 해 보고서의 전기값, 그다음 전전기값 순으로 채운다. 어떤 출처인지 열에 남긴다.
6. 공시일(rcept_date)은 DART 공시검색(tidy/filings_annual.csv)의 사업보고서 최초 공시일이다(정정공시 제외 효과).
   공시검색에 없으면 접수번호(rcept_no) 앞 8자리를 쓴다.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
RAW = BASE / "data_raw" / "dart_multi"
OUT = BASE / "데이터" / "tidy"
OUT.mkdir(exist_ok=True)

ACCOUNTS = {
    "자산총계": "total_assets", "부채총계": "total_liabilities", "자본총계": "total_equity",
    "자본금": "capital_stock", "이익잉여금": "retained_earnings",
    "유동자산": "current_assets", "비유동자산": "noncurrent_assets",
    "유동부채": "current_liabilities", "비유동부채": "noncurrent_liabilities",
    "매출액": "sales", "영업이익": "operating_income", "영업이익(손실)": "operating_income",
    "법인세차감전 순이익": "pretax_income", "당기순이익(손실)": "net_income",
    "총포괄손익": "comprehensive_income",
}
VALUE_COLS = list(dict.fromkeys(ACCOUNTS.values()))


def amt(x):
    if x in (None, "", "-"):
        return np.nan
    try:
        return float(str(x).replace(",", ""))
    except ValueError:
        return np.nan


# ---------------------------------------------------------------- 1) 읽기와 정규화
recs = []
for f in sorted(RAW.glob("*.json.gz")):
    for x in json.load(gzip.open(f, "rt", encoding="utf-8"))["list"]:
        acc = ACCOUNTS.get(x["account_nm"])
        if acc is None:
            continue
        recs.append((x["corp_code"], x["stock_code"], int(x["bsns_year"]), x["fs_div"], acc, int(x["ord"]),
                     x["rcept_no"], x["currency"], amt(x["thstrm_amount"]), amt(x["frmtrm_amount"]),
                     amt(x["bfefrmtrm_amount"])))
df = pd.DataFrame(recs, columns=["corp_code", "stock_code", "report_year", "fs_div", "account", "ord",
                                 "rcept_no", "currency", "v0", "v1", "v2"])
print("읽은 행(대상 계정만):", len(df))

# ---------------------------------------------------------------- 2) 중복 제거
df = df.sort_values("ord").drop_duplicates(["corp_code", "report_year", "fs_div", "account"], keep="first")

# ---------------------------------------------------------------- 3) 연결/별도 선택
has_cfs_eq = (df[(df.fs_div == "CFS") & (df.account == "total_equity")]
              [["corp_code", "report_year"]].drop_duplicates().assign(use_cfs=True))
df = df.merge(has_cfs_eq, on=["corp_code", "report_year"], how="left")
df["use_cfs"] = df["use_cfs"].fillna(False).astype(bool)
df = df[((df.fs_div == "CFS") & df.use_cfs) | ((df.fs_div == "OFS") & ~df.use_cfs)].copy()

# ---------------------------------------------------------------- 3-1) 단위 오류 보고서 제거
# DART 원자료에는 보고서 한 건 전체가 단위 오류(예: 소프트센 FY2022, 값이 100만 배)인 경우가 있다.
# 그 해 12월 시가총액 대비 자본총계가 100 초과이거나 0.001 미만이면 단위 오류로 보고 그 보고서를 통째로 버린다.
# (정상 기업의 BE/ME 99.9%분위는 약 11이라 이 기준에는 정상 기업이 걸리지 않는다)
# 버려진 해의 값은 다음 해 보고서의 전기 열이 채운다.
_me_path = BASE / "데이터" / "panel" / "monthly_stock.csv"
if _me_path.exists():
    _me = pd.read_csv(_me_path, usecols=["isu", "ym", "mktcap"], dtype={"isu": str})
    _me = _me[_me["ym"].str.endswith("-12")].copy()
    _me["fy"] = _me["ym"].str[:4].astype(int)
    _eq = df[(df.account == "total_equity") & (df.currency == "KRW")][["corp_code", "stock_code", "report_year", "v0"]]
    _eq = _eq.merge(_me, left_on=["stock_code", "report_year"], right_on=["isu", "fy"])
    _eq["bm"] = _eq["v0"] / _eq["mktcap"]
    _bad = _eq[(_eq.v0 > 0) & ((_eq.bm > 100) | (_eq.bm < 0.001))][["corp_code", "report_year", "stock_code", "bm"]]
    print("단위 오류로 제거하는 보고서:", len(_bad), "건")
    print(_bad.assign(bm=_bad.bm.round(1)).to_string(index=False))
    _key = set(zip(_bad.corp_code, _bad.report_year))
    df = df[[(c, y) not in _key for c, y in zip(df.corp_code, df.report_year)]].copy()

# ---------------------------------------------------------------- 4) 당기/전기/전전기를 회계연도별 값으로 풀기
parts = []
for lag, col in ((0, "v0"), (1, "v1"), (2, "v2")):
    t = df[["corp_code", "stock_code", "report_year", "fs_div", "account", "rcept_no", "currency", col]].copy()
    t = t.rename(columns={col: "value"})
    t["fiscal_year"] = t["report_year"] - lag
    t["source_lag"] = lag                      # 0=그 해 보고서(처음 공시), 1=다음 해 보고서의 전기, 2=2년 뒤 보고서의 전전기
    parts.append(t)
long = pd.concat(parts, ignore_index=True).dropna(subset=["value"])

# ---------------------------------------------------------------- 5) 우선순위로 하나 고르기 (계정별)
long = long.sort_values(["corp_code", "fiscal_year", "account", "source_lag"])
best = long.drop_duplicates(["corp_code", "fiscal_year", "account"], keep="first")
wide = best.pivot(index=["corp_code", "fiscal_year"], columns="account", values="value").reindex(columns=VALUE_COLS)

# 자본총계의 출처(공시일, 연결/별도, 통화, 출처 종류)를 행의 대표 출처로 붙인다
eq = best[best.account == "total_equity"].set_index(["corp_code", "fiscal_year"])
wide["equity_source_lag"] = eq["source_lag"]
wide["fs_div"] = eq["fs_div"]
wide["currency"] = eq["currency"]
wide["rcept_no"] = eq["rcept_no"]
wide["rcept_date"] = pd.to_datetime(wide["rcept_no"].str[:8], format="%Y%m%d", errors="coerce")
# 공시일은 DART 공시검색(collect_dart_filings.py)의 그 회계연도 사업보고서 최초 공시일로 바꾼다. rcept_no 는 정정공시일 수 있다.
# 제출기한연장신고서는 보고서가 아니라 뺀다. 공시검색에 없는 행만 rcept_no 날짜를 그대로 쓴다.
_fl = pd.read_csv(OUT / "filings_annual.csv", dtype={"corp_code": str, "rcept_dt": str})
_fl = _fl[~_fl["report_nm"].str.contains("연장신고서")]
_first = pd.to_datetime(_fl.groupby(["corp_code", "fiscal_year"])["rcept_dt"].min(), format="%Y%m%d")
wide["rcept_date"] = _first.reindex(wide.index).fillna(wide["rcept_date"])
wide["stock_code"] = eq["stock_code"]
wide = wide.reset_index()
wide["is_krw"] = wide["currency"].eq("KRW")
wide = wide[["corp_code", "stock_code", "fiscal_year", "fs_div", "currency", "is_krw", "equity_source_lag",
             "rcept_no", "rcept_date"] + VALUE_COLS].sort_values(["corp_code", "fiscal_year"])
wide.to_csv(OUT / "accounts_annual.csv", index=False, encoding="utf-8-sig")

# ---------------------------------------------------------------- 6) 요약
print("저장:", OUT / "accounts_annual.csv", "| 행(기업x회계연도):", len(wide), "| 기업 수:", wide.corp_code.nunique())
print("\n[회계연도별] 기업 수 / 자본총계 출처(0=처음공시,1=다음해 전기,2=2년뒤 전전기)")
tab = wide.groupby("fiscal_year").agg(기업수=("corp_code", "nunique"),
                                      자본총계있음=("total_equity", lambda s: int(s.notna().sum())))
src = wide.pivot_table(index="fiscal_year", columns="equity_source_lag", values="corp_code", aggfunc="count").fillna(0).astype(int)
print(tab.join(src).to_string())
print("\n연결(CFS) 비율:", round((wide.fs_div == "CFS").mean() * 100, 1), "% | KRW 아닌 행:", int((~wide.is_krw).sum()),
      "| 자본총계<=0:", int((wide.total_equity <= 0).sum()))

# ---------------------------------------------------------------- 7) 재작성 영향: 같은 연도 값이 처음 공시와 다음 해 전기값에서 얼마나 다른가
a = long[(long.account == "total_equity") & (long.source_lag == 0)][["corp_code", "fiscal_year", "value"]]
b = long[(long.account == "total_equity") & (long.source_lag == 1)][["corp_code", "fiscal_year", "value"]]
m = a.merge(b, on=["corp_code", "fiscal_year"], suffixes=("_orig", "_next"))
m = m[(m.value_orig > 0)]
rel = (m.value_next / m.value_orig - 1).abs()
print("\n[재작성 영향] 자본총계, 처음 공시값 vs 다음 해 보고서의 전기값 (비교 가능", len(m), "건)")
print("  완전히 같음:", round((rel == 0).mean() * 100, 1), "% | 1% 이내:", round((rel < 0.01).mean() * 100, 1),
      "% | 5% 이내:", round((rel < 0.05).mean() * 100, 1), "% | 중앙값 차이:", f"{rel.median() * 100:.3f}%",
      "| 90%분위:", f"{rel.quantile(.9) * 100:.2f}%")
