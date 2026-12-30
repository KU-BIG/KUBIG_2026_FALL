"""한국판 Factor Timing 입력 데이터를 만든다. 미국 ret10 / bmc10 / totalme10 / n10 과 같은 모양.

입력: 데이터/panel/monthly_stock.csv (월 수익률, 시총, 거래량), 데이터/tidy/accounts_annual.csv (DART 재무),
      데이터/tidy/krx_dart_map.csv (종목코드 -> corp_code)
출력: 데이터/korea_ft/{ret10,bmc10,totalme10,n10}_{팩터}.csv  (date=MM/YYYY, p1..p10)

규칙 (anom_doc.pdf 기준, 한국에 맞게 바꾼 부분은 표시)
- 연간 팩터: 매년 6월 말에 포트폴리오를 만들어 7월~다음해 6월 보유. 회계변수는 직전 회계연도(Dec Y-1) 값,
  value/ep/sp 의 시가총액은 직전 12월(ME_Dec), size 는 6월 말 시가총액.
- 월간 팩터: 매달 말 형성, 다음 달 보유. 투자 대상(universe)은 그 해 6월 말 기준으로 고정.
- 투자 대상: DART와 연결된 보통주, 스팩/투자회사/리츠 제외, 직전 회계연도 BE(아래 정의) > 0.
  공시일은 공시검색의 사업보고서 최초 공시일이다. 그 해 보고서 값(lag 0)이 6월 말 뒤에 처음 공시됐으면 제외한다(거의 없다).
  (FY2014 이하는 처음 공시값과 94.6% 같은 전기/전전기 값을 쓴다)
- 10분위 경계: 코스피 종목만으로 계산(미국의 NYSE 경계에 해당), 전체 종목에 적용. p10 - p1 이 롱숏.
- ret10: 직전 월말 시가총액 가중 수익률. totalme10: 그 가중치 합(월초 시총).
  bmc10: 보유 종목의 장부가치 합 / 월말 시가총액 합. (장부가치는 연 1회 값이라 연중 고정)
- 거래정지(한 달 거래량 0) 달의 수익률은 제외.

추가 팩터 (DART 전체 재무제표 data_raw/dart_full 에서 뽑은 tidy/accounts_full.csv 사용)
- DART 전체 재무제표는 FY2015 부터 받았다. FY2013/14 값은 FY2015 보고서의 전기 열에서만 얻으므로 FY2015 말까지
  살아 있던 기업만 있다(생존편향). 그래서 이 계정을 쓰는 팩터는 2016년 6월 형성분(2016-07 시작)부터 만든다.
- cfp 는 (이익+감가상각)/ME 대신 영업현금흐름/ME (감가상각을 현금흐름표에 적는 기업이 1/3뿐). accruals 는 (순이익-영업현금흐름)/평균자산.
- 가격만 쓰는 추가 팩터(momrev, lrrev, season, ciss)는 60개월 과거가 필요해서 2015-07 시작.
- 일별 폴더(korea_ft_daily/, 미국 FT-17APR19-daily 에 해당: ret10, totalme10, n10): 월별과 같은 보유 종목을 그 달 안 매 거래일
  직전 거래일 시가총액으로 가중한 일 수익률. 월별에서 쓰인 종목(수익률, 가중치가 있는 종목)만 쓴다.
  가격제한폭(15%, 2015-06-15부터 30%)을 넘는 일 수익률도 그대로 둔다. 2014-07 이후 831건 중 94%가 상장폐지 직전 정리매매(가격제한 없음)이고
  시가총액이 가격과 같이 움직여서(98%) 실제 변동이다. 거르면 폐지 직전 손실이 빠진다.
- 가격/주식수/업종 기반 추가 팩터
  roe/roa/rome/valuem/sue: 분기 재무(tidy/accounts_quarterly.csv, 2016 1분기~). 형성 시점(직전 월말)까지 실제 공시된 최신 분기.
    roe=분기 지배주주순이익/직전 분기 지배지분자본, roa=분기순이익/직전 분기 자산, rome=분기순이익/ME(t-4), valuem=최신 자본/ME(t-1),
    sue=(분기이익-4분기 전)/직전 8개 분기 변화의 표준편차(6개 이상). 원문 식의 '수준 표준편차'가 아니라 본문(Foster 1984) 정의를 따랐다.
  age: log(1 + 최초 상장 후 개월 수), 직전 월말 기준. 상장일은 KRX 종목기본정보 LIST_DD(tidy/krx_listdate.csv). 젊을수록 p10(미국과 같음).
  nissa/nissm: 분할 조정 주식수의 변화. 월 말 주식수는 KRX 상장주식수이고, 가격 기준가 조정비(분할, 무상증자)와 같은 비율로
    주식수가 변한 달만 분할로 보고 조정한다(삼성전자 2018-05 50:1 확인). 유상증자처럼 비율이 다른 변화는 발행으로 남긴다.
  ivol: 최근 3개월(t-4~t-2, 직전 달 제외) 일 수익률을 시장/SMB/HML(이 데이터의 size, value 일별 10분위로 만든 3요인)에 회귀한 잔차 표준편차.
    요인이 2014-07-01부터라 첫 값은 2014-11.
  betaarb: 전 종목 동일가중 시장 수익률에 대한 일별 베타, 최근 60개월(t-61~t-2, 최소 약 36개월 분량의 일 수익률).
  indmom/indrrev/indrrevlv/indmomrev: 한국표준산업분류 2자리(DART 기업개황 induty_code, 현재 분류를 과거에도 사용) 업종의 시총가중 월 수익률.
- fscore, noa, inv (정의가 미국과 다른 근사. DART 전체 재무제표 기반이라 2016-07 시작)
  fscore: Piotroski 9개 신호의 합. 장기부채 대신 비유동부채/자산, 주식 발행은 분할 조정 주식수가 1% 넘게 늘었는지로 판정.
          9개 신호가 모두 계산되는 기업만 포함. 점수가 0~9뿐이라 동점이 많아 일부 분위가 빌 수 있음.
  noa:    (총자본 + 차입금 + 사채 - 현금) / 전전기 자산. 미국 식 (AT-CHE)-(AT-DLC-DLTT-MIB-PSTK-CEQ) 와 대수적으로 같다.
          차입금은 재무상태표 항목 이름에 차입금, 사채, 유동성장기부채가 들어간 것의 합(없으면 0).
  inv:    (순유형자산+재고자산의 변화) / 전전기 자산. 미국은 총유형자산(PPEGT)이라 감가상각만큼 다르다.
- BE 와 이익 정의 (2026-11-14 수정)
  BE: 지배기업 소유주지분(DART controlling_equity). 자본총계 대비 비율이 -5~1.5 밖이거나 없으면 자본총계로 대신한다(단위 오류, 결측 대비).
      BE <= 0 이면 제외. 이전에는 자본총계(비지배지분, 우선주 포함)를 썼다.
  ep, roaa, roea 의 이익: 지배기업 소유주 귀속 당기순이익. 당기순이익과 차이가 2*|순이익|+0.05*자산 넘으면 당기순이익으로 대신한다.
      accruals, fscore 는 영업현금흐름과 비교하므로 연결 당기순이익을 그대로 쓴다.
  FY2013/14 지배지분은 FY2015 보고서 전기 열에서만 얻어서 2014, 2015 형성분은 그 시점에 살아남은 기업 위주로 채워지고 나머지는 자본총계다.
- 형성 연도는 2014 이상으로 고정 (가격은 2010-07부터 있지만 재무제표가 FY2013부터 있음).
"""
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
# 가중 방식 (환경변수 WEIGHT, 2026-12-10 JHP 재구축과 같은 정의). 분위 구성, 리밸런싱, 부호는 그대로이고 가중만 바꾼다.
#   base    : 시총 가중 (기존)
#   ex2     : 삼성전자(005930), SK하이닉스(000660)를 묶음에서 뺀 시총 가중 (삼성전자우 005935 는 원래 투자 대상이 아님)
#   capw    : 시총을 코스피 전체 종목 시총의 80번째 백분위로 누른 가중. 월별은 직전 월말, 일별은 직전 거래일 기준 (JKP 방식)
#   capshare: 묶음 안 한 종목 비중 10% 상한, 넘는 몫은 나머지에 시총 비율로 나눔. 종목이 10개 미만이면 1/n (= 동일가중)
#             totalme 는 원래 시총 합 (수익률에만 상한 적용)
# ONLY=age,roe,... 이면 그 팩터만 만든다. base 가 아니면 data/04_factors_{WEIGHT}/ 에 저장한다 (기존 파일은 건드리지 않음).
WEIGHT = os.environ.get("WEIGHT", "base")
assert WEIGHT in ("base", "ex2", "capw", "capshare"), WEIGHT
ONLY = set(os.environ["ONLY"].split(",")) if os.environ.get("ONLY") else None
EX2 = ["005930", "000660"]
if WEIGHT == "base":
    OUT, OUT_D = BASE / "데이터" / "korea_ft", BASE / "데이터" / "korea_ft_daily"
else:
    OUT, OUT_D = (BASE.parent / "data" / f"04_factors_{WEIGHT}" / s for s in ("monthly", "daily"))
OUT.mkdir(parents=True, exist_ok=True)
OUT_D.mkdir(parents=True, exist_ok=True)

ANNUAL = ["size", "value", "growth", "ep", "roaa", "roea", "sp"]
MONTHLY = ["mom", "mom12", "strev", "price", "shvol", "age"]
ANNUAL_DART = ["prof", "gmargins", "aturnover", "lev", "sgrowth", "igrowth", "invcap", "cfp", "accruals", "valprof", "fscore", "noa", "inv"]
MONTHLY_NEW = ["momrev", "lrrev", "season", "ciss", "valmom"]      # 가격(+연간 value)만 쓰는 월간 팩터
MONTHLY_DART = ["valmomprof", "roe", "roa", "rome", "valuem", "sue"]   # roe~sue: 분기 재무(accounts_quarterly.csv)
ANNUAL_PRICE = ["nissa"]
MONTHLY_X = ["nissm", "betaarb", "ivol", "indmom", "indrrev", "indrrevlv", "indmomrev"]
# 미국 파일은 p10 = long. 특성값이 낮을수록 기대수익이 높은 팩터는 부호를 뒤집어 정렬한다 (2026-11-14 추가).
# 근거: 원 논문의 long 방향 + 미국 FT 파일과 분위별 시총비중/종목수/BM 패턴 비교 (size, ciss, invcap, sgrowth, ivol 은 데이터로도 확인).
# nissm 은 식이 t-13/t-1 (발행 적을수록 큼)이라 그대로 두고, nissa(Jun/Jun-12)만 뒤집는다 (미국 두 파일의 분위 패턴이 같음).
FLIP = {"size", "growth", "inv", "igrowth", "invcap", "sgrowth", "nissa", "accruals", "noa", "ciss",
        "lrrev", "momrev", "strev", "indrrev", "indrrevlv", "ivol", "betaarb", "shvol", "age"}
MIN_Y_DART = 2016                                                  # DART 전체 재무제표 기반 팩터의 첫 형성 연도
MIN_Y = 2014
BAD_NAME = re.compile(r"스팩|기업인수목적|\d+호|리츠|REIT|부동산투자|투자회사|인프라투융자|선박투자|맥쿼리")

# ------------------------------------------------------------------ 데이터 읽기
P = pd.read_csv(BASE / "데이터" / "panel" / "monthly_stock.csv", dtype={"isu": str})
P["ym"] = pd.PeriodIndex(P["ym"], freq="M")
P.loc[P["vol"].fillna(0) <= 0, "ret"] = np.nan          # 거래정지 달
P = P.rename(columns={"isu": "code"})
months = pd.period_range(P.ym.min(), P.ym.max(), freq="M")


def wide(col):
    return P.pivot(index="ym", columns="code", values=col).reindex(months)


R, CL, MC, SH, VOL = wide("ret"), wide("close"), wide("mktcap"), wide("shares"), wide("vol")
R0 = R.copy()      # 투자 대상(universe) 판정용: 월말에 거래 중이던 종목만

# 상장폐지 처리 (환경변수 DELIST=0 이면 끔). 월 중에 거래가 끝난 종목은 월말 가격이 없어 월 수익률이 비어 있다.
# 그대로 두면 정리매매 등 마지막 달의 큰 손실이 빠져서 수익률이 위로 치우친다. 마지막 거래일까지의 일 수익률을 복리로
# 곱해 그 달 수익률로 쓰고(마지막 거래일에 현금화, 이후 수익률 0), 이후 달에는 들어가지 않는다.
DELIST = os.environ.get("DELIST", "1") == "1"
N_DELIST = 0
if DELIST:
    _zz = np.load(BASE / "데이터" / "panel" / "daily_panel.npz", allow_pickle=True)
    _dd = pd.DatetimeIndex(_zz["dates"])
    _rr = pd.DataFrame(_zz["ret"], _dd, _zz["codes"])
    _last = _rr.apply(lambda c: c.last_valid_index())
    _end = _dd.max()
    for c, d_last in _last.items():
        if pd.isna(d_last) or d_last > _end - pd.Timedelta(days=45) or c not in R.columns:
            continue
        m = d_last.to_period("M")
        if m not in R.index or not np.isnan(R.loc[m, c]) or not (VOL.loc[m, c] > 0):
            continue
        x = _rr[c][(_dd.to_period("M") == m)].dropna()
        if len(x):
            R.loc[m, c] = float((1 + x).prod() - 1)
            N_DELIST += 1
    del _zz, _rr
print(f"상장폐지/거래종료 마지막 달 수익률을 채운 종목-월: {N_DELIST}건" if DELIST else "DELIST=0: 상장폐지 달 처리 없음")
NAME = P.sort_values("ym").drop_duplicates("code", keep="last").set_index("code")["name"]
MKTW = wide("market")      # 그 달의 소속 시장 (이전상장 등으로 바뀌므로 형성 시점 값을 쓴다)
NAMEW = wide("name")       # 그 달의 종목명 (나중에 바뀐 이름을 과거에 쓰면 미래 정보)
CAPV = MC.where(MKTW == "kospi").quantile(0.8, axis=1)     # WEIGHT=capw: 월말 코스피 시총 80분위 (다음 달 월별 가중의 상한)


def capshare(w):
    """묶음 안 비중 상한 max(10%, 1/n). 넘는 종목은 상한으로 고정하고 남는 몫을 나머지에 원래 시총 비율로 나눈다 (반복)"""
    w = np.asarray(w, float)
    c = max(0.1, 1 / len(w))
    s, fixed = w / w.sum(), np.zeros(len(w), bool)
    while True:
        over = ~fixed & (s > c + 1e-12)
        if not over.any():
            return s
        fixed |= over
        s = np.where(fixed, c, w / w[~fixed].sum() * (1 - c * fixed.sum())) if (~fixed).any() else np.full(len(w), c)


_s = capshare([50, 30, 10, 5, 2, 1, 1, 0.5, 0.3, 0.1, 0.05, 0.05])
assert abs(_s.sum() - 1) < 1e-12 and _s.max() <= 0.1 + 1e-12 and np.allclose(capshare([3, 1, 1]), 1 / 3)


def wavg(r, w):
    return float(np.dot(r, capshare(w))) if WEIGHT == "capshare" else np.average(r, weights=w)

dmap = pd.read_csv(BASE / "데이터" / "tidy" / "krx_dart_map.csv", dtype=str)
dmap = dmap[dmap["matched"] == "True"].set_index("stock_code")["corp_code"]

A = pd.read_csv(BASE / "데이터" / "tidy" / "accounts_annual.csv", dtype={"corp_code": str, "stock_code": str},
                parse_dates=["rcept_date"])
A = A[A["is_krw"]].set_index(["corp_code", "fiscal_year"]).sort_index()
FULL = pd.read_csv(BASE / "데이터" / "tidy" / "accounts_full.csv", dtype={"corp_code": str}).set_index(["corp_code", "fiscal_year"]).sort_index()


# ------------------------------------------------------------------ 주식수 조정, 업종, 베타
_zp = np.load(BASE / "데이터" / "panel" / "daily_panel.npz", allow_pickle=True)
_pd = pd.DatetimeIndex(_zp["dates"])
_adj = pd.DataFrame(_zp["adj"], _pd, _zp["codes"]).reindex(columns=R.columns)
_am = _adj.groupby(_pd.to_period("M")).prod(min_count=1).reindex(months).values        # 월 누적 기준가 조정비
_sh = SH.values
with np.errstate(all="ignore"):
    _r = _sh / np.vstack([np.full((1, _sh.shape[1]), np.nan), _sh[:-1]])                # 월 주식수 변화율
    _s1 = (np.abs(_r / _am - 1) < 0.08) & (np.abs(_am - 1) > 0.2)                          # 가격 조정과 같은 비율로 주식수 변화
    _s2 = ((_r < 0.4) | (_r > 2.5)) & (np.abs(_am - 1) > 0.2) & (np.sign(np.log(_r)) == np.sign(np.log(_am)))   # 병합, 큰 분할
_split = np.where(np.isnan(_r) | np.isnan(_am), False, _s1 | _s2)
_f = np.where(_split, _r, 1.0)
SH_ADJ = pd.DataFrame(_sh / np.cumprod(np.nan_to_num(_f, nan=1.0), axis=0), index=months, columns=R.columns)
print(f"주식수 조정: 분할로 본 종목-월 {int(_split.sum())}건")

# 업종 (KSIC 2자리)
_ind = pd.read_csv(BASE / "데이터" / "tidy" / "industry.csv", dtype=str)
_ind = _ind[_ind["induty_code"].notna()].set_index("corp_code")["induty_code"].str[:2]
_dm = pd.read_csv(BASE / "데이터" / "tidy" / "krx_dart_map.csv", dtype=str)
_dm = _dm[_dm["matched"] == "True"].set_index("stock_code")["corp_code"]
IND = pd.Series({c: _ind.get(_dm.get(c), np.nan) for c in R.columns})
_g = IND.dropna()
_w = MC.shift(1)
_rv = R.where(_w > 0)
IR = {}
for g, cs in _g.groupby(_g).groups.items():
    cs = list(cs)
    ww = _w[cs].where(_rv[cs].notna())
    cnt = _rv[cs].notna().sum(axis=1)
    IR[g] = ((_rv[cs] * ww).sum(axis=1) / ww.sum(axis=1)).where(cnt >= 5)
IR = pd.DataFrame(IR)
IR_STOCK = pd.DataFrame({c: IR[IND[c]] for c in _g.index}).reindex(columns=R.columns)      # 종목별 소속 업종 수익률
print(f"업종 {IR.shape[1]}개, 업종 지정 종목 {len(_g)}개")

# 일별 수익률 행렬 (가격제한폭 필터 후), 동일가중 시장, betaarb
# 가격제한폭을 넘는 일 수익률은 거르지 않는다. 대부분(94%)이 상장폐지 직전 정리매매(가격제한 없음)이고 시가총액이 가격과 같이 움직여서 실제 변동이다.
_drv = pd.DataFrame(_zp["ret"], _pd, _zp["codes"]).reindex(columns=R.columns).values
_ew = np.nanmean(_drv, axis=1)
_dm_idx = _pd.to_period("M")


def _beta_row(t):
    lo, hi = t - 61, t - 2
    rows = np.where((_dm_idx >= lo) & (_dm_idx <= hi))[0]
    if len(rows) == 0:
        return pd.Series(np.nan, index=R.columns)
    x = _ew[rows][:, None]
    y = _drv[rows]
    m = ~np.isnan(y)
    n = m.sum(axis=0)
    sx = (x * m).sum(0); sxx = (x * x * m).sum(0)
    y0 = np.where(m, y, 0.0)
    sy = y0.sum(0); sxy = (x * y0).sum(0)
    with np.errstate(all="ignore"):
        b = (n * sxy - sx * sy) / (n * sxx - sx ** 2)
    return pd.Series(np.where(n >= 750, b, np.nan), index=R.columns)


BETA = pd.DataFrame({t: _beta_row(t) for t in months}).T
print("betaarb 계산 완료")

# age: KRX 종목기본정보의 최초 상장일(collect_krx_listdate.py, 이전상장은 처음 시장 기준) 이후 개월 수. 월 t 말 값
_ld = pd.to_datetime(pd.read_csv(BASE / "데이터" / "tidy" / "krx_listdate.csv", dtype=str).set_index("stock_code")["list_dd"]
                     .reindex(R.columns), format="%Y%m%d")
_mo = np.array([p.year * 12 + p.month - 1 for p in months], dtype=float)
AGE = pd.DataFrame(np.log1p(np.clip(_mo[:, None] - (_ld.dt.year * 12 + _ld.dt.month - 1).to_numpy(float)[None, :], 0, None)),
                   index=months, columns=R.columns)
assert AGE.notna().mean().mean() > 0.99, "상장일 없는 종목이 많다"

# 분기 특성 (make_tidy_quarterly.py). 분기 격자(qi)에서 직전 분기/4분기 전을 정확히 맞춘 뒤, 공시월 말부터 쓴다.
AQ = pd.read_csv(BASE / "데이터" / "tidy" / "accounts_quarterly.csv", dtype={"corp_code": str}, parse_dates=["rcept_date"])
AQ["qi"] = AQ["fiscal_year"] * 4 + AQ["q"] - 1
_qw = lambda c: AQ.pivot(index="qi", columns="corp_code", values=c).reindex(range(AQ.qi.min(), AQ.qi.max() + 1))
_ni, _be, _at = _qw("ni_q"), _qw("be"), _qw("at")
_chg = _ni - _ni.shift(4)                                                  # 전년 동기 대비 분기 이익 변화
QV = {"roe": _ni / _be.shift(1).where(_be.shift(1) > 0), "roa": _ni / _at.shift(1).where(_at.shift(1) > 0),
      "sue": _chg / _chg.shift(1).rolling(8, min_periods=6).std(), "ni": _ni, "be": _be.where(_be > 0)}
_k = AQ[["corp_code", "qi", "rcept_date"]].assign(m=AQ["rcept_date"].dt.to_period("M")).sort_values(["corp_code", "m", "qi"])
_k = _k[_k["qi"] >= _k.groupby("corp_code")["qi"].cummax()].drop_duplicates(["corp_code", "m"], keep="last")   # 늦게 낸 옛 분기가 새 분기를 덮지 않게
_scode = dmap.reindex(R.columns)


def qpanel(name):
    """월 m 말에 공시돼 있던 최신 분기 값 (종목 x 월). 새 보고서가 6개월 넘게 없으면 비운다"""
    v = QV[name].stack().rename("v").reset_index()
    x = _k.merge(v, on=["corp_code", "qi"]).pivot(index="m", columns="corp_code", values="v")
    x = x.reindex(months).ffill(limit=6)
    out = x.reindex(columns=_scode.values)
    out.columns = R.columns
    return out


QP = {n: qpanel(n) for n in QV}
print("분기 특성 종목-월 채움 비율:", {n: round(float(QP[n].loc[pd.Period("2020-06", "M")].notna().mean()), 3) for n in QP})

# ------------------------------------------------------------------ 월간 특성 (월 t 수익률을 예측하는 값, t-1 말까지의 정보)
CH_M = {
    "mom": sum(R.shift(l) for l in range(2, 8)),
    "mom12": sum(R.shift(l) for l in range(2, 13)),
    "strev": R.shift(1),
    "price": np.log(CL.shift(1)),
    "age": AGE.shift(1),
    "roe": QP["roe"].shift(1),
    "roa": QP["roa"].shift(1),
    "rome": QP["ni"].shift(1) / MC.shift(4).where(MC.shift(4) > 0),        # IBQ / ME(t-4)
    "valuem": QP["be"].shift(1) / MC.shift(1).where(MC.shift(1) > 0),      # 최신 공시 BE / ME(t-1)
    "sue": QP["sue"].shift(1),
    "shvol": ((VOL.shift(1) + VOL.shift(2) + VOL.shift(3)) / 3) / SH.shift(1),
    "nissm": (SH_ADJ.shift(13) / SH_ADJ.shift(1)).where(lambda x: (x - 1).abs() > 1e-9),   # 식 그대로 (t-13 / t-1), 변화 없는 기업 제외(원문)
    "betaarb": BETA,
    "indmom": sum(IR_STOCK.shift(l) for l in range(1, 7)),
    "indrrev": R.shift(1) - IR_STOCK.shift(1),
    "momrev": sum(R.shift(l) for l in range(14, 20)),                   # t-19 ~ t-14
    "lrrev": sum(R.shift(l) for l in range(13, 61)),                    # t-60 ~ t-13
    "season": None,                                                     # 아래에서 채움
    "ciss": np.log(MC.shift(13) / MC.shift(60)) - sum(np.log1p(R.shift(l)) for l in range(13, 61)),
}


_sv = np.stack([R.shift(l).values for l in (12, 24, 36, 48, 60)])          # 같은 달 과거 5년 평균 (3개 이상 있을 때)
_cnt = np.sum(~np.isnan(_sv), axis=0)
with np.errstate(all="ignore"):
    _avg = np.nanmean(_sv, axis=0)
CH_M["season"] = pd.DataFrame(np.where(_cnt >= 3, _avg, np.nan), index=R.index, columns=R.columns)

DD = _pd
DRv = _drv
DMv = pd.DataFrame(_zp["mktcap"], DD, _zp["codes"]).reindex(columns=R.columns).values
COL_POS = {c: i for i, c in enumerate(R.columns)}
DAY_ROWS = {t: np.where(DD.to_period("M") == t)[0] for t in months}
if WEIGHT == "capw":       # 일별 상한 DCAP[i]: 직전 거래일 시총의 코스피 80분위. 코스피 구분은 날 i 가 속한 달의 형성 시점(직전 월말) 값
    _kos = (MKTW == "kospi").shift(1).reindex(DD.to_period("M")).fillna(False).values.astype(bool)
    DCAP = np.r_[np.nan, np.nanquantile(np.where(_kos[1:], DMv[:-1], np.nan), 0.8, axis=1)]
LAST_OK = None
print("일별 패널:", DRv.shape)

EXCL = {}
BM_ALERT = []      # 보유 중 B/M(장부/월말시총)이 30을 넘는 종목-월 기록 (이상치 점검용)


def formation(Y):
    """Y년 6월 말 투자 대상과 연간 특성"""
    j = pd.Period(f"{Y}-06", "M")
    d = pd.Period(f"{Y - 1}-12", "M")
    codes = R0.columns[R0.loc[j].notna() | (CL.loc[j].notna() & (VOL.loc[j] > 0))]
    rows = []
    ex = {"6월말 거래종목": len(codes), "이름(스팩 등)": 0, "DART 미연결(우선주 등)": 0, "해당 회계연도 재무 없음": 0,
          "자본<=0": 0, "6월 이후 최초 공시": 0, "(포함) 지배지분 사용": 0, "(포함) 전기값으로 채움": 0}
    for c in codes:
        if BAD_NAME.search(str(NAMEW.loc[j, c])):
            ex["이름(스팩 등)"] += 1
            continue
        if c not in dmap.index:
            ex["DART 미연결(우선주 등)"] += 1
            continue
        key = (dmap[c], Y - 1)
        if key not in A.index:
            ex["해당 회계연도 재무 없음"] += 1
            continue
        r = A.loc[key]
        # 공시 시점: 그 해 보고서에서 처음 공시된 값(lag 0)은 6월 말 이전이어야 한다.
        # 다음 해 보고서의 전기 열로만 얻은 값(lag>0)은 처음 공시값과 94.6% 같으므로 '알려져 있었다'고 본다.
        # (6월 말에 이미 상장된 종목만 대상이라 나중에 상장한 기업의 소급 값이 섞이지 않는다)
        # rcept_date 는 공시검색의 사업보고서 최초 공시일이다(make_tidy_accounts.py). 6월 말 뒤에 처음 공시됐으면 형성 시점에
        # 몰랐던 값이라 제외한다. (재무 값 자체는 정정된 최신 값일 수 있음)
        if r["equity_source_lag"] == 0 and Y - 1 > 2014 and r["rcept_date"] > pd.Timestamp(f"{Y}-06-30"):
            ex["6월 이후 최초 공시"] += 1
            continue
        if r["equity_source_lag"] > 0 or Y - 1 <= 2014:
            ex["(포함) 전기값으로 채움"] += 1
        prev = A.loc[(dmap[c], Y - 2)] if (dmap[c], Y - 2) in A.index else None
        fu = FULL.loc[key] if key in FULL.index else None
        fu0 = FULL.loc[(dmap[c], Y - 2)] if (dmap[c], Y - 2) in FULL.index else None
        g = lambda x, k: (x[k] if x is not None else np.nan)
        te = r["total_equity"]
        ce = g(fu, "controlling_equity")
        use_ce = (ce == ce) and (te > 0) and (-5 <= ce / te <= 1.5)
        be = ce if use_ce else te
        if use_ce:
            ex["(포함) 지배지분 사용"] += 1
        if not (be > 0):
            ex["자본<=0"] += 1
            continue
        ni_t, no = r["net_income"], g(fu, "ni_owners")
        ni_o = no if ((no == no) and (ni_t == ni_t) and abs(no - ni_t) <= 2 * abs(ni_t) + 0.05 * r["total_assets"]) else ni_t
        gp = g(fu, "gross_profit")
        if not (gp == gp) and fu is not None and r["sales"] == r["sales"] and g(fu, "cogs") == g(fu, "cogs"):
            gp = r["sales"] - fu["cogs"]                  # 매출총이익 항목이 없으면 매출-매출원가
        gp_prev = g(fu0, "gross_profit")
        if not (gp_prev == gp_prev) and prev is not None and prev["sales"] == prev["sales"] and g(fu0, "cogs") == g(fu0, "cogs"):
            gp_prev = prev["sales"] - fu0["cogs"]
        dd = pd.Period(f"{Y - 1}-12", "M")
        sh_chg = (SH_ADJ.loc[dd, c] / SH_ADJ.loc[dd - 12, c]) if (dd - 12) in SH_ADJ.index else np.nan
        rows.append(dict(code=c, be=be, at=r["total_assets"], ni=r["net_income"], ni_o=ni_o, sales=r["sales"],
                         ca=r["current_assets"], cl=r["current_liabilities"], ncl=r["noncurrent_liabilities"],
                         ni_prev=(prev["net_income"] if prev is not None else np.nan),
                         ca_prev=(prev["current_assets"] if prev is not None else np.nan),
                         cl_prev=(prev["current_liabilities"] if prev is not None else np.nan),
                         ncl_prev=(prev["noncurrent_liabilities"] if prev is not None else np.nan),
                         gp_prev=gp_prev, sh_chg=sh_chg, cash=g(fu, "cash"), debt=g(fu, "debt_total"),
                         invt=g(fu, "inventory"), invt_prev=g(fu0, "inventory"), ppe_prev=g(fu0, "ppe"),
                         gp=gp, cfo=g(fu, "cfo"), capex=g(fu, "capex_ppe"), ppe=g(fu, "ppe"),
                         capex_prev=g(fu0, "capex_ppe"), sales_prev=(prev["sales"] if prev is not None else np.nan),
                         at_prev=(prev["total_assets"] if prev is not None else np.nan),
                         me_jun=MC.loc[j, c], me_dec=MC.loc[d, c] if d in MC.index else np.nan))
    f = pd.DataFrame(rows).set_index("code")
    EXCL[Y] = {**ex, "최종 투자 대상": len(f)}
    f["market"] = MKTW.loc[j, f.index]
    f["size"] = f["me_jun"]
    ok = f["me_dec"] > 0
    f["value"] = (f["be"] / f["me_dec"]).where(ok)
    f["ep"] = (f["ni_o"] / f["me_dec"]).where(ok)
    f["sp"] = (f["sales"] / f["me_dec"]).where(ok)
    f["growth"] = f["at"] / f["at_prev"]
    f["roaa"] = f["ni_o"] / f["at"]
    f["roea"] = f["ni_o"] / f["be"]
    # 추가 (DART 전체 재무제표 기반)
    f["prof"] = f["gp"] / f["at"]
    f["gmargins"] = f["gp"] / f["sales"]
    f["aturnover"] = f["sales"] / f["at"]
    f["lev"] = (f["at"] / f["me_dec"]).where(ok)
    f["sgrowth"] = f["sales"] / f["sales_prev"]
    f["igrowth"] = f["capex"] / f["capex_prev"]
    f["invcap"] = f["capex"] / f["ppe"]
    f["cfp"] = (f["cfo"] / f["me_dec"]).where(ok)
    f["accruals"] = (f["ni"] - f["cfo"]) / ((f["at"] + f["at_prev"]) / 2)
    f["valprof"] = f["value"].rank(pct=True) + f["prof"].rank(pct=True)
    # fscore (Piotroski 9개 신호). 하나라도 계산 못 하면 NaN
    roa, roa_p = f["ni"] / f["at"], f["ni_prev"] / f["at_prev"]
    sig = {
        "ib": f["ni"] > 0, "droa": roa > roa_p, "cfo": f["cfo"] > 0, "accr": f["cfo"] > f["ni"],
        "lev": (f["ncl"] / f["at"]) < (f["ncl_prev"] / f["at_prev"]),
        "liq": (f["ca"] / f["cl"]) > (f["ca_prev"] / f["cl_prev"]),
        "iss": f["sh_chg"] <= 1.01,
        "dgm": (f["gp"] / f["sales"]) > (f["gp_prev"] / f["sales_prev"]),
        "dato": (f["sales"] / f["at"]) > (f["sales_prev"] / f["at_prev"]),
    }
    inputs_ok = (f[["ni", "at", "ni_prev", "at_prev", "cfo", "ncl", "ncl_prev", "ca", "cl", "ca_prev", "cl_prev", "sh_chg",
                    "gp", "sales", "gp_prev", "sales_prev"]].notna().all(axis=1) & (f["at"] > 0) & (f["at_prev"] > 0)
                 & (f["cl"] > 0) & (f["cl_prev"] > 0) & (f["sales"] > 0) & (f["sales_prev"] > 0))
    f["fscore"] = sum(v.astype(float) for v in sig.values()).where(inputs_ok)
    f["noa"] = ((f["be"] + f["debt"].fillna(0) - f["cash"]) / f["at_prev"]).where(f["at_prev"] > 0)
    f["inv"] = (((f["ppe"] + f["invt"].fillna(0)) - (f["ppe_prev"] + f["invt_prev"].fillna(0))) / f["at_prev"]).where(f["at_prev"] > 0)
    f["nissa"] = (SH_ADJ.loc[j, f.index] / SH_ADJ.loc[j - 12, f.index]) if (j - 12) in SH_ADJ.index else np.nan
    f["nissa"] = f["nissa"].where((f["nissa"] - 1).abs() > 1e-9)          # 주식수 변화 없는 기업 제외(원문)
    return f.replace([np.inf, -np.inf], np.nan)


def decile(x, kospi_mask, f=None):
    """코스피 종목의 10분위 경계를 전체에 적용. 라벨 1..10 (값이 클수록 큰 번호, f 가 FLIP 이면 작을수록 큰 번호)"""
    if f in FLIP:
        x = -x
    base = x[kospi_mask].dropna()
    if len(base) < 50:
        return pd.Series(np.nan, index=x.index)
    bp = np.quantile(base, np.arange(1, 10) / 10)
    lab = pd.Series(np.searchsorted(bp, x.values, side="right") + 1, index=x.index, dtype=float)
    return lab.where(x.notna())


def portfolio_stats(t, members, be):
    """members: Series(code -> decile) 이번 달 보유 종목. 반환: (ret, totalme, bm, n) 각 길이 10 배열"""
    tprev = t - 1
    ret = np.full(10, np.nan); tme = np.full(10, np.nan); bm = np.full(10, np.nan); n = np.zeros(10)
    r = R.loc[t, members.index]
    w = MC.loc[tprev, members.index] if tprev in MC.index else pd.Series(np.nan, index=members.index)
    if WEIGHT == "ex2":
        w = w.where(~w.index.isin(EX2))            # 빠진 종목은 ok=False 라 일별에서도 빠진다
    if WEIGHT == "capw":
        w = np.minimum(w, CAPV.get(tprev, np.inf))
    me_end = MC.loc[t, members.index]
    ok = r.notna() & (w > 0) & (me_end > 0)
    global LAST_OK
    LAST_OK = ok
    bm_i = (be.reindex(members.index) / me_end).where(ok)
    for c in bm_i.index[bm_i > 30]:
        BM_ALERT.append((str(t), c, NAME.get(c, ""), be[c] / 1e8, me_end[c] / 1e8, bm_i[c]))
    for p in range(1, 11):
        idx = members.index[(members.values == p) & ok.values]
        n[p - 1] = len(idx)
        if len(idx) == 0:
            continue
        ww = w[idx]
        ret[p - 1] = wavg(r[idx].values, ww.values)
        tme[p - 1] = ww.sum()
        bm[p - 1] = be[idx].sum() / me_end[idx].sum()
    return ret, tme, bm, n



def ff_days(days):
    """size, value 일별 10분위로 만든 시장/SMB/HML (이미 계산된 날만)"""
    out = {}
    for dt in days:
        try:
            r1, t1 = resd["size"]["ret"][dt], resd["size"]["tme"][dt]
            r2 = resd["value"]["ret"][dt]
        except KeyError:
            continue
        mkt = np.nansum(r1 * t1) / np.nansum(t1)
        out[dt] = (mkt, np.nanmean(r1[7:]) - np.nanmean(r1[:3]), np.nanmean(r2[7:]) - np.nanmean(r2[:3]))   # size 는 FLIP 이라 p10 = 소형
    return pd.DataFrame(out, index=["mkt", "smb", "hml"]).T


IVOL_CACHE = {}


def ivol_row(t):
    if t in IVOL_CACHE:
        return IVOL_CACHE[t]
    lo, hi = t - 4, t - 2
    rows = np.where((_dm_idx >= lo) & (_dm_idx <= hi))[0]
    out = pd.Series(np.nan, index=R.columns)
    fac = ff_days([_pd[i] for i in rows])
    if len(rows) > 0 and len(fac) == len(rows):          # 3개월 전체 요인이 있어야 함
        X = np.column_stack([np.ones(len(rows)), fac.values])
        y = _drv[rows]
        m = ~np.isnan(y)
        y0 = np.where(m, y, 0.0)
        xtx = np.einsum("ti,tj,tk->kij", X, X, m.astype(float))
        xty = np.einsum("ti,tk->ki", X, y0)
        n = m.sum(0)
        ok = n >= 40
        beta = np.full((y.shape[1], 4), np.nan)
        beta[ok] = np.linalg.solve(xtx[ok], xty[ok][..., None])[..., 0]
        res_ = np.where(m, y0 - X @ beta.T, 0.0)
        sd = np.sqrt((res_ ** 2).sum(0) / np.maximum(n - 4, 1))
        out = pd.Series(np.where(ok, sd, np.nan), index=R.columns)
    IVOL_CACHE[t] = out
    return out


def daily_stats(t, members, ok):
    """이번 달 보유 종목의 일별 10분위 가중 수익률. 반환: {날짜: (ret[10], totalme[10], n[10])}"""
    sel = ok.values
    pos = np.array([COL_POS[c] for c in members.index[sel]])
    lab = members.values[sel].astype(int)
    out = {}
    for i in DAY_ROWS.get(t, []):
        if i == 0:
            continue
        r, w = DRv[i, pos], DMv[i - 1, pos]
        if WEIGHT == "capw":
            w = np.minimum(w, DCAP[i])
        v = np.isfinite(r) & np.isfinite(w) & (w > 0)
        ret = np.full(10, np.nan); tme = np.full(10, np.nan); n = np.zeros(10)
        for p in range(1, 11):
            m = v & (lab == p)
            n[p - 1] = m.sum()
            if m.any():
                ret[p - 1] = wavg(r[m], w[m])
                tme[p - 1] = w[m].sum()
        out[DD[i]] = (ret, tme, n)
    return out


# ------------------------------------------------------------------ 본 계산
first_valid = months[0]
Ys = [Y for Y in range(MIN_Y, months[-1].year + 1)
      if pd.Period(f"{Y - 1}-07", "M") >= first_valid and pd.Period(f"{Y}-06", "M") in months]
print("형성 연도:", Ys[0], "~", Ys[-1], "| 월 범위:", months[0], "~", months[-1])

ALL = ANNUAL + MONTHLY + ANNUAL_DART + MONTHLY_NEW + MONTHLY_DART + ANNUAL_PRICE + MONTHLY_X
res = {f: {k: {} for k in ("ret", "tme", "bm", "n")} for f in ALL}
resd = {f: {k: {} for k in ("ret", "tme", "n")} for f in ALL}
univ_log = []
for Y in Ys:
    F = formation(Y)
    kospi = (F["market"] == "kospi")
    univ_log.append((Y, len(F), int(kospi.sum())))
    win = [t for t in pd.period_range(f"{Y}-07", f"{Y + 1}-06", freq="M") if t in months]
    ann_lab = {f: decile(F[f], kospi, f) for f in ANNUAL}
    ann_lab.update({f: decile(F[f], kospi, f) for f in ANNUAL_PRICE})
    if Y >= MIN_Y_DART:
        ann_lab.update({f: decile(F[f], kospi, f) for f in ANNUAL_DART})
    for t in win:
        for f in ann_lab:
            if ONLY and f not in ONLY:
                continue
            lab = ann_lab[f].dropna()
            if len(lab) == 0:
                continue
            a, b, c, n = portfolio_stats(t, lab, F["be"])
            for k, v in zip(("ret", "tme", "bm", "n"), (a, b, c, n)):
                res[f][k][t] = v
            for dt, (a_, b_, n_) in daily_stats(t, lab, LAST_OK).items():
                for k, v in zip(("ret", "tme", "n"), (a_, b_, n_)):
                    resd[f][k][dt] = v
        mom_rank = CH_M["mom"].loc[t, F.index].rank(pct=True)
        combo = {"valmom": F["value"].rank(pct=True) + mom_rank}
        iv = ivol_row(t).reindex(F.index)
        combo["ivol"] = iv
        if iv.notna().sum() > 100:
            low = iv <= iv[kospi].median()
            irl = CH_M["indrrev"].loc[t, F.index].where(low)
            combo["indrrevlv"] = irl
            combo["indmomrev"] = CH_M["indmom"].loc[t, F.index].rank(pct=True) + (-irl).rank(pct=True)   # 반전: 낮은 indrrevlv 가 long
        if Y >= MIN_Y_DART:
            combo["valmomprof"] = F["value"].rank(pct=True) + F["prof"].rank(pct=True) + mom_rank
        for f in MONTHLY + MONTHLY_NEW + MONTHLY_DART + MONTHLY_X:
            if ONLY and f not in ONLY:
                continue
            if f in combo:
                x = combo[f]
            elif f in CH_M:
                x = CH_M[f].loc[t, F.index]
            else:
                continue
            lab = decile(x, kospi, f).dropna()
            if len(lab) == 0:
                continue
            a, b, c, n = portfolio_stats(t, lab, F["be"])
            for k, v in zip(("ret", "tme", "bm", "n"), (a, b, c, n)):
                res[f][k][t] = v
            for dt, (a_, b_, n_) in daily_stats(t, lab, LAST_OK).items():
                for k, v in zip(("ret", "tme", "n"), (a_, b_, n_)):
                    resd[f][k][dt] = v

print("연도별 투자 대상(전체/코스피):", univ_log)
if BM_ALERT:
    al = pd.DataFrame(BM_ALERT, columns=["월", "코드", "이름", "BE(억)", "월말시총(억)", "BE/ME"]).drop_duplicates(["월", "코드"])
    print(f"\n[이상치] 월말 B/M>30 인 종목-월 {len(al)}건, 종목 {al['코드'].nunique()}개. 상위:")
    print(al.sort_values("BE/ME", ascending=False).head(12).round(1).to_string(index=False))
print("\n[형성 연도별 제외 사유]")
print(pd.DataFrame(EXCL).T.to_string())

NAMES = {"ret": "ret10", "tme": "totalme10", "bm": "bmc10", "n": "n10"}
summary = []
for f in ALL:
    for k, fn in NAMES.items():
        d = pd.DataFrame(res[f][k]).T
        if d.empty:
            continue
        d.columns = [f"p{i}" for i in range(1, 11)]
        d.index = [p.strftime("%m/%Y") for p in d.index]
        d.index.name = "date"
        d.to_csv(OUT / f"{fn}_{f}.csv", encoding="utf-8")
    for k, fn in (("ret", "ret10"), ("tme", "totalme10"), ("n", "n10")):
        dd = pd.DataFrame(resd[f][k]).T.sort_index()
        if dd.empty:
            continue
        dd.columns = [f"p{i}" for i in range(1, 11)]
        dd.index = [x.strftime("%m/%d/%Y") for x in dd.index]
        dd.index.name = "date"
        dd.to_csv(OUT_D / f"{fn}_{f}.csv", encoding="utf-8")
    rr = pd.DataFrame(res[f]["ret"]).T
    nn = pd.DataFrame(res[f]["n"]).T
    if rr.empty:
        summary.append((f, 0, np.nan, np.nan, np.nan)); continue
    ls = rr[9] - rr[0]
    summary.append((f, len(rr), nn.values.mean(), nn.values.min(), ls.mean() * 12 * 100, ls.std() * np.sqrt(12) * 100))
print("\n팩터 | 개월 | 분위당 평균 종목 | 최소 종목 | 롱숏 연평균% | 연변동성%")
for s in summary:
    if s[1] == 0:
        print(f"{s[0]:7s}| 0")
    else:
        print(f"{s[0]:7s}| {s[1]:4d} | {s[2]:7.1f} | {s[3]:4.0f} | {s[4]:7.2f} | {s[5]:6.2f}")
print("\n저장 위치:", OUT)
