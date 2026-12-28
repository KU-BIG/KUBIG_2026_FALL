"""입력 어댑터. 공통 형식 Data:
- ls_d : 일별 롱숏 (날짜 × 팩터) DataFrame
- mkt_d: 일별 Rm Series
- ls_m : 월별 롱숏 (월 첫날 인덱스 × 팩터)
- mkt_m: 월별 Rm
- bm_m : (선택) 월별 bm 신호. 없으면 V 전략을 만들지 않는다.
비중 상한 팩터나 미국 자료도 같은 형식으로 만들어 넣으면 run.run 이 그대로 돈다.
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT, Spec

KOREA_CSV = ROOT / "korea_data_factor.csv"
_RAW = {}


@dataclass
class Data:
    ls_d: pd.DataFrame
    mkt_d: pd.Series
    ls_m: pd.DataFrame
    mkt_m: pd.Series
    bm_m: pd.DataFrame | None = None
    source: str = ""

    def copy(self):
        return Data(self.ls_d.copy(), self.mkt_d.copy(), self.ls_m.copy(), self.mkt_m.copy(),
                    None if self.bm_m is None else self.bm_m.copy(), self.source)


def _hi_lo(d):
    return d["p10"] - d["p1"]


def _korea_freq(freq, path=KOREA_CSV):
    """work/code/run_mvp.py 의 load() 와 같은 연산 (long csv → ls, mkt, bm)."""
    key = str(path)
    if key not in _RAW:
        _RAW[key] = pd.read_csv(path)
    x = _RAW[key]
    x = x[x.frequency == ("D" if freq == "daily" else "M")].copy()
    x["date"] = pd.to_datetime(x["date"])
    names = sorted(n for n in x.factor.unique() if n != "sue")

    def rd(f, col):
        d = x[x.factor == f].set_index("date").sort_index()
        return d[[f"{col}_p{i}" for i in range(1, 11)]].set_axis([f"p{i}" for i in range(1, 11)], axis=1)

    # [P3] DataFrame.eval("p10 - p1") 대신 직접 뺄셈 (같은 IEEE 연산). 이 PC 의 numexpr 2.14.1 이 가끔 틀린 값(열 전체 0)을 냈다.
    ls = pd.concat({f: _hi_lo(rd(f, "ret")) for f in names}, axis=1)
    r, me = rd("size", "ret"), rd("size", "totalme")
    mkt = (r * me).sum(axis=1) / me.sum(axis=1)
    out = {"ls": ls.loc["2016-07":], "mkt": mkt.loc["2016-07":]}
    if freq == "monthly":
        out["bm"] = pd.concat({f: _hi_lo(np.log(rd(f, "bm"))) for f in names}, axis=1).loc["2016-07":]
    return out


def load_korea(spec: Spec, path=KOREA_CSV) -> Data:
    """한국 자료. spec.flip 의 팩터는 롱숏·bm 부호를 뒤집고, spec.bmlag 이면 bm 을 한 달 지연한다 (0~1단계와 같은 순서)."""
    d, m = _korea_freq("daily", path), _korea_freq("monthly", path)
    if spec.flip:
        fl = list(spec.flip)
        for x in (d["ls"], m["ls"], m["bm"]):
            x[fl] = -x[fl]
    if spec.bmlag:
        m["bm"] = m["bm"].shift(1)
    return Data(d["ls"], d["mkt"], m["ls"], m["mkt"], m["bm"], source=f"korea:{path.name}")


# =====================================================================
# [P3] 44개 팩터 v4 long 파일 (SJY factor_long, 가중 4종). work/data/factors_44_{scheme}.csv
# =====================================================================
DATA_DIR = ROOT / "work/data"


def long_path(scheme):
    return DATA_DIR / f"factors_44_{scheme}.csv"


def load_long(path, rm="base", spec: Spec | None = None) -> Data:
    """44개 팩터 long 파일 → Data. 롱숏 = ret_p10 − ret_p1 (파일이 이미 v4 방향이라 기본 부호 반전 없음).
    rm = "base"  : base 파일(factors_44_base.csv)의 size 10분위 VW (프로토콜 v0.2 2.1절, 가중 방식 사이에 z 정의를 같게).
    rm = "scheme": 이 파일 자신의 size 10분위 VW (견고성용; JHP market_return_{scheme}.csv 와 같은 정의).
    spec: flip(등변성 확인용 부호 반전), bmlag 만 쓴다. None 이면 flip 없음, bmlag True.
    bm 신호 = log bm_p10 − log bm_p1 (load_korea 와 같은 식)."""
    path = Path(path)
    if rm == "base":
        mpath = long_path("base")
    elif rm == "scheme":
        mpath = path
    else:
        raise ValueError(f"rm = {rm!r}")
    d, m = _korea_freq("daily", path), _korea_freq("monthly", path)
    if mpath != path:
        md, mm = _korea_freq("daily", mpath), _korea_freq("monthly", mpath)
        d["mkt"], m["mkt"] = md["mkt"], mm["mkt"]
    assert len(d["ls"].columns) == 44 and not d["ls"].isna().any().any() and not m["ls"].isna().any().any()
    assert (d["ls"].std() > 0).all() and (m["ls"].std() > 0).all(), "롱숏 열이 상수(0) — 로딩 오류"
    assert d["mkt"].index.equals(d["ls"].index) and m["mkt"].index.equals(m["ls"].index)
    flip = tuple(spec.flip) if spec is not None else ()
    if flip:
        fl = list(flip)
        for x in (d["ls"], m["ls"], m["bm"]):
            x[fl] = -x[fl]
    if spec is None or spec.bmlag:
        m["bm"] = m["bm"].shift(1)
    return Data(d["ls"], d["mkt"], m["ls"], m["mkt"], m["bm"], source=f"long:{path.name}:rm={rm}")


def load_data(spec: Spec) -> Data:
    """사양의 자료 선택(spec.scheme, spec.rm)대로 읽는다. "orig" 는 원본 csv (load_korea). [P4] "hks" 는 미국 HKS (load_hks)."""
    if spec.scheme == "orig":
        return load_korea(spec)
    if spec.scheme == "hks":
        return load_hks(spec)
    return load_long(long_path(spec.scheme), rm=spec.rm, spec=spec)


# =====================================================================
# [P4] 미국 HKS(2020) anomaly 포트폴리오 (프로토콜 v1 후보 2.2절). work/data/us/hks/{daily,monthly}/
# - 팩터: hks_anomaly_map.csv 의 in_hks2020_50 = True (50개)
# - 일별 롱숏 = 일별 ret10 p10 − p1, 월별 롱숏 = 월별 원본 ret10 p10 − p1
# - Rm = size 10분위 수익을 같은 행의 totalme10 으로 가중 (일별, 월별 각각; 한국 _korea_freq 와 같은 식)
# - 패널 시작(hks_panel): 매달 말(그달 마지막 거래일) 일별 n10 의 p1, p10 이 모두 min_n 이상이고, 그달 일별 p1·p10 수익과
#   월별 ret10 p1·p10 이 비어 있지 않으면 "충족". 그 달부터 끝까지 계속 충족하는 첫 달 = 팩터의 첫 충족 달.
#   끝달이 미충족이면 제외. 남은 팩터의 첫 충족 달 중 가장 늦은 달 = 패널 시작. 종목 수와 결측 여부만 쓴다.
# - 수익률의 평균·분산·상관 같은 통계는 여기서 계산하지 않는다(미국은 확증 표본).
# [P5] (4단계 Q1 답, 프로토콜 v1.1 후보 2.2절) 미국 표본 끝 = 2018-01 (50개 팩터 모두 일별·월별 자료가 있는 마지막 달).
#      hks_panel 의 기본 end = HKS_END. end=None 이면 배포 자료 끝(2018-06)까지 보는 4단계 규칙(42개)이다(재현용).
# [P5] (4단계 Q3 답) Rm 가중 시점 판정: size 10분위마다 totalme_{t+1}/totalme_t − 1 의 상관이 같은 기간 수익 ret_t 와
#      분위 10개 × 일별·월별 × (배포 자료 전체, 미국 표본) 40칸 모두 0.50~0.97, 다음 기간 수익 ret_{t+1} 과 −0.00~0.19 → 기초 값.
#      따라서 같은 행으로 가중한다(HKS_RM_WEIGHT = "same", 4단계 구현 그대로). work/code/p5_part2_rm_timing.py
# =====================================================================
US_HKS = DATA_DIR / "us/hks"
HKS_MIN_N = 10
HKS_EVAL_TRAIN_MONTHS = 36
HKS_END = "2018-01"
HKS_RM_WEIGHT = "same"           # "same": 같은 행 totalme10 (기초 값) | "prev": 직전 행 (기말 값일 때)
_HKS = {}


def hks_names():
    """논문 50개 (hks_anomaly_map.csv 의 in_hks2020_50 = True), 이름순 (한국 로더와 같이 정렬)."""
    m = pd.read_csv(US_HKS / "hks_anomaly_map.csv")
    keep = m[m.in_hks2020_50.astype(str).str.lower() == "true"].file_key
    names = sorted(keep)
    assert len(names) == 50, len(names)
    return names


def _hks_file(kind, freq, key):
    k = (kind, freq, key)
    if k not in _HKS:
        x = pd.read_csv(US_HKS / freq / f"{kind}_{key}.csv")
        x["date"] = pd.to_datetime(x["date"], format="%m/%d/%Y" if freq == "daily" else "%m/%Y")
        x = x.set_index("date").sort_index()
        assert list(x.columns) == [f"p{i}" for i in range(1, 11)] and x.index.is_unique
        _HKS[k] = x
    return _HKS[k]


def hks_raw(names=None, rm_weight=None):
    """50개 팩터의 원자료 (결측 포함, 자르지 않음).
    반환 dict: ls_d, ls_m (롱숏), r1_d, r10_d, r1_m, r10_m (다리 수익), n1_d, n10_d (일별 종목 수), mkt_d, mkt_m.
    [P5] rm_weight: None = HKS_RM_WEIGHT. "same" = 같은 행 totalme10, "prev" = 직전 행 (첫 행은 NaN)."""
    names = names or hks_names()
    rm_weight = rm_weight or HKS_RM_WEIGHT
    assert rm_weight in ("same", "prev"), rm_weight
    out = {}
    for freq, sfx in (("daily", "d"), ("monthly", "m")):
        r = {f: _hks_file("ret10", freq, f) for f in names}
        out[f"r1_{sfx}"] = pd.concat({f: r[f]["p1"] for f in names}, axis=1)
        out[f"r10_{sfx}"] = pd.concat({f: r[f]["p10"] for f in names}, axis=1)
        out[f"ls_{sfx}"] = pd.concat({f: _hi_lo(r[f]) for f in names}, axis=1)
        rs, me = _hks_file("ret10", freq, "size"), _hks_file("totalme10", freq, "size")
        assert rs.index.equals(me.index)
        if rm_weight == "prev":
            me = me.shift(1)
        out[f"mkt_{sfx}"] = (rs * me).sum(axis=1) / me.sum(axis=1)
        out[f"mkt_{sfx}_nan"] = int(rs.isna().any(axis=1).sum() + me.isna().any(axis=1).sum())
    n = {f: _hks_file("n10", "daily", f) for f in names}
    out["n1_d"] = pd.concat({f: n[f]["p1"] for f in names}, axis=1)
    out["n10_d"] = pd.concat({f: n[f]["p10"] for f in names}, axis=1)
    out["ls_m"].index = out["ls_m"].index.to_period("M").to_timestamp()       # 월 첫날 인덱스 (한국과 같음)
    for k in ("r1_m", "r10_m", "mkt_m"):
        out[k].index = out[k].index.to_period("M").to_timestamp()
    return out


def hks_month_ok(raw, min_n=HKS_MIN_N):
    """(달 × 팩터) 충족 여부와 구성 요소. 달 인덱스 = 월 첫날."""
    per = raw["n1_d"].index.to_period("M")
    last = raw["n1_d"].groupby(per).tail(1)                                    # 그달 마지막 거래일 행
    n1 = last.set_axis(last.index.to_period("M").to_timestamp())
    n10 = raw["n10_d"].groupby(per).tail(1)
    n10 = n10.set_axis(n10.index.to_period("M").to_timestamp())
    cnt_ok = (n1 >= min_n) & (n10 >= min_n)                                    # NaN 은 False
    pd_ = raw["r1_d"].index.to_period("M")
    dnan = (raw["r1_d"].isna() | raw["r10_d"].isna()).groupby(pd_).any()
    dnan.index = dnan.index.to_timestamp()
    mnan = raw["r1_m"].isna() | raw["r10_m"].isna()
    months = cnt_ok.index
    assert months.equals(dnan.index) and months.equals(mnan.index), "일별·월별 달 범위가 다름"
    ok = cnt_ok & ~dnan & ~mnan
    return dict(ok=ok, cnt_ok=cnt_ok, daily_nan=dnan, monthly_nan=mnan, n1=n1, n10=n10)


def hks_panel(min_n=HKS_MIN_N, raw=None, end=HKS_END):
    """패널 시작 규칙. 반환 dict(table(팩터별), factors(남은 팩터), panel_start, first_rebalance, first_scored, ...).
    end: "YYYY-MM" 이면 그 달을 표본 끝으로 보고 규칙을 적용한다. [P5] 기본 = HKS_END (2018-01, 프로토콜 v1.1 2.2절).
    None 이면 배포 자료 끝(2018-06)까지 (4단계 규칙, 재현용)."""
    raw = raw or hks_raw()
    mo = hks_month_ok(raw, min_n)
    if end is not None:
        mo = {k: v.loc[:pd.Timestamp(end)] for k, v in mo.items()}
    ok = mo["ok"]
    rows = []
    for f in ok.columns:
        o = ok[f].values
        tail_ok = np.flip(np.cumprod(np.flip(o)).astype(bool))                 # 그 달부터 끝까지 모두 충족
        first = ok.index[np.argmax(tail_ok)] if tail_ok.any() else pd.NaT
        first_data = raw["r1_m"][f].dropna().index.min()
        reason = ""
        if not tail_ok.any():
            why = []
            if not mo["cnt_ok"][f].iloc[-1]:
                why.append(f"끝달 종목 수 p1 {mo['n1'][f].iloc[-1]:.0f}, p10 {mo['n10'][f].iloc[-1]:.0f}")
            if mo["daily_nan"][f].iloc[-1] or mo["monthly_nan"][f].iloc[-1]:
                why.append("끝달 수익률 결측")
            reason = "자료 끝까지 조건을 채우지 못함" + (f" ({'; '.join(why)})" if why else "")
        # 첫 충족 달을 정한 마지막 미충족 달 (참고)
        bad = ok.index[~ok[f].values]
        last_bad = bad[bad < first].max() if (tail_ok.any() and (bad < first).any()) else pd.NaT
        rows.append(dict(factor=f, first_data_month=first_data, first_ok_month=first, last_fail_before=last_bad,
                         n_fail_months_after_data_start=int((~ok[f].loc[first_data:]).sum()) if pd.notna(first_data) else None,
                         excluded=not tail_ok.any(), reason=reason))
    tab = pd.DataFrame(rows)
    keep = tab[~tab.excluded]
    start = keep.first_ok_month.max()
    months = ok.index
    i0 = months.get_loc(start)
    first_reb = months[i0 + HKS_EVAL_TRAIN_MONTHS - 1] if i0 + HKS_EVAL_TRAIN_MONTHS - 1 < len(months) else pd.NaT
    first_scored = months[i0 + HKS_EVAL_TRAIN_MONTHS] if i0 + HKS_EVAL_TRAIN_MONTHS < len(months) else pd.NaT
    tab["binding"] = tab.first_ok_month == start
    return dict(table=tab, factors=list(keep.factor), panel_start=start, first_rebalance=first_reb, first_scored=first_scored,
                last_month=months[-1], min_n=min_n, month_ok=mo, end=end)


def load_hks(spec: Spec | None = None, min_n=HKS_MIN_N, raw=None, panel=None) -> Data:
    """HKS 패널 (패널 시작 달 첫 거래일 ~ 표본 끝 달 마지막 거래일, 남은 팩터). [P5] 기본 panel = hks_panel() → 표본 끝 2018-01.
    spec.flip 은 롱숏 부호 반전(등변성 확인용). bm 신호 없음."""
    raw = raw or hks_raw()
    panel = panel or hks_panel(min_n, raw)
    fac, start, lastm = panel["factors"], panel["panel_start"], panel["last_month"]
    lastd = lastm + pd.offsets.MonthEnd(0)
    ls_d = raw["ls_d"].loc[start:lastd, fac].copy()
    ls_m = raw["ls_m"].loc[start:lastm, fac].copy()
    mkt_d, mkt_m = raw["mkt_d"].loc[start:lastd].copy(), raw["mkt_m"].loc[start:lastm].copy()
    assert mkt_d.index.equals(ls_d.index) and mkt_m.index.equals(ls_m.index)
    assert not ls_d.isna().any().any() and not ls_m.isna().any().any(), "패널 구간 안에 결측"
    assert not mkt_d.isna().any() and not mkt_m.isna().any()
    flip = tuple(spec.flip) if spec is not None else ()
    if flip:
        fl = list(flip)
        ls_d[fl], ls_m[fl] = -ls_d[fl], -ls_m[fl]
    return Data(ls_d, mkt_d, ls_m, mkt_m, None, source=f"hks:{len(fac)}f:{start:%Y-%m}~{lastm:%Y-%m}:min_n{panel['min_n']}")
