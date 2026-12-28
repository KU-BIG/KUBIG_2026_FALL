r"""[P5 Part 1] 미국 HKS 패널, 표본 끝 2018-01 (프로토콜 v1.1 후보 2.2절, 4단계 Q1 답 (b)). 종목 수와 결측 여부만 쓴다.
수익률의 평균·분산·상관·SR 은 계산하지 않는다.
- hks_panel() 기본값(end = HKS_END = 2018-01)으로 팩터 수, 패널 시작, 정한 팩터, 첫 리밸런싱, 첫 채점, 채점 달 수.
- 최소 종목 수 5, 10, 20 민감도. 로더 점검(기간, 행 수, 결측).
출력: work/results/p5/us_panel/{panel_factors.csv, panel_start_by_min_n.csv, loader_check.csv}
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.data import HKS_END, hks_names, hks_panel, hks_raw, load_hks  # noqa: E402

OUT = ROOT / "work/results/p5/us_panel"


def ym(x):
    return "" if pd.isna(x) else f"{pd.Timestamp(x):%Y-%m}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = hks_names()
    raw = hks_raw(names)
    panels = {n: hks_panel(n, raw) for n in (5, 10, 20)}
    P = panels[10]
    assert f"{P['last_month']:%Y-%m}" == HKS_END
    tab = P["table"].copy()
    tab["last_data_month"] = tab.factor.map({f: ym(raw["r1_m"][f].dropna().index.max()) for f in names})
    for c in ("first_data_month", "first_ok_month", "last_fail_before"):
        tab[c] = tab[c].map(ym)
    tab = tab.sort_values(["excluded", "first_ok_month", "factor"], ascending=[False, False, True])
    tab.to_csv(OUT / "panel_factors.csv", index=False, encoding="utf-8-sig")
    rows = []
    for n, p in panels.items():
        t = p["table"]
        d = load_hks(None, n, raw, p)
        rows.append(dict(end=HKS_END, min_n=n, n_factors=len(p["factors"]), excluded=", ".join(t[t.excluded].factor),
                         panel_start=ym(p["panel_start"]), binding=", ".join(t[t.binding & ~t.excluded].factor),
                         first_rebalance=ym(p["first_rebalance"]), first_scored=ym(p["first_scored"]), last_month=ym(p["last_month"]),
                         scored_months=len(d.ls_m.loc[p["first_scored"]:])))
    ps = pd.DataFrame(rows)
    ps.to_csv(OUT / "panel_start_by_min_n.csv", index=False, encoding="utf-8-sig")
    # 로더 점검 (기준 10개)
    data = load_hks(None, 10, raw, P)
    mo = P["month_ok"]
    ret_only = (mo["cnt_ok"] & (mo["daily_nan"] | mo["monthly_nan"]))
    dpm = data.ls_d.groupby(data.ls_d.index.to_period("M")).size()
    chk = [("팩터 수", f"{len(P['factors'])} / {len(names)}"),
           ("표본 끝 (HKS_END)", HKS_END),
           ("패널 일별 기간", f"{data.ls_d.index.min():%Y-%m-%d} ~ {data.ls_d.index.max():%Y-%m-%d}"),
           ("패널 거래일 수", len(data.ls_d)),
           ("패널 월 수", len(data.ls_m)),
           ("패널 월별 거래일 수 (최소~최대)", f"{dpm.min()} ~ {dpm.max()}"),
           ("패널 일별 달과 월별 달 일치", bool((dpm.index.to_timestamp() == data.ls_m.index).all())),
           ("패널 구간 결측: 일별 롱숏, 월별 롱숏", f"{int(data.ls_d.isna().sum().sum())}, {int(data.ls_m.isna().sum().sum())}"),
           ("패널 구간 결측: Rm 일별, 월별", f"{int(data.mkt_d.isna().sum())}, {int(data.mkt_m.isna().sum())}"),
           ("(팩터, 달) 미충족 중 종목 수 충족·수익률 결측", int(ret_only.sum().sum())),
           ("평가: 첫 리밸런싱 달 말 / 첫 채점 달", f"{ym(P['first_rebalance'])} / {ym(P['first_scored'])}"),
           ("평가 채점 달 수", len(data.ls_m.loc[P["first_scored"]:])),
           ("source", data.source)]
    lc = pd.DataFrame(chk, columns=["item", "value"])
    lc.to_csv(OUT / "loader_check.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(ps.to_string())
    print(tab[tab.binding | (tab.first_ok_month != tab.first_ok_month.min())].to_string())
    print(lc.to_string())


if __name__ == "__main__":
    main()
