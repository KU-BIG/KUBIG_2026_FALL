r"""[P4 Part 6] 미국 HKS 로더 점검과 패널 시작 (프로토콜 v1 후보 2.2절). 종목 수와 결측 여부만 쓴다.
수익률의 평균·분산·상관·SR 은 계산하지 않는다.
출력: work/results/p4/hks/{panel_factors_n10.csv, panel_start_by_min_n.csv, loader_check.csv, month_ok_n10.csv}
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.data import hks_names, hks_panel, hks_raw, load_hks  # noqa: E402

OUT = ROOT / "work/results/p4/hks"


def ym(x):
    return "" if pd.isna(x) else f"{pd.Timestamp(x):%Y-%m}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    names = hks_names()
    raw = hks_raw(names)
    panels = {n: hks_panel(n, raw, end=None) for n in (5, 10, 20)}     # [P5] 기본 end 가 2018-01 로 바뀌어, 4단계 규칙(자료 끝)을 명시
    P = panels[10]
    tab = P["table"].copy()
    for c in ("first_data_month", "first_ok_month", "last_fail_before"):
        tab[c] = tab[c].map(ym)
    tab = tab.sort_values(["excluded", "first_ok_month", "factor"], ascending=[False, False, True])
    tab.to_csv(OUT / "panel_factors_n10.csv", index=False, encoding="utf-8-sig")
    P["month_ok"]["ok"].astype(int).to_csv(OUT / "month_ok_n10.csv")
    # 참고: 자료 끝을 50개 팩터가 모두 충족하는 마지막 달로 둘 때 (8개 팩터의 자료가 2018-01·2018-03 에 끝나서)
    ok = P["month_ok"]["ok"]
    end_all = min(ok.index[ok[f].values][-1] for f in ok.columns)
    alt = {n: hks_panel(n, raw, end=f"{end_all:%Y-%m}") for n in (5, 10, 20)}
    data_end = {f: ym(raw["r1_m"][f].dropna().index.max()) for f in names}
    tab["last_data_month"] = tab.factor.map(data_end)
    tab["first_ok_month_if_end_" + f"{end_all:%Y-%m}"] = tab.factor.map(
        alt[10]["table"].set_index("factor").first_ok_month.map(ym))
    tab.to_csv(OUT / "panel_factors_n10.csv", index=False, encoding="utf-8-sig")
    rows = []
    for (rule, n), p in [*((("protocol", n), p) for n, p in panels.items()), *(((f"end={end_all:%Y-%m}", n), p) for n, p in alt.items())]:
        t = p["table"]
        rows.append(dict(rule=rule, min_n=n, n_factors=len(p["factors"]), excluded=", ".join(t[t.excluded].factor), panel_start=ym(p["panel_start"]),
                         binding=", ".join(t[t.binding & ~t.excluded].factor), first_rebalance=ym(p["first_rebalance"]),
                         first_scored=ym(p["first_scored"]), last_month=ym(p["last_month"])))
    ps = pd.DataFrame(rows)
    ps.to_csv(OUT / "panel_start_by_min_n.csv", index=False, encoding="utf-8-sig")
    # 충족 조건의 구성: 종목 수는 충족인데 수익률 결측으로 미충족인 (팩터, 달)
    mo = P["month_ok"]
    ret_only = (mo["cnt_ok"] & (mo["daily_nan"] | mo["monthly_nan"]))
    cnt_only = (~mo["cnt_ok"] & ~(mo["daily_nan"] | mo["monthly_nan"]))
    # 로더 점검 (패널 구간)
    start, fac = P["panel_start"], P["factors"]
    d_nan = int(raw["ls_d"].loc[start:, fac].isna().sum().sum())
    m_nan = int(raw["ls_m"].loc[start:, fac].isna().sum().sum())
    data = load_hks(None, 10, raw, P)
    dpm = data.ls_d.groupby(data.ls_d.index.to_period("M")).size()
    chk = [("팩터 수 (논문 50개 중 패널에 남은 수)", f"{len(fac)} / {len(names)}"),
           ("원자료 일별 기간", f"{raw['ls_d'].index.min():%Y-%m-%d} ~ {raw['ls_d'].index.max():%Y-%m-%d} ({len(raw['ls_d'])}일)"),
           ("원자료 월별 기간", f"{raw['ls_m'].index.min():%Y-%m} ~ {raw['ls_m'].index.max():%Y-%m} ({len(raw['ls_m'])}개월)"),
           ("패널 일별 기간", f"{data.ls_d.index.min():%Y-%m-%d} ~ {data.ls_d.index.max():%Y-%m-%d}"),
           ("패널 거래일 수", len(data.ls_d)),
           ("패널 월 수", len(data.ls_m)),
           ("패널 월별 거래일 수 (최소~최대)", f"{dpm.min()} ~ {dpm.max()}"),
           ("패널 일별 달과 월별 달 일치", bool((dpm.index.to_timestamp() == data.ls_m.index).all())),
           ("패널 구간 결측: 일별 롱숏 칸", d_nan), ("패널 구간 결측: 월별 롱숏 칸", m_nan),
           ("패널 구간 결측: Rm 일별·월별", f"{int(data.mkt_d.isna().sum())}, {int(data.mkt_m.isna().sum())}"),
           ("Rm 원자료(size ret10·totalme10) 결측 행: 일별, 월별", f"{raw['mkt_d_nan']}, {raw['mkt_m_nan']}"),
           ("(팩터, 달) 미충족 중 종목 수 충족·수익률 결측", int(ret_only.sum().sum())),
           ("(팩터, 달) 미충족 중 수익률 있음·종목 수 미달", int(cnt_only.sum().sum())),
           ("평가: 첫 리밸런싱 달 말 / 첫 채점 달", f"{ym(P['first_rebalance'])} / {ym(P['first_scored'])}"),
           ("평가 채점 달 수", len(data.ls_m.loc[P["first_scored"]:]))]
    lc = pd.DataFrame(chk, columns=["item", "value"])
    lc.to_csv(OUT / "loader_check.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(ps.to_string())
    print(tab.to_string())
    print(lc.to_string())


if __name__ == "__main__":
    main()
