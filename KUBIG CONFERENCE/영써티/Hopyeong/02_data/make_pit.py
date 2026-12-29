"""최초 공시 값으로 만든 팩터 결과(출력/{mode}_origfin_v3)를 long 형식 CSV로 조립하고 검증한다.

먼저 실행할 것 (Factor Timing 폴더에서, mode = capw, base):
  NISS_VARIANT=B INDMOMREV_VARIANT=B NISSA_FLIP=1 OUT_SUFFIX=_origfin_v3 WEIGHT_MODE=<mode> python C_2종목영향_재구축/build_origfin.py
열과 방향 규약은 C_2종목영향_재구축/결과/korea_data_factor_{mode}.csv 와 같다 (p10 = long).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
C = ROOT / "C_2종목영향_재구축"
P = [f"p{i}" for i in range(1, 11)]
read = lambda p: pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
tab = read(ROOT / "B_가격신호" / "v3" / "orientation_table.csv")
FLIP = set(tab.loc[tab["orientation_fixed"].astype(bool), "factor"])


def ft(folder, kind, f, daily):
    x = pd.read_csv(folder / ("korea_ft_daily" if daily else "korea_ft") / f"{kind}_{f}.csv")
    x["date"] = pd.to_datetime(x["date"], format="%m/%d/%Y" if daily else "%m/%Y")
    return x.set_index("date")[P]


def assemble(mode, suffix="_origfin_v3", save=True):
    ref = read(C / "결과" / f"korea_data_factor_{mode}.csv")          # 정정본 값 파일 (열, 순서의 기준)
    folder = C / "출력" / f"{mode}{suffix}"
    split = ref.drop_duplicates("month").set_index("month")["baseline_split"].to_dict()
    meta_cols = ["factor_source", "orientation_fixed", "definition_status", "orientation_rule", "direction_confidence"]
    meta = ref.drop_duplicates("factor").set_index("factor")[meta_cols]
    rows = []
    for f in sorted(ref["factor"].unique()):
        lag = None
        for daily in (False, True):
            kinds = [("ret", "ret10"), ("n", "n10"), ("totalme", "totalme10")] + ([] if daily else [("bm", "bmc10")])
            idx = ft(folder, "ret10", f, daily).index
            t = pd.DataFrame(index=idx)
            for pre, k in kinds:
                a = ft(folder, k, f, daily).reindex(idx).to_numpy()
                a = a[:, ::-1] if f in FLIP else a
                for j, p in enumerate(P):
                    t[f"{pre}_{p}"] = a[:, j]
            t["ls_return_p10_minus_p1"] = t["ret_p10"] - t["ret_p1"]
            month = t.index.strftime("%Y-%m")
            if daily:
                for p in P:
                    t[f"bm_{p}"] = np.nan
                t["bm_spread_p10_minus_p1"] = np.nan
                for c in ("bm_signal_lag1_month", "bm_signal_lag2_month"):
                    t[c] = pd.Series(month, index=t.index).map(lag[c]).to_numpy()
            else:
                t["bm_spread_p10_minus_p1"] = t["bm_p10"] - t["bm_p1"]
                t["bm_signal_lag1_month"] = t["bm_spread_p10_minus_p1"].shift(1)
                t["bm_signal_lag2_month"] = t["bm_spread_p10_minus_p1"].shift(2)
                lag = t[["bm_signal_lag1_month", "bm_signal_lag2_month"]].set_axis(month)
            t = t.assign(frequency="D" if daily else "M", date=t.index.strftime("%Y-%m-%d"), month=month, factor=f,
                         bm_signal_status="PIT_UNVERIFIED", weight_scheme=mode)
            t["baseline_split"] = t["month"].map(split)
            for c in meta_cols:
                t[c] = meta.loc[f, c]
            rows.append(t.reset_index(drop=True))
    out = pd.concat(rows, ignore_index=True)[list(ref.columns)]
    pos = {k: i for i, k in enumerate(zip(ref["factor"], ref["frequency"], ref["date"]))}
    out["_pos"] = [pos.get(k, 10**9) for k in zip(out["factor"], out["frequency"], out["date"])]
    out = out.sort_values("_pos", kind="stable").drop(columns="_pos").reset_index(drop=True)
    if save:
        out.to_csv(HERE / f"korea_data_factor_{mode}_firstfiled.csv", index=False, encoding="utf-8-sig")
    return out, ref


L, res = [], {}
for mode in ("capw", "base"):
    out, ref = assemble(mode)
    res[mode] = out
    key = lambda d: list(zip(d["factor"], d["frequency"], d["date"]))
    L.append(f"[{mode}] 행 {len(out)} (정정본 파일 {len(ref)}), 팩터 {out.factor.nunique()}개, "
             f"월별 {int((out.frequency == 'M').sum())}, 일별 {int((out.frequency == 'D').sum())}, 행 키와 순서 같음 {key(out) == key(ref)}")
    err = np.nanmax(np.abs(out["ls_return_p10_minus_p1"] - (out["ret_p10"] - out["ret_p1"])))
    L.append(f"  ls = ret_p10 - ret_p1 최대 오차 {err:.1e}")

# 분위 구성은 가중 방식과 무관해야 한다
nc = [f"n_{p}" for p in P]
L.append(f"capw 와 base 의 종목 수 최대 차이 {np.nanmax(np.abs(res['capw'][nc].to_numpy(float) - res['base'][nc].to_numpy(float))):.0f} (0이어야 함)")

# 조립 코드 검산: 정정본 값 결과(출력/{mode}_full)를 넣으면 기존 결과 파일이 그대로 나와야 한다
for mode in ("capw", "base"):
    again, ref = assemble(mode, suffix="_full", save=False)
    num = ref.select_dtypes("number").columns
    x, y = ref[num].to_numpy(float), again[num].to_numpy(float)
    same_nan = bool((np.isnan(x) == np.isnan(y)).all())
    worst = float(np.nanmax(np.abs(x - y) / np.maximum(1, np.abs(x))))
    txt = [c for c in ref.columns if c not in num]
    same_txt = bool((ref[txt].fillna("").astype(str).to_numpy() == again[txt].fillna("").astype(str).to_numpy()).all())
    L.append(f"조립 코드 검산 [{mode}]: 빈칸 위치 같음 {same_nan}, 숫자 최대 상대 차이 {worst:.1e}, 문자 열 같음 {same_txt}")

# 정정본 값 파일 대비 영향 (월별 롱숏, 2025-12 까지)
ref = read(C / "결과" / "korea_data_factor_capw.csv")
ser = lambda d, f: d[(d.factor == f) & (d.frequency == "M") & (d.date <= "2025-12-31")].set_index("date")["ls_return_p10_minus_p1"]
imp = []
for f in sorted(res["capw"].factor.unique()):
    j = pd.concat([ser(ref, f), ser(res["capw"], f)], axis=1, join="inner").dropna()
    d = j.iloc[:, 1] - j.iloc[:, 0]
    imp.append(dict(factor=f, months=len(j), corr=j.iloc[:, 0].corr(j.iloc[:, 1]), mean_annual_corrected=j.iloc[:, 0].mean() * 12,
                    mean_annual_firstfiled=j.iloc[:, 1].mean() * 12, diff_annual=d.mean() * 12, changed=bool(d.abs().max() > 1e-12)))
imp = pd.DataFrame(imp)
imp.to_csv(HERE / "impact_capw.csv", index=False, encoding="utf-8-sig")
ch = imp[imp.changed]
L.append(f"정정본 대비(capw, 월별, 2025-12까지): 변한 팩터 {len(ch)}개, 안 변한 팩터 {len(imp) - len(ch)}개, 상관 최소 {imp['corr'].min():.4f} ({imp.loc[imp['corr'].idxmin(), 'factor']}), "
         f"변한 팩터의 |연평균 차이| 평균 {ch.diff_annual.abs().mean() * 100:.2f}%p, 최대 {ch.diff_annual.abs().max() * 100:.2f}%p ({ch.loc[ch.diff_annual.abs().idxmax(), 'factor']}), "
         f"상승 {int((ch.diff_annual > 0).sum())} / 하락 {int((ch.diff_annual < 0).sum())}")
(HERE / "check_results.txt").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
