r"""[P3 Part 1] 새 자료 점검 (성과 통계 없음).
1. factors_44_{scheme}.csv: 행 수, 팩터, 빈도, 기간, 2016-07-01~2026-10-30 균형, 결측, ls = p10 − p1, weight_scheme
2. 교차 확인: SJY base ↔ JHP v4 (39 + 5), SJY {scheme} 의 JHP 39 ↔ JHP 결과\korea_data_factor_{scheme}.csv
3. 원본 csv 와의 관계(base, 44개): 그대로 / 부호만 반대(p1..p10 뒤집힘) / 정의 다름. direction_list 와 대조
4. 시장수익률: base size VW = JHP market_base = 원본 Rm
출력: work/results/p3/part1/*.csv, 화면 요약
사용: python work/code/p3_part1_inspect.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("compute.use_numexpr", False)     # [P3] 이 PC 의 numexpr 오류 회피 (pipeline/__init__.py 참고)
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "work/data"
JHP = ROOT / "team/JHP/조호평 작업 1-3"
OUT = ROOT / "work/results/p3/part1"
SCHEMES = ("base", "ex2", "capw", "capshare")
KEY = ["factor", "frequency", "date"]
P = [f"p{i}" for i in range(1, 11)]
BLOCKS = ("ret", "bm", "n", "totalme")
NUM = ["ls_return_p10_minus_p1", "bm_spread_p10_minus_p1", "bm_signal_lag1_month", "bm_signal_lag2_month"] + \
      [f"{b}_{p}" for b in BLOCKS for p in P]
JHP39_SRC = "JHP_v2"
SJY5 = ["age", "roa", "roe", "rome", "valuem"]


def rd(path):
    x = pd.read_csv(path, low_memory=False)
    return x.sort_values(KEY).reset_index(drop=True)


def maxdiff_frames(a, b, cols):
    """같은 키로 정렬된 두 프레임: 열별 최대 절대 차이, NaN 위치 불일치 수."""
    out = {}
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        nx, ny = np.isnan(x), np.isnan(y)
        ok = ~nx & ~ny
        out[c] = (float(np.abs(x[ok] - y[ok]).max()) if ok.any() else 0.0, int((nx != ny).sum()))
    return out


def summarize_diff(d):
    return max(v[0] for v in d.values()), sum(v[1] for v in d.values())


def part1_1(F):
    rows, bal = [], []
    for s, x in F.items():
        facs = sorted(x.factor.unique())
        r = dict(scheme=s, rows=len(x), n_factors=len(facs), has_sue="sue" in facs,
                 rows_D=int((x.frequency == "D").sum()), rows_M=int((x.frequency == "M").sum()),
                 weight_scheme_values="|".join(map(str, x.weight_scheme.unique())),
                 factor_source="|".join(f"{k}:{v}" for k, v in x.drop_duplicates("factor").factor_source.value_counts().items()),
                 dup_keys=int(x.duplicated(KEY).sum()))
        for fq in ("D", "M"):
            y = x[x.frequency == fq]
            r[f"{fq}_first_min"], r[f"{fq}_first_max"] = y.groupby("factor").date.min().agg(["min", "max"])
            r[f"{fq}_last_min"], r[f"{fq}_last_max"] = y.groupby("factor").date.max().agg(["min", "max"])
        ls_err = (x.ls_return_p10_minus_p1 - (x.ret_p10 - x.ret_p1)).abs()
        r["ls_minus_p10p1_maxabs"] = float(ls_err.max())
        r["ls_nan_where_ret_ok"] = int((x.ls_return_p10_minus_p1.isna() & x.ret_p10.notna() & x.ret_p1.notna()).sum())
        # 분석 기간 균형
        for fq, lo, hi in (("D", "2016-07-01", "2026-10-30"), ("M", "2016-07-01", "2026-10-01")):
            y = x[(x.frequency == fq) & (x.date >= lo) & (x.date <= hi)]
            piv = y.pivot(index="date", columns="factor", values="ls_return_p10_minus_p1")
            r[f"{fq}_win_dates"] = piv.shape[0]
            r[f"{fq}_win_factors"] = piv.shape[1]
            r[f"{fq}_win_ls_nan"] = int(piv.isna().sum().sum())
            r[f"{fq}_win_ret_nan"] = int(y[[f"ret_{p}" for p in P]].isna().sum().sum())
            r[f"{fq}_win_totalme_nan_size"] = int(y[y.factor == "size"][[f"totalme_{p}" for p in P]].isna().sum().sum())
            cnt = y.groupby("factor").size()
            r[f"{fq}_win_rows_per_factor"] = f"{cnt.min()}..{cnt.max()}"
            if fq == "M":
                r["M_win_bm_nan"] = int(y[[f"bm_{p}" for p in ("p1", "p10")]].isna().sum().sum())
        rows.append(r)
        for f, g in x.groupby("factor"):
            for fq in ("D", "M"):
                gg = g[g.frequency == fq]
                bal.append(dict(scheme=s, factor=f, freq=fq, first=gg.date.min(), last=gg.date.max(), rows=len(gg),
                                ls_nan=int(gg.ls_return_p10_minus_p1.isna().sum())))
    return pd.DataFrame(rows), pd.DataFrame(bal)


def part1_2(F, V4):
    rows = []
    b = F["base"]
    assert (b[KEY].values == V4[KEY].values).all(), "base 와 v4 의 행 키가 다르다"
    for grp, mask in (("JHP39", b.factor_source == JHP39_SRC), ("SJY5", b.factor.isin(SJY5))):
        d = maxdiff_frames(b[mask], V4[mask], NUM)
        m, nn = summarize_diff(d)
        worst = max(d, key=lambda c: d[c][0])
        str_cols = [c for c in V4.columns if c not in NUM and c in b.columns]
        str_bad = {c: int((b.loc[mask, c].astype(str) != V4.loc[mask, c].astype(str)).sum()) for c in str_cols}
        rows.append(dict(check=f"SJY base {grp} vs JHP v4", rows=int(mask.sum()), max_abs_diff=m, worst_col=worst, nan_mismatch=nn,
                         string_cols_mismatch={k: v for k, v in str_bad.items() if v} or "none"))
    for s in SCHEMES:
        J = rd(JHP / f"결과/korea_data_factor_{s}.csv")
        x = F[s][F[s].factor_source == JHP39_SRC].reset_index(drop=True)
        same_keys = len(x) == len(J) and (x[KEY].values == J[KEY].values).all()
        if same_keys:
            d = maxdiff_frames(x, J, NUM)
            m, nn = summarize_diff(d)
            worst = max(d, key=lambda c: d[c][0])
        else:
            m, nn, worst = np.inf, -1, "keys differ"
        str_cols = [c for c in J.columns if c not in NUM]
        str_bad = {c: int((x[c].astype(str) != J[c].astype(str)).sum()) for c in str_cols} if same_keys else {}
        rows.append(dict(check=f"SJY {s} JHP39 vs JHP 결과 {s}", rows=len(x), max_abs_diff=m, worst_col=worst, nan_mismatch=nn,
                         string_cols_mismatch={k: v for k, v in str_bad.items() if v} or "none"))
        # SJY5 의 bm 열은 가중과 무관 (base 와 같아야 함), ret 은 달라야 함
        if s != "base":
            y5, b5 = F[s][F[s].factor.isin(SJY5)], b[b.factor.isin(SJY5)]
            d = maxdiff_frames(y5, b5, [f"bm_{p}" for p in P] + [f"n_{p}" for p in P])
            rows.append(dict(check=f"SJY {s} SJY5 bm, n vs base", rows=len(y5), max_abs_diff=summarize_diff(d)[0],
                             worst_col="", nan_mismatch=summarize_diff(d)[1], string_cols_mismatch=""))
            frac = float((y5.ret_p10.to_numpy() != b5.ret_p10.to_numpy()).mean())
            rows.append(dict(check=f"SJY {s} SJY5 ret_p10 != base 비율", rows=len(y5), max_abs_diff=frac, worst_col="",
                             nan_mismatch=0, string_cols_mismatch=""))
    return pd.DataFrame(rows)


def part1_3(B, O, DL):
    """원본(O) 대 base(B): 팩터마다 분류. 비교는 공통 키 행의 ret_p1..p10 (일별 + 월별)."""
    m = B.merge(O, on=KEY, suffixes=("", "_o"), how="inner")
    rows = []
    for f, g in m.groupby("factor"):
        rb = g[[f"ret_{p}" for p in P]].to_numpy(float)
        ro = g[[f"ret_{p}_o" for p in P]].to_numpy(float)
        same = np.nanmax(np.abs(rb - ro))
        rev = np.nanmax(np.abs(rb - ro[:, ::-1]))
        nb, no = g[[f"n_{p}" for p in P]].to_numpy(float), g[[f"n_{p}_o" for p in P]].to_numpy(float)
        lsb, lso = g.ls_return_p10_minus_p1.to_numpy(float), g.ls_return_p10_minus_p1_o.to_numpy(float)
        ok = np.isfinite(lsb) & np.isfinite(lso)
        corr = np.corrcoef(lsb[ok], lso[ok])[0, 1]
        tol = 1e-12
        cls = "same" if same <= tol else ("reversed" if rev <= tol else "definition_changed")
        rows.append(dict(factor=f, rows=len(g), maxabs_same=same, maxabs_reversed=rev, n_same=bool(np.nanmax(np.abs(nb - no)) == 0),
                         n_reversed=bool(np.nanmax(np.abs(nb - no[:, ::-1])) == 0), corr_ls_vs_original=corr, cls=cls,
                         orientation_fixed=g.orientation_fixed.iloc[0], definition_status=g.definition_status.iloc[0]))
    R = pd.DataFrame(rows)
    D = DL.set_index("factor")
    R["lit_long_in_original"] = R.factor.map(D["문헌상 롱"])
    R["jhp_compare"] = R.factor.map(D["현재 csv와 비교"])
    R["confidence"] = R.factor.map(D["확신도"])
    # v4 방향이 문헌상 롱과 맞는가: 원본에서 문헌상 롱 = p1 이면 base 에서는 뒤집혀 있어야 함.
    # 정의가 바뀐 팩터는 원본과의 롱숏 상관 부호로 판정(뒤집힘이면 음)
    def agree(r):
        want_rev = r.lit_long_in_original == "p1"
        if r.cls == "same":
            return not want_rev
        if r.cls == "reversed":
            return want_rev
        return (r.corr_ls_vs_original < 0) == want_rev
    R["direction_matches_literature"] = R.apply(agree, axis=1)
    return R


def part1_4(B, O):
    rows = []
    mk = {}
    for name, x in (("base_file_size_vw", B), ("original_csv_size_vw", O)):
        s = x[x.factor == "size"]
        r = s[[f"ret_{p}" for p in P]].to_numpy(float)
        me = s[[f"totalme_{p}" for p in P]].to_numpy(float)
        mk[name] = pd.Series((r * me).sum(1) / me.sum(1), index=pd.MultiIndex.from_frame(s[["frequency", "date"]]))
    J = pd.read_csv(DATA / "market_base.csv").set_index(["frequency", "date"])["market_return_size10_vw"]
    mk["jhp_market_base"] = J
    for s in ("ex2", "capw", "capshare"):
        mk[f"jhp_market_{s}"] = pd.read_csv(DATA / f"market_{s}.csv").set_index(["frequency", "date"])["market_return_size10_vw"]
    M = pd.DataFrame(mk)
    for fq in ("D", "M"):
        y = M.loc[fq]
        y = y[(y.index >= "2016-07-01")]
        for a, b in (("base_file_size_vw", "jhp_market_base"), ("base_file_size_vw", "original_csv_size_vw"),
                     ("jhp_market_base", "original_csv_size_vw")):
            d = (y[a] - y[b]).abs()
            rows.append(dict(freq=fq, a=a, b=b, n=int(d.notna().sum()), nan_mismatch=int((y[a].isna() != y[b].isna()).sum()),
                             max_abs_diff=float(d.max())))
        for s in ("ex2", "capw", "capshare"):
            rows.append(dict(freq=fq, a="original_csv_size_vw", b=f"jhp_market_{s}", n=int(y[f"jhp_market_{s}"].notna().sum()),
                             nan_mismatch=0, max_abs_diff=float((y["original_csv_size_vw"] - y[f"jhp_market_{s}"]).abs().max()),
                             corr=float(y[["original_csv_size_vw", f"jhp_market_{s}"]].corr().iloc[0, 1])))
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
    F = {s: rd(DATA / f"factors_44_{s}.csv") for s in SCHEMES}
    V4 = rd(DATA / "korea_v4.csv")
    O = rd(ROOT / "korea_data_factor.csv")
    DL = pd.read_csv(DATA / "direction_list.csv")

    s1, bal = part1_1(F)
    s1.to_csv(OUT / "p1_1_files.csv", index=False); bal.to_csv(OUT / "p1_1_factor_ranges.csv", index=False)
    print(s1.T.to_string())
    print("factors:", ",".join(sorted(F["capw"].factor.unique())))
    print("v4 factors:", V4.factor.nunique(), "sue" in set(V4.factor), "rows", len(V4))
    b = bal[bal.scheme == "capw"]
    print(b.groupby("freq")[["first", "last"]].agg(["min", "max"]))

    s2 = part1_2(F, V4[V4.factor != "sue"].reset_index(drop=True))
    s2.to_csv(OUT / "p1_2_crosscheck.csv", index=False)
    print(s2.to_string())

    s3 = part1_3(F["base"], O, DL)
    s3.to_csv(OUT / "p1_3_vs_original.csv", index=False)
    print(s3.to_string())
    print(s3.cls.value_counts().to_string())
    print("reversed:", ",".join(s3[s3.cls == "reversed"].factor))
    print("definition_changed:", ",".join(s3[s3.cls == "definition_changed"].factor))
    print("direction all match:", bool(s3.direction_matches_literature.all()))

    s4 = part1_4(F["base"], O)
    s4.to_csv(OUT / "p1_4_market.csv", index=False)
    print(s4.to_string())


if __name__ == "__main__":
    main()
