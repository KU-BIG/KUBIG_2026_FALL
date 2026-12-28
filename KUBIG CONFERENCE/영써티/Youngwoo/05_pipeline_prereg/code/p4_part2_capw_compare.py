r"""[P4 Part 2] capw 44개 파일 두 판 대조: factors_44_capw.csv (SJY, 분석 파일) 대 factors_44_capw_jhp.csv (JHP).
- 행 키(factor, frequency, date)의 집합과 순서
- 열 이름·순서, 문자열 열의 값
- 수치 열: NaN 위치, 최대 절대·상대 차이
- 다르면 (팩터, 빈도, 열)별 표와, 다른 칸의 기간(첫·마지막 날짜, 칸 수)
출력: work/results/p4/capw_compare/{summary.csv, by_column.csv, by_factor_column.csv}
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
A_PATH, B_PATH = ROOT / "work/data/factors_44_capw.csv", ROOT / "work/data/factors_44_capw_jhp.csv"
OUT = ROOT / "work/results/p4/capw_compare"
KEY = ["factor", "frequency", "date"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    A = pd.read_csv(A_PATH, low_memory=False)
    B = pd.read_csv(B_PATH, low_memory=False)
    summ = [("rows", len(A), len(B)), ("columns", len(A.columns), len(B.columns)),
            ("column names and order equal", list(A.columns) == list(B.columns), "")]
    ka, kb = A[KEY].astype(str), B[KEY].astype(str)
    same_order = len(A) == len(B) and (ka.values == kb.values).all()
    sa, sb = set(map(tuple, ka.values)), set(map(tuple, kb.values))
    summ += [("row keys: same order", same_order, ""), ("row keys only in SJY", len(sa - sb), ""), ("row keys only in JHP", len(sb - sa), ""),
             ("duplicate keys", int(ka.duplicated().sum()), int(kb.duplicated().sum()))]
    # 키로 맞춘다 (순서가 다르더라도)
    A2 = A.set_index(KEY).sort_index()
    B2 = B.set_index(KEY).sort_index()
    common = A2.index.intersection(B2.index)
    A2, B2 = A2.loc[common], B2.loc[common]
    cols = [c for c in A.columns if c in B.columns and c not in KEY]
    rows_col, rows_fc = [], []
    for c in cols:
        a, b = A2[c], B2[c]
        num = pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b)
        if num:
            av, bv = a.values.astype(float), b.values.astype(float)
            na, nb = np.isnan(av), np.isnan(bv)
            both = ~na & ~nb
            d = np.abs(av - bv)
            d[~both] = 0.0
            rel = np.zeros_like(d)
            nz = both & (np.abs(bv) > 0)
            rel[nz] = d[nz] / np.abs(bv[nz])
            diff = (na != nb) | (both & (av != bv))
            rows_col.append(dict(column=c, kind="numeric", n_cells=len(av), nan_SJY=int(na.sum()), nan_JHP=int(nb.sum()),
                                 nan_pos_diff=int((na != nb).sum()), n_value_diff=int((both & (av != bv)).sum()),
                                 max_abs_diff=float(d.max()), max_rel_diff=float(rel.max())))
        else:
            sa_, sb_ = a.astype(str).values, b.astype(str).values
            diff = sa_ != sb_
            rows_col.append(dict(column=c, kind="string", n_cells=len(sa_), n_value_diff=int(diff.sum()),
                                 examples="; ".join(sorted({f"{x}→{y}" for x, y in zip(sa_[diff][:2000], sb_[diff][:2000])})[:5])))
        if diff.any():
            idx = common[diff]
            g = pd.DataFrame(idx.tolist(), columns=KEY)
            if num:
                g["abs_diff"] = d[diff]
            for (f, fr), gg in g.groupby(["factor", "frequency"]):
                r = dict(factor=f, frequency=fr, column=c, n_cells=len(gg), first_date=gg.date.min(), last_date=gg.date.max())
                if num:
                    r["max_abs_diff"] = float(gg.abs_diff.max())
                rows_fc.append(r)
    pd.DataFrame(summ, columns=["item", "SJY", "JHP"]).to_csv(OUT / "summary.csv", index=False, encoding="utf-8-sig")
    bc = pd.DataFrame(rows_col)
    bc.to_csv(OUT / "by_column.csv", index=False, encoding="utf-8-sig")
    fc = pd.DataFrame(rows_fc)
    fc.to_csv(OUT / "by_factor_column.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summ, columns=["item", "SJY", "JHP"]).to_string())
    print(bc.to_string())
    print(f"\n(팩터, 빈도, 열) 차이 칸: {len(fc)}")
    if len(fc):
        print(fc.to_string())


if __name__ == "__main__":
    main()
