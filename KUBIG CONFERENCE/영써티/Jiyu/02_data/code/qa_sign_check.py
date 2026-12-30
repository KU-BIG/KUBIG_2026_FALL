"""부호 반대 팩터 진단: build_korea_ft_data.py 의 정의부만 실행해 같은 분위 라벨로 EW/VW 롱숏을 비교한다. 파일을 쓰지 않는다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(sys.argv[1])
src = SRC.read_text(encoding="utf-8").split('NAMES = {"ret"')[0]   # 메인 계산까지 (ivol_row 가 resd 를 쓴다), 저장 전에서 자름
assert "to_csv" not in src, "저장 전 부분에 파일 쓰기가 있으면 안 된다"
g = {"__file__": str(SRC), "__name__": "diag"}
exec(compile(src, str(SRC), "exec"), g)
R, MC, CH_M, decile, formation, ivol_row = g["R"], g["MC"], g["CH_M"], g["decile"], g["formation"], g["ivol_row"]
months, MIN_Y_DART = g["months"], g["MIN_Y_DART"]

ANN = ["invcap", "aturnover", "prof"]
MON = ["betaarb", "indrrev", "indrrevlv", "shvol", "strev"]
rows = {f: [] for f in ANN + MON}
top = {f: {} for f in ANN + MON}
for Y in range(MIN_Y_DART, months[-1].year + 1):   # 비교 기간을 2016-07 이후로 통일
    if pd.Period(f"{Y}-06", "M") not in months:
        continue
    F = formation(Y)
    kospi = F["market"] == "kospi"
    ann = {f: decile(F[f], kospi, f) for f in ANN}
    for t in [t for t in pd.period_range(f"{Y}-07", f"{Y + 1}-06", freq="M") if t in months]:
        labs = dict(ann)
        iv = ivol_row(t).reindex(F.index)
        for f in MON:
            if f == "indrrevlv":
                if iv.notna().sum() <= 100:
                    continue
                x = CH_M["indrrev"].loc[t, F.index].where(iv <= iv[kospi].median())
            else:
                x = CH_M[f].loc[t, F.index]
            labs[f] = decile(x, kospi, f)
        r, w, me = R.loc[t], MC.loc[t - 1] if (t - 1) in MC.index else None, MC.loc[t]
        if w is None:
            continue
        for f, lab in labs.items():
            lab = lab.dropna()
            ok = r.reindex(lab.index).notna() & (w.reindex(lab.index) > 0) & (me.reindex(lab.index) > 0)
            lab = lab[ok]
            out = []
            for p in (1, 10):
                idx = lab.index[lab.values == p]
                if len(idx) == 0:
                    out = None
                    break
                ww = w[idx]
                out += [r[idx].mean(), np.average(r[idx], weights=ww), ww.max() / ww.sum()]
                for c in ww.nlargest(3).index:   # 시총가중 기여 상위 종목 집계
                    top[f].setdefault((p, c), 0.0)
                    top[f][(p, c)] += (ww[c] / ww.sum()) * r[c]
            if out:
                rows[f].append(out)

NAME = g["NAME"]
print(f"{'factor':10s} {'n월':>4s} {'EW롱숏%':>8s} {'t':>6s} {'VW롱숏%':>8s} {'t':>6s} {'p1최대비중':>9s} {'p10최대비중':>10s}")
for f, v in rows.items():
    a = np.array(v)
    ew, vw = a[:, 3] - a[:, 0], a[:, 4] - a[:, 1]
    tt = lambda s: s.mean() / s.std() * np.sqrt(len(s))
    print(f"{f:10s} {len(a):4d} {ew.mean()*1200:8.1f} {tt(ew):6.2f} {vw.mean()*1200:8.1f} {tt(vw):6.2f} {a[:,2].mean()*100:8.0f}% {a[:,5].mean()*100:9.0f}%")
print("\n[시총가중 롱숏을 끌어내린 종목] (p10 누적기여 하위 3 / p1 누적기여 상위 3, 단위 %p 합)")
for f in rows:
    s = pd.Series(top[f])
    p10 = s[10].nsmallest(3) if 10 in s.index.get_level_values(0) else pd.Series(dtype=float)
    p1 = s[1].nlargest(3) if 1 in s.index.get_level_values(0) else pd.Series(dtype=float)
    fmt = lambda x: ", ".join(f"{NAME.get(c, c)}({v*100:+.0f})" for c, v in x.items())
    print(f"{f:10s} p10: {fmt(p10)} | p1: {fmt(p1)}")
