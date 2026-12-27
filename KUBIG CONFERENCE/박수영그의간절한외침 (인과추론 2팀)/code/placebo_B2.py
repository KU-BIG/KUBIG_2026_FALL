"""B2 규칙 그대로, 문턱만 옮긴 가짜 문턱 시험."""
import numpy as np, pandas as pd
import experiments as E
from run_B2 import P

def sample_thr(df, lo, mid, hi):
    tr = (df.kb1911 > mid) & (df.kb1911 <= hi); ct = (df.kb1911 > lo) & (df.kb1911 <= mid)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    pre_n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(pre_n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tcx = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tcx.get(r.cell, set()), axis=1)]
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]

for name, (lo, mid, hi) in {'진짜 15억 (B2)': (9, 15, 20), '가짜 18억': (15, 18, 21), '가짜 12억': (9, 12, 15)}.items():
    x = sample_thr(P, lo, mid, hi)
    b, V = E.event_study(x, x.cell)
    c = pd.Series({q: b.get(f'T_{q}', np.nan) * 100 for q in E.PRE + E.POST})
    m6, s6 = E.lincomb(b, V, E.POST6)
    print(f'{name}: {mid}억 위 {x[x.treat==1].kbunit.nunique()} vs 아래 {x[x.treat==0].kbunit.nunique()}, 칸 {x.cell.nunique()}, '
          f'6개월 평균 {m6*100:.2f} (95% {m6*100-1.96*s6*100:.2f}~{m6*100+1.96*s6*100:.2f}), 대책 전 RMS {np.sqrt((c[E.PRE]**2).mean()):.2f}, p(대책 전 0) {E.wald(b, V, E.PRE):.3f}')
    print('   분기별:', c.round(2).to_dict())
