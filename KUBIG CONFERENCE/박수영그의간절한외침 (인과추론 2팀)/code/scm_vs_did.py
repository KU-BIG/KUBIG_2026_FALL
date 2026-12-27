"""맞히기 시험 (KB 시세): 2015~2018년만 보고 2019년을 맞힌다. 이중차분법(같은 칸) vs 통제집단합성법. 기준: kb/SCM2_실거래_사전기록.md 가"""
import numpy as np, pandas as pd
from scipy.optimize import nnls
import experiments as E

src = open('scm.py', encoding='utf-8').read().split('PRE = [m')[0]   # 데이터·집단 정의만 재사용 (결과 파일을 다시 쓰지 않음)
S = {}; exec(src, S); L, G, donors_all = S['L'], S['G'], S['donors_all']

def simplex(A, b, big=1e4):                                           # 0 이상, 합 1, 제곱 오차 최소
    w, _ = nnls(np.vstack([A, big * np.ones(A.shape[1])]), np.append(b, big)); return w / w.sum()
def sample_B2(df):
    df = df.copy(); df['acls2'] = pd.cut(df.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=False).astype(str)
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)]
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]

if __name__ == '__main__':
    B0 = sample_B2(E.P).drop_duplicates('kbunit').set_index('kbunit')[['gu', 'cell', 'treat']]
    u = B0[B0.index.isin(L.index)]; u = u[u.cell.map(u.groupby('cell').treat.nunique()) == 2]
    print('B2 단지·평형', len(B0), '→ 2015년부터 KB 시세가 다 있는 것', len(u), '실험', int(u.treat.sum()), '칸', u.cell.nunique())
    fit = [m for m in L.columns if m <= 201812]; val = [m for m in L.columns if 201901 <= m <= 201911]
    post = [m for m in L.columns if 201912 <= m <= 202006]; rm = lambda s: float(np.sqrt((s ** 2).mean()))
    X = G.loc[donors_all]; X12 = X[X.index.str.endswith('9-12')]
    def pair(units):                                                   # 칸 가중 실험/대조 지수
        num = {1: 0, 0: 0}; W = 0
        for _, c in units.groupby('cell'):
            n1, n0 = (c.treat == 1).sum(), (c.treat == 0).sum(); w = n1 * n0 / (n1 + n0); W += w
            for k in (1, 0): num[k] = num[k] + w * L.loc[c.index[c.treat == k]].mean()
        return num[1] / W, num[0] / W
    rows = []
    gus = [g for g, d in u.groupby('gu') if d.treat.sum() >= 10]
    for name, units in [(g, u[u.gu == g]) for g in gus] + [('전체 한 번에', u)]:
        y, d = pair(units); r = {'구': name, '실험': int(units.treat.sum()), '대조': int((units.treat == 0).sum())}
        def score(lab, f):                                             # f(기준월, 맞춤구간) → 비교 지수
            s = f(201812, fit); g = (y - y[201812]) - s
            r[lab + ' 맞춤'], r[lab + ' 2019'] = rm(g[fit]), rm(g[val])
            s = f(201911, fit + val); r[lab + ' 효과'] = float((y - y[201911] - s)[post].mean())
        def scm(D): return lambda b, ft: (D.sub(D[b], axis=0)).T @ simplex(D.sub(D[b], axis=0)[ft].values.T, (y - y[b])[ft].values)
        score('이중차분', lambda b, ft: d - d[b])
        score('합성', scm(X)); score('합성9-12', scm(X12)); score('단순평균', lambda b, ft: (X.sub(X[b], axis=0)).mean())
        rows.append(r)
    T = pd.DataFrame(rows).round(2); m = T[T['구'] != '전체 한 번에'].mean(numeric_only=True).round(2)
    T = pd.concat([T, pd.DataFrame([{'구': '구별 평균', **m.to_dict()}])], ignore_index=True)
    print(T.to_string(index=False))
    open('kb/SCM2_맞히기시험_결과.md', 'w', encoding='utf-8').write('# 맞히기 시험 결과 (KB 시세, 기준: SCM2_실거래_사전기록.md 가)\n\n' + T.to_markdown(index=False) + '\n')
