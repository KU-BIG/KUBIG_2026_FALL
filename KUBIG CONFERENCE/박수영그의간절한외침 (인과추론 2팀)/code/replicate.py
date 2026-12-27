"""임현묵 논문 표 23·26·27 재현. 집단 = 각 거래의 실거래가(논문 방식).
A: 실거래 변수만 / B: A + 단지 고정효과."""
import numpy as np, pandas as pd, statsmodels.api as sm
from load import load

def design(d, spec, base=None, post_only=False):
    d = d.copy()
    d['lnp'] = np.log(d.price * 1e4 / d.area)
    d['size2'] = d.area ** 2; d['age2'] = d.age ** 2
    d['f1'] = (d.floor == 1) * 1.0; d['f2'] = (d.floor == 2) * 1.0
    d['cx'] = d.sggCd + d.umdNm + d.jibun.fillna('') + d.aptNm
    qs = sorted(d.q.unique())
    X = d[['treat', 'area', 'size2', 'f1', 'f2']].astype(float).copy()
    if spec == 'A':
        X[['age', 'age2']] = d[['age', 'age2']].astype(float)
        X = X.join(pd.get_dummies(d.umdNm + d.sggCd, prefix='dong', drop_first=True).astype(float))
    X = X.join(pd.get_dummies(d.q, prefix='Q', drop_first=True).astype(float))
    if base is None:  # 전후 평균 효과
        X['did'] = d.treat * (d.q >= '2020Q1')
    else:
        for q in qs:
            if q != base:
                X[f'T_{q}'] = d.treat * (d.q == q) * 1.0
    y = d.lnp
    if spec == 'B':
        keep = d.groupby('cx').cx.transform('size') > 1
        X, y, g = X[keep], y[keep], d.cx[keep]
        X = X - X.groupby(g).transform('mean'); y = y - y.groupby(g).transform('mean')
        X = X.loc[:, X.std() > 1e-10]
    else:
        X = sm.add_constant(X)
    return y, X

def fit(d, spec, **kw):
    y, X = design(d, spec, **kw)
    return sm.OLS(y, X).fit(cov_type='HC1'), len(y)

d = load()
G = {'G1 15억초과': d[d.band.isin(['6-9', '15+'])].assign(treat=lambda x: (x.band == '15+') * 1.0),
     'G2 9~15억': d[d.band.isin(['6-9', '9-15'])].assign(treat=lambda x: (x.band == '9-15') * 1.0)}
T23 = {'G1 15억초과': (26080, .0611), 'G2 9~15억': (18907, .0350)}
T27 = {'G1 15억초과': dict(zip(['2020Q1','2020Q2','2020Q3','2020Q4','2021Q1','2021Q2','2021Q3','2021Q4'],
                             [-.0329,-.0285,.0140,.0580,.1120,.0571,.1079,.1169])),
       'G2 9~15억': dict(zip(['2020Q1','2020Q2','2020Q3','2020Q4','2021Q1','2021Q2','2021Q3','2021Q4'],
                            [.0042,.0044,.0431,.0617,.0742,.0171,.0577,.0164]))}
T26 = {'G1 15억초과': dict(zip(['2018Q2','2018Q3','2018Q4','2019Q1','2019Q2','2019Q3','2019Q4'],
                             [-.0029,-.0033,.0085,-.0650,-.0177,.0160,.0328])),
       'G2 9~15억': dict(zip(['2018Q2','2018Q3','2018Q4','2019Q1','2019Q2','2019Q3','2019Q4'],
                            [-.0178,-.0075,.0038,-.0196,-.0110,-.0137,-.0032]))}
pd.set_option('display.width', 200)
for name, g in G.items():
    print(f'\n===== {name} =====')
    print('표23  논문 N=%d did=%+.4f' % T23[name])
    for s in 'AB':
        m, n = fit(g, s)
        print(f'  {s}: N={n} did={m.params["did"]:+.4f} (se {m.bse["did"]:.4f}) R2={m.rsquared:.3f}')
    rows = {}
    for s in 'AB':
        m, _ = fit(g, s, base='2019Q4')
        rows[s] = {q: m.params[f'T_{q}'] for q in T27[name]}
    print('표27 (기준 2019Q4)\n', pd.DataFrame({'논문': T27[name], **rows}).round(4))
    pre = g[g.q <= '2019Q4']
    rows = {}
    for s in 'AB':
        m, n = fit(pre, s, base='2018Q1')
        rows[s] = {q: m.params[f'T_{q}'] for q in T26[name]}
    print('표26 (기준 2018Q1, 대책 전만)\n', pd.DataFrame({'논문': T26[name], **rows}).round(4))
