"""가짜 시점 검정: 1년 앞으로 옮겨 같은 절차 반복. 배정 = 2018.01~11 평균가, 기준 = 2018Q4, 창 = 2019Q3까지(실제 대책 전)."""
import numpy as np, pandas as pd, statsmodels.api as sm
from load import load
d = load(); d = d[~d.cancel].copy()
d['cx'] = d.sggCd + d.umdNm + d.jibun.fillna('') + d.aptNm
d['unit'] = d.cx + '_' + d.area.round(0).astype(int).astype(str)
d['lnp'] = np.log(d.price * 1e4 / d.area); d['ym'] = d.year * 100 + d.mon
d = d.join(d[(d.ym >= 201801) & (d.ym <= 201811)].groupby('unit').price.mean().rename('p0'), on='unit')
d = d[d.q <= '2019Q3']
for name, tr, ct in [('15억초과 vs 6~9억', (15, 1e4), (6, 9)), ('9~15억 vs 6~9억', (9, 15), (6, 9)),
                     ('15~18억 vs 12~15억', (15, 18), (12, 15))]:
    x = d[d.p0.between(*tr, inclusive='right') | d.p0.between(*ct, inclusive='right')].copy()
    x['treat'] = x.p0.between(*tr, inclusive='right') * 1.0
    X = pd.get_dummies(x.q, prefix='Q', drop_first=True).astype(float)
    for q in sorted(x.q.unique()):
        if q != '2018Q4': X[f'T_{q}'] = x.treat * (x.q == q)
    y = x.lnp; keep = x.unit.groupby(x.unit).transform('size') > 1
    X, y, x = X[keep], y[keep], x[keep]
    X = X - X.groupby(x.unit).transform('mean'); y = y - y.groupby(x.unit).transform('mean')
    X = X.loc[:, X.std() > 1e-10]
    m = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(x.cx)[0]})
    r = pd.DataFrame({'coef': m.params.filter(like='T_') * 100, 'se': m.bse.filter(like='T_') * 100}).round(2)
    r.index = r.index.str[2:]
    print(f'\n{name}: 처치 {x[x.treat==1].unit.nunique()} 대조 {x[x.treat==0].unit.nunique()} 거래 {len(y)}\n', r.T.to_string())
