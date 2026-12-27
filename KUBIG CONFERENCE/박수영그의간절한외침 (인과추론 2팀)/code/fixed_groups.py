"""단계 2 (1차 확인): 집단을 대책 전 실거래가로 고정.
단위 = 단지×전용면적. 배정가격 = 2019.01~2019.11 평균 거래가. 해제 거래 제외. 표준오차는 단지 클러스터."""
import numpy as np, pandas as pd, statsmodels.api as sm
from load import load

d = load()
d = d[~d.cancel].copy()
d['cx'] = d.sggCd + d.umdNm + d.jibun.fillna('') + d.aptNm
d['unit'] = d.cx + '_' + d.area.round(0).astype(int).astype(str)
d['lnp'] = np.log(d.price * 1e4 / d.area)
d['ym'] = d.year * 100 + d.mon
pre = d[(d.ym >= 201901) & (d.ym <= 201911)].groupby('unit').price.mean().rename('p0')
d = d.join(pre, on='unit')
print('전체', len(d), '/ 2019.1~11 거래 있는 단위의 거래', d.p0.notna().sum(), '/ 단위 수', pre.size)
QS = sorted(d.q.unique())

def es(tr, ct, base='2019Q4', fe='unit'):
    x = d[d.p0.between(*tr, inclusive='right') | d.p0.between(*ct, inclusive='right')].copy()
    x['treat'] = x.p0.between(*tr, inclusive='right') * 1.0
    X = pd.get_dummies(x.q, prefix='Q', drop_first=True).astype(float)
    for q in QS:
        if q != base:
            X[f'T_{q}'] = x.treat * (x.q == q)
    if fe == 'unit':          # 같은 단지·같은 평형끼리 시간 변화
        g = x.unit
        X['floor1'] = (x.floor == 1) * 1.0; X['floor2'] = (x.floor == 2) * 1.0
    else:                     # 논문식 특성 통제(동 더미)
        g = None
        X['treat'] = x.treat
        for c in ['area', 'age']:
            X[c] = x[c].astype(float); X[c + '2'] = x[c].astype(float) ** 2
        X['floor1'] = (x.floor == 1) * 1.0; X['floor2'] = (x.floor == 2) * 1.0
        X = X.join(pd.get_dummies(x.umdNm + x.sggCd, prefix='d', drop_first=True).astype(float))
    y = x.lnp
    if g is not None:
        keep = g.groupby(g).transform('size') > 1
        X, y, x = X[keep], y[keep], x[keep]
        X = X - X.groupby(x.unit).transform('mean'); y = y - y.groupby(x.unit).transform('mean')
        X = X.loc[:, X.std() > 1e-10]
    else:
        X = sm.add_constant(X)
    m = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(x.cx)[0]})
    out = pd.DataFrame({'coef': m.params.filter(like='T_') * 100, 'se': m.bse.filter(like='T_') * 100})
    out.index = out.index.str[2:]
    return out, len(y), x[x.treat == 1].unit.nunique(), x[x.treat == 0].unit.nunique(), x.cx.nunique()

pd.set_option('display.width', 200)
for name, tr, ct in [('15억초과 vs 6~9억 (논문 비교)', (15, 1e4), (6, 9)),
                     ('9~15억 vs 6~9억 (논문 비교)', (9, 15), (6, 9)),
                     ('15~18억 vs 12~15억 (문턱 근처)', (15, 18), (12, 15))]:
    a = es(tr, ct, fe='hedonic'); b = es(tr, ct, fe='unit')
    print(f'\n=== {name}  단위 처치 {b[2]} / 대조 {b[3]}, 단지 {b[4]}, 거래 {b[1]} ===')
    t = pd.DataFrame({'특성통제': a[0].coef, '  se': a[0].se, '단위FE': b[0].coef, ' se': b[0].se}).round(2)
    print(t.to_string())
