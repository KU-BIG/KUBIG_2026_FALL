"""실험군(15~18억)·대조군(12~15억) 진단: 비슷한가 / 대책 전 평행한가 / 대안 비교 / 수요 이동."""
import numpy as np, pandas as pd, statsmodels.api as sm
from load import load
d = load(); d = d[~d.cancel].copy()
d['cx'] = d.sggCd + d.umdNm + d.jibun.fillna('') + d.aptNm
d['unit'] = d.cx + '_' + d.area.round(0).astype(int).astype(str)
d['lnp'] = np.log(d.price * 1e4 / d.area); d['ym'] = d.year * 100 + d.mon
d = d.join(d[(d.ym >= 201901) & (d.ym <= 201911)].groupby('unit').price.mean().rename('p0'), on='unit')
QS = sorted(d.q.unique())

def es(x, tr):
    x = x.copy(); x['treat'] = tr(x) * 1.0
    X = pd.get_dummies(x.q, prefix='Q', drop_first=True).astype(float)
    for q in QS:
        if q != '2019Q4' and (x.q == q).any():
            X[f'T_{q}'] = x.treat * (x.q == q)
    y = x.lnp; k = x.unit.groupby(x.unit).transform('size') > 1
    X, y, x = X[k], y[k], x[k]
    X = X - X.groupby(x.unit).transform('mean'); y = y - y.groupby(x.unit).transform('mean')
    X = X.loc[:, X.std() > 1e-10]
    m = sm.OLS(y, X).fit(cov_type='cluster', cov_kwds={'groups': pd.factorize(x.cx)[0]})
    pre = [c for c in X if c.startswith('T_') and c[2:] < '2019Q4']
    w = m.wald_test(np.eye(len(X.columns))[[list(X.columns).index(c) for c in pre]], scalar=True, use_f=False)
    s = (m.params.filter(like='T_') * 100).round(2); s.index = s.index.str[2:]
    b = (m.bse.filter(like='T_') * 100).round(2); b.index = b.index.str[2:]
    return s, b, float(w.pvalue), x.unit.nunique(), x.cx.nunique()

T = d[(d.p0 > 15) & (d.p0 <= 18)]; C = d[(d.p0 > 12) & (d.p0 <= 15)]
print('== 1. 집단 비교 (단위 1개씩) ==')
rows = {}
for n, x in [('실험 15~18', T), ('대조 12~15', C)]:
    u = x.groupby('unit').agg(area=('area', 'first'), build=('buildYear', 'first'), gu=('gu', 'first'), p0=('p0', 'first'), n=('price', 'size'))
    u['build'] = u.build.astype(int)
    rows[n] = {'단위수': len(u), '평균가격(억)': u.p0.mean(), '전용면적': u.area.mean(), '건축연도': u.build.mean(),
               '2019기준 30년+ 비중%': (2019 - u.build >= 30).mean() * 100, '강남%': (u.gu == '강남구').mean() * 100,
               '서초%': (u.gu == '서초구').mean() * 100, '송파%': (u.gu == '송파구').mean() * 100}
print(pd.DataFrame(rows).round(1).to_string())

print('\n== 2. 비교 방식별 (값=%p, 기준 2019Q4) ==')
both = set(T.cx) & set(C.cx)
near = d[(d.p0 > 12) & (d.p0 <= 18)]
specs = {
 '기본 15~18 vs 12~15': (near, lambda x: x.p0 > 15),
 '같은단지만': (near[near.cx.isin(both)], lambda x: x.p0 > 15),
 '재건축연령 제외(30년 미만)': (near[(2019 - near.buildYear.astype(int)) < 30], lambda x: x.p0 > 15),
 '같은 면적대 75~95㎡': (near[near.area.between(75, 95)], lambda x: x.p0 > 15),
 '좁은문턱 14~16': (d[(d.p0 > 14) & (d.p0 <= 16)], lambda x: x.p0 > 15),
 '넓은문턱 10~20': (d[(d.p0 > 10) & (d.p0 <= 20)], lambda x: x.p0 > 15),
 '토허 4개동 제외': (near[~near.umdNm.isin(['잠실동', '삼성동', '청담동', '대치동'])], lambda x: x.p0 > 15),
 '가짜문턱 12: 12~15 vs 9~12': (d[(d.p0 > 9) & (d.p0 <= 15)], lambda x: x.p0 > 12),
 '가짜문턱 18: 18~21 vs 15~18': (d[(d.p0 > 15) & (d.p0 <= 21)], lambda x: x.p0 > 18),
}
out = {}; info = {}
for n, (x, tr) in specs.items():
    s, b, p, nu, nc = es(x, tr)
    out[n] = s; info[n] = {'대책전 전부0 검정 p': round(p, 3), '단위': nu, '단지': nc}
print(pd.DataFrame(out).T.to_string()); print(pd.DataFrame(info).T.to_string())
s, b, p, *_ = es(near, lambda x: x.p0 > 15)
print('\n기본 se:', b.to_dict())

print('\n== 3. 거래량 (단위당 분기 건수 평균) ==')
v = pd.DataFrame({'실험': T.groupby('q').size(), '대조': C.groupby('q').size()})
v['실험/대조'] = (v['실험'] / v['대조']).round(2); print(v.T.to_string())
