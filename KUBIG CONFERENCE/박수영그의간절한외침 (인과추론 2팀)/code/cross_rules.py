"""15억을 넘은 집을 다루는 세 방법, 그리고 집단 나누는 기준만 바꾼 선행 연구식 비교. 기준: kb/대본5차_보강_사전기록.md 4"""
import sys, numpy as np, pandas as pd
def a():
    import pretrend_map as M; D = M.D; x = D.b2_sample(M.P); s = pd.read_csv('kb/series.csv')
    for ym, qs, nm in [(202006, ['2020Q1', '2020Q2'], '6개월'), (202012, ['2020Q3', '2020Q4'], '7~12개월')]:
        k = x.kbunit.map(s[s.ym == ym].set_index('kbunit').sale); up = (x.treat == 0) & (k > 15); dn = (x.treat == 1) & (k <= 15); print(nm, '넘은 대조', x[up].kbunit.nunique(), '/', x[x.treat == 0].kbunit.nunique(), '내려간 실험', x[dn].kbunit.nunique())
        for lab, z in [('그대로', x), ('넘은 집 빼기', x[~up & ~dn]), ('옮기기', x.assign(treat=np.where(up, 1, np.where(dn, 0, x.treat))))]:
            z = D.keep_both(z); b, V = M.price_fit(z); t = [f'T_{q}' for q in qs]; e = b[t].mean() * 100; se = np.sqrt(V.loc[t, t].values.sum()) / 2 * 100; print(f'  {lab}: {e:.2f} ({e - 1.96 * se:.2f} ~ {e + 1.96 * se:.2f}) 칸 {z.cell.nunique()} 집 {z.kbunit.nunique()} 대책 전 차이 {D.rms(b):.2f}')
def b():
    import statsmodels.api as sm; from load import load
    d = load(); d = d[~d.cancel & d.sggCd.astype(str).isin(['11680', '11650', '11710'])].copy(); d['cx'] = d.sggCd.astype(str) + d.umdNm + d.jibun.fillna('') + d.aptNm; d['unit'] = d.cx + '_' + d.area.round(0).astype(int).astype(str); d['ym'] = d.year * 100 + d.mon
    d = d.join(d[d.ym.between(201901, 201911)].groupby('unit').price.mean().rename('p0'), on='unit'); d['lnp'] = np.log(d.price * 1e4 / d.area); div = 1.0 if d.price.median() < 1000 else 1e4; print('거래', len(d), '가격 단위 확인', d.price.median(), d.q.min(), d.q.max()); O = {}
    for nm, v, z in [('각 거래의 가격', 'price', d), ('각 거래의 가격(표본 맞춤)', 'price', d[d.p0.notna()]), ('대책 전 가격으로 고정', 'p0', d[d.p0.notna()])]:
        c = z[v] / div; z = z[(c > 15) | ((c > 6) & (c <= 9))].copy(); z['t'] = (z[v] / div > 15) * 1.0; X = pd.DataFrame({'t': z.t, 'a': z.area, 'a2': z.area ** 2, 'g': z.age.astype(float), 'g2': z.age.astype(float) ** 2, 'f1': (z.floor == 1) * 1.0, 'f2': (z.floor == 2) * 1.0})
        X = X.join(pd.get_dummies(z.umdNm + z.sggCd.astype(str), prefix='d', drop_first=True).astype(float)).join(pd.get_dummies(z.q, prefix='Q', drop_first=True).astype(float))
        for q in sorted(z.q.unique()):
            if q != '2019Q4': X[f'T_{q}'] = z.t * (z.q == q)
        m = sm.OLS(z.lnp, sm.add_constant(X)).fit(); O[f'{nm} (N={len(z)})'] = (m.params.filter(like='T_') * 100).round(1)
    T = pd.DataFrame(O); T.index = T.index.str[2:]; T['논문'] = pd.Series({'2020Q1': -3.3, '2020Q2': -2.9, '2020Q3': 1.4, '2020Q4': 5.8, '2021Q1': 11.2, '2021Q2': 5.7, '2021Q3': 10.8, '2021Q4': 11.7}); print(T.to_string()); print('2021 평균', T.loc[T.index.str.startswith('2021')].mean().round(1).to_dict())
{'a': a, 'b': b}[sys.argv[1]]()
