"""재료(묶는 방법)를 바꿔 본다. 기준: kb/SCM2_실거래_사전기록.md 마"""
import contextlib, io, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): import scm_tune as S                 # y(실험 260개), main(같은 칸 차이), err
R, E, u, y, main, err = S.R, S.E, S.u, S.y, S.main, S.err
a = E.P.drop_duplicates('kbunit').set_index('kbunit')[['dong', 'kb_complex', 'kb_area_m2']]
c = R.d[R.d.band != '15-20'].join(a, on='kbunit'); c = c[~c.kb_complex.isin(set(u.kb_complex[u.treat == 1]))].copy()
c['gd'] = c.gu + ' ' + c.dong; c['ga'] = c.gu + ' ' + pd.cut(c.kb_area_m2, [0, 62, 90, 1000], labels=['소형', '중형', '대형']).astype(str)
t1 = E.P.drop_duplicates('kbunit').set_index('kbunit'); td = set((t1.gu + ' ' + t1.dong).loc[u.index[u.treat == 1]])
def low():                                                                        # 7~9억 거래 (scm_real의 1절을 그대로 재사용)
    d = pd.concat([R.o, R.P])[['date', 'gu', 'kbunit', 'kb1911', 'floor', 'log_price_per_m2']].dropna(); d = d[(d.kb1911 > 7) & (d.kb1911 <= 9)].copy()
    d['date'] = pd.to_datetime(d.date); d['t'] = (d.date.dt.year - 2015) * 4 + (d.date.dt.month - 1) // 3; d = d[d.t <= 21]
    d['y'] = d.log_price_per_m2 * 100; d['fb'] = pd.cut(d.floor, [-10, 1, 2, 3, 5, 1000], labels=False); d['g'] = d.gu + ' 7~9억'; return d
def build(d, col):
    out = {}
    for g, x in d.groupby(col):
        n = x.groupby('t').size().reindex(range(22), fill_value=0)
        if x.kbunit.nunique() >= 5 and n.min() >= 3: out[g] = R.index(x)
    return pd.DataFrame(out).T
base = R.Y.loc[R.DA]
sets = {'1 구×가격대 (지금)': base, '2 동': build(c, 'gd'), '3 실험 집이 있는 동만': build(c[c.gd.isin(td)], 'gd'), '4 구×평형': build(c, 'ga'),
        '5 구×7~9억': build(low(), 'g'), '6 구×가격대 + 메인 대조군': pd.concat([base, pd.DataFrame([y - main], index=['메인 대조군'], columns=base.columns)])}
rows, tops = [], []
for lab, D in sets.items():
    X = D.values; w_of = lambda m, p: R.simplex(X[:, p].T, y[p], m * R.zeta(X, p, 8), True)
    for m in (0, .1, .25, .5, 1, 2, 5, 100):
        r = {'재료': lab, '개수': len(X), '벌점': m}
        for Y_ in (2017, 2018, 2019):
            p = np.arange((Y_ - 2015) * 4); g = y - w_of(m, p) @ X; r[f'{Y_}'] = err(g, Y_)
            if Y_ == 2019: r['맞춘 4년'] = R.rm(g[p] - g[p].mean())
        r['연습'] = (r['2017'] + r['2018']) / 2; w = w_of(m, R.PRE); h = y - w @ X; r['효과'] = h[20:].mean() - h[19]; r['w'] = pd.Series(w, D.index).sort_values(ascending=False).head(4); rows.append(r)
T = pd.DataFrame(rows); B = T.loc[T.groupby('재료')['연습'].idxmin()].copy(); best = B['연습'].idxmin(); B['고름'] = ['←' if i == best else '' for i in B.index]
B['많이 쓴 재료'] = [', '.join(f'{k} {v:.0%}' for k, v in w.items()) for w in B.w]; rng = T.groupby('재료').agg(**{'2019 최소': ('2019', 'min'), '효과 최소': ('효과', 'min'), '효과 최대': ('효과', 'max')})
B = B.drop(columns='w').merge(rng, on='재료').round(2)[['재료', '개수', '벌점', '맞춘 4년', '2017', '2018', '연습', '고름', '2019', '2019 최소', '효과', '효과 최소', '효과 최대', '많이 쓴 재료']]
print(B.to_string(index=False)); print('메인', [round(err(main, k), 2) for k in (2017, 2018, 2019)], round(main[20:].mean(), 2))
print(T.drop(columns='w').round(2).to_string(index=False))
open('kb/SCM2_재료바꾸기_결과.md', 'w', encoding='utf-8').write('# 재료 바꾸기 (기준: SCM2_실거래_사전기록.md 마)\n\n재료마다 연습 점수로 고른 벌점\n\n' + B.to_markdown(index=False) + '\n\n전체\n\n' + T.drop(columns='w').round(2).to_markdown(index=False) + '\n')
