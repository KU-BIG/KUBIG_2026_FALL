"""대책이 금지하지 않은 9~15억 집: 강남·서초구와 나머지 구의 흐름 차이. 기준: kb/대본5차_보강_사전기록.md 2"""
import numpy as np, pandas as pd, pretrend_map as M
D = M.D; D.rng = np.random.default_rng(5)
x = M.population(M.P); o = []
for nm, z in [('9~15억(금지 안 됨)', x[x.treat == 0].copy())]:
    z['treat'] = z.gu.isin(['강남구', '서초구']).astype(int); z['cell'] = '서울'; b, V = M.price_fit(z); se = np.sqrt(np.diag(V)); s = pd.Series(se, V.index)
    q95 = np.quantile([D.rms(D.price_coef_fast(D.shuffle(z))) for _ in range(100)], .95); r = D.rms(b)
    t = pd.DataFrame({'강남·서초 − 나머지(%p)': (b.filter(like='T_') * 100).round(2), 'se': (s.filter(like='T_') * 100).round(2)}); print(nm, '집', z.drop_duplicates('kbunit').treat.value_counts().to_dict()); print(t.T.to_string()); print(f'대책 전 흔들림 {r:.2f}, 우연 95% {q95:.2f}')
u = x.drop_duplicates('kbunit'); u = u.assign(gs=u.gu.isin(['강남구', '서초구'])); print('강남·서초 비율', u.groupby('treat').gs.mean().round(3).to_dict()); print('구별 비율(%)'); print((pd.crosstab(u.gu, u.treat, normalize='columns') * 100).round(1).sort_values(1, ascending=False).head(12).T.to_string())
for nm, z in [('서울 전체', x.assign(cell='서울')), ('같은 동·평형', D.b2_sample(M.P))]:
    b, V = M.price_fit(z); print(nm, '차이', (b.filter(like='T_') * 100).round(2).to_dict()); g = M.group_trend(z); print(g.round(2).T.to_string())
