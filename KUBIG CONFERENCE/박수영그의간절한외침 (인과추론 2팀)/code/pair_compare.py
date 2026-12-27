"""데이터가 고른 짝(추세) 대 아무 집 대 같은 동·평형 짝. 기준: kb/짝고르기비교_사전기록.md"""
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import experiments as E
W, units, months = E.W, E.units, E.months
kb = units.kb1911
s = units.unit_id.str.split('_'); ac = pd.cut(units.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000]).astype(str)
cell = units.gu + units.dong + ac; cx = units.kb_complex
rng = np.random.default_rng(20261227)
def run(mw, vw):
    mw, vw = months(*mw), months(*vw); L = np.log(W[mw + vw].dropna()); idx = [u for u in L.index if u in kb.index]
    T = [u for u in idx if 15 < kb[u] <= 20]; C = [u for u in idx if 9 < kb[u] <= 15]
    X = L[mw].sub(L[mw].mean(axis=1), axis=0); B = L.sub(L[mw[-1]], axis=0) * 100
    cc, cd = cell[C].values, cx[C].values; Xc, Bc = X.loc[C].values, B.loc[C]; Vc, Mc = Bc[vw].values, Bc[mw].values
    rms = lambda t, c: np.sqrt(((t - c) ** 2).mean(axis=-1)); out = []
    for t in T:
        same = np.where((cc == cell[t]) & (cd != cx[t]))[0]
        if not len(same): continue
        o = np.argsort(((Xc - X.loc[t].values) ** 2).sum(axis=1)); n = len(same); tv, tm = B.loc[t, vw].values, B.loc[t, mw].values
        av, am = rms(tv, Vc), rms(tm, Mc); rn = np.mean([rms(tv, Vc[rng.choice(len(C), n, replace=False)].mean(0)) for _ in range(200)])
        out.append({'단지': cx[t], '추세 짝': av[o[0]], '아무 집': av.mean(), '같은 동·평형': av[same].mean(),
                    '학습 추세 짝': am[o[0]], '학습 아무 집': am.mean(), '학습 같은 동·평형': am[same].mean(),
                    'n평균 추세': rms(tv, Vc[o[:n]].mean(0)), 'n평균 아무': rn, 'n평균 같은칸': rms(tv, Vc[same].mean(0))})
    return pd.DataFrame(out)
def ci(d, a, b, R=2000):
    x = (d[a] - d[b]).groupby(d.단지).agg(['sum', 'size']).values; k = len(x); i = rng.integers(0, k, (R, k))
    m = x[i, 0].sum(1) / x[i, 1].sum(1); return f'{(d[a] - d[b]).mean():+.2f} ({np.quantile(m, .025):+.2f} ~ {np.quantile(m, .975):+.2f})'
md = ['# 짝 고르기 비교 결과 (기준: 짝고르기비교_사전기록.md)', '']
for nm, mw, vw in [('창 1 (고르기 2018.01~2019.06, 안 본 2019.07~10)', (201801, 201906), (201907, 201910)), ('창 2 (고르기 2018년, 안 본 2019.01~04)', (201801, 201812), (201901, 201904))]:
    d = run(mw, vw); q = d.drop(columns='단지')
    t = pd.DataFrame({'평균': q.mean().round(2), '중앙값': q.median().round(2)})
    md += [f'## {nm}', '', f'- 15억 넘는 집 {len(d)}개', f'- 같은 동·평형 − 추세 짝: {ci(d, "같은 동·평형", "추세 짝")}', f'- 추세 짝 − 아무 집: {ci(d, "추세 짝", "아무 집")}',
           f'- 같은 동·평형 − 아무 집: {ci(d, "같은 동·평형", "아무 집")}', f'- n개 평균끼리, 같은 칸 − 추세: {ci(d, "n평균 같은칸", "n평균 추세")}', '', t.to_markdown(), '']
open('kb/짝고르기비교_결과.md', 'w', encoding='utf-8').write('\n'.join(md)); print('\n'.join(md))
