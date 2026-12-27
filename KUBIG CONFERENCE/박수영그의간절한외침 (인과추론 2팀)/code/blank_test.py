"""예측 모델(M4)이 틀린 이유: 빈칸이 통째로 비어서인가, 재료(집 평균 가격) 때문인가. 기준: kb/빈칸시험_사전기록.md"""
import time, numpy as np, pandas as pd
import cf_predict as C
from sklearn.ensemble import HistGradientBoostingRegressor as GBR
def fitpred(x, tr, te, cm, cut=None):
    kf = C.kb_feats(x.kbunit.unique(), cm); b = tr if cut is None else tr[tr.quarter < cut]
    um = b.groupby('kbunit').log_price_per_m2.mean()
    gc = {k: i for i, k in enumerate(sorted(x.gu.unique()))}; cc = {k: i for i, k in enumerate(sorted(x.cell.unique()))}
    ex = lambda d: {'um': um.reindex(d.kbunit).values, 'gu': d.gu.map(gc).values, 'cell': d.cell.map(cc).values}
    Xr, Xe = C.feats(tr, kf, ex(tr)), C.feats(te, kf, ex(te)); ok = ~np.isnan(Xr.um.values)
    g = GBR(**C.GB, categorical_features=[list(Xr.columns).index(c) for c in ['gu', 'cell']]).fit(Xr[ok], tr.log_price_per_m2.values[ok])
    p = g.predict(Xe); p[np.isnan(Xe.um.values)] = np.nan; return p
def score(te, p, w):
    r = (te.log_price_per_m2.values - p) * 100; k = ~np.isnan(r)
    return float(np.mean([r[k & (te.quarter.values == q)].mean() for q in w['target']])), float(np.sqrt(np.mean(r[k] ** 2))), int(k.sum())
def block(x, w, fix):
    d = x[x.quarter <= w['last']]; h = (d.treat == 1) & (d.quarter >= w['cut']); te = d[h & d.quarter.isin(w['target'])]
    return score(te, fitpred(x, d[~h], te, w['cm'], w['cut'] if fix else None), w)
def scatter(x, w, seed):
    d = x[x.quarter <= w['last']].reset_index(drop=True); i = np.where((d.treat == 1) & d.quarter.isin(w['target']))[0]
    f = np.random.default_rng(seed).integers(0, 5, len(i)); p = np.full(len(d), np.nan)
    for k in range(5):
        te = i[f == k]; p[te] = fitpred(x, d.drop(index=te), d.loc[te], w['cm'])
    return score(d.loc[i], p[i], w)
def job(a):
    seed, n = a; C.D.rng = np.random.default_rng(seed); x = C.D.b2_sample(C.P); o = []
    for _ in range(n):
        s = C.D.shuffle(x); o.append({(m, wn): block(s, w, m == '고침')[0] for wn, w in C.WIN.items() for m in ['통째', '고침']})
    return o
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); x = C.D.b2_sample(C.P); rows = []
    with ProcessPoolExecutor(max_workers=10) as ex: perms = sum(ex.map(job, [(777 + j, 20) for j in range(10)]), [])
    for wn, w in C.WIN.items():
        for m, nm in [('통째', '통째'), ('고침', '통째 + 재료 고침')]:
            e, r, n = block(x, w, m == '고침'); lo, hi = np.quantile([p[(m, wn)] for p in perms], [.025, .975])
            rows.append({'창': wn, '방식': nm, '평균 오차': round(e, 2), '섞기 폭': f'{lo:+.2f} ~ {hi:+.2f}', '개별 오차': round(r, 2), '거래': n})
        if wn != '진짜':
            s = np.array([scatter(x, w, k) for k in range(5)]); rows.append({'창': wn, '방식': '흩어짐', '평균 오차': round(s[:, 0].mean(), 2), '섞기 폭': f'(5번: {s[:,0].min():+.2f} ~ {s[:,0].max():+.2f})', '개별 오차': round(s[:, 1].mean(), 2), '거래': int(s[0, 2])})
    md = '# 빈칸 시험 결과 (기준: 빈칸시험_사전기록.md, 코드: blank_test.py)\n\n' + pd.DataFrame(rows).to_markdown(index=False) + '\n'
    open('kb/빈칸시험_결과.md', 'w', encoding='utf-8').write(md); print(md, f'{time.time()-t0:.0f}s')
