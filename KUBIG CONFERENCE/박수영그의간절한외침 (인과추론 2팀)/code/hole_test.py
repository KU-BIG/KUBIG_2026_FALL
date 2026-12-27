"""흩어진 구멍 시험과 오차의 금액. 기준: kb/대본5차_보강_사전기록.md 3"""
import numpy as np, pandas as pd, cf_predict as C, blank_test as B
def one(seed):
    x = C.D.b2_sample(C.P); w = C.WIN['가짜 2']; d = x[x.quarter <= w['last']].reset_index(drop=True); f = np.random.default_rng(seed).integers(0, 5, len(d)); p = np.full(len(d), np.nan)
    for k in range(5): p[f == k] = B.fitpred(x, d[f != k], d[f == k], w['cm'])
    m = ((d.treat == 1) & d.quarter.isin(w['target'])).values; r = (d.log_price_per_m2.values - p) * 100; return B.score(d[m], p[m], w) + (float(np.nanmean(r)), int((~np.isnan(r)).sum()))
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=5) as ex: s = np.array(list(ex.map(one, range(5))))
    print('흩어진 구멍(전체 1/5씩): 2019하 15억 넘는 집 평균 오차', s[:, 0].round(2), '평균', s[:, 0].mean().round(2), '거래', s[0, 2], '| 전체 거래 평균 오차', s[:, 3].mean().round(3), '거래', s[0, 4])
    x = C.D.b2_sample(C.P); w = C.WIN['가짜 2']; d = x[x.quarter <= w['last']]; h = (d.treat == 1) & (d.quarter >= w['cut']); te = d[h].copy(); te['p'] = B.fitpred(x, d[~h], te, w['cm'], w['cut']); te = te.dropna(subset=['p'])
    te['r'] = (te.log_price_per_m2 - te.p) * 100; te['pe'] = te.price_eok / np.exp(te.r / 100); print('통째', B.score(te, te.p.values, w), '실제 평균', te.price_eok.mean().round(2), '예측 평균', te.pe.mean().round(2), '차이(만원)', ((te.price_eok - te.pe).mean() * 1e4).round(0), '실제가 더 높은 비율', (te.r > 0).mean().round(3))
    print('단지별 평균 오차 양수 비율', (te.groupby('kbunit').r.mean() > 0).mean().round(3)); u = te.groupby('kbunit').agg(apt=('apt', 'first'), dong=('dong', 'first'), area=('kb_area_m2', 'first'), n=('r', 'size'), r=('r', 'mean'), 실제=('price_eok', 'mean'), 예측=('pe', 'mean')); u = u[u.n >= 5]; u['g'] = (u.r - 4.0).abs(); print(u.sort_values('g').head(6).round(2).to_string())
