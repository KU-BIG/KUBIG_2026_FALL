"""실거래가 통제집단합성법 + 과적합 방지 장치(합성 이중차분법, 책 9.8). 기준: kb/SCM2_실거래_사전기록.md 나"""
import glob, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.optimize import nnls

# ---------- 1. 거래: 2015~2017(raw_old) + 2018~2020.6(panel) ----------
M = pd.read_csv('kb/units.csv').drop_duplicates('unit_id')[['unit_id', 'kbunit', 'kb1911']].dropna()
P = pd.read_csv('kb/panel.csv', usecols=['date', 'gu', 'sgg_code', 'kbunit', 'kb1911', 'floor', 'log_price_per_m2'], dtype={'sgg_code': str}).dropna(subset=['kb1911'])
gu_of = P.drop_duplicates('kbunit').set_index('kbunit').gu
def rd(f): return pd.read_csv(f, encoding='utf-8-sig', dtype=str, usecols=['sggCd', 'umdNm', 'jibun', 'aptNm', 'excluUseAr', 'floor', 'dealAmount', 'dealYear', 'dealMonth', 'dealDay'])
fs = [f for f in sorted(glob.glob('raw_old/*.csv')) if '201501' <= f[-10:-4] <= '201712']
with ThreadPoolExecutor(4) as ex: o = pd.concat(list(ex.map(rd, fs)))
area = o.excluUseAr.astype(float)
o = pd.DataFrame({'unit_id': o.sggCd + '_' + o.umdNm + '_' + o.jibun.fillna('') + '_' + o.aptNm + '_' + area.round(0).astype(int).astype(str),
                  'date': o.dealYear + '-' + o.dealMonth.str.zfill(2) + '-' + o.dealDay.str.strip().str.zfill(2), 'floor': pd.to_numeric(o.floor),
                  'log_price_per_m2': np.log(o.dealAmount.str.replace(',', '').astype(float) / area)}).merge(M, on='unit_id')
o['gu'] = o.kbunit.map(gu_of)
d = pd.concat([o, P])[['date', 'gu', 'kbunit', 'kb1911', 'floor', 'log_price_per_m2']].dropna()
d['date'] = pd.to_datetime(d.date); d['t'] = (d.date.dt.year - 2015) * 4 + (d.date.dt.month - 1) // 3
d = d[d.t <= 21]                                                       # 2015Q1(0) ~ 2020Q2(21)
Q = [f'{2015 + t // 4}Q{t % 4 + 1}' for t in range(22)]
d['band'] = pd.cut(d.kb1911, [9, 12, 15, 20], labels=['9-12', '12-15', '15-20']); d = d.dropna(subset=['band'])
d['grp'] = d.gu + '|' + d.band.astype(str); d['y'] = d.log_price_per_m2 * 100
d['fb'] = pd.cut(d.floor, [-10, 1, 2, 3, 5, 1000], labels=False)

# ---------- 2. 집단별 분기 지수: 단지·평형 고정효과 + 층 + 분기 ----------
def index(x):
    Z = pd.concat([x.y] + [(x.t == t).astype(float).rename(t) for t in range(21)] + [(x.fb == f).astype(float).rename(f'f{f}') for f in range(4)], axis=1)
    Z = Z - Z.groupby(x.kbunit).transform('mean')
    b = np.linalg.lstsq(Z.iloc[:, 1:].values, Z.y.values, rcond=None)[0][:21]
    s = np.append(b, 0.0); return s - s[19]                            # 2019Q4 = 0
idx, info = {}, []
for g, x in d.groupby('grp'):
    c = x.groupby('t').size().reindex(range(22), fill_value=0)
    ok = x.kbunit.nunique() >= 10 and c.min() >= 3; info.append((g, x.kbunit.nunique(), len(x), c.min(), ok))
    if ok: idx[g] = index(x)
Y = pd.DataFrame(idx).T; I = pd.DataFrame(info, columns=['집단', '단지평형', '거래', '분기 최소 거래', '사용'])
TR = [g for g in Y.index if g.endswith('15-20')]; DA = [g for g in Y.index if not g.endswith('15-20')]; D12 = [g for g in DA if g.endswith('9-12')]

# ---------- 3. 비율 ----------
def simplex(A, b, zeta=0.0, icpt=False, big=1e4):
    """||A w - b||^2 + zeta^2 * T * ||w||^2, w>=0, 합 1. icpt=True면 절편 허용(열·대상의 평균을 뺌)."""
    if icpt: A = A - A.mean(0); b = b - b.mean()
    k = A.shape[1]; w, _ = nnls(np.vstack([A, zeta * np.sqrt(len(A)) * np.eye(k), big * np.ones(k)]), np.concatenate([b, np.zeros(k), [big]])); return w / w.sum()
def zeta(X, pre, ntr, tpost=2): return (ntr * tpost) ** .25 * np.diff(X[:, pre], axis=1).std(ddof=1)
PRE = np.arange(20); POST = np.array([20, 21]); FIT = np.arange(16); VAL = np.arange(16, 20); Y18 = np.arange(12, 16)
rm = lambda v: float(np.sqrt((v ** 2).mean()))
def methods(y, X, ntr):
    """y: 대상 지수(22), X: 재료(k×22). 방법별 (비율, 2019 시험 오차, 6개월 효과)"""
    out = {}
    def rec(name, wf):
        w1 = wf(FIT); g = y - w1 @ X; g = g - g[Y18].mean()
        w2 = wf(PRE); h = y - w2 @ X
        out[name] = {'w': w2, 'test': rm(g[VAL]), 'fit': rm(h[PRE] - h[PRE].mean()), 'eff': h[POST].mean() - h[19], 'gap': h - h[19]}
    rec('이중차분(단순 평균)', lambda p: np.ones(len(X)) / len(X))
    rec('합성(벌점 없음)', lambda p: simplex(X[:, p].T, y[p]))
    rec('합성+방지 장치', lambda p: simplex(X[:, p].T, y[p], zeta(X, p, ntr), True))
    w = out['합성+방지 장치']['w']; lam = simplex(X[:, PRE], X[:, POST].mean(1), 1e-6 * zeta(X, PRE, ntr), True)
    h = y - w @ X; out['합성+방지 장치']['sdid'] = h[POST].mean() - lam @ h[PRE]; out['합성+방지 장치']['lam'] = lam
    return out

if __name__ == '__main__':
    print(I.sort_values('집단').to_string(index=False)); print('실험', len(TR), '재료', len(DA), '(9~12억', len(D12), ')')
    rng = np.random.default_rng(20261225); md = ['# 실거래가 통제집단합성법 결과 (기준: SCM2_실거래_사전기록.md 나)', '']
    for lab, D in [('재료 전체(9~15억)', DA), ('재료 9~12억만', D12)]:
        X = Y.loc[D].values; real = methods(Y.loc[TR].mean().values, X, len(TR)); n8 = min(len(TR), 8)
        fake = []
        for _ in range(200):
            s = rng.choice(len(D), n8, replace=False); r = np.setdiff1d(np.arange(len(D)), s)
            f = methods(X[s].mean(0), X[r], n8); fake.append({(k, j): f[k].get(j, np.nan) for k in f for j in ('test', 'eff', 'sdid')})
        F = pd.DataFrame(fake); rows = []
        for k, v in real.items():
            sd = F[(k, 'eff')].std(); row = {'방법': k, '맞춤 오차': v['fit'], '2019 시험 오차': v['test'], '가짜 95%': F[(k, 'test')].quantile(.95),
                '6개월 효과': v['eff'], '하한': v['eff'] - 1.96 * sd, '상한': v['eff'] + 1.96 * sd, '가짜 평균': F[(k, 'eff')].mean(), '가짜 중 더 낮은 비율': (F[(k, 'eff')] <= v['eff']).mean(), '5% 넘는 재료': int((v['w'] > .05).sum())}
            rows.append(row)
        v = real['합성+방지 장치']; sd = F[('합성+방지 장치', 'sdid')].std()
        T = pd.DataFrame(rows).round(2); print('\n==', lab); print(T.to_string(index=False))
        ex = f"시간 비율까지 쓴 합성 이중차분법: {v['sdid']:.2f} ({v['sdid'] - 1.96 * sd:.2f} ~ {v['sdid'] + 1.96 * sd:.2f}), 시간 비율 " + ', '.join(f'{Q[t]} {l:.0%}' for t, l in enumerate(v['lam']) if l > .03)
        top = '방지 장치 비율: ' + ', '.join(f'{k} {w:.0%}' for k, w in pd.Series(v['w'], D).sort_values(ascending=False).head(8).items())
        top0 = '벌점 없음 비율: ' + ', '.join(f'{k} {w:.0%}' for k, w in pd.Series(real['합성(벌점 없음)']['w'], D).sort_values(ascending=False).head(8).items() if w > .01)
        gap = pd.DataFrame({k: r['gap'] for k, r in real.items()}, index=Q).T.round(1); print(ex); print(top); print(top0); print(gap.to_string())
        per = pd.DataFrame([{'구': t.split('|')[0], **{f'{k} {j}': m[k][j] for k in m for j in ('test', 'eff')}} for t in TR for m in [methods(Y.loc[t].values, X, 1)]]).round(2); print(per.to_string(index=False))
        md += [f'## {lab}', '', T.to_markdown(index=False), '', f'- {ex}', f'- {top}', f'- {top0}', '', '분기별 차이(2019Q4 = 0)', '', gap.to_markdown(), '', per.to_markdown(index=False), '']
    open('kb/SCM2_실거래_결과.md', 'w', encoding='utf-8').write('\n'.join(md))
