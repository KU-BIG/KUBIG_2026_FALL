"""의심 3: 15억을 넘을 수 없는 9~12억을 비교 상대로. 가격과 거래량. 기준: kb/의심3_사전기록.md"""
import numpy as np, pandas as pd, statsmodels.api as sm
import experiments as E
P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
def keep_both(x): return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]
def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    return keep_both(x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)])
H2 = ['2020Q3', '2020Q4']; Q18 = [q for q in E.QS if q[:4] == '2018']; Q19 = [q for q in E.QS if q[:4] == '2019']
def lin(b, V, w):
    w = pd.Series(w).reindex(b.index).fillna(0).values; return float(w @ b.values), float(np.sqrt(w @ V.values @ w))
def W(post, base):
    w = {}
    for q in post: w[f'T_{q}'] = w.get(f'T_{q}', 0) + 1 / len(post)
    for q in base: w[f'T_{q}'] = w.get(f'T_{q}', 0) - 1 / len(base)
    w.pop('T_' + E.BASE, None); return w
def fmt(m, s, f=lambda v: v): return f'{f(m):+.1f} ({f(m - 1.96 * s):+.1f} ~ {f(m + 1.96 * s):+.1f})'
def price(x):
    b, V = E.event_study(x, x.cell); pre = b[[f'T_{q}' for q in E.PRE]] * 100
    r = {'6개월': fmt(*[100 * v for v in lin(b, V, W(E.POST6, []))]), '하반기': fmt(*[100 * v for v in lin(b, V, W(H2, []))]),
         '대책 전 p': round(E.wald(b, V, E.PRE), 3), '대책 전 흔들림': round(float(np.sqrt((pre ** 2).mean())), 2)}
    return r, (b[[c for c in b.index if c.startswith('T_')]] * 100).round(1)
def volume(x):
    u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'treat', 'kb_complex']]
    n = x.groupby(['kbunit', 'quarter']).size().unstack(fill_value=0).reindex(columns=E.QS, fill_value=0).stack().rename('n').reset_index()
    n = n.join(u, on='kbunit'); n['cq'] = n.cell + '|' + n.quarter
    n = n[n.groupby('cq').n.transform('sum') > 0]; n = n[n.groupby('kbunit').n.transform('sum') > 0].reset_index(drop=True)
    X = pd.DataFrame({f'T_{q}': ((n.quarter == q) & (n.treat == 1)).astype(float) for q in E.QS if q != E.BASE})
    cq = pd.get_dummies(n.cq).astype(float); un = pd.get_dummies(n.kbunit).astype(float)
    first = u.loc[un.columns].groupby('cell').head(1).index; un = un.drop(columns=first)
    A = np.column_stack([X.values, cq.values, un.values]); y = n.n.values.astype(float)
    mu = y + .5; eta = np.log(mu)
    for _ in range(200):
        z = eta + (y - mu) / mu; XtW = A.T * mu; be = np.linalg.lstsq(XtW @ A + 1e-9 * np.eye(A.shape[1]), XtW @ z, rcond=None)[0]
        new = np.clip(A @ be, -15, 10); done = np.abs(np.exp(new) - mu).max() < 1e-7; eta = new; mu = np.exp(eta)
        if done: break
    bread = np.linalg.pinv((A.T * mu) @ A); cl = n.kb_complex.values; g = np.unique(cl)
    M = np.array([A[cl == c].T @ (y - mu)[cl == c] for c in g]); VV = bread @ (M.T @ M) @ bread * len(g) / (len(g) - 1)
    k = X.shape[1]; b = pd.Series(be[:k], X.columns); V = pd.DataFrame(VV[:k, :k], X.columns, X.columns)
    pc = lambda v: (np.exp(v) - 1) * 100; r = {}
    for nm, post in [('6개월', E.POST6), ('하반기', H2), ('1분기', ['2020Q1']), ('2분기', ['2020Q2'])]:
        for bn, base in [('2019 기준', Q19), ('2018 기준', Q18)]: r[f'{nm}, {bn}'] = fmt(*lin(b, V, W(post, base)), pc)
    r['2019 대비 2018 (대책 전끼리)'] = fmt(*lin(b, V, W(Q19, Q18)), pc)
    return r, pc(b).round(0)
x0 = sample_B2(P); far = keep_both(x0[(x0.treat == 1) | (x0.kb1911 <= 12)]); same = x0[x0.cell.isin(far.cell.unique())]
out, vol = {}, {}
for nm, x in [('본 결과: 76칸, 9~15억', x0), ('같은 42칸, 9~15억', same), ('같은 42칸, 9~12억', far)]:
    i = {'칸': x.cell.nunique(), '실험': x[x.treat == 1].kbunit.nunique(), '대조': x[x.treat == 0].kbunit.nunique(), '거래': len(x)}
    r, q = price(x); out[nm] = {**i, **r}; print(nm, '가격 분기별:', q.rename(lambda s: s[2:]).to_dict())
    v, q = volume(x); vol[nm] = v; print(nm, '거래량 분기별(%):', q.rename(lambda s: s[2:]).to_dict(), '\n')
A, B = pd.DataFrame(out).T, pd.DataFrame(vol).T
print(A.to_string()); print(); print(B.T.to_string())
open('kb/의심3_결과.md', 'w', encoding='utf-8').write('# 의심 3 결과 (기준: 의심3_사전기록.md)\n\n## 가격 격차(%p)\n\n' + A.to_markdown() + '\n\n## 거래량 격차(%)\n\n' + B.T.to_markdown() + '\n')
