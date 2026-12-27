"""의심 7b (코로나): 31번 환자(2020.2.18) 전후로 다시 자르기. 기준: kb/의심7b_코로나날짜_사전기록.md"""
import numpy as np, pandas as pd
import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
P['date'] = pd.to_datetime(P.date)
def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)]
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]

CUTS = [('2019-12-17', '2020-02-17'), ('2020-02-18', '2020-04-17'), ('2020-04-18', '2020-06-17')]
PRE3 = ['2019-07', '2019-09', '2019-11']
def bins(d, split):
    b = d.dt.year.astype(str) + '-' + ((d.dt.month - 1) // 2 * 2 + 1).astype(str).str.zfill(2)
    b = b.where(d < '2020-06-18', 'Z' + b)                       # 6.18 이후는 별도 구간
    for i, (a, c) in enumerate(CUTS): b = b.mask((d >= a) & (d <= c), f'W{i + 1}')
    if split:
        b = b.mask((d >= '2019-12-17') & (d <= '2020-01-19'), 'W1a'); b = b.mask((d >= '2020-01-20') & (d <= '2020-02-17'), 'W1b')
    return b
OMIT = '2019-11'
def contrast(bv, V, post, base=PRE3):
    w = pd.Series(0.0, index=bv.index)
    for ps, sg in [(post, 1), (base, -1)]:
        for p_ in ps:
            if p_ != OMIT: w[f'T_{p_}'] += sg / len(ps)          # 없는 열이면 KeyError로 멈춘다
    return float(w @ bv), float(np.sqrt(w @ V.values @ w))
def price(x, split):
    x = x.copy(); x['bin'] = bins(x.date, split); B = sorted(x.bin.unique())
    X = pd.DataFrame({f'T_{b}': ((x.bin == b) & (x.treat == 1)).astype(float) for b in B if b != OMIT}, index=x.index)
    for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
    D = E.demean(pd.concat([x.log_price_per_m2.rename('y'), X], axis=1), [x.kbunit.values, (x.cell + '|' + x.bin).values])
    Xd = D.drop(columns='y'); keep = Xd.columns[Xd.std() > 1e-9]; A = Xd[keep].values; y = D.y.values
    b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; XtXi = np.linalg.pinv(A.T @ A)
    cl = x.kb_complex.values; G = len(np.unique(cl)); N, K = A.shape; meat = np.zeros((K, K))
    for g in np.unique(cl):
        m = cl == g; s = A[m].T @ e[m]; meat += np.outer(s, s)
    return pd.Series(b, keep) * 100, pd.DataFrame(XtXi @ meat @ XtXi * G / (G - 1) * (N - 1) / (N - K), keep, keep) * 1e4
def volume(x, split):
    x = x.copy(); x['bin'] = bins(x.date, split); xv = x[x.date.dt.year.isin([2019, 2020])]; BV = sorted(xv.bin.unique())
    u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'treat', 'kb_complex']]
    n = xv.groupby(['kbunit', 'bin']).size().unstack(fill_value=0).reindex(index=u.index, columns=BV, fill_value=0).stack().rename('n').reset_index()
    n = n.join(u, on='kbunit'); n['cb'] = n.cell + '|' + n.bin
    n = n[n.groupby('cb').n.transform('sum') > 0]; n = n[n.groupby('kbunit').n.transform('sum') > 0].reset_index(drop=True)
    Xv = pd.DataFrame({f'T_{b_}': ((n.bin == b_) & (n.treat == 1)).astype(float) for b_ in BV if b_ != OMIT})
    cb = pd.get_dummies(n.cb).astype(float); un = pd.get_dummies(n.kbunit).astype(float)
    un = un.drop(columns=u.loc[un.columns].groupby('cell').head(1).index)
    Av = np.column_stack([Xv.values, cb.values, un.values]); yv = n.n.values.astype(float); mu = yv + .5; eta = np.log(mu)
    for _ in range(300):
        z = eta + (yv - mu) / mu; XtW = Av.T * mu
        be = np.linalg.lstsq(XtW @ Av + 1e-9 * np.eye(Av.shape[1]), XtW @ z, rcond=None)[0]
        new = np.clip(Av @ be, -15, 10); done = np.abs(np.exp(new) - mu).max() < 1e-7; eta = new; mu = np.exp(eta)
        if done: break
    bread = np.linalg.pinv((Av.T * mu) @ Av); clv = n.kb_complex.values; gv = np.unique(clv)
    M = np.array([Av[clv == c].T @ (yv - mu)[clv == c] for c in gv]); VV = bread @ (M.T @ M) @ bread * len(gv) / (len(gv) - 1); k = Xv.shape[1]
    return pd.Series(be[:k], Xv.columns) * 100, pd.DataFrame(VV[:k, :k], Xv.columns, Xv.columns) * 1e4
pc = lambda v: (np.exp(v / 100) - 1) * 100
ci = lambda t: f'{t[0]:+.2f} ({t[0] - 1.96 * t[1]:+.2f} ~ {t[0] + 1.96 * t[1]:+.2f})'
civ = lambda t: f'{pc(t[0]):+.0f}% ({pc(t[0] - 1.96 * t[1]):+.0f} ~ {pc(t[0] + 1.96 * t[1]):+.0f})'
if __name__ == '__main__':
    x = sample_B2(P); m, s = price(x, False), price(x, True); vm = volume(x, False)
    six, w1, w2, w3, late = [contrast(*m, p) for p in (['W1', 'W2', 'W3'], ['W1'], ['W2'], ['W3'], ['W2', 'W3'])]
    a, b = contrast(*s, ['W1a']), contrast(*s, ['W1b']); gap = contrast(*m, ['W2', 'W3'], ['W1'])
    hi = lambda t: t[0] + 1.96 * t[1]; lo = lambda t: t[0] - 1.96 * t[1]
    if six[0] < 0 and w1[0] <= .5 * six[0] and hi(w1) < 0: v = '코로나가 주원인은 아님'
    elif lo(w1) < 0 < hi(w1) and w1[0] > .5 * six[0] and hi(late) < 0: v = '코로나 시기에 생김'
    else: v = '흐림'
    cnt = lambda p, q: x[(x.date >= p) & (x.date <= q)].groupby('treat').size().to_dict()
    out = [f'칸 {x.cell.nunique()}, 비싼 집 {x[x.treat == 1].kbunit.nunique()}, 덜 비싼 집 {x[x.treat == 0].kbunit.nunique()}, 거래 {len(x)}',
           f'6개월 격차(세 구간 평균): {ci(six)}', f'12.17~2.17 (31번 환자 전): {ci(w1)} = 6개월 격차의 {w1[0] / six[0]:.0%}',
           f'2.18~4.17: {ci(w2)}', f'4.18~6.17: {ci(w3)}', f'2.18~6.17 평균: {ci(late)}', f'뒤 넉 달 - 앞 두 달: {ci(gap)}',
           f'참고 12.17~1.19 (첫 확진 전): {ci(a)}', f'참고 1.20~2.17: {ci(b)}', f'**가격 판정: {v}**',
           '거래 수(0=덜 비싼 집, 1=비싼 집): ' + ', '.join(f'{p}~{q} {cnt(p, q)}' for p, q in CUTS),
           '거래량(참고): ' + ', '.join(f'{l} {civ(contrast(*vm, p))}' for l, p in [('12.17~2.17', ['W1']), ('2.18~4.17', ['W2']), ('4.18~6.17', ['W3']), ('6개월', ['W1', 'W2', 'W3'])])]
    print('\n'.join(out))
    open('kb/의심7b_코로나날짜_결과.md', 'w', encoding='utf-8').write('# 의심 7b 코로나 날짜로 다시 자르기 결과 (기준: 의심7b_코로나날짜_사전기록.md)\n\n' + '\n'.join('- ' + o for o in out) + '\n')
