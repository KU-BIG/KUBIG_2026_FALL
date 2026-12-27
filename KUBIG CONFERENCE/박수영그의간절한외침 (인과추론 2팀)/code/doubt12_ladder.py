"""의심 12: 거리 사다리. 옆(N) / 같은 구 다른 동(F1) / 먼 구(F2)의 9~15억을 같은 평형·같은 1억대 칸 안에서 비교.
기준: kb/의심12_거리사다리_사전기록.md.  python doubt12_ladder.py check  → 빠른 계산이 예전 계산과 같은지 확인만."""
import sys, io, contextlib
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000],
                    labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
P['pband'] = pd.cut(P.kb1911, [9, 10, 11, 12, 13, 14, 15], labels=['9-10', '10-11', '11-12', '12-13', '13-14', '14-15']).astype(str)
QS, BASE, PRE, POST6 = E.QS, E.BASE, E.PRE, E.POST6
Q18 = [q for q in QS if q[:4] == '2018']; Q19 = [q for q in QS if q[:4] == '2019']
TIDX = {q: i - QS.index(BASE) for i, q in enumerate(QS)}          # 2018Q1=-7 … 2019Q4=0, 2020Q1=1
TCOLS = [f'T_{q}' for q in QS if q != BASE]
N_PERM = 200
rng = np.random.default_rng(20261223)


# ---------------- 표본 ----------------
def keep_both(x):
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]


def b2_sample(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    return keep_both(x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)])


def ladder_groups(df):
    b2 = b2_sample(df); n_units = set(b2[b2.treat == 0].kbunit)
    U = df.drop_duplicates('kbunit')
    hi = U[U.kb1911 > 15]; hi_dong = set(hi.gu + '|' + hi.dong); hi_gu = set(hi.gu)
    x = df[(df.kb1911 > 9) & (df.kb1911 <= 15)].copy()
    n = x[x.quarter <= BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    in_hi_dong = (x.gu + '|' + x.dong).isin(hi_dong)
    x['grp'] = np.where(x.kbunit.isin(n_units), 'N',
                np.where(in_hi_dong, 'Nprime', np.where(x.gu.isin(hi_gu), 'F1', 'F2')))
    x['cell'] = x.acls2 + '|' + x.pband
    return x, b2


def pair(x, near, far):
    y = x[x.grp.isin([near, far])].copy(); y['treat'] = (y.grp == near).astype(int)
    return keep_both(y)


# ---------------- 빠른 고정효과 제거 (가중) ----------------
def codes(*cols):
    return [pd.factorize(c)[0] for c in cols]


def wdemean(M, groups, w, tol=1e-10, iters=1000):
    M = M.copy(); sws = [np.bincount(g, weights=w) for g in groups]
    for _ in range(iters):
        old = M.copy()
        for g, sw in zip(groups, sws):
            for j in range(M.shape[1]):
                M[:, j] -= (np.bincount(g, weights=w * M[:, j]) / sw)[g]
        if np.abs(M - old).max() < tol:
            break
    return M


# ---------------- 가격 ----------------
def price_design(x):
    X = np.column_stack([((x.quarter == q) & (x.treat == 1)).values.astype(float) for q in QS if q != BASE] +
                        [(x.fb == f).values.astype(float) for f in ['f1', 'f2', 'f3', 'f45']])
    names = TCOLS + ['f1', 'f2', 'f3', 'f45']
    return X, names


def price_coef_fast(x):
    X, names = price_design(x)
    g = codes(x.kbunit.values, (x.cell + '|' + x.quarter).values)
    M = wdemean(np.column_stack([x.log_price_per_m2.values, X]), g, np.ones(len(x)))
    yd, Xd = M[:, 0], M[:, 1:]; keep = Xd.std(axis=0) > 1e-9
    b = np.linalg.lstsq(Xd[:, keep], yd, rcond=None)[0]
    return pd.Series(b, np.array(names)[keep])


# ---------------- 거래량 (포아송, 고정효과는 가중 제거) ----------------
def vol_panel(x):
    u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'treat', 'kb_complex']]
    n = (x.groupby(['kbunit', 'quarter']).size().unstack(fill_value=0).reindex(columns=QS, fill_value=0)
         .stack().rename('n').reset_index())
    n = n.join(u, on='kbunit'); n['cq'] = n.cell + '|' + n.quarter
    n = n[n.groupby('cq').n.transform('sum') > 0]; n = n[n.groupby('kbunit').n.transform('sum') > 0].reset_index(drop=True)
    return n


def ppml(n, se=True):
    X = np.column_stack([((n.quarter == q) & (n.treat == 1)).values.astype(float) for q in QS if q != BASE])
    y = n.n.values.astype(float); g = codes(n.kbunit.values, n.cq.values)
    mu = y + 0.5; eta = np.log(mu); beta = np.zeros(X.shape[1])
    for it in range(200):
        z = eta + (y - mu) / mu
        M = wdemean(np.column_stack([z, X]), g, mu, tol=1e-9)
        zt, Xt = M[:, 0], M[:, 1:]; keep = (Xt ** 2 * mu[:, None]).sum(0) > 1e-9
        sw = np.sqrt(mu); bk = np.linalg.lstsq(Xt[:, keep] * sw[:, None], zt * sw, rcond=None)[0]
        bn = np.zeros(X.shape[1]); bn[keep] = bk
        eta = z - (zt - Xt @ bn); mu = np.exp(np.clip(eta, -30, 30))
        if it > 2 and np.abs(bn - beta).max() < 1e-8:
            beta = bn; break
        beta = bn
    b = pd.Series(beta[keep], np.array(TCOLS)[keep])
    if not se:
        return b, None
    Xk = Xt[:, keep]; bread = np.linalg.pinv(Xk.T @ (Xk * mu[:, None]))
    cl = pd.factorize(n.kb_complex.values)[0]; G = cl.max() + 1
    S = np.zeros((G, Xk.shape[1]))
    np.add.at(S, cl, Xk * (y - mu)[:, None])
    V = bread @ (S.T @ S) @ bread * G / (G - 1)
    return b, pd.DataFrame(V, b.index, b.index)


# ---------------- 공통: 선형결합, 나란함 ----------------
def wvec(post, base):
    w = {}
    for q in post: w[f'T_{q}'] = w.get(f'T_{q}', 0) + 1 / len(post)
    for q in base: w[f'T_{q}'] = w.get(f'T_{q}', 0) - 1 / len(base)
    w.pop(f'T_{BASE}', None); return w


def slope_w():
    t = np.array([TIDX[q] for q in PRE] + [0.0]); w = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    return {f'T_{q}': w[i] for i, q in enumerate(PRE)}


def trend_adj(post, base):
    w = wvec(post, base); sw = slope_w()
    shift = np.mean([TIDX[q] for q in post]) - (np.mean([TIDX[q] for q in base]) if base else 0.0)
    for k, v in sw.items(): w[k] = w.get(k, 0) - shift * v
    return w


def lin(b, V, w):
    w = pd.Series(w).reindex(b.index).fillna(0).values
    return float(w @ b.values), float(np.sqrt(w @ V.values @ w))


def wald(b, V):
    nm = [f'T_{q}' for q in PRE if f'T_{q}' in b.index]
    bb = b[nm].values; st = float(bb @ np.linalg.pinv(V.loc[nm, nm].values) @ bb)
    from scipy import stats
    return float(1 - stats.chi2.cdf(st, len(nm)))


def rms(b, scale=100):
    return float(np.sqrt(np.mean([(b.get(f'T_{q}', np.nan) * scale) ** 2 for q in PRE])))


def shuffle(x):
    lab = x.drop_duplicates('kbunit')[['kbunit', 'cell', 'treat']].copy()
    lab['treat'] = lab.groupby('cell').treat.transform(lambda s: rng.permutation(s.values))
    y = x.drop(columns='treat').merge(lab[['kbunit', 'treat']], on='kbunit'); y.index = x.index
    return y


def parallel(b, V, perm_rms, scale=100):
    r = rms(b, scale); band = float(np.quantile(perm_rms, 0.95)); p = wald(b, V)
    s, ss = lin(b, V, slope_w()); s, ss = s * scale, ss * scale
    fails = [r > band, p < 0.05, not (s - 1.96 * ss <= 0 <= s + 1.96 * ss)]
    verdict = ['나란함', '약하게 나란함', '안 나란함', '안 나란함'][sum(fails)]
    return {'흔들림': round(r, 2), '우연 95%': round(band, 2), 'p(전부 0)': round(p, 3),
            '기울기(분기당)': f'{s:+.2f} ({s - 1.96 * ss:+.2f} ~ {s + 1.96 * ss:+.2f})', '걸린 수': sum(fails), '나란함 판정': verdict}


def fmt(m, s, f=lambda v: v):
    return f'{f(m):+.2f} ({f(m - 1.96 * s):+.2f} ~ {f(m + 1.96 * s):+.2f})'


def price_verdict(m, s):
    lo, hi = m - 1.96 * s, m + 1.96 * s
    if lo > 0: return '옆으로 옮겨 갔다'
    if hi < 0: return '옆 집이 오히려 덜 올랐다'
    if abs(m) < 0.5: return '옆으로 옮겨 간 흔적 없음'
    return '흐림'


def vol_verdict(r19, r18):
    (m1, s1), (m2, s2) = r19, r18
    if m1 - 1.96 * s1 > 0 and m2 - 1.96 * s2 > 0: return '거래가 옆으로 옮겨 왔다'
    if m1 + 1.96 * s1 < 0 and m2 + 1.96 * s2 < 0: return '옆 거래가 더 줄었다'
    return '기준에 따라 달라 말할 수 없다'


# ---------------- 확인 모드 ----------------
def check():
    b2 = b2_sample(P)
    b_old, V_old = E.event_study(b2, b2.cell); b_new = price_coef_fast(b2)
    d = (b_old - b_new.reindex(b_old.index)).abs().max()
    m, s = lin(b_old, V_old, wvec(POST6, []))
    out = [f'가격: 예전 계산과 빠른 계산의 최대 차이 {d:.2e}, B2 6개월 {100 * m:.2f}']
    bv, Vv = ppml(vol_panel(b2))
    m, s = lin(bv, Vv, wvec(POST6, Q19))
    pc = lambda v: (np.exp(v) - 1) * 100
    out.append(f'거래량: B2 6개월 2019 기준 {fmt(m, s, pc)} (의심3 결과 -35.5 (-45.3 ~ -24.0))')
    return out


# ---------------- 본 실행 ----------------
def run():
    x, b2 = ladder_groups(P)
    lines, rows_p, rows_v, quarters = [], {}, {}, {}
    cnt = x.drop_duplicates('kbunit').grp.value_counts().to_dict()
    lines.append(f'무리별 집 수(칸 맞추기 전): {cnt}')
    pc = lambda v: (np.exp(v) - 1) * 100
    for near, far in [('N', 'F1'), ('N', 'F2'), ('F1', 'F2')]:
        nm = f'{near} − {far}'; y = pair(x, near, far)
        info = {'칸': y.cell.nunique(), f'{near} 집': y[y.treat == 1].kbunit.nunique(), f'{far} 집': y[y.treat == 0].kbunit.nunique(), '거래': len(y)}
        info = {'칸': info['칸'], '가까운 무리 집': info[f'{near} 집'], '먼 무리 집': info[f'{far} 집'], '거래': info['거래']}
        # 가격
        b, V = E.event_study(y, y.cell)
        perm = [rms(price_coef_fast(shuffle(y))) for _ in range(N_PERM)]
        par = parallel(b, V, perm)
        m, s = lin(b, V, wvec(POST6, [])); m, s = 100 * m, 100 * s
        ma, sa = lin(b, V, trend_adj(POST6, [])); ma, sa = 100 * ma, 100 * sa
        mh, sh = lin(b, V, wvec(['2020Q3', '2020Q4'], [])); mh, sh = 100 * mh, 100 * sh
        rows_p[nm] = {**info, **par, '6개월': fmt(m, s), '6개월(추세 보정)': fmt(ma, sa), '하반기(참고)': fmt(mh, sh),
                      '판정(6개월)': price_verdict(m, s), '판정(추세 보정)': price_verdict(ma, sa)}
        quarters[nm + ' 가격'] = (b.reindex(TCOLS) * 100).round(2)
        # 거래량
        n = vol_panel(y); bv, Vv = ppml(n)
        permv = [rms(ppml(vol_panel(shuffle(y)), se=False)[0]) for _ in range(N_PERM)]
        parv = parallel(bv, Vv, permv)
        r19 = lin(bv, Vv, wvec(POST6, Q19)); r18 = lin(bv, Vv, wvec(POST6, Q18))
        a19 = lin(bv, Vv, trend_adj(POST6, Q19)); a18 = lin(bv, Vv, trend_adj(POST6, Q18))
        rows_v[nm] = {**parv, '6개월, 2019 기준': fmt(*r19, pc), '6개월, 2018 기준': fmt(*r18, pc),
                      '추세 보정, 2019 기준': fmt(*a19, pc), '추세 보정, 2018 기준': fmt(*a18, pc),
                      '판정': vol_verdict(r19, r18), '판정(추세 보정)': vol_verdict(a19, a18)}
        quarters[nm + ' 거래량(%)'] = pc(bv.reindex(TCOLS)).round(1)
        print(nm, 'done', flush=True)
    Pt, Vt, Qt = pd.DataFrame(rows_p).T, pd.DataFrame(rows_v).T, pd.DataFrame(quarters)
    Qt.index = [c[2:] for c in Qt.index]
    Qt.to_csv('kb/의심12_분기별.csv', encoding='utf-8-sig')
    md = ['# 의심 12 결과: 거리 사다리 (기준: 의심12_거리사다리_사전기록.md, 코드: doubt12_ladder.py)', '',
          *lines, '', '나란함: 흔들림·우연 95%는 대책 전 7개 분기 격차(가격 %p, 거래량은 로그×100). 우연 95%는 칸 안 이름표 섞기 200번.', '',
          '## 가격 격차(%p, 가까운 무리 − 먼 무리)', '', Pt.T.to_markdown(), '',
          '## 거래량 격차(%, 가까운 무리 − 먼 무리)', '', Vt.T.to_markdown(), '',
          '## 분기별 계수 (기준 2019Q4)', '', Qt.to_markdown(), '']
    open('kb/의심12_결과.md', 'w', encoding='utf-8').write('\n'.join(md))
    print('saved', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        open('kb/의심12_check.txt', 'w', encoding='utf-8').write('\n'.join(check()))
    else:
        run()
