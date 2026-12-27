"""대책 전 나란함 지도: (A) B2 같은 동·평형 칸 안의 대책 전 흐름, (B) 칸을 얼마나 잘게 맞추느냐에 따른 흔들림,
(C) 구별·동별 흔들림. 대책 뒤 숫자는 보지 않는다(대책 전 7개 분기만).  python pretrend_map.py [check]"""
import sys, io, contextlib, time
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import doubt12_ladder as D
E = D.E; P = D.P; QS, BASE, PRE = D.QS, D.BASE, D.PRE
N_PERM = 200
D.rng = np.random.default_rng(20261224)


# ---------------- 빠른 가격 추정 + 군집 표준오차 (E.event_study와 같은 식) ----------------
def price_fit(x):
    X, names = D.price_design(x)
    g = D.codes(x.kbunit.values, (x.cell + '|' + x.quarter).values)
    M = D.wdemean(np.column_stack([x.log_price_per_m2.values, X]), g, np.ones(len(x)))
    yd, Xd = M[:, 0], M[:, 1:]; keep = Xd.std(axis=0) > 1e-9; Xd = Xd[:, keep]; nm = np.array(names)[keep]
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]; e = yd - Xd @ b
    XtXi = np.linalg.pinv(Xd.T @ Xd); cl = pd.factorize(x.kb_complex.values)[0]; G = cl.max() + 1
    S = np.zeros((G, Xd.shape[1])); np.add.at(S, cl, Xd * e[:, None])
    N, K = Xd.shape
    V = XtXi @ (S.T @ S) @ XtXi * (G / max(G - 1, 1)) * ((N - 1) / max(N - K, 1))
    return pd.Series(b, nm), pd.DataFrame(V, nm, nm)


def population(df):
    """KB 2019.11 시세 9~20억, 2019Q4까지 거래 5건 이상. 실험 = 15억 초과."""
    x = df[(df.kb1911 > 9) & (df.kb1911 <= 20)].copy(); x['treat'] = (x.kb1911 > 15).astype(int)
    n = x[x.quarter <= BASE].groupby('kbunit').size()
    return x[x.kbunit.map(n).fillna(0) >= 5]


LEVELS = [('서울 전체 한 칸', lambda x: pd.Series('서울', index=x.index)),
          ('평형만', lambda x: x.acls2),
          ('구', lambda x: x.gu),
          ('구×평형', lambda x: x.gu + x.acls2),
          ('구×동', lambda x: x.gu + x.dong),
          ('구×동×평형', lambda x: x.gu + x.dong + x.acls2)]


def info(x):
    return {'칸': x.cell.nunique(), '실험 집': x[x.treat == 1].kbunit.nunique(), '대조 집': x[x.treat == 0].kbunit.nunique(),
            '단지': x.kb_complex.nunique(), '거래': len(x)}


def price_par(x, nperm=N_PERM):
    b, V = price_fit(x)
    perm = [D.price_coef_fast(D.shuffle(x)) * 100 for _ in range(nperm)]
    pr = np.array([D.rms(p, 1) for p in perm])
    par = D.parallel(b, V, pr)
    r = par['흔들림']; par['우연보다 큰 비율'] = round(float((pr >= r).mean()), 3)
    par['흔들림/우연95'] = round(r / par['우연 95%'], 2)
    qb = pd.DataFrame([p.reindex([f'T_{q}' for q in PRE]) for p in perm])
    return b, V, par, qb


def vol_par(x, nperm=N_PERM):
    bv, Vv = D.ppml(D.vol_panel(x))
    pr = np.array([D.rms(D.ppml(D.vol_panel(D.shuffle(x)), se=False)[0]) for _ in range(nperm)])
    par = D.parallel(bv, Vv, pr)
    par['우연보다 큰 비율'] = round(float((pr >= par['흔들림']).mean()), 3)
    par['흔들림/우연95'] = round(par['흔들림'] / par['우연 95%'], 2)
    return bv, Vv, par


def group_trend(x):
    """실험·대조 각각: 집 고정효과 + 분기 고정효과 + 층. 2019Q4 대비 ㎡당 가격 변화(%)."""
    out = {}
    for t, nm in [(1, '실험(15~20억)'), (0, '대조(9~15억)')]:
        z = x[x.treat == t]
        X = np.column_stack([(z.quarter == q).values.astype(float) for q in QS if q != BASE] +
                            [(z.fb == f).values.astype(float) for f in ['f1', 'f2', 'f3', 'f45']])
        g = D.codes(z.kbunit.values)
        M = D.wdemean(np.column_stack([z.log_price_per_m2.values, X]), g, np.ones(len(z)))
        b = np.linalg.lstsq(M[:, 1:], M[:, 0], rcond=None)[0]
        out[nm] = pd.Series(b[:len(QS) - 1] * 100, [q for q in QS if q != BASE])
    return pd.DataFrame(out).reindex(PRE + [BASE]).fillna(0.0)


def check():
    b2 = D.b2_sample(P)
    b0, V0 = E.event_study(b2, b2.cell); b1, V1 = price_fit(b2)
    db = (b0 - b1.reindex(b0.index)).abs().max(); dv = (V0 - V1.reindex(index=V0.index, columns=V0.columns)).abs().values.max()
    return [f'계수 최대 차이 {db:.2e}, 분산 최대 차이 {dv:.2e}', f'B2 대책 전 {(b1.reindex([f"T_{q}" for q in PRE]) * 100).round(2).tolist()}']


def row(name, x, par, vpar=None):
    r = {'수준': name, **info(x), **{f'가격 {k}': v for k, v in par.items()}}
    if vpar is not None:
        r.update({f'거래량 {k}': v for k, v in vpar.items()})
    return r


def subset(kind, name):
    b2 = D.b2_sample(P)
    if kind == 'A':
        return b2
    if kind == 'B':
        if name == 'B2':
            return b2
        x = population(P); x['cell'] = dict(LEVELS)[name](x).astype(str); return D.keep_both(x)
    if kind == 'C1':
        if name.startswith('그 외'):
            gc = b2.groupby('gu').cell.nunique(); return b2[b2.gu.isin(gc[gc < 4].index)]
        return b2[b2.gu == name]
    return b2[(b2.gu + ' ' + b2.dong) == name]


def job(args):
    i, kind, name = args
    D.rng = np.random.default_rng(20261224 + i); t = time.time()
    x = subset(kind, name)
    b, V, par, qb = price_par(x)
    if kind == 'C2':
        return i, kind, name, row(name, x, par), None, time.time() - t
    bv, Vv, vpar = vol_par(x)
    extra = None
    if kind == 'A':
        se = np.sqrt(np.diag(V.loc[[f'T_{q}' for q in PRE], [f'T_{q}' for q in PRE]])) * 100
        A = group_trend(x)
        A['격차(회귀, %p)'] = [b.get(f'T_{q}', 0) * 100 for q in PRE] + [0.0]
        A['격차 95% 하한'] = list(A['격차(회귀, %p)'][:-1] - 1.96 * se) + [0.0]
        A['격차 95% 상한'] = list(A['격차(회귀, %p)'][:-1] + 1.96 * se) + [0.0]
        A['우연 2.5%'] = list(qb.quantile(.025)) + [0.0]; A['우연 97.5%'] = list(qb.quantile(.975)) + [0.0]
        sev = np.sqrt(np.diag(Vv.loc[[f'T_{q}' for q in PRE], [f'T_{q}' for q in PRE]])) * 100
        A['거래량 격차(로그×100)'] = [bv.get(f'T_{q}', 0) * 100 for q in PRE] + [0.0]
        A['거래량 95% 하한'] = list(A['거래량 격차(로그×100)'][:-1] - 1.96 * sev) + [0.0]
        A['거래량 95% 상한'] = list(A['거래량 격차(로그×100)'][:-1] + 1.96 * sev) + [0.0]
        extra = A
    return i, kind, name, row(name, x, par, vpar), extra, time.time() - t


def run():
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed
    b2 = D.b2_sample(P)
    gc = b2.groupby('gu').cell.nunique().sort_values(ascending=False)
    dn = b2.assign(gd=b2.gu + ' ' + b2.dong).groupby('gd').size().sort_values(ascending=False)
    tasks = [('A', 'B2')] + [('B', n) for n, _ in LEVELS] + [('C1', g) for g in gc[gc >= 4].index] + \
            ([('C1', f'그 외 {int((gc < 4).sum())}개 구')] if (gc < 4).any() else []) + [('C2', d) for d in dn.index[:10]]
    tasks = [(i, k, n) for i, (k, n) in enumerate(tasks)]
    log = open('kb/대책전지도_log.txt', 'w', encoding='utf-8'); t0 = time.time(); res = {}
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(job, t) for t in tasks]
        for f in as_completed(futs):
            i, kind, name, r, extra, dt = f.result(); res[i] = (kind, name, r, extra)
            log.write(f'{kind} {name} {dt:.0f}s (누적 {time.time() - t0:.0f}s)\n'); log.flush()
    A = [v for v in res.values() if v[0] == 'A'][0]
    md = ['# 대책 전 나란함 지도 (코드: pretrend_map.py, 대책 전 7개 분기만, 우연 = 칸 안 이름표 섞기 200번)', '',
          '## A. B2(같은 구·동·평형 칸) 안 대책 전 흐름 (2019Q4 = 0)', '', A[3].round(2).to_markdown(), '',
          pd.DataFrame([A[2]]).set_index('수준').T.to_markdown(), '']
    for kind, title in [('B', '## B. 칸을 얼마나 잘게 맞추나 (9~20억, 2019Q4까지 거래 5건 이상 전체에서 시작; 마지막 줄 B2는 같은 단지 대조 제외)'),
                        ('C1', '## C1. 구별 (B2 칸 그대로, 그 구의 칸만)'), ('C2', '## C2. 거래 많은 동 10곳 (B2 칸, 가격만)')]:
        rows = [res[i][2] for i in sorted(res) if res[i][0] == kind]
        if kind == 'B':
            rows.append({**A[2], '수준': '구×동×평형 + 같은 단지 대조 제외 (=B2)'})
        md += [title, '', pd.DataFrame(rows).set_index('수준').T.to_markdown(), '']
    open('kb/대책전지도_결과.md', 'w', encoding='utf-8').write('\n'.join(md))
    log.write(f'saved {time.time() - t0:.0f}s\n')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'check':
        open('kb/대책전지도_check.txt', 'w', encoding='utf-8').write('\n'.join(check()))
    elif len(sys.argv) > 1 and sys.argv[1] == 'time':
        pop = population(P); x = pop.copy(); x['cell'] = '서울'; x = D.keep_both(x)
        t = time.time(); D.price_coef_fast(D.shuffle(x)); t1 = time.time() - t
        t = time.time(); D.ppml(D.vol_panel(D.shuffle(x)), se=False); t2 = time.time() - t
        open('kb/대책전지도_check.txt', 'w', encoding='utf-8').write(f'{info(x)}\nprice {t1:.2f}s vol {t2:.2f}s')
    else:
        run()
