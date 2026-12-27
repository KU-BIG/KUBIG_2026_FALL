"""대조군 설계 비교 실험: A(같은 단지 다른 평형), B(같은 동·평형 다른 단지), C1(다른 동네 비슷한 가격대),
C2(다른 동네 같은 평형·연식), D(대책 전 KB 추세가 가장 비슷한 짝).
분류 = KB 2019.11 매매 시세. 실험군 15~20억(초과), 대조군 9~15억(C1은 12~15억).
결과 변수 = 실거래 ㎡당 로그 가격. 단위 고정효과 + (칸 × 분기) 고정효과 + 층. 기준 분기 2019Q4.
사전 등록 원칙: 대책 전 진단은 results_pre.md, 대책 후 효과는 results_post_SEALED.md에 따로 저장."""
import numpy as np, pandas as pd
from scipy import stats

P = pd.read_csv('kb/panel.csv', dtype={'sgg_code': str, 'jibun': str})
P = P.dropna(subset=['kb1911'])
P['age19'] = 2019 - P.build_year
P['acls'] = pd.cut(P.kb_area_m2, [0, 62, 90, 135, 1000], labels=['소형', '중형', '중대형', '대형']).astype(str)
P['agecls'] = pd.cut(P.age19, [-100, 10, 20, 30, 300], labels=['0-10년', '11-20년', '21-30년', '31년+']).astype(str)
P['fb'] = pd.cut(P.floor, [-10, 1, 2, 3, 5, 1000], labels=['f1', 'f2', 'f3', 'f45', 'f6']).astype(str)
P['gn3'] = P.gu.isin(['강남구', '서초구', '송파구'])
QS = sorted(P.quarter.unique()); BASE = '2019Q4'
PRE = [q for q in QS if q < BASE]; PRE18 = [q for q in PRE if q.startswith('2018')]; PRE19 = [q for q in PRE if q.startswith('2019')]
POST = [q for q in QS if q > BASE]; POST6 = ['2020Q1', '2020Q2']


def demean(A, groups, iters=200, tol=1e-10):
    A = A.copy()
    for _ in range(iters):
        old = A.copy()
        for g in groups:
            A = A - A.groupby(g).transform('mean')
        if np.abs((A - old).values).max() < tol:
            break
    return A


def event_study(x, cell):
    x = x.copy()
    X = pd.DataFrame(index=x.index)
    for q in QS:
        if q != BASE:
            X[f'T_{q}'] = ((x.quarter == q) & (x.treat == 1)).astype(float)
    for f in ['f1', 'f2', 'f3', 'f45']:
        X[f] = (x.fb == f).astype(float)
    y = x.log_price_per_m2.to_frame('y')
    groups = [x.kbunit.values, (cell.astype(str) + '|' + x.quarter).values]
    D = demean(pd.concat([y, X], axis=1), groups)
    Xd = D.drop(columns='y'); keep = Xd.columns[Xd.std() > 1e-9]; Xd = Xd[keep].values; yd = D.y.values
    b, *_ = np.linalg.lstsq(Xd, yd, rcond=None)
    e = yd - Xd @ b
    XtXi = np.linalg.pinv(Xd.T @ Xd)
    cl = x.kb_complex.values; G = len(np.unique(cl)); N, K = Xd.shape
    meat = np.zeros((K, K))
    for g in np.unique(cl):
        m = cl == g; s = Xd[m].T @ e[m]; meat += np.outer(s, s)
    V = XtXi @ meat @ XtXi * (G / max(G - 1, 1)) * ((N - 1) / max(N - K, 1))
    return pd.Series(b, keep), pd.DataFrame(V, keep, keep)


def wald(b, V, qs):
    names = [f'T_{q}' for q in qs if f'T_{q}' in b.index]
    if not names:
        return np.nan
    bb = b[names].values; VV = V.loc[names, names].values
    stat = float(bb @ np.linalg.pinv(VV) @ bb)
    return float(1 - stats.chi2.cdf(stat, len(names)))


def lincomb(b, V, qs):
    names = [f'T_{q}' for q in qs if f'T_{q}' in b.index]
    w = np.ones(len(names)) / len(names)
    return float(w @ b[names].values), float(np.sqrt(w @ V.loc[names, names].values @ w))


def sample(design, df):
    tr = df.kb1911.between(15, 20, inclusive='right') & (df.kb1911 > 15)
    lo = 12 if design == 'C1' else 9
    ct = (df.kb1911 > lo) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    cell = {'A': x.kb_complex.astype(str), 'B': x.gu + x.dong + x.acls, 'C1': pd.Series('all', index=x.index),
            'C2': x.acls + x.agecls}[design]
    x['cell'] = cell
    both = x.groupby('cell').treat.agg(lambda s: s.nunique() == 2)
    x = x[x.cell.map(both)]
    x = x[x.groupby('kbunit').kbunit.transform('size') > 1]
    return x


def run_design(design, df):
    x = sample(design, df)
    out = {'설계': design, '칸': x.cell.nunique(), '실험군 단위': x[x.treat == 1].kbunit.nunique(),
           '대조군 단위': x[x.treat == 0].kbunit.nunique(), '거래': len(x)}
    if out['실험군 단위'] < 3 or out['대조군 단위'] < 3:
        return out, None, None
    b, V = event_study(x, x.cell)
    pre = pd.DataFrame({'coef': [b.get(f'T_{q}', np.nan) * 100 for q in PRE],
                        'se': [np.sqrt(V.loc[f'T_{q}', f'T_{q}']) * 100 if f'T_{q}' in b else np.nan for q in PRE]}, index=PRE)
    out.update({'대책 전 평균 차(%p)': round(pre.coef.mean(), 2), '대책 전 차 RMS(%p)': round(np.sqrt((pre.coef ** 2).mean()), 2),
                'p(대책 전 전부 0)': round(wald(b, V, PRE), 3), 'p(2018 구간)': round(wald(b, V, PRE18), 3), 'p(2019 구간)': round(wald(b, V, PRE19), 3)})
    post = pd.DataFrame({'coef': [b.get(f'T_{q}', np.nan) * 100 for q in POST],
                         'se': [np.sqrt(V.loc[f'T_{q}', f'T_{q}']) * 100 if f'T_{q}' in b else np.nan for q in POST]}, index=POST)
    m6, s6 = lincomb(b, V, POST6)
    post.loc['6개월 평균'] = [m6 * 100, s6 * 100]
    return out, pre.round(2), post.round(2)


# ---------------- D: 대책 전 KB 추세가 가장 비슷한 짝 ----------------
S = pd.read_csv('kb/series.csv')
W = S.pivot_table(index='kbunit', columns='ym', values='sale')
units = P.drop_duplicates('kbunit').set_index('kbunit')
kb1911 = units.kb1911


def months(a, b):
    return [m for m in W.columns if a <= m <= b]


def match_pairs(fake, match_win, val_win, eff_end, k=1, rng=None):
    """fake = 기준월(대책 직전). 실험군/대조군은 2019.11 KB 시세로 분류(가짜 시점에도 동일 분류 사용)."""
    mw, vw = months(*match_win), months(*val_win)
    need = mw + vw + [fake, eff_end]
    L = np.log(W[need].dropna())
    T = [u for u in L.index if u in kb1911.index and 15 < kb1911[u] <= 20]
    C = [u for u in L.index if u in kb1911.index and 9 < kb1911[u] <= 15]
    if len(T) < 3 or len(C) < 3:
        return pd.DataFrame()
    Xm = L[mw]; Xm = Xm.sub(Xm.mean(axis=1), axis=0)            # 수준 제거한 추세 모양
    dist = ((Xm.loc[T].values[:, None, :] - Xm.loc[C].values[None, :, :]) ** 2).sum(axis=2)
    rows = []
    for i, t in enumerate(T):
        order = np.argsort(dist[i])[:k]; cs = [C[j] for j in order]
        rnd = [C[j] for j in (rng.choice(len(C), size=k, replace=False) if rng is not None else order)]
        def val_rms(cc):
            gt = L.loc[t, vw] - L.loc[t, mw[-1]]; gc = (L.loc[cc, vw].sub(L.loc[cc, mw[-1]], axis=0)).mean()
            return float(np.sqrt(((gt - gc) ** 2).mean()) * 100)
        eff = ((L.loc[t, eff_end] - L.loc[t, fake]) - (L.loc[cs, eff_end] - L.loc[cs, fake]).mean()) * 100
        rows.append({'treated': t, 'controls': '|'.join(cs), 'match_sse': float(dist[i][order].mean()),
                     'val_rms': val_rms(cs), 'val_rms_random': val_rms(rnd), 'effect_kb': eff})
    return pd.DataFrame(rows)


def d_realtrade(pairs):
    rows = []
    for pid, r in pairs.iterrows():
        for u, tr in [(r.treated, 1)] + [(c, 0) for c in r.controls.split('|')]:
            z = P[P.kbunit == u].copy(); z['treat'] = tr; z['cell'] = f'p{pid}'; z['kbunit'] = f'{u}#p{pid}'; rows.append(z)
    x = pd.concat(rows); x = x[x.groupby('kbunit').kbunit.transform('size') > 1]
    both = x.groupby('cell').treat.agg(lambda s: s.nunique() == 2); x = x[x.cell.map(both)]
    if x.cell.nunique() < 3:
        return None, None
    b, V = event_study(x, x.cell)
    pre = pd.DataFrame({'coef': [b.get(f'T_{q}', np.nan) * 100 for q in PRE]}, index=PRE)
    post = pd.DataFrame({'coef': [b.get(f'T_{q}', np.nan) * 100 for q in POST],
                         'se': [np.sqrt(V.loc[f'T_{q}', f'T_{q}']) * 100 if f'T_{q}' in b else np.nan for q in POST]}, index=POST)
    m6, s6 = lincomb(b, V, POST6); post.loc['6개월 평균'] = [m6 * 100, s6 * 100]
    return {'짝(칸)': x.cell.nunique(), 'p(대책 전 전부 0)': round(wald(b, V, PRE), 3), '대책 전 평균 차(%p)': round(pre.coef.mean(), 2),
            '대책 전 차 RMS(%p)': round(np.sqrt((pre.coef ** 2).mean()), 2)}, post.round(2)


def desc(s):
    return {'n': len(s), '중앙값': round(s.median(), 2), '평균': round(s.mean(), 2), '25%': round(s.quantile(.25), 2),
            '75%': round(s.quantile(.75), 2), '0보다 작은 비율': round((s < 0).mean(), 2)}


if __name__ == '__main__':
    pre_md, post_md = ['# 대조군 설계 비교: 대책 전 진단', '', f'기준 분기 {BASE}, 값은 실험군 − 대조군 차이(%p). 대책 후 효과는 별도 파일에 봉인.', ''], \
                      ['# 대조군 설계 비교: 대책 후 효과 (봉인 파일)', '', '대책 전 진단으로 설계를 고른 뒤에 열어 볼 것.', '']
    summ, pres = [], {}
    for d in ['A', 'B', 'C1', 'C2']:
        out, pre, post = run_design(d, P)
        summ.append(out)
        if pre is not None:
            pres[d] = pre.coef
            post_md += [f'## {d}', '', post.to_markdown(), '']
        for reg, sub in [('강남3구', P[P.gn3]), ('그 외', P[~P.gn3])]:
            o2, p2, _ = run_design(d, sub)
            summ.append({**o2, '설계': f'{d} ({reg})'})
    pre_md += ['## 설계별 요약', '', pd.DataFrame(summ).to_markdown(index=False), '',
               '## 분기별 대책 전 차이(%p)', '', pd.DataFrame(pres).to_markdown(), '']

    rng = np.random.default_rng(0)
    real1 = match_pairs(201911, (201801, 201906), (201907, 201910), 202005, k=1, rng=rng)
    real5 = match_pairs(201911, (201801, 201906), (201907, 201910), 202005, k=5, rng=rng)
    fake1 = match_pairs(201905, (201801, 201812), (201901, 201904), 201911, k=1, rng=rng)
    fake5 = match_pairs(201905, (201801, 201812), (201901, 201904), 201911, k=5, rng=rng)
    pre_md += ['## D. 추세 짝짓기', '',
               '짝 찾기 = 2018.01~2019.06 KB 월별 시세 추세 모양(제곱합 최소), 검증 = 2019.07~10.', '',
               '### 검증 구간에서도 나란했나 (짝 vs 무작위 대조군, 차이의 RMS %p, 작을수록 나란함)', '',
               pd.DataFrame({k: {'짝 중앙값': round(v.val_rms.median(), 2), '무작위 중앙값': round(v.val_rms_random.median(), 2), '실험군 수': len(v)}
                             for k, v in {'1개 짝': real1, '5개 짝': real5}.items() if len(v)}).to_markdown(), '',
               '### 가짜 시점(2019.05) 효과: 0 근처여야 절차를 믿을 수 있음 (KB 시세 기준, %p)', '',
               pd.DataFrame({k: desc(v.effect_kb) for k, v in {'1개 짝': fake1, '5개 짝': fake5}.items() if len(v)}).to_markdown(), '']
    post_md += ['## D. 추세 짝짓기 효과 (2019.11 → 2020.05, KB 시세 기준, %p)', '',
                pd.DataFrame({k: desc(v.effect_kb) for k, v in {'1개 짝': real1, '5개 짝': real5}.items() if len(v)}).to_markdown(), '']
    if len(real1):
        info, post = d_realtrade(real1)
        if info:
            pre_md += ['### D 짝을 실거래로 본 대책 전 진단', '', pd.DataFrame([info]).to_markdown(index=False), '']
            post_md += ['## D 짝의 실거래 효과', '', post.to_markdown(), '']
        real1.to_csv('kb/d_pairs.csv', index=False, encoding='utf-8-sig')
    open('kb/results_pre.md', 'w', encoding='utf-8').write('\n'.join(pre_md))
    open('kb/results_post_SEALED.md', 'w', encoding='utf-8').write('\n'.join(post_md))
    print('\n'.join(pre_md))
