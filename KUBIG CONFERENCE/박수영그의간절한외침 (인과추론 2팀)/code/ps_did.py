"""성향점수 이중차분(IPW-DiD). 기준: kb/성향점수_사전기록.md"""
import io, contextlib, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    import post_map as PM
M = PM.M; D = M.D; P = M.P; QS, BASE, PRE = D.QS, D.BASE, D.PRE
N_PERM = 200; TRIM = (0.05, 0.95)


def units(x):
    u = x.groupby('kbunit').agg(treat=('treat', 'first'), gu=('gu', 'first'), dong=('dong', 'first'), area=('kb_area_m2', 'first'),
                                by=('build_year', 'first'), kb=('kb1911', 'first'), cx=('kb_complex', 'first'))
    u['floor'] = x[x.quarter <= BASE].groupby('kbunit').floor.mean()
    u['gn3'] = u.gu.isin(['강남구', '서초구', '송파구']).astype(float)
    return u


def design(u, kind):
    z = lambda s: (s - s.mean()) / s.std()
    X = pd.DataFrame({'area': z(u.area), 'area2': z(u.area) ** 2, 'by': z(u.by), 'by2': z(u.by) ** 2, 'floor': z(u.floor.fillna(u.floor.mean()))})
    X = pd.concat([X, pd.get_dummies(u.gu, prefix='gu', drop_first=True).astype(float)], axis=1)
    if kind == 'PS2':
        X = pd.concat([X, pd.get_dummies(u.gu + u.dong, prefix='dong', drop_first=True).astype(float)], axis=1)
    return X.values


def pscore(u, treat, kind):
    X = design(u, kind)
    m = LogisticRegression(C=1e6 if kind == 'PS1' else 1.0, max_iter=5000)
    m.fit(X, treat); return m.predict_proba(X)[:, 1]


def weights(e, treat):
    keep = (e >= TRIM[0]) & (e <= TRIM[1])
    w = np.where(treat == 1, 1.0, e / (1 - e)); w[~keep] = 0
    c = (treat == 0) & keep; w[c] = w[c] / w[c].sum() * ((treat == 1) & keep).sum()
    return w, keep


def wfit(x, w_unit):
    """가중 이벤트 스터디: 집 FE + 분기 FE + 층, 단지 군집."""
    w = x.kbunit.map(w_unit).values; x = x[w > 0]; w = w[w > 0]
    X, names = D.price_design(x)
    g = D.codes(x.kbunit.values, x.quarter.values)
    Mx = D.wdemean(np.column_stack([x.log_price_per_m2.values, X]), g, w)
    yd, Xd = Mx[:, 0], Mx[:, 1:]; keep = (Xd ** 2 * w[:, None]).sum(0) > 1e-9; Xd = Xd[:, keep]; nm = np.array(names)[keep]
    sw = np.sqrt(w); b = np.linalg.lstsq(Xd * sw[:, None], yd * sw, rcond=None)[0]; e = yd - Xd @ b
    bread = np.linalg.pinv(Xd.T @ (Xd * w[:, None])); cl = pd.factorize(x.kb_complex.values)[0]; G = cl.max() + 1
    S = np.zeros((G, Xd.shape[1])); np.add.at(S, cl, Xd * (w * e)[:, None])
    V = bread @ (S.T @ S) @ bread * G / (G - 1)
    return pd.Series(b, nm), pd.DataFrame(V, nm, nm)


def run_once(x, u, treat, kind, se=True):
    e = pscore(u, treat, kind); w, keep = weights(e, treat)
    xx = x.drop(columns='treat').merge(pd.DataFrame({'kbunit': u.index, 'treat': treat}), on='kbunit')
    b, V = wfit(xx, pd.Series(w, u.index))
    return b, (V if se else None), e, w, keep


def balance(u, treat, w):
    rows = {}
    for c, lab in [('area', '전용면적'), ('by', '준공연도'), ('floor', '대책 전 평균 층'), ('gn3', '강남3구 비율'), ('kb', '2019.11 시세(성향점수에 안 넣음)')]:
        v = u[c].fillna(u[c].mean()).values; t, k = treat == 1, treat == 0
        sd = np.sqrt((v[t].var() + v[k].var()) / 2)
        rows[lab] = {'가중 전 차이(표준화)': round((v[t].mean() - v[k].mean()) / sd, 2),
                     '가중 후 차이(표준화)': round((np.average(v[t], weights=w[t]) - np.average(v[k], weights=np.maximum(w[k], 1e-12))) / sd, 2) if w[k].sum() > 0 else np.nan}
    return pd.DataFrame(rows).T


def perm_job(args):
    seed, kind, n = args
    rng = np.random.default_rng(seed); x = M.population(P); u = units(x); out = []
    for _ in range(n):
        t = rng.permutation(u.treat.values)
        b, _, _, _, _ = run_once(x, u, t, kind, se=False); out.append(b)
    return out


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); x = M.population(P); u = units(x); tr = u.treat.values
    md = ['# 성향점수 이중차분 결과 (기준: kb/성향점수_사전기록.md, 코드: ps_did.py, 가격만)', '']
    jobs = [(20261226 + 100 * k + j, kind, N_PERM // 10) for k, kind in enumerate(['PS1', 'PS2']) for j in range(10)]
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(perm_job, jobs))
    perms = {'PS1': sum(res[:10], []), 'PS2': sum(res[10:], [])}
    rows = []
    for kind in ['PS1', 'PS2']:
        b, V, e, w, keep = run_once(x, u, tr, kind)
        pr = np.array([D.rms(p) for p in perms[kind]])
        par = D.parallel(b, V, pr); ps = PM.post_stats(b, perms[kind], V)
        n_t, n_c = int(((tr == 1) & keep).sum()), int(((tr == 0) & keep).sum())
        rows.append({'성향점수': kind, '남은 실험 집': n_t, '남은 대조 집': n_c, '뺀 집(겹침 밖)': int((~keep).sum()),
                     '대조 가중치 최대': round(float(w[tr == 0].max()), 1), '대책 전 흔들림': par['흔들림'], '우연 95%': par['우연 95%'],
                     'p(전부 0)': par['p(전부 0)'], '기울기': par['기울기(분기당)'], '대책 전 판정': par['나란함 판정'],
                     **{k: v for k, v in ps.items() if not k.startswith('_')}, '판정': PM.verdict(par['나란함 판정'], ps)})
        md += [f'## {kind} 균형표', '', balance(u, tr, w).to_markdown(), '',
               f'## {kind} 분기별 계수 (%p, 2019Q4 = 0)', '', (b.reindex([f"T_{q}" for q in QS if q != BASE]) * 100).round(2).rename(lambda s: s[2:]).to_frame('계수').T.to_markdown(), '']
    md += ['## 요약 (비교: B2 대책 전 1.06 / 우연 1.28 / 나란함, 6개월 −3.50)', '', pd.DataFrame(rows).set_index('성향점수').T.to_markdown(), '']
    open('kb/성향점수_결과.md', 'w', encoding='utf-8').write('\n'.join(md))
    open('kb/대책전지도_log.txt', 'a', encoding='utf-8').write(f'ps saved {time.time() - t0:.0f}s\n')
