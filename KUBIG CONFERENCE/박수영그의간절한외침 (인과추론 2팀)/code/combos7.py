"""조건 일곱 조합의 대책 전 나란함. 기준: kb/대본5차_보강_사전기록.md 1"""
import time, numpy as np, pandas as pd, pretrend_map as M
D = M.D; N = 200
def base():
    x = M.population(M.P); by = x.groupby('kbunit').build_year.min()
    x['era'] = pd.cut(x.kbunit.map(by), [0, 1989, 1999, 2009, 3000], labels=['~1989', '1990s', '2000s', '2010~']).astype(str); x['town'] = x.gu + x.dong; return x
C = {'서울 전체': [], '평형': ['acls2'], '연식': ['era'], '동네': ['town'], '평형+연식': ['acls2', 'era'], '동네+연식': ['town', 'era'], '동네+평형': ['town', 'acls2'], '동네+평형+연식': ['town', 'acls2', 'era']}
def cells(x, k):
    x = x.copy(); x['cell'] = x[C[k]].agg('|'.join, axis=1) if C[k] else '서울'; return D.keep_both(x)
OLD = {'서울 전체': 1.02, '평형': 1.06, '동네': 0.96, '동네+평형': 1.32}          # 이미 200번 섞은 값: kb/대책전지도_결과.md B
class Fast:
    """price_coef_fast와 같은 회귀. 집×분기로 묶고, 고정효과를 한 번만 풀어 둔 뒤 실험 이름표만 바꿔 끼운다."""
    def __init__(s, x):
        from scipy.linalg import qr
        x = x.reset_index(drop=True); s.iq, _ = pd.factorize(x.kbunit + '#' + x.quarter); f = x.groupby(s.iq).first(); s.n = np.bincount(s.iq).astype(float)
        s.u, _ = pd.factorize(f.kbunit); s.q = f.quarter.values; s.cell = f.cell.values; c, _ = pd.factorize(f.cell + '#' + f.quarter); s.su = np.bincount(s.u, s.n); s.r = np.sqrt(s.n)
        G = np.zeros((len(f), c.max() + 1)); G[np.arange(len(f)), c] = 1; Qm, R, _ = qr(s.un(G) * s.r[:, None], mode='economic', pivoting=True); d = np.abs(np.diag(R)); s.Q = Qm[:, d > d[0] * 1e-9]
        X, nm = D.price_design(x); Z = np.column_stack([x.log_price_per_m2.values, X[:, -4:]]); g = D.codes(x.kbunit.values, (x.cell + '|' + x.quarter).values); Z = D.wdemean(Z, g, np.ones(len(x)))
        s.y, s.F = Z[:, 0], Z[:, 1:]; s.ys = np.bincount(s.iq, s.y); s.Fs = np.column_stack([np.bincount(s.iq, s.F[:, j]) for j in range(4)]); s.FF, s.Fy = s.F.T @ s.F, s.F.T @ s.y
        s.qs = [q for q in D.QS if q != D.BASE]; l = f.groupby(s.u).agg(cell=('cell', 'first'), treat=('treat', 'first')); s.lc, s.lt = l.cell.values, l.treat.values; s.ix = [np.where(s.lc == k)[0] for k in pd.unique(s.lc)]
    def un(s, A): return A - (np.column_stack([np.bincount(s.u, s.n * A[:, j]) for j in range(A.shape[1])]) / s.su[:, None])[s.u]
    def coef(s, tr):
        T = np.column_stack([(s.q == q) * tr[s.u] for q in s.qs]).astype(float); A = s.un(T) * s.r[:, None]; A = A - s.Q @ (s.Q.T @ A); k = T.shape[1]
        H = np.block([[A.T @ A, T.T @ s.Fs], [s.Fs.T @ T, s.FF]]); b = np.linalg.lstsq(H, np.concatenate([T.T @ s.ys, s.Fy]), rcond=1e-10)[0]; return pd.Series(b[:k], [f'T_{q}' for q in s.qs])
    def shuf(s, rng):
        t = s.lt.copy()
        for i in s.ix: t[i] = rng.permutation(t[i])
        return t
def job(k):
    x = cells(base(), k); f = Fast(x); b, _ = M.price_fit(x); chk = float((f.coef(f.lt) - b.reindex(f.coef(f.lt).index)).abs().max() * 100); r = D.rms(b)
    rng = np.random.default_rng(9000 + list(C).index(k)); p = [D.rms(f.coef(f.shuf(rng))) for _ in range(N)] if k not in OLD or k == '동네+평형' else []; q = OLD.get(k) or float(np.quantile(p, .95))
    return {'조합': k, '칸': x.cell.nunique(), '실험 집': x[x.treat == 1].kbunit.nunique(), '대조 집': x[x.treat == 0].kbunit.nunique(), '차이': round(r, 2), '우연 95%': round(q, 2), '우연의 몇 배': round(r / q, 2), '통과': '○' if r <= q else '×'}, [round(b.get(f'T_{p_}', np.nan) * 100, 2) for p_ in M.PRE], chk, (round(float(np.quantile(p, .95)), 2) if p else None)
if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=4) as ex: o = list(ex.map(job, list(C)[::-1]))[::-1]
    print('원래 식과 계수 최대 차이(%p)', max(v[2] for v in o), '| 섞기 95% 다시 잰 값', {v[0]['조합']: v[3] for v in o})
    md = '# 조건 일곱 조합 (대책 전만, 코드 combos7.py. 우연 95%는 이름표 섞기 200번, 서울 전체·평형·동네·동네+평형은 kb/대책전지도_결과.md B의 값)\n\n' + pd.DataFrame([v[0] for v in o]).to_markdown(index=False) + '\n\n' + pd.DataFrame({v[0]['조합']: v[1] for v in o}, index=M.PRE).T.to_markdown() + '\n'
    open('kb/조건7조합_결과.md', 'w', encoding='utf-8').write(md); print(md, f'{time.time() - t0:.0f}s')
