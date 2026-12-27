"""대출에 더 기대던 집(전세가율 낮은 집)이 더 눌렸나. 기준: kb/메타러너2_전세가율_사전기록.md"""
import warnings, numpy as np, pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import GroupKFold
warnings.filterwarnings('ignore')
F = ['전세가율', '건축연도', '면적', '강남3구', '거래 수', '직전 상승률']
P = pd.read_csv('kb/panel.csv', usecols=['kbunit', 'kb_complex', 'gu', 'date', 'build_year', 'kb_area_m2'], low_memory=False)
S0 = pd.read_csv('kb/series.csv'); S = S0.pivot_table(index='kbunit', columns='ym', values='sale'); J = S0.pivot_table(index='kbunit', columns='ym', values='jeonse')
U0 = P.groupby('kbunit').agg(cx=('kb_complex', 'first'), gu=('gu', 'first'), by=('build_year', 'min'), area=('kb_area_m2', 'first'))
def window(a, b):
    """a달 시작, b달 끝. 집단·피처는 모두 a달까지의 값."""
    U = U0.copy(); p = S[a].reindex(U.index); U['p'] = p
    U['y'] = np.log(S[b].reindex(U.index) / p) * 100; U['t'] = (p > 15).astype(int); U = U[(p > 9) & (p <= 20)]
    n = P[pd.to_datetime(P.date) < pd.Timestamp(f'{a // 100}-{a % 100:02d}-01')].groupby('kbunit').size()
    U['전세가율'] = (J[a] / S[a] * 100).reindex(U.index); U['건축연도'] = U.by; U['면적'] = U.area; U['강남3구'] = U.gu.isin(['강남구', '서초구', '송파구']).astype(int)
    U['거래 수'] = np.log1p(n.reindex(U.index).fillna(0)); U['직전 상승률'] = np.log(S[a] / S[a - 100]).reindex(U.index) * 100
    U = U.dropna(subset=['y'] + F); k = U.groupby('gu').t.agg(['sum', 'size']); ok = k.index[(k['sum'] >= 10) & (k['size'] - k['sum'] >= 10)]
    return U[U.gu.isin(ok)].copy()
C = {'전세가율': (50, 10), '건축연도': (2000, 10), '면적': (100, 10), '강남3구': (0, 1), '거래 수': (np.log(10), 1), '직전 상승률': (8, 10)}   # (기준, 단위)
Z = lambda U: np.column_stack([(U[f] - C[f][0]) / C[f][1] for f in F])
def design(U):
    z = Z(U); t = U.t.values[:, None]; keep = [i for i, f in enumerate(F) if f != '강남3구']
    return np.column_stack([t, t * z, z[:, keep]])                                # 0: 기본 효과, 1~6: 피처별 기울기
def within(A, g, w=None):
    A = np.asarray(A, float); A = A[:, None] if A.ndim == 1 else A; w = np.ones(len(A)) if w is None else w; code = pd.factorize(g)[0]; k = code.max() + 1
    sw = np.bincount(code, w, k); return A - np.column_stack([np.bincount(code, w * A[:, j], k) / np.where(sw > 0, sw, 1) for j in range(A.shape[1])])[code]
def ols(U, w=None):
    X = within(design(U), U.gu, w); y = within(U.y, U.gu, w)[:, 0]; W = np.ones(len(y)) if w is None else w
    return np.linalg.lstsq((X.T * W) @ X, (X.T * W) @ y, rcond=None)[0], X, y
def ols_se(U):
    b, X, y = ols(U); e = y - X @ b; I = np.linalg.pinv(X.T @ X); s = pd.DataFrame(X * e[:, None]).groupby(U.cx.values).sum().values
    return b, np.sqrt(np.diag(I @ (s.T @ s) @ I) * len(s) / (len(s) - 1))
def gap(U):                                                                       # 구 고정효과 실험 − 대조
    t = within(U.t, U.gu)[:, 0]; y = within(U.y, U.gu)[:, 0]; return (t @ y) / (t @ t)

if __name__ == '__main__':
    out = ['# 전세가율 메타러너 결과 (기준: 메타러너2_전세가율_사전기록.md)', '']; R_, K_ = window(201911, 202006), window(201905, 201911)
    def say(*a): s = ' '.join(map(str, a)); print(s); out.append(s)
    for lab, U in [('진짜', R_), ('가짜', K_)]: say(f'- {lab} 창: 집 {len(U)}개(실험 {U.t.sum()}, 단지로 세면 {U[U.t == 1].cx.nunique()}), 대조 {(1 - U.t).sum()}(단지 {U[U.t == 0].cx.nunique()}), 구 {U.gu.nunique()}개, 평균 차이 {gap(U):.2f}')
    # 1. 직선 모델 + 가짜 시점
    br, sr = ols_se(R_); bf, sf = ols_se(K_); rng = np.random.default_rng(0); cx = np.union1d(R_.cx.unique(), K_.cx.unique()); D = []
    for _ in range(500):
        w = pd.Series(np.bincount(rng.integers(0, len(cx), len(cx)), minlength=len(cx)).astype(float), cx)
        D.append(ols(R_, R_.cx.map(w).values)[0][:7] - ols(K_, K_.cx.map(w).values)[0][:7])
    lo, hi = np.percentile(D, [2.5, 97.5], axis=0); nm = ['기본 효과(전세가율 50%·2000년·100㎡·비강남)', '전세가율 +10%p', '건축연도 +10년', '면적 +10㎡', '강남3구', '거래 수(로그) +1', '직전 상승률 +10%p']
    T = pd.DataFrame({'항목': nm, '진짜': [f'{b:.2f} ({b - 1.96 * s:.2f} ~ {b + 1.96 * s:.2f})' for b, s in zip(br[:7], sr)], '가짜': [f'{b:.2f} ({b - 1.96 * s:.2f} ~ {b + 1.96 * s:.2f})' for b, s in zip(bf[:7], sf)],
                      '진짜 − 가짜': [f'{a - b:.2f} ({l:.2f} ~ {h:.2f})' for a, b, l, h in zip(br, bf, lo, hi)]})
    say('\n## 1. 직선 모델\n'); say(T.to_markdown(index=False))
    # 눈으로 보는 표: 전세가율 구간별 실험 − 대조
    rows = []
    for a, b in [(0, 40), (40, 50), (50, 60), (60, 100)]:
        r = {'전세가율': f'{a}~{b}%'}
        for lab, U in [('진짜', R_), ('가짜', K_)]: u = U[(U['전세가율'] >= a) & (U['전세가율'] < b)]; r[f'{lab} 실험/대조'] = f'{u.t.sum()}/{(1 - u.t).sum()}'; r[f'{lab} 차이'] = round(gap(u), 2)
        rows.append(r)
    say('\n## 구간별 단순 차이(구 고정효과만)\n'); say(pd.DataFrame(rows).to_markdown(index=False))
    # 2. 반반 나누기
    c = R_.cx.unique(); V = []
    kk = K_[~K_.index.duplicated()]
    for _ in range(200):
        h = set(rng.choice(c, len(c) // 2, replace=False)); a, b = R_[R_.cx.isin(h)], R_[~R_.cx.isin(h)]
        th = ols(a)[0][:7]; tau = th[0] + Z(b) @ th[1:]; m = tau <= np.median(tau); f = kk.loc[kk.index.intersection(b.index)]; mf = pd.Series(m, b.index).reindex(f.index).values
        V.append((gap(b[m]), gap(b[~m]), gap(f[mf]), gap(f[~mf])))
    V = np.array(V); say('\n## 2. 반반 나누기 (200번 평균)\n')
    say(f'- 안 보여준 절반: 더 눌릴 집 {V[:, 0].mean():.2f}, 덜 눌릴 집 {V[:, 1].mean():.2f}, 차이 {(V[:, 0] - V[:, 1]).mean():.2f}, 예측대로인 비율 {(V[:, 0] < V[:, 1]).mean():.1%}')
    say(f'- 같은 집을 가짜 창에서: {V[:, 2].mean():.2f}, {V[:, 3].mean():.2f}, 차이 {(V[:, 2] - V[:, 3]).mean():.2f}')
    # 트리를 쓸 만한가: R-손실
    G = pd.get_dummies(R_.gu).values.astype(float); X6 = Z(R_); XN = np.column_stack([X6, G]); y, t, g = R_.y.values, R_.t.values, R_.cx.values
    gb = lambda s: GradientBoostingRegressor(max_depth=2, n_estimators=100, learning_rate=.05, min_samples_leaf=25, subsample=.8, random_state=s)
    L = {k: [] for k in ['같은 효과', '직선', '트리(R)', '트리(T)']}; TR = {k: [] for k in L}
    for s in range(20):
        perm = np.random.default_rng(s).permutation(np.unique(g)); mp = pd.Series(np.arange(len(perm)) % 5, perm); fold = pd.Series(g).map(mp).values; q = {k: 0 for k in L}
        for f in range(5):
            a, b = fold != f, fold == f; e = LogisticRegression(max_iter=2000).fit(XN[a], t[a]); m = LinearRegression().fit(XN[a], y[a])
            ra, rb = y[a] - m.predict(XN[a]), y[b] - m.predict(XN[b]); ta, tb = t[a] - e.predict_proba(XN[a])[:, 1], t[b] - e.predict_proba(XN[b])[:, 1]
            c0 = (ta @ ra) / (ta @ ta); XA = np.column_stack([np.ones(a.sum()), X6[a]]); th = np.linalg.lstsq(XA * ta[:, None], ra, rcond=None)[0]
            mR = gb(s).fit(X6[a], np.clip(ra / np.where(abs(ta) < .02, .02 * np.sign(ta + 1e-9), ta), -200, 200), sample_weight=ta ** 2)
            A, B = gb(s).fit(XN[a][t[a] == 1], y[a][t[a] == 1]), gb(s).fit(XN[a][t[a] == 0], y[a][t[a] == 0])
            for k, tau in {'같은 효과': c0, '직선': np.column_stack([np.ones(b.sum()), X6[b]]) @ th, '트리(R)': mR.predict(X6[b]), '트리(T)': A.predict(XN[b]) - B.predict(XN[b])}.items(): q[k] += ((rb - tb * tau) ** 2).sum()
        for k in L: L[k].append(q[k] / len(y))
    L = pd.DataFrame(L); d = L.sub(L['같은 효과'], axis=0); say('\n## 트리를 쓸 만한가 (안 보여준 단지에서의 R-손실, 작을수록 좋음)\n')
    say(pd.DataFrame({'점수': L.mean().round(3), '같은 효과와의 차이': d.mean().round(3), '20번 중 같은 효과보다 나은 횟수': (d < 0).sum()}).to_markdown())
    open('kb/메타러너2_전세가율_결과.md', 'w', encoding='utf-8').write('\n'.join(out) + '\n')
