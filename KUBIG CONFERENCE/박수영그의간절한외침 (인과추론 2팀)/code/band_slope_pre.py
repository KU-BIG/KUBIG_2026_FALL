"""29p 확인: '비쌀수록 덜 오름'이 대책 전에도 있던 모양인가. 의심8과 같은 회귀를 반년씩 앞당겨 다시. 줄 = 그때(기준 달)의 KB 시세"""
import sys, numpy as np, pandas as pd
import experiments as E
ser = pd.read_csv('kb/series.csv'); B = list(range(9, 20))
P0 = E.P.copy(); P0['acls2'] = pd.cut(P0.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=False).astype(str)
def run(ym, pre, post):
    P = P0.copy(); P['v'] = P.kbunit.map(ser[ser.ym == ym].set_index('kbunit').sale)
    x = P[(P.v > 9) & (P.v <= 20) & P.quarter.isin(pre + post)].copy(); x['band'] = np.ceil(x.v).astype(int) - 1; x['post'] = x.quarter.isin(post) * 1
    k = x.groupby('kbunit').post.nunique(); x = x[x.kbunit.map(k) == 2]; x['cell'] = x.gu + x.dong + x.acls2; x = x[x.cell.map(x.groupby('cell').band.nunique() >= 2)].copy()
    def fit(X):
        for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
        D = E.demean(pd.concat([x.log_price_per_m2.rename('y'), X], axis=1), [x.kbunit.values, (x.cell + '|' + x.quarter).values]); A = D.drop(columns='y').values; y = D.y.values
        b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; Xi = np.linalg.pinv(A.T @ A); cl = x.kb_complex.values; S = pd.DataFrame(A * e[:, None]).groupby(cl).sum().values; G = len(S)
        return b * 100, Xi @ (S.T @ S) @ Xi * G / (G - 1) * 1e4
    b, V = fit(pd.DataFrame({'s': (x.v * x.post).astype(float)}, index=x.index)); se = V[0, 0] ** .5
    c, W = fit(pd.DataFrame({f'b{k}': ((x.band == k) & (x.post == 1)).astype(float) for k in B[1:]}, index=x.index))
    j = lambda a, z: (c[a - 10] - c[z - 10], (W[a - 10, a - 10] + W[z - 10, z - 10] - 2 * W[a - 10, z - 10]) ** .5)
    s1, s2 = j(15, 14), j(15, 13)
    print(f'{pre}->{post} 기준 {ym} 칸 {x.cell.nunique()} 집 {x.kbunit.nunique()} 거래 {len(x)} | 1억당 {b[0]:+.2f} ({b[0]-1.96*se:+.2f}~{b[0]+1.96*se:+.2f}) | 15-14 {s1[0]:+.1f}({s1[1]:.1f}) 15-13 {s2[0]:+.1f}({s2[1]:.1f}) |', ' '.join(f'{v:+.1f}' for v in [0, *c[:10]]))
for a in [(201805, ['2018Q1', '2018Q2'], ['2018Q3', '2018Q4']), (201811, ['2018Q3', '2018Q4'], ['2019Q1', '2019Q2']), (201905, ['2019Q1', '2019Q2'], ['2019Q3', '2019Q4']), (201911, ['2019Q3', '2019Q4'], ['2020Q1', '2020Q2'])]: run(*a)
