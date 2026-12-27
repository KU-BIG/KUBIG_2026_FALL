"""3번 시험: 메인(B2) 실거래 회귀에 실험 × 분기 × 전세가율을 넣는다. 기준: kb/메타러너2_전세가율_사전기록.md"""
import numpy as np, pandas as pd, experiments as E
from scm_vs_did import sample_B2
x = sample_B2(E.P); x['r'] = (x.jeonse1911 / x.kb1911 * 100 - 50) / 10; x['b'] = (x.groupby('kbunit').build_year.transform('min') - 2000) / 10; x = x.dropna(subset=['r', 'b'])
def fit(feats):
    X = {}
    for q in E.QS:
        if q == E.BASE: continue
        m = (x.quarter == q).astype(float); X[f'T_{q}'] = m * x.treat
        for f in feats: X[f'{f}_{q}'] = m * x[f]; X[f'T{f}_{q}'] = m * x[f] * x.treat
    for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
    D = E.demean(pd.concat([x.log_price_per_m2.rename('y'), pd.DataFrame(X, index=x.index)], axis=1), [x.kbunit.values, (x.cell + '|' + x.quarter).values])
    A = D.drop(columns='y'); A = A[A.columns[A.std() > 1e-9]]; b = np.linalg.lstsq(A.values, D.y.values, rcond=None)[0]; e = D.y.values - A.values @ b
    s = pd.DataFrame(A.values * e[:, None]).groupby(x.kb_complex.values).sum().values; I = np.linalg.pinv(A.values.T @ A.values)
    return pd.Series(b, A.columns) * 100, pd.DataFrame(I @ (s.T @ s) @ I * len(s) / (len(s) - 1), A.columns, A.columns) * 1e4
def avg(b, V, p, qs): c = [f'{p}_{q}' for q in qs]; w = np.ones(len(c)) / len(c); m = w @ b[c]; s = np.sqrt(w @ V.loc[c, c].values @ w); return f'{m:.2f} ({m - 1.96 * s:.2f} ~ {m + 1.96 * s:.2f})'
rows = []
for lab, fs in [('전세가율만', ['r']), ('전세가율 + 건축연도 (주)', ['r', 'b'])]:
    b, V = fit(fs); rows.append({'회귀': lab, '기본 효과(전세가율 50%)': avg(b, V, 'T', E.POST6), '전세가율 +10%p 기울기, 6개월': avg(b, V, 'Tr', E.POST6), '같은 기울기, 2019Q1~Q3(대책 전)': avg(b, V, 'Tr', ['2019Q1', '2019Q2', '2019Q3']),
                             '건축연도 +10년 기울기': avg(b, V, 'Tb', E.POST6) if 'b' in fs else ''})
u = x.drop_duplicates('kbunit'); lo = u.r < -1; T = pd.DataFrame(rows); print(T.to_string(index=False)); print('집', len(u), '전세가율 40% 미만 실험/대조', int((lo & (u.treat == 1)).sum()), int((lo & (u.treat == 0)).sum()))
print({q: round(b[f'Tr_{q}'], 2) for q in E.QS if q != E.BASE and q < '2020Q3'})
open('kb/메타러너2_실거래_결과.md', 'w', encoding='utf-8').write('# 3번 시험: 실거래 (기준: 메타러너2_전세가율_사전기록.md)\n\n' + T.to_markdown(index=False) + '\n')
