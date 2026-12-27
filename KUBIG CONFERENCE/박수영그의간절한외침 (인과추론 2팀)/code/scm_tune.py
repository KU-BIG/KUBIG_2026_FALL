"""제약(벌점) 정도 고르기: 2017·2018로 고르고 2019로 시험. 기준: kb/SCM2_실거래_사전기록.md 라"""
import numpy as np, pandas as pd
import experiments as E, scm_real as R
from scm_vs_did import sample_B2

x = sample_B2(E.P); u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'treat', 'kb_complex']]
y = R.index(R.d[R.d.kbunit.isin(u.index[u.treat == 1])]); X = R.Y.loc[R.DA].values; k = len(X)
# 메인(같은 칸)을 2015Q1~2020Q2로 늘려서 잰 분기별 차이
z = R.d[R.d.kbunit.isin(u.index)].drop(columns='y').join(u, on='kbunit').reset_index(drop=True)
z['quarter'] = [R.Q[t] for t in z.t]; z['fb'] = z.fb.map({0: 'f1', 1: 'f2', 2: 'f3', 3: 'f45', 4: 'f6'})
E.QS = R.Q; b, _ = E.event_study(z, z.cell); main = np.array([0.0 if q == '2019Q4' else b[f'T_{q}'] * 100 for q in R.Q])

def free(A, t, zeta):                                                  # 음수 허용, 합 1, 벌점, 절편
    A = A - A.mean(0); t = t - t.mean(); n = A.shape[1]
    K = np.block([[A.T @ A + zeta ** 2 * len(A) * np.eye(n), np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    return np.linalg.solve(K, np.append(A.T @ t, 1))[:n]
def w_of(fam, m, p):
    zt = m * R.zeta(X, p, 8); return R.simplex(X[:, p].T, y[p], zt, True) if fam == '0 이상' else free(X[:, p].T, y[p], zt)
def err(g, year): s = (year - 2015) * 4; return R.rm(g[s:s + 4] - g[s - 4:s].mean())
rows = []
for fam in ('0 이상', '음수 허용'):
    for m in (0, .1, .25, .5, 1, 2, 5, 100):
        if fam == '음수 허용' and m == 0: continue
        r = {'계열': fam, '벌점 배수': m}
        for Y_ in (2017, 2018, 2019):
            p = np.arange((Y_ - 2015) * 4); g = y - w_of(fam, m, p) @ X; r[f'{Y_} 오차'] = err(g, Y_)
            if Y_ == 2019: r['맞춘 4년 오차'] = R.rm(g[p] - g[p].mean())
        r['연습 평균'] = (r['2017 오차'] + r['2018 오차']) / 2
        w = w_of(fam, m, R.PRE); h = y - w @ X; h = h - h[19]; r['6개월 효과'] = h[20:].mean(); r['흔들림'] = R.rm(h[12:19]); r['가장 큰 비율'] = w.max(); r['가장 작은 비율'] = w.min(); rows.append(r)
T = pd.DataFrame(rows); best = T['연습 평균'].idxmin()
mr = {'계열': '메인(같은 칸)', '벌점 배수': np.nan, **{f'{Y_} 오차': err(main, Y_) for Y_ in (2017, 2018, 2019)}, '6개월 효과': main[20:].mean(), '흔들림': R.rm(main[12:19])}
mr['연습 평균'] = (mr['2017 오차'] + mr['2018 오차']) / 2
T['고름'] = ['←' if i == best else '' for i in T.index]; T = pd.concat([T, pd.DataFrame([mr])], ignore_index=True)
T = T[['계열', '벌점 배수', '맞춘 4년 오차', '2017 오차', '2018 오차', '연습 평균', '고름', '2019 오차', '흔들림', '6개월 효과', '가장 큰 비율', '가장 작은 비율']].round(2)
print(T.to_string(index=False)); print('메인 분기별', dict(zip(R.Q, main.round(1)))); print('메인 거래 수', len(z), '2015~17', int((z.t < 12).sum()))
open('kb/SCM2_제약고르기_결과.md', 'w', encoding='utf-8').write('# 제약 정도 고르기 (기준: SCM2_실거래_사전기록.md 라)\n\n' + T.to_markdown(index=False) + '\n')
