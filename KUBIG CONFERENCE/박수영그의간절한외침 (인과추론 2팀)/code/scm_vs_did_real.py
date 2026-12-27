"""−3.5 대 −4.9: 실거래, 같은 실험 집(B2 260개)에 대조군만 바꿔 비교. 기준: kb/SCM2_실거래_사전기록.md 다"""
import numpy as np, pandas as pd
import experiments as E, scm_real as R
from scm_vs_did import sample_B2

x = sample_B2(E.P); tr = x.kbunit[x.treat == 1].unique(); ct = x.kbunit[x.treat == 0].unique()
Q8 = [f'{y}Q{q}' for y in (2018, 2019) for q in (1, 2, 3, 4)] + ['2020Q1', '2020Q2']
def ev(cell):
    b, _ = E.event_study(x, cell); return np.array([0.0 if q == '2019Q4' else b[f'T_{q}'] * 100 for q in Q8])
def show(lab, g):                                                      # g: 2018Q1~2020Q2 차이, 2019Q4 = 0
    t = g - g[:4].mean()
    return {'대조군': lab, '2019 시험 오차': R.rm(t[4:8]), '흔들림': R.rm(g[:7]), '6개월 효과': g[8:].mean(), **dict(zip(Q8, g))}
rows = [show('① 같은 칸(메인)', ev(x.cell)), show('참고: 같은 구만', ev(x.gu)), show('참고: B2 대조 집 전체, 칸 없이', ev(pd.Series('all', index=x.index)))]
y = R.index(R.d[R.d.kbunit.isin(tr)])
for lab, D in [('② 가짜 쌍둥이(9~15억)', R.DA), ('② 가짜 쌍둥이(9~12억만)', R.D12)]:
    m = R.methods(y, R.Y.loc[D].values, 8)
    rows.append(show(lab + ' 방지 장치', m['합성+방지 장치']['gap'][12:])); rows.append(show(lab + ' 벌점 없음', m['합성(벌점 없음)']['gap'][12:]))
y8 = R.Y.loc[R.TR].mean().values
rows.append(show('참고: 앞의 −4.9 (8개 구 평균)', R.methods(y8, R.Y.loc[R.DA].values, 8)['합성+방지 장치']['gap'][12:]))
T = pd.DataFrame(rows).round(2); print('실험', len(tr), '대조', len(ct)); print(T.to_string(index=False))
open('kb/SCM2_크기비교_결과.md', 'w', encoding='utf-8').write('# −3.5 대 −4.9 (기준: SCM2_실거래_사전기록.md 다)\n\n' + T.to_markdown(index=False) + '\n')
