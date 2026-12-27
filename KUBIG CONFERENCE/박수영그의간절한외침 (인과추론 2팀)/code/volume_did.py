"""같은 구, 같은 동, 같은 평형끼리 비교한 거래량 차이. 비교하는 해를 2019년과 2018년으로 바꿔 본다.
거래가 없던 분기도 0건으로 넣는다. 포아송 회귀(집 고정효과 + 묶음 × 분기 고정효과). 사용: python code/volume_did.py"""
import numpy as np, pandas as pd, pretrend_map as M
D = M.D; n = D.vol_panel(D.b2_sample(M.P)); b, V = D.ppml(n); pc = lambda v: (np.exp(v) - 1) * 100
print('실험군', n[n.treat == 1].kbunit.nunique(), '대조군', n[n.treat == 0].kbunit.nunique())
for nm, base in [('2019년 네 분기 평균', D.Q19), ('2018년 네 분기 평균', D.Q18), ('2019년 4분기', [])]:
    m, s = D.lin(b, V, D.wvec(D.POST6, base)); print(f'{nm} 대비 6개월: {pc(m):+.0f}% ({pc(m - 1.96 * s):+.0f} ~ {pc(m + 1.96 * s):+.0f})')
q = pd.Series({k: 0. if k == D.BASE else b.get(f'T_{k}', np.nan) for k in D.QS}); print('분기별 차이(%, 2019년 4분기 = 0)', pc(q).round(0).astype(int).to_dict()); print('대책 전 차이(로그×100)', round(D.rms(b), 1))
