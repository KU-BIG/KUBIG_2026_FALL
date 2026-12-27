"""그림의 점 하나(2020Q2)를 손계산으로 재현: 단위별 분기 평균 → 단위별 변화 → 칸별 이중차분 → 칸 평균."""
import numpy as np, pandas as pd
import experiments as E
from run_B2 import sample_B2, P
x = sample_B2(P)
a, b = '2019Q4', '2020Q2'
z = x[x.quarter.isin([a, b])]
u = z.groupby(['cell', 'kbunit', 'treat', 'quarter']).agg(ppm=('price_per_m2', 'mean'), n=('price_per_m2', 'size'), apt=('apt', 'first')).unstack('quarter')
u = u.dropna(subset=[('ppm', a), ('ppm', b)])
u.columns = [f'{c}_{q}' for c, q in u.columns]; u = u.reset_index()
u['chg'] = np.log(u[f'ppm_{b}'] / u[f'ppm_{a}']) * 100
u['apt'] = u[f'apt_{a}']

cell = '송파구잠실동75-90'
print('== 1~2단계: 잠실동 84㎡형 칸, 단위별 변화 ==')
k = u[u.cell == cell].sort_values('treat', ascending=False)
print(k.assign(집단=k.treat.map({1: '실험', 0: '대조'}))[['집단', 'apt', f'n_{a}', f'ppm_{a}', f'n_{b}', f'ppm_{b}', 'chg']].round(1).to_string(index=False))
t = k[k.treat == 1].chg.mean(); c = k[k.treat == 0].chg.mean()
print(f'\n3단계: 실험군 평균 변화 {t:.2f}%, 대조군 평균 변화 {c:.2f}%, 칸의 이중차분 {t - c:.2f}%p')

g = u.groupby('cell').apply(lambda d: pd.Series({'did': d[d.treat == 1].chg.mean() - d[d.treat == 0].chg.mean(),
                                                  'nt': (d.treat == 1).sum(), 'nc': (d.treat == 0).sum()})).dropna()
g = g[(g.nt > 0) & (g.nc > 0)]
g['w'] = 1 / (1 / g.nt + 1 / g.nc)
print(f'\n== 4단계: 칸 {len(g)}개의 이중차분 ==')
print('칸별 이중차분 분포:', g.did.describe().round(2)[['min', '25%', '50%', '75%', 'max']].to_dict())
print(f'단순 평균 {g.did.mean():.2f}, 칸 크기 가중 평균 {np.average(g.did, weights=g.w):.2f}  (그림의 2020Q2 회귀 값 -3.91)')
print('\n칸 몇 개 예시:'); print(g.sort_values('w', ascending=False).head(8).round(2).to_string())
