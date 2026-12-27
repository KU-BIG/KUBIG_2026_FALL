"""실험 코드 검증: ① 분류 점검 ② 가짜 효과 심기 ③ 집단 뒤섞기."""
import numpy as np, pandas as pd
import experiments as E

P = E.P
print('== ① 분류 점검 ==')
for apt, area in [('은마', 77), ('은마', 84), ('파크리오', 85), ('파크리오', 60), ('잠실엘스', 85), ('잠실엘스', 60)]:
    z = P[(P.apt == apt) & (P.kb_area_m2.round() == area)]
    if len(z):
        r = z.iloc[0]; k = r.kb1911
        grp = '실험군(15~20억)' if 15 < k <= 20 else ('대조군(9~15억)' if 9 < k <= 15 else '제외')
        print(f'  {apt} {area}㎡: KB 2019.11 = {k:.2f}억 → {grp}, 2019 실거래 평균 {r.p0_eok:.2f}억')

def coefs(x):
    b, V = E.event_study(x, x.cell)
    return pd.Series({q: b.get(f'T_{q}', np.nan) * 100 for q in E.PRE + E.POST})

print('\n== ② 가짜 효과 심기: 실험군 대책 후 가격에 +5% ==')
for d in ['A', 'B', 'C2']:
    x = E.sample(d, P)
    base = coefs(x)
    y = x.copy(); post = (y.treat == 1) & (y.quarter > E.BASE)
    y.loc[post, 'log_price_per_m2'] += np.log(1.05)
    diff = coefs(y) - base
    print(f'  {d}: 대책 전 변화 {diff[E.PRE].abs().max():.4f}, 대책 후 변화 {diff[E.POST].min():.3f}~{diff[E.POST].max():.3f} (기대값 {np.log(1.05)*100:.3f})')

print('\n== ③ 집단 뒤섞기 (칸 안에서 단위의 실험군 표시를 무작위로, 200회) ==')
rng = np.random.default_rng(1)
for d in ['B']:
    x = E.sample(d, P)
    lab = x.drop_duplicates('kbunit')[['kbunit', 'cell', 'treat']]
    real = coefs(x)
    sims = []
    for i in range(200):
        l2 = lab.copy(); l2['treat'] = l2.groupby('cell').treat.transform(lambda s: rng.permutation(s.values))
        y = x.drop(columns='treat').merge(l2[['kbunit', 'treat']], on='kbunit')
        y.index = x.index
        sims.append(coefs(y))
    S = pd.DataFrame(sims)
    rms_sim = np.sqrt((S[E.PRE] ** 2).mean(axis=1))
    rms_real = np.sqrt((real[E.PRE] ** 2).mean())
    print(f'  뒤섞은 결과 분기별 평균: {S.mean().round(2).abs().max():.2f} 이하 (0에 가까워야 함)')
    print(f'  대책 전 흔들림(RMS): 진짜 {rms_real:.2f} vs 뒤섞은 경우 중앙값 {rms_sim.median():.2f}, 95% {rms_sim.quantile(.95):.2f}')
    print(f'  진짜보다 흔들림이 큰 뒤섞기 비율: {(rms_sim >= rms_real).mean():.2f}')
    print('  분기별 진짜 값과 뒤섞기 95% 범위:')
    print(pd.DataFrame({'진짜': real[E.PRE].round(2), '하한': S[E.PRE].quantile(.025).round(2), '상한': S[E.PRE].quantile(.975).round(2)}).to_string())
