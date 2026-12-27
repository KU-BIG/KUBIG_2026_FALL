"""설계 확정 후 대책 후 효과: B2(메인) + 지역별, A 추세 보정, 민감도 분석. 그리고 봉인 파일 출력."""
import numpy as np, pandas as pd
import experiments as E
from run_B2 import sample_B2, P

def full(x):
    b, V = E.event_study(x, x.cell)
    qs = E.PRE + E.POST
    c = pd.Series({q: b.get(f'T_{q}', np.nan) * 100 for q in qs})
    s = pd.Series({q: np.sqrt(V.loc[f'T_{q}', f'T_{q}']) * 100 if f'T_{q}' in b else np.nan for q in qs})
    m6, s6 = E.lincomb(b, V, E.POST6)
    return c, s, m6 * 100, s6 * 100

x = sample_B2(P)
c, s, m6, s6 = full(x)
print('== B2 (메인) 분기별 효과 (%p, 기준 2019Q4) ==')
print(pd.DataFrame({'효과': c.round(2), 'se': s.round(2), '95% 하한': (c - 1.96 * s).round(2), '95% 상한': (c + 1.96 * s).round(2)}).loc[E.POST].to_string())
print(f'6개월 평균(2020Q1~Q2): {m6:.2f}%p (se {s6:.2f}, 95% {m6-1.96*s6:.2f} ~ {m6+1.96*s6:.2f})')
for reg, msk in [('강남3구', x.gn3), ('그 외', ~x.gn3)]:
    z = x[msk]; z = z[z.cell.map(z.groupby('cell').treat.nunique() == 2)]
    cc, ss, mm, sm = full(z)
    print(f'  {reg}: 6개월 평균 {mm:.2f} (se {sm:.2f}), 분기별 {cc[E.POST].round(2).to_dict()}')

print('\n== 민감도 분석 (단순화 버전) ==')
pre_max = c[E.PRE].abs().max()
print(f'대책 전 최대 어긋남 {pre_max:.2f}%p')
for M in [0, 0.25, 0.5, 0.75, 1.0, 1.5]:
    lo, hi = m6 - 1.96 * s6 - M * pre_max, m6 + 1.96 * s6 + M * pre_max
    print(f'  대책 후 어긋남 ≤ {M:.2f} × 최대치 → 6개월 효과 범위 {lo:.2f} ~ {hi:.2f}  {"(0 포함)" if lo <= 0 <= hi else "(0 미포함)"}')

print('\n== A 추세 보정 ==')
xa = E.sample('A', E.P); ca, sa, ma, sma = full(xa)
t = {q: i for i, q in enumerate(E.PRE + ['2019Q4'] + E.POST)}
pre_q = [q for q in E.PRE if not np.isnan(ca[q])]
sl, ic = np.polyfit([t[q] for q in pre_q + ['2019Q4']], [ca[q] for q in pre_q] + [0.0], 1)
adj = pd.Series({q: ca[q] - sl * (t[q] - t['2019Q4']) for q in E.POST})
print(f'대책 전 기울기 {sl:.2f}%p/분기. 원래 6개월 평균 {ma:.2f} → 보정 후 {adj[E.POST6].mean():.2f}')
print('분기별 원래 / 보정:', {q: (round(ca[q], 2), round(adj[q], 2)) for q in E.POST})
