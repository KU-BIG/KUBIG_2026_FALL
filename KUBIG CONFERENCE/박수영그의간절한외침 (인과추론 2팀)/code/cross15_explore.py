"""넘나든 집: 결과를 본 뒤에 한 탐색(판정에 쓰지 않음)."""
from cross15 import *
L = (13., 14., 15., 16., 17.); out = ['# 넘나든 집 탐색 (결과를 본 뒤에 한 확인, 판정에 쓰지 않음)', '']
def tab(ttl, fn):
    T = pd.DataFrame({p: {f'{c:.0f}억': fn(p, c) for c in L} for p in PER}); out.extend([f'## {ttl}', '', T.to_markdown(), ''])
def fit(p, c, lag=1, **k):
    b, i, _ = ppml(cut(p, c, lag=lag), c, **k); return f(b, se(i))
def raw(p, c):
    g = cut(p, c); u = g.sale > c + 1e-9; a, b = 100 * g[~u].n.mean(), 100 * g[u].n.mean(); return f'{a:.1f} → {b:.1f} ({100 * (b / a - 1):+.0f}%)'
def bunch(p, c):
    s = cut(p, c).sale; return round(s.between(c - .1 + 1e-6, c + 1e-6).sum() / s.between(c + 1e-6, c + .1 + 1e-6).sum(), 1)
tab('100집·달당 거래: 선 아래 1억 → 선 위 1억 (보정 없음)', raw)
tab('같은 달 시세로 짝지었을 때 점프 %', lambda p, c: fit(p, c, lag=0))
tab('두 달 전 시세로 짝지었을 때 점프 %', lambda p, c: fit(p, c, lag=2))
tab('집 고정효과 없이 점프 %', lambda p, c: fit(p, c, unit_fe=False))
tab('선 바로 아래 0.1억 집·달 ÷ 바로 위 0.1억 집·달', bunch)
# 시세가 짝지은 달에서 다음 달로 갈 때 선의 편이 얼마나 바뀌나(금지 중, 14.5~15.5억)
a = G[1]; a = a[a.t.between(24, 58) & a.sale.between(14.5, 15.5)]
for h, nm in [(0, '한 달 뒤'), (1, '두 달 뒤'), (2, '세 달 뒤')]:
    z = pd.Series(SER.reindex(pd.MultiIndex.from_arrays([a.kbunit, a.t + h])).values, a.index)
    for lab, m in [('아래였던', a.sale <= 15), ('위였던', a.sale > 15)]:
        q = z[m].dropna(); out.append(f'- 기준 달에 15억 {lab} 집이 {nm} 15억 위에 있는 비율: {100 * (q > 15).mean():.0f}%')
open('kb/넘나든집_탐색.md', 'w', encoding='utf-8').write('\n'.join(out)); print('\n'.join(out))
