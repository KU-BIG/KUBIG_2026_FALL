"""가격대별 6개월 효과 그림. 자료: kb/curve.csv (curve.py)"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = pd.read_csv('kb/curve.csv'); LAB = list(R['구간'])
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1 = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6'
fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=200); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
xs = np.arange(len(LAB)); ax.axhline(0, color=INK2, lw=1)
for thr, t in [(0.5, '9억: 초과분 LTV 축소'), (2.5, '15억: 대출 금지')]:
    ax.axvline(thr, color=INK2, lw=1, ls=(0, (4, 3))); ax.text(thr + 0.07, 1.75, t, color=INK2, fontsize=8.5, va='top')
ax.errorbar(xs, R['6개월 효과'], yerr=1.96 * R.se, fmt='o', color=S1, ecolor=S1, elinewidth=2, capsize=0, markersize=7,
            markeredgecolor=SURF, markeredgewidth=1.5, zorder=3)
for xi, v in zip(xs, R['6개월 효과']):
    ax.text(xi + 0.12, v, '기준' if v == 0 else f'{v:+.1f}', ha='left', va='center', fontsize=8.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([l + '억' for l in LAB], color=INK2, fontsize=9)
ax.set_ylabel('대책 후 6개월 상승률 차이 (%p)', color=INK2, fontsize=9); ax.set_ylim(-10.5, 2)
ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title('KB 2019.11 시세 구간별 대책 후 6개월 효과 (9~12억 대비, 같은 동·평형 안 비교)', color=INK, fontsize=10.5, loc='left')
ax.text(0, -0.15, '점 = 추정치, 막대 = 95% 범위. 25~35억은 단위 10개뿐. 단위 고정효과 + 칸×분기 고정효과, 단지 클러스터 표준오차.', transform=ax.transAxes, fontsize=7.5, color=INK2)
fig.tight_layout(); fig.savefig('kb/curve_6m.png', facecolor=SURF); print('ok')
