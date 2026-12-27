"""B2 이벤트 스터디 그림: 분기별 실험군-대조군 차이와 무작위 뒤섞기 범위."""
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt

Q = ['2018Q1', '2018Q2', '2018Q3', '2018Q4', '2019Q1', '2019Q2', '2019Q3', '2019Q4',
     '2020Q1', '2020Q2', '2020Q3', '2020Q4', '2021Q1', '2021Q2', '2021Q3', '2021Q4']
c = np.array([0.19, -1.72, -0.81, -1.31, -1.45, -0.19, 0.59, 0, -3.09, -3.91, -3.60, -4.84, -4.82, -4.48, -5.54, -4.74])
s = np.array([0.68, 0.85, 0.64, 1.26, 1.10, 0.62, 0.47, 0, 0.76, 0.57, 0.79, 0.75, 0.88, 1.05, 1.32, 1.33])
lo = [-1.03, -1.51, -0.92, -1.73, -1.98, -0.80, -0.75]
hi = [1.07, 1.54, 1.02, 1.91, 2.18, 1.38, 1.01]

plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1, BAND = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#e9e8e3'
fig, ax = plt.subplots(figsize=(9, 5), dpi=200)
fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
x = np.arange(len(Q))
ax.fill_between(x[:7], lo, hi, color=BAND, zorder=1)
ax.axhline(0, color=INK2, lw=1, zorder=2)
ax.axvline(7.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
ax.text(7.6, -7.4, '2019.12.17\n대출 금지 시행', fontsize=8.5, color=INK2, va='bottom')
ax.errorbar(x, c, yerr=1.96 * s, fmt='o', color=S1, ecolor=S1, elinewidth=2, capsize=0, markersize=6.5,
            markeredgecolor=SURF, markeredgewidth=1.4, zorder=3)
ax.annotate('기준 분기 (0으로 고정)', (7, 0), (6.7, -2.9), fontsize=8, color=INK2, ha='right',
            arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
ax.set_xticks(x); ax.set_xticklabels([q[2:4] + '.' + q[-1] + 'Q' for q in Q], fontsize=8.5, color=INK2)
ax.set_ylabel('실험군 - 대조군 (%p, 2019Q4 대비)', fontsize=9, color=INK2)
ax.set_ylim(-8.8, 2.4)
ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title('B2: 15~20억 vs 9~15억 (같은 동·평형, 다른 단지) 분기별 차이', fontsize=10.5, color=INK, loc='left')
cap = ('점 = 추정치, 막대 = 95% 신뢰구간. 회색 띠 = 실험군·대조군 표시를 무작위로 섞었을 때의 95% 범위(우연만으로 생기는 흔들림).\n'
       '실험군 260개, 대조군 240개 단지·평형, 칸 76개.')
ax.text(0, -0.11, cap, transform=ax.transAxes, fontsize=7.5, color=INK2, va='top')
fig.tight_layout(); fig.savefig('kb/eventstudy_B2.png', facecolor=SURF); print('ok')
