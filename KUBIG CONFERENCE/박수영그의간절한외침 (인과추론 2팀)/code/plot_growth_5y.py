"""가격대별 반년 상승률 그림. 자료: kb/가격대별_반년상승률.csv (growth_5y.py)"""
import pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF = '#191919', '#666666', '#e6e6e6', '#ffffff'
COL = {'9~11억': '#84b9f3', '11~13억': '#257de0', '13~15억': '#0e3d7e', '15~17억': '#f47230', '17~20억': '#9c2f0c'}
T = pd.read_csv('kb/가격대별_반년상승률.csv', index_col=0); xs = range(len(T)); c = list(T.index).index('2020H1')
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=180); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
ax.axhline(0, color=INK2, lw=1, zorder=1); ax.axvline(c - .5, color=INK2, lw=1.2, ls=(0, (4, 3)), zorder=1)
ax.text(c - .44, 17.3, '12·16 대책\n(15억 초과 대출 금지)', fontsize=10, color=INK, va='top')
for k in T: ax.plot(xs, T[k], color=COL[k], lw=2.2, marker='o', ms=8, mec=SURF, mew=1.6, label=k, zorder=3)
for k, (dx, dy) in zip(T, ((0, .85), (0, .85), (0, .85), (.2, -.1), (0, -1.0))): ax.text(c + dx, T[k].iloc[c] + dy, f'{T[k].iloc[c]:.1f}%', fontsize=10, color=INK, ha='center' if dx == 0 else 'left', va='center', zorder=5)
ax.set_xticks(list(xs)); ax.set_xticklabels([f"{i[:4]}\n{'상반기' if i[-1] == '1' else '하반기'}" for i in T.index], fontsize=10, color=INK2)
ax.set_ylim(-7.5, 18); ax.set_yticks(range(-5, 16, 5)); ax.set_yticklabels([f'{v}%' for v in range(-5, 16, 5)], fontsize=10, color=INK2)
ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_xlim(-.4, len(T) - .5)
for s in ax.spines.values(): s.set_visible(False)
fig.text(.045, .955, '가격대별 반년 상승률 (서울 아파트 실거래)', fontsize=15, color=INK, weight='bold')
ax.legend(loc='lower left', bbox_to_anchor=(-.01, 1.0), ncol=5, frameon=False, fontsize=10.5, labelcolor=INK, title='2019년 11월 시세 (파랑 = 15억 이하, 주황 = 15억 초과)', title_fontsize=9.5, alignment='left', handlelength=1.6, columnspacing=1.6)
fig.text(.045, .018, '점 = 그 전 반년 평균 가격에서 그 반년 평균 가격까지의 상승률. 같은 집끼리 비교, 층 보정, 1,197개 단지·평형. 집은 2019년 11월 시세로 한 번만 나눔. 동네 차이는 맞추지 않음.', fontsize=8.5, color=INK2)
fig.subplots_adjust(left=.055, right=.985, top=.83, bottom=.135); fig.savefig('kb/가격대별_반년상승률.png', facecolor=SURF)
