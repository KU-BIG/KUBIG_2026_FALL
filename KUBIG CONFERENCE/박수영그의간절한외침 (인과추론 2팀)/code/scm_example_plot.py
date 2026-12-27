"""통제집단합성법 설명용 그림: 서초구·강남구 15~20억 지수(실제)와 가짜 쌍둥이. 2019.11 = 100."""
import io, contextlib, runpy, warnings
import numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scm.py')
G, donors, weights, PRE = g['G'], g['donors_all'], g['weights'], g['PRE']

plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1, TW = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#8a8984'
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
fig.patch.set_facecolor(SURF)
for ax, (t, nm) in zip(axes, [('서초구|15-20', '서초구'), ('강남구|15-20', '강남구')]):
    w = weights(G.loc[t], G.loc[donors], PRE); twin = G.loc[donors].T @ w
    idx = [m for m in G.columns if m <= 202112]; xs = np.arange(len(idx))
    real, tw = 100 * np.exp(G.loc[t, idx] / 100), 100 * np.exp(twin[idx] / 100)
    ax.set_facecolor(SURF)
    b, e = idx.index(201912), idx.index(202006)
    ax.axvspan(b - 0.5, e + 0.5, color='#eef3fb', zorder=0)
    ax.axvline(b - 0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.plot(xs, tw.values, color=TW, lw=2, ls=(0, (5, 2)), zorder=2)
    ax.plot(xs, real.values, color=S1, lw=2.2, zorder=3)
    ax.axhline(100, color=GRID, lw=1, zorder=1)
    top = w.sort_values(ascending=False).head(3)
    recipe = ' + '.join(f"{k.split('|')[0]} {k.split('|')[1].replace('-', '~')}억 {v:.0%}" for k, v in top.items())
    ax.set_title(f'{nm} 15~20억', fontsize=10.5, color=INK, loc='left', pad=20)
    ax.text(0, 1.01, f'쌍둥이 = {recipe} + 기타', transform=ax.transAxes, fontsize=8, color=INK2, va='bottom').set_in_layout(False)
    j = idx.index(202012)
    ax.annotate(f'2020.12\n실제 {real.iloc[j]:.0f} · 쌍둥이 {tw.iloc[j]:.0f}', (j, real.iloc[j]), (j - 42, real.iloc[j] + 16),
                fontsize=8, color=INK2, arrowprops=dict(arrowstyle='-', color=INK2, lw=0.8))
    ticks = [idx.index(y * 100 + 1) for y in range(2015, 2022)]
    ax.set_xticks(ticks); ax.set_xticklabels([str(y) for y in range(2015, 2022)], fontsize=8.5, color=INK2)
    ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.text(b + 1, 47, '대책 후\n6개월', fontsize=8, color=INK2, va='bottom')
axes[0].set_ylim(45, 150)
axes[0].set_ylabel('KB 시세 수준 (2019.11 = 100)', fontsize=9, color=INK2)
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], color=S1, lw=2.2), Line2D([], [], color=TW, lw=2, ls=(0, (5, 2)))],
           ['실제: 그 구의 15~20억 아파트 평균', '가짜 쌍둥이: 15억 이하 집단을 섞어 대책 전 흐름을 맞춘 것'],
           loc='upper right', ncol=2, fontsize=8.5, frameon=False, labelcolor=INK2)
fig.suptitle('통제집단합성법: 실제와 가짜 쌍둥이', fontsize=11.5, color=INK, x=0.01, ha='left', y=0.98)
fig.text(0.01, 0.01, '2015.01~2019.11(59개월) 동안 두 선이 최대한 겹치도록 섞는 비율을 정함. 대책 후 두 선이 벌어진 만큼이 효과.', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig('kb/scm_example.png', facecolor=SURF); print('ok')
