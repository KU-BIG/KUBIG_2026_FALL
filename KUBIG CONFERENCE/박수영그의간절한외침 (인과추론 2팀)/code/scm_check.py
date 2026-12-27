"""통제집단합성법 결과 정리용 점검 두 가지 + 그림.
(1) 8개 구를 묶은 평균 효과의 공간 플라시보 (구 하나씩보다 검정력이 큼)
(2) 이중차분과 크기가 다른 이유: B2 칸에 결과 변수만 KB 시세로 바꿔 이중차분 → 방법 차이인가, 결과 변수 차이인가
(3) 그림: 구별 차이(파랑) vs 가짜 실험 단위(회색)"""
import io, contextlib, runpy, glob, json, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path('scm.py')
G, donors_all, run, POST6, info = g['G'], g['donors_all'], g['run'], g['POST6'], g['info']
treated = [t for t in G.index if t.endswith('15-20')]
rng = np.random.default_rng(3)

# ---------- (1) 묶은 평균의 공간 플라시보 ----------
sets = {'도너 전체(9~15억)': donors_all, '도너 9~12억만': [d for d in donors_all if d.endswith('9-12')]}
gaps = {}
for name, D in sets.items():
    X = G.loc[D]
    res = {t: run(G.loc[t], X) for t in treated}
    plac = {d: run(G.loc[d], G.loc[[e for e in D if e != d]]) for d in D}
    gaps[name] = (pd.DataFrame({t: r['gap'] for t, r in res.items()}), pd.DataFrame({d: r['gap'] for d, r in plac.items()}),
                  {d: r['pre_rmse'] for d, r in plac.items()})
    real = np.mean([r['post6'] for r in res.values()])
    pv = np.array([r['post6'] for r in plac.values()])
    k = min(len(treated), len(pv))
    draws = np.array([rng.choice(pv, k, replace=False).mean() for _ in range(20000)])
    print(f'[{name}] 실험 {len(treated)}개 구 평균 6개월 효과 {real:.2f} | 가짜 실험 단위 {len(pv)}개 중 {k}개씩 뽑은 평균의 분포: '
          f'중앙값 {np.median(draws):.2f}, 5% {np.quantile(draws, .05):.2f} | 진짜보다 작거나 같은 비율 p = {(draws <= real).mean():.3f}')

# ---------- (2) B2 칸에서 결과 변수만 KB 시세로 ----------
rows = []
for f in glob.glob('kb/raw_hist/*.json'):
    d = json.load(open(f, encoding='utf-8'))
    rows += [{'kbunit': d['kbunit'], 'ym': int(k), 'sale': v['매매일반거래가'] / 1e4} for k, v in d['series'].items() if v.get('매매일반거래가')]
S = pd.concat([pd.DataFrame(rows), pd.read_csv('kb/series.csv')[['kbunit', 'ym', 'sale']]]).drop_duplicates(['kbunit', 'ym'])
Wk = S.pivot_table(index='kbunit', columns='ym', values='sale')
Lk = np.log(Wk).sub(np.log(Wk[201911]), axis=0) * 100
B = pd.read_csv('kb/B2_units.csv').drop_duplicates('kbunit')
months = [m for m in Lk.columns if 201801 <= m <= 202112]


def cell_did_month(m):
    z = B.assign(v=B.kbunit.map(Lk[m])).dropna(subset=['v'])
    c = z.groupby(['cell', 'treat']).v.agg(['mean', 'size']).unstack('treat').dropna()
    w = 1 / (1 / c['size'][1] + 1 / c['size'][0])
    return np.average(c['mean'][1] - c['mean'][0], weights=w)


kbdid = pd.Series({m: cell_did_month(m) for m in months})
p6 = [m for m in months if 201912 <= m <= 202006]
print(f'\nB2 칸, 결과 = KB 시세: 6개월 평균(2019.12~2020.06) {kbdid[p6].mean():.2f}%p  (같은 칸, 결과 = 실거래: -3.50)')
print('월별:', {m: round(kbdid[m], 2) for m in [201905, 201908, 201911, 201912, 202001, 202003, 202006, 202009, 202012, 202106, 202112]})

# ---------- (3) 그림 ----------
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1, GRAY = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#c9c8c2'
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=200, sharey=True)
fig.patch.set_facecolor(SURF)
for ax, (name, (tg, pg, pre)) in zip(axes, gaps.items()):
    ax.set_facecolor(SURF)
    mx = 2 * max(np.sqrt((tg.loc[[m for m in tg.index if m <= 201911]] ** 2).mean()))
    keep = [d for d in pg.columns if pre[d] <= mx]
    idx = [m for m in tg.index if m <= 202112]
    xs = np.arange(len(idx))
    for d in keep:
        ax.plot(xs, pg.loc[idx, d], color=GRAY, lw=0.8, zorder=1)
    for t in tg.columns:
        ax.plot(xs, tg.loc[idx, t], color=S1, lw=0.8, alpha=0.45, zorder=2)
    ax.plot(xs, tg.loc[idx].mean(axis=1), color=S1, lw=2.2, zorder=3)
    b = idx.index(201912)
    ax.axvspan(b - 0.5, idx.index(202006) + 0.5, color='#eef3fb', zorder=0)
    ax.axvline(b - 0.5, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.axhline(0, color=INK2, lw=1)
    ticks = [idx.index(y * 100 + 1) for y in range(2015, 2022)]
    ax.set_xticks(ticks); ax.set_xticklabels([str(y) for y in range(2015, 2022)], fontsize=8.5, color=INK2)
    ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f'{name}', fontsize=10.5, color=INK, loc='left')
    ax.text(b + 1, ax.get_ylim()[0] if False else -14.2, '대책 후\n6개월', fontsize=8, color=INK2, va='bottom')
axes[0].set_ylim(-15, 10)
axes[0].set_ylabel('실제 - 가짜 쌍둥이 (%, 2019.11 = 0)', fontsize=9, color=INK2)
from matplotlib.lines import Line2D
h = [Line2D([], [], color=S1, lw=2.2), Line2D([], [], color=S1, lw=0.8, alpha=0.45), Line2D([], [], color=GRAY, lw=0.8)]
fig.legend(h, ['15~20억, 8개 구 평균', '15~20억, 구별', '가짜 실험 단위 (9~15억 지수)'], loc='upper right', ncol=3, fontsize=8.5,
           frameon=False, labelcolor=INK2)
fig.suptitle('통제집단합성법: 구별 15~20억 지수와 가짜 쌍둥이의 차이', fontsize=11.5, color=INK, x=0.01, ha='left', y=0.98)
fig.text(0.01, 0.01, '0보다 아래 = 쌍둥이보다 덜 오름. 회색 = 도너 하나를 가짜 실험 단위로 놓고 같은 절차를 돌린 결과(대책 전 적합도가 나쁜 것은 제외). '
         'KB 월별 매매 시세, 대책 전 59개월로 가중치를 맞춤.', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.93))
fig.savefig('kb/scm_gaps.png', facecolor=SURF)
print('그림: kb/scm_gaps.png')
