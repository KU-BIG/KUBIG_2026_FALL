"""메타러너: 연식과 강남3구 여부에 따라 효과가 달랐나 (kb/메타러너_사전기록.md).
A. 손계산 (실거래, B2 이벤트 스터디를 묶음별로)
B. T-러너·X-러너 (KB 시세 변화, 9~20억 전체, 같은 구 평균 대비) + 가짜 시점 시험"""
import warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
import experiments as E
warnings.filterwarnings('ignore')
GN3 = ['강남구', '서초구', '송파구']
out = ['# 메타러너 결과: 연식과 강남3구', '', '설계: kb/메타러너_사전기록.md', '']

# ---------------- A. 손계산 (실거래, B2) ----------------
P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000],
                    labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)


def keep_both(x):
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]


def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    pre_n = x[x.quarter <= E.BASE].groupby('kbunit').size()
    x = x[x.kbunit.map(pre_n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tcx = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    same = x.apply(lambda r: r.treat == 0 and r.kb_complex in tcx.get(r.cell, set()), axis=1)
    return keep_both(x[~same])


def six(x):
    b, V = E.event_study(x, x.cell)
    m6, s6 = E.lincomb(b, V, E.POST6)
    return m6 * 100, s6 * 100, E.wald(b, V, E.PRE)


x = sample_B2(P)
by = x.groupby('kbunit').build_year.min(); x['old'] = x.kbunit.map(by) <= 1989
rowsA = []
for name, z in [('B2 전체', x), ('강남3구 칸', x[x.gu.isin(GN3)]), ('그 외 칸', x[~x.gu.isin(GN3)]),
                ('구축끼리 (1989년 이전)', x[x.old]), ('신축끼리 (1990년 이후)', x[~x.old])]:
    z = keep_both(z); m, s, p = six(z)
    rowsA.append({'묶음': name, '칸': z.cell.nunique(), '실험 단위': z[z.treat == 1].kbunit.nunique(), '대조 단위': z[z.treat == 0].kbunit.nunique(),
                  '6개월 효과': round(m, 2), '95% 하한': round(m - 1.96 * s, 2), '95% 상한': round(m + 1.96 * s, 2), '대책 전 전부 0 p': round(p, 3)})
A = pd.DataFrame(rowsA); print(A.to_string(index=False))
out += ['## A. 손계산: 실거래, B2 이벤트 스터디를 묶음별로', '', A.to_markdown(index=False), '']

# ---------------- B. T-러너·X-러너 (KB) ----------------
S = pd.read_csv('kb/series.csv').pivot_table(index='kbunit', columns='ym', values='sale')
U = P.groupby('kbunit').agg(gu=('gu', 'first'), by=('build_year', 'min'), kb=('kb1911', 'first')).reset_index()
U = U[(U.kb > 9) & (U.kb <= 20)].copy()
U['t'] = (U.kb > 15).astype(int); U['gn3'] = U.gu.isin(GN3).astype(int)
for nm, (a, b) in {'real': (201911, 202006), 'fake': (201905, 201911)}.items():
    U[nm] = (np.log(S[b] / S[a]) * 100).reindex(U.kbunit).values
U = U.dropna(subset=['real', 'fake', 'by'])
for nm in ['real', 'fake']:
    U[nm] = U[nm] - U.groupby('gu')[nm].transform('mean')             # 같은 구 평균 대비
U['era'] = pd.cut(U.by, [0, 1989, 1999, 2009, 3000], labels=['~1989', '1990s', '2000s', '2010~'])

ov = pd.crosstab([U.gn3.map({1: '강남3구', 0: '그 외'}), U.era], U.t.map({1: '실험', 0: '대조'}))
print('\n겹침 확인 (단위 수):\n', ov.to_string())
out += ['## B. T-러너·X-러너 (KB 시세 변화 2019.11→2020.06, 같은 구 평균 대비, 9~20억 전체)', '',
        f'단위 {len(U)}개 (실험 {U.t.sum()}, 대조 {(1 - U.t).sum()}).', '', '### 겹침 확인 (강남3구 × 연식대별 단위 수)', '', ov.to_markdown(), '']

# 손계산 2x2 (KB)
def cell2(d, y):
    t, c = d[d.t == 1][y], d[d.t == 0][y]
    return t.mean() - c.mean(), np.sqrt(t.var() / len(t) + c.var() / len(c))

rows = []
for g in (1, 0):
    for old in (True, False):
        d = U[(U.gn3 == g) & ((U.by <= 1989) == old)]
        r, rs = cell2(d, 'real'); f, fs = cell2(d, 'fake')
        rows.append({'지역': '강남3구' if g else '그 외', '연식': '구축 (~1989)' if old else '신축 (1990~)', '실험': int(d.t.sum()), '대조': int((1 - d.t).sum()),
                     '효과 (2019.11→2020.06)': f'{r:.2f} ± {1.96 * rs:.2f}', '가짜 시점 (2019.05→11)': f'{f:.2f} ± {1.96 * fs:.2f}'})
H = pd.DataFrame(rows); print('\n손계산 2×2 (KB):\n', H.to_string(index=False))
out += ['### 손계산 2×2 (KB, 실험 평균 − 대조 평균, ± 95% 폭)', '', H.to_markdown(index=False), '']

Xcols = ['by', 'gn3']
gb = lambda: GradientBoostingRegressor(max_depth=2, n_estimators=150, learning_rate=0.05, min_samples_leaf=25, subsample=0.8, random_state=0)
grid = pd.DataFrame([(y, g) for g in (0, 1) for y in range(1975, 2020)], columns=Xcols)


def t_learner(d, y):
    mA = gb().fit(d[d.t == 1][Xcols], d[d.t == 1][y]); mB = gb().fit(d[d.t == 0][Xcols], d[d.t == 0][y])
    return lambda X: mA.predict(X) - mB.predict(X)


def x_learner(d, y):
    t1, t0 = d[d.t == 1], d[d.t == 0]
    mA = gb().fit(t1[Xcols], t1[y]); mB = gb().fit(t0[Xcols], t0[y])
    tau1 = gb().fit(t1[Xcols], t1[y] - mB.predict(t1[Xcols]))          # 실험군: 실제 − 대조 모델 예측
    tau0 = gb().fit(t0[Xcols], mA.predict(t0[Xcols]) - t0[y])          # 대조군: 실험 모델 예측 − 실제
    ps = LogisticRegression().fit((d[Xcols] - d[Xcols].mean()) / d[Xcols].std(), d.t)
    mu, sd = d[Xcols].mean(), d[Xcols].std()
    def f(X):
        e = ps.predict_proba((X - mu) / sd)[:, 1]
        return e * tau0.predict(X) + (1 - e) * tau1.predict(X)
    return f


rng = np.random.default_rng(0)
curves, groups = {}, []
sub = {'강남3구 구축': (1, True), '강남3구 신축': (1, False), '그 외 구축': (0, True), '그 외 신축': (0, False)}
for lname, learner in [('T-러너', t_learner), ('X-러너', x_learner)]:
    for y in ['real', 'fake']:
        f = learner(U, y); base = f(grid)
        bs, gs = [], []
        for _ in range(200):
            d = U.iloc[rng.integers(0, len(U), len(U))]
            fb = learner(d, y); bs.append(fb(grid)); gs.append([fb(U[(U.gn3 == g) & ((U.by <= 1989) == o)][Xcols]).mean() for g, o in sub.values()])
        bs, gs = np.array(bs), np.array(gs)
        curves[(lname, y)] = (base, np.quantile(bs, .05, axis=0), np.quantile(bs, .95, axis=0))
        for i, (k, (g, o)) in enumerate(sub.items()):
            est = f(U[(U.gn3 == g) & ((U.by <= 1989) == o)][Xcols]).mean()
            groups.append({'방법': lname, '구간': '진짜' if y == 'real' else '가짜 시점', '묶음': k, '평균 효과': round(est, 2),
                           '90% 범위': f'{np.quantile(gs[:, i], .05):.2f} ~ {np.quantile(gs[:, i], .95):.2f}'})
Gt = pd.DataFrame(groups); print('\n학습기 묶음별 평균 효과:\n', Gt.to_string(index=False))
out += ['### T-러너·X-러너: 묶음별 평균 효과 (부트스트랩 200회, 90% 범위)', '', Gt.to_markdown(index=False), '']
open('kb/메타러너_결과.md', 'w', encoding='utf-8').write('\n'.join(out))

# ---------------- 그림 ----------------
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, BLUE, ORANGE, GRAY = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#eb6834', '#a9a8a2'
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), dpi=200, sharey=True); fig.patch.set_facecolor(SURF)
for ax, g, nm in [(axes[0], 0, '그 외 지역'), (axes[1], 1, '강남3구')]:
    ax.set_facecolor(SURF); m = (grid.gn3 == g).values; xs = grid.by[m].values
    for key, col, ls, lab in [(('T-러너', 'real'), BLUE, '-', 'T-러너 (대책 후)'), (('X-러너', 'real'), ORANGE, (0, (5, 2)), 'X-러너 (대책 후)'),
                              (('T-러너', 'fake'), GRAY, '-', '가짜 시점 (대책 전, T-러너)')]:
        b, lo, hi = curves[key]
        if key == ('T-러너', 'real'):
            ax.fill_between(xs, lo[m], hi[m], color='#dbe7f8', zorder=1)
        ax.plot(xs, b[m], color=col, lw=2, ls=ls, label=lab, zorder=3)
    ax.axhline(0, color=INK2, lw=1); ax.axvline(1989.5, color=GRID, lw=1, ls=(0, (3, 3)))
    ax.set_title(nm, fontsize=10.5, color=INK, loc='left')
    ax.set_xlabel('건축연도', fontsize=9, color=INK2)
    ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
axes[0].set_ylabel('효과 (%p, 실험 - 대조)', fontsize=9, color=INK2)
axes[1].legend(loc='lower right', frameon=False, fontsize=8.5, labelcolor=INK2)
fig.suptitle('메타러너: 건축연도·지역별 효과 (KB 시세, 2019.11→2020.06, 같은 구 평균 대비)', fontsize=11, color=INK, x=0.01, ha='left')
fig.text(0.01, 0.01, '파란 띠 = T-러너 부트스트랩 90% 범위. 회색 = 같은 절차를 대책 전 구간(2019.05→11)에 돌린 결과(0 근처여야 정상). 점선 = 1990년.',
         fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 0.94)); fig.savefig('kb/meta_age_gn.png', facecolor=SURF); print('그림: kb/meta_age_gn.png')
