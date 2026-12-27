"""가격 구간별 효과 곡선: 같은 동·평형(7단계) 칸 안에서 각 KB 2019.11 가격 구간을 기준 구간(9~12억)과 비교.
15억에서 곡선이 추가로 꺾이는지 본다."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager
import experiments as E
from run_B2 import P

BINS = [6, 9, 12, 15, 18, 21, 25, 35]; LAB = ['6~9', '9~12', '12~15', '15~18', '18~21', '21~25', '25~35']; REF = '9~12'
x = P[(P.kb1911 > 6) & (P.kb1911 <= 35)].copy()
x['bin'] = pd.cut(x.kb1911, BINS, labels=LAB).astype(str)
pre_n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(pre_n).fillna(0) >= 5]
x['cell'] = x.gu + x.dong + x.acls2
x = x[x.cell.map(x.groupby('cell').bin.nunique() >= 2)]

X = pd.DataFrame(index=x.index)
for b in LAB:
    if b == REF: continue
    for q in E.QS:
        if q != E.BASE: X[f'{b}|{q}'] = ((x.bin == b) & (x.quarter == q)).astype(float)
for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
D = E.demean(pd.concat([x.log_price_per_m2.rename('y'), X], axis=1), [x.kbunit.values, (x.cell + '|' + x.quarter).values])
Xd = D.drop(columns='y'); keep = Xd.columns[Xd.std() > 1e-9]; A = Xd[keep].values; y = D.y.values
b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; XtXi = np.linalg.pinv(A.T @ A)
cl = x.kb_complex.values; G = len(np.unique(cl)); N, K = A.shape; meat = np.zeros((K, K))
for g in np.unique(cl):
    m = cl == g; s = A[m].T @ e[m]; meat += np.outer(s, s)
V = pd.DataFrame(XtXi @ meat @ XtXi * G / (G - 1) * (N - 1) / (N - K), keep, keep); b = pd.Series(b, keep)

rows = []
for lab in LAB:
    n_units = x[x.bin == lab].kbunit.nunique()
    if lab == REF:
        rows.append({'구간': lab, '단위': n_units, '6개월 효과': 0.0, 'se': 0.0, '대책 전 RMS': 0.0, 'p(대책 전 0)': np.nan}); continue
    nm = [f'{lab}|{q}' for q in E.POST6 if f'{lab}|{q}' in b]; w = np.ones(len(nm)) / len(nm)
    est = float(w @ b[nm]) * 100; se = float(np.sqrt(w @ V.loc[nm, nm].values @ w)) * 100
    pn = [f'{lab}|{q}' for q in E.PRE if f'{lab}|{q}' in b]
    rms = float(np.sqrt((b[pn] ** 2).mean())) * 100
    from scipy import stats
    st = float(b[pn].values @ np.linalg.pinv(V.loc[pn, pn].values) @ b[pn].values); p = 1 - stats.chi2.cdf(st, len(pn))
    rows.append({'구간': lab, '단위': n_units, '6개월 효과': round(est, 2), 'se': round(se, 2), '대책 전 RMS': round(rms, 2), 'p(대책 전 0)': round(p, 3)})
R = pd.DataFrame(rows); print(f'칸 {x.cell.nunique()}, 단위 {x.kbunit.nunique()}, 거래 {len(x)}'); print(R.to_string(index=False))
R.to_csv('kb/curve.csv', index=False, encoding='utf-8-sig')

# --- 그림 ---
for f in ['Malgun Gothic']:
    plt.rcParams['font.family'] = f
plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1 = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6'
fig, ax = plt.subplots(figsize=(8.6, 4.8), dpi=200); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
xs = np.arange(len(LAB))
ax.axhline(0, color=INK2, lw=1)
for thr, lab_t in [(1.5, '9억\nLTV 축소 시작'), (3.5, '15억\n대출 금지')]:
    ax.axvline(thr, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(thr + 0.06, ax.get_ylim()[1] if False else 1.6, lab_t, color=INK2, fontsize=8.5, va='top')
ax.errorbar(xs, R['6개월 효과'], yerr=1.96 * R.se, fmt='o', color=S1, ecolor=S1, elinewidth=2, capsize=0, markersize=7,
            markeredgecolor=SURF, markeredgewidth=1.5, zorder=3)
for xi, v in zip(xs, R['6개월 효과']):
    ax.text(xi, v + (0.35 if v >= 0 else -0.35), f'{v:+.1f}' if v != 0 else '기준', ha='center', va='bottom' if v >= 0 else 'top', fontsize=8.5, color=INK)
ax.set_xticks(xs); ax.set_xticklabels([l + '억' for l in LAB], color=INK2, fontsize=9)
ax.set_ylabel('대책 후 6개월 상승률 차이 (%p)', color=INK2, fontsize=9)
ax.set_ylim(min(-8, (R['6개월 효과'] - 2.2 * R.se).min() - 0.5), 2)
ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title('KB 2019.11 시세 구간별 대책 후 6개월 효과 (9~12억 대비, 같은 동·평형 안 비교)', color=INK, fontsize=10.5, loc='left')
ax.text(0, -0.17, '점 = 추정치, 막대 = 95% 범위. 단위 고정효과 + 칸×분기 고정효과, 단지 클러스터 표준오차.', transform=ax.transAxes, fontsize=7.5, color=INK2)
fig.tight_layout(); fig.savefig('kb/curve_6m.png', facecolor=SURF)
print('saved kb/curve_6m.png')
