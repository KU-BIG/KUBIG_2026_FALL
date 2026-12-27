"""의심 7 (코로나): 두 달 구간마다 비싼 집 - 덜 비싼 집 격차. 기준: kb/의심7_코로나_사전기록.md"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
P['date'] = pd.to_datetime(P.date)
P = P[~((P.date >= '2019-12-17') & (P.date <= '2019-12-31'))]
def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)]
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]
x = sample_B2(P)
x['bin'] = x.date.dt.year.astype(str) + '-' + ((x.date.dt.month - 1) // 2 * 2 + 1).astype(str).str.zfill(2)   # '2020-01' = 1~2월
BINS = sorted(x.bin.unique()); OMIT = '2019-11'
BASE3 = ['2019-07', '2019-09', '2019-11']; POST3 = ['2020-01', '2020-03', '2020-05']; PREB = [b for b in BINS if b <= '2019-05']
lab = lambda b: f"{b[2:4]}.{int(b[5:])}~{int(b[5:]) + 1}월"

# ---------- 가격 ----------
X = pd.DataFrame({f'T_{b}': ((x.bin == b) & (x.treat == 1)).astype(float) for b in BINS if b != OMIT}, index=x.index)
for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
D = E.demean(pd.concat([x.log_price_per_m2.rename('y'), X], axis=1), [x.kbunit.values, (x.cell + '|' + x.bin).values])
Xd = D.drop(columns='y'); keep = Xd.columns[Xd.std() > 1e-9]; A = Xd[keep].values; y = D.y.values
b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; XtXi = np.linalg.pinv(A.T @ A)
cl = x.kb_complex.values; G = len(np.unique(cl)); N, K = A.shape; meat = np.zeros((K, K))
for g in np.unique(cl):
    m = cl == g; s = A[m].T @ e[m]; meat += np.outer(s, s)
bp = pd.Series(b, keep) * 100; Vp = pd.DataFrame(XtXi @ meat @ XtXi * G / (G - 1) * (N - 1) / (N - K), keep, keep) * 1e4
def contrast(bv, V, post, base):
    w = pd.Series(0.0, index=bv.index)
    for p_ in post:
        if f'T_{p_}' in w: w[f'T_{p_}'] += 1 / len(post)
    for q in base:
        if f'T_{q}' in w: w[f'T_{q}'] -= 1 / len(base)
    return float(w @ bv), float(np.sqrt(w @ V.values @ w))

# ---------- 거래량 (2019~2020) ----------
xv = x[x.date.dt.year.isin([2019, 2020])]; BV = sorted(xv.bin.unique())
u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'treat', 'kb_complex']]
n = xv.groupby(['kbunit', 'bin']).size().unstack(fill_value=0).reindex(index=u.index, columns=BV, fill_value=0).stack().rename('n').reset_index()
n = n.join(u, on='kbunit'); n['cb'] = n.cell + '|' + n.bin
n = n[n.groupby('cb').n.transform('sum') > 0]; n = n[n.groupby('kbunit').n.transform('sum') > 0].reset_index(drop=True)
Xv = pd.DataFrame({f'T_{b_}': ((n.bin == b_) & (n.treat == 1)).astype(float) for b_ in BV if b_ != OMIT})
cb = pd.get_dummies(n.cb).astype(float); un = pd.get_dummies(n.kbunit).astype(float)
un = un.drop(columns=u.loc[un.columns].groupby('cell').head(1).index)
Av = np.column_stack([Xv.values, cb.values, un.values]); yv = n.n.values.astype(float)
mu = yv + .5; eta = np.log(mu)
for _ in range(300):
    z = eta + (yv - mu) / mu; XtW = Av.T * mu
    be = np.linalg.lstsq(XtW @ Av + 1e-9 * np.eye(Av.shape[1]), XtW @ z, rcond=None)[0]
    new = np.clip(Av @ be, -15, 10); done = np.abs(np.exp(new) - mu).max() < 1e-7; eta = new; mu = np.exp(eta)
    if done: break
bread = np.linalg.pinv((Av.T * mu) @ Av); clv = n.kb_complex.values; gv = np.unique(clv)
M = np.array([Av[clv == c].T @ (yv - mu)[clv == c] for c in gv]); VV = bread @ (M.T @ M) @ bread * len(gv) / (len(gv) - 1)
kv = Xv.shape[1]; bv = pd.Series(be[:kv], Xv.columns) * 100; Vv = pd.DataFrame(VV[:kv, :kv], Xv.columns, Xv.columns) * 1e4
pc = lambda v: (np.exp(v / 100) - 1) * 100

# ---------- 표 ----------
rows = []
for b_ in BINS:
    if b_ < '2018-01' or b_ > '2020-11': continue
    m_, s_ = contrast(bp, Vp, [b_], BASE3)
    r = {'구간': lab(b_), '가격(%p)': round(m_, 2), '가격 95%': f'{m_ - 1.96 * s_:+.1f} ~ {m_ + 1.96 * s_:+.1f}',
         '비싼 집 거래': int(((x.bin == b_) & (x.treat == 1)).sum()), '덜 비싼 집 거래': int(((x.bin == b_) & (x.treat == 0)).sum())}
    if b_ in BV:
        mv, sv = contrast(bv, Vv, [b_], BASE3); r['거래량(%)'] = round(pc(mv), 1); r['거래량 95%'] = f'{pc(mv - 1.96 * sv):+.0f} ~ {pc(mv + 1.96 * sv):+.0f}'
    rows.append(r)
T = pd.DataFrame(rows)
six = contrast(bp, Vp, POST3, BASE3); jf = contrast(bp, Vp, ['2020-01'], BASE3); late = contrast(bp, Vp, ['2020-03', '2020-05'], BASE3)
pre_vals = np.array([contrast(bp, Vp, [b_], BASE3)[0] for b_ in PREB]); rms = float(np.sqrt((pre_vals ** 2).mean()))
jfv = contrast(bv, Vv, ['2020-01'], BASE3); mav = contrast(bv, Vv, ['2020-03'], BASE3); sixv = contrast(bv, Vv, POST3, BASE3)
pre_v = np.array([contrast(bv, Vv, [b_], BASE3)[0] for b_ in BV if b_ <= '2019-05']); rmsv = float(np.sqrt((pre_v ** 2).mean()))
ci = lambda t: f'{t[0]:+.2f} ({t[0] - 1.96 * t[1]:+.2f} ~ {t[0] + 1.96 * t[1]:+.2f})'
civ = lambda t: f'{pc(t[0]):+.1f}% ({pc(t[0] - 1.96 * t[1]):+.0f} ~ {pc(t[0] + 1.96 * t[1]):+.0f})'
if jf[0] <= 0.5 * six[0] and jf[0] + 1.96 * jf[1] < 0 and six[0] < 0: verdict = '코로나는 주원인 아님'
elif jf[0] - 1.96 * jf[1] < 0 < jf[0] + 1.96 * jf[1] and jf[0] > 0.5 * six[0] and late[0] + 1.96 * late[1] < 0: verdict = '코로나 시기에 생김'
else: verdict = '흐림'
vol1 = '비싼 집 거래는 코로나 전부터 더 줄었다' if jfv[0] + 1.96 * jfv[1] < 0 else '1~2월 거래량 격차는 0과 구분 안 됨'
vol2 = '코로나는 둘 다 같이 눌렀다(3~4월 격차 0 근처)' if mav[0] - 1.96 * mav[1] < 0 < mav[0] + 1.96 * mav[1] else '3~4월에도 격차가 0과 구분됨'
summ = [f'칸 {x.cell.nunique()}, 비싼 집 {x[x.treat == 1].kbunit.nunique()}, 덜 비싼 집 {x[x.treat == 0].kbunit.nunique()}, 거래 {len(x)}. 거래량 표본 집 {n.kbunit.nunique()}.',
        f'가격 6개월 격차: {ci(six)}', f'가격 1~2월: {ci(jf)}', f'가격 3~6월: {ci(late)}', f'가격 대책 전 평소 흔들림(두 달 구간, 2018.1~2019.6): {rms:.2f}',
        f'**가격 판정: {verdict}**', f'거래량 6개월: {civ(sixv)}, 1~2월: {civ(jfv)}, 3~4월: {civ(mav)}, 대책 전 평소 흔들림(로그x100): {rmsv:.1f}',
        f'**거래량: {vol1}; {vol2}**']
print('\n'.join(summ)); print(T.to_string(index=False))
open('kb/의심7_코로나_결과.md', 'w', encoding='utf-8').write('# 의심 7 코로나 결과 (기준: 의심7_코로나_사전기록.md)\n\n' + '\n'.join(f'- {s}' for s in summ) +
    '\n\n각 구간 값 = 그 두 달 동안의 (비싼 집 - 덜 비싼 집) 차이가 대책 전 반년(2019.7~12.16)보다 얼마나 달라졌나.\n\n' + T.to_markdown(index=False) + '\n')

# ---------- 그림 ----------
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1, S2 = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#d9822b'
show = [b_ for b_ in BINS if '2019-01' <= b_ <= '2020-11']
fig, axs = plt.subplots(2, 1, figsize=(10, 7), dpi=200, sharex=True); fig.patch.set_facecolor(SURF)
for ax, bb, VVv, col, ttl, yl, f, src in [(axs[0], bp, Vp, S1, '가격: 비싼 집 - 덜 비싼 집 차이 (대책 전 반년 대비)', '%p', lambda v: v, BINS),
                                         (axs[1], bv, Vv, S2, '거래량: 비싼 집 - 덜 비싼 집 건수 차이 (대책 전 반년 대비, 참고)', '%', pc, BV)]:
    xs = np.arange(len(show)); vals = [contrast(bb, VVv, [b_], BASE3) for b_ in show]
    m_ = np.array([v[0] for v in vals]); s_ = np.array([v[1] for v in vals]); mm, lo, hi = f(m_), f(m_ - 1.96 * s_), f(m_ + 1.96 * s_)
    ax.set_facecolor(SURF); ax.axhline(0, color=INK2, lw=1)
    i0 = show.index('2020-01'); ax.axvline(i0 - 0.5, color=INK2, lw=1, ls=(0, (4, 3))); ax.text(i0 - 0.45, 0.97, '대책', transform=ax.get_xaxis_transform(), color=INK2, fontsize=8, va='top')
    i1 = show.index('2020-03'); ax.axvspan(i1 - 0.5, i1 + 0.5, color='#eeeeea', zorder=0); ax.text(i1 - 0.45, 0.97, '코로나', transform=ax.get_xaxis_transform(), color=INK2, fontsize=8, va='top')
    ax.errorbar(xs, mm, yerr=[mm - lo, hi - mm], fmt='o', color=col, ecolor=col, elinewidth=2, capsize=0, markersize=5.5, markeredgecolor=SURF, markeredgewidth=1.2, zorder=3)
    ax.set_title(ttl, color=INK, fontsize=10, loc='left'); ax.set_ylabel(yl, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
axs[1].set_xticks(np.arange(len(show))); axs[1].set_xticklabels([lab(b_) for b_ in show], color=INK2, fontsize=7.5, rotation=45)
fig.text(0.01, 0.005, '비싼 집 = 2019.11 KB 시세 15~20억, 덜 비싼 집 = 9~15억, 같은 동·평형 안 비교. 막대 = 95% 범위. 2019.12.17~31 거래 제외.', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig('kb/의심7_코로나.png', facecolor=SURF); print('saved')
