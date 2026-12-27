"""의심 8: 1억 단위 줄마다 대책 전 반년 -> 후 반년 상승률(9억대 대비). 15억에서 계단이 있나. 기준: kb/의심8_사전기록.md"""
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
BANDS = list(range(9, 20)); REF = 9
x = P[(P.kb1911 > 9) & (P.kb1911 <= 20)].copy()
x['band'] = np.ceil(x.kb1911).astype(int) - 1                      # 9억 초과 10억 이하 -> 9
pre_n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(pre_n).fillna(0) >= 5]
x['cell'] = x.gu + x.dong + x.acls2
x = x[x.cell.map(x.groupby('cell').band.nunique() >= 2)].copy()
PRE_H = ['2019Q3', '2019Q4']; POST_H = ['2020Q1', '2020Q2']

# ---------- 가격: 줄 × 분기 더미, 집 FE + 칸×분기 FE + 층 ----------
X = pd.DataFrame(index=x.index)
for k in BANDS:
    if k == REF: continue
    for q in E.QS:
        if q != E.BASE: X[f'{k}|{q}'] = ((x.band == k) & (x.quarter == q)).astype(float)
for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
D = E.demean(pd.concat([x.log_price_per_m2.rename('y'), X], axis=1), [x.kbunit.values, (x.cell + '|' + x.quarter).values])
Xd = D.drop(columns='y'); keep = Xd.columns[Xd.std() > 1e-9]; A = Xd[keep].values; y = D.y.values
b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; XtXi = np.linalg.pinv(A.T @ A)
cl = x.kb_complex.values; G = len(np.unique(cl)); N, K = A.shape; meat = np.zeros((K, K))
for g in np.unique(cl):
    m = cl == g; s = A[m].T @ e[m]; meat += np.outer(s, s)
Vp = pd.DataFrame(XtXi @ meat @ XtXi * G / (G - 1) * (N - 1) / (N - K), keep, keep); bp = pd.Series(b, keep)
Lp = pd.DataFrame(0.0, index=BANDS, columns=keep)
for k in BANDS:
    if k == REF: continue
    for q in POST_H: Lp.loc[k, f'{k}|{q}'] += 0.5 if f'{k}|{q}' in keep else 0
    for q in PRE_H:
        if q != E.BASE and f'{k}|{q}' in keep: Lp.loc[k, f'{k}|{q}'] -= 0.5
ep = Lp.values @ bp.values * 100; Cp = Lp.values @ Vp.values @ Lp.values.T * 1e4

# ---------- 거래량: 집 × 반기 건수, 포아송(집 FE + 칸×반기 FE + 줄×후) ----------
u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'band', 'kb_complex']]
cnt = lambda qs: x[x.quarter.isin(qs)].groupby('kbunit').size().reindex(u.index, fill_value=0)
n = pd.concat([u.assign(post=0, n=cnt(PRE_H)), u.assign(post=1, n=cnt(POST_H))]).rename_axis('kbunit').reset_index()
n['cp'] = n.cell + '|' + n.post.astype(str)
n = n[n.groupby('cp').n.transform('sum') > 0]; n = n[n.groupby('kbunit').n.transform('sum') > 0]
n = n[n.groupby('kbunit').post.transform('nunique') == 2].reset_index(drop=True)
Xv = pd.DataFrame({f'{k}|post': ((n.band == k) & (n.post == 1)).astype(float) for k in BANDS if k != REF})
cp = pd.get_dummies(n.cp).astype(float); un = pd.get_dummies(n.kbunit).astype(float)
un = un.drop(columns=u.loc[un.columns].groupby('cell').head(1).index)
Av = np.column_stack([Xv.values, cp.values, un.values]); yv = n.n.values.astype(float)
mu = yv + .5; eta = np.log(mu)
for _ in range(300):
    z = eta + (yv - mu) / mu; XtW = Av.T * mu
    be = np.linalg.lstsq(XtW @ Av + 1e-9 * np.eye(Av.shape[1]), XtW @ z, rcond=None)[0]
    new = np.clip(Av @ be, -15, 10); done = np.abs(np.exp(new) - mu).max() < 1e-7; eta = new; mu = np.exp(eta)
    if done: break
bread = np.linalg.pinv((Av.T * mu) @ Av); clv = n.kb_complex.values; gv = np.unique(clv)
M = np.array([Av[clv == c].T @ (yv - mu)[clv == c] for c in gv]); VV = bread @ (M.T @ M) @ bread * len(gv) / (len(gv) - 1)
kv = Xv.shape[1]; ev = np.r_[0.0, be[:kv]] * 100; Cv = np.zeros((11, 11)); Cv[1:, 1:] = VV[:kv, :kv] * 1e4   # 로그 단위 x100

# ---------- 계단 판정 ----------
def steps(est, C, gap):
    out = []
    for i in range(gap, len(BANDS)):
        a = np.zeros(len(BANDS)); a[i] += 1; a[i - gap] -= 1
        out.append((BANDS[i], float(a @ est), float(np.sqrt(a @ C @ a))))
    return pd.DataFrame(out, columns=['to', 'step', 'se'])
def verdict(est, C):
    r = {}
    for gap, nm in [(1, '주'), (2, '보조')]:
        s = steps(est, C, gap); s15 = s[s.to == 15].iloc[0]
        r[nm] = '계단 있음' if (s15.step == s.step.min()) and (s15.step + 1.96 * s15.se < 0) else '비탈'
        r[f'{nm} 15억 계단'] = f'{s15.step:+.2f} ({s15.step - 1.96 * s15.se:+.2f} ~ {s15.step + 1.96 * s15.se:+.2f})'
        r[f'{nm} 순위'] = f'{int((s.step < s15.step).sum()) + 1}/{len(s)}'
        r[f'{nm} 계단표'] = s
    r['종합'] = r['주'] if r['주'] == r['보조'] else '흐림(경계 문제)'
    xs = np.array(BANDS) + 0.5; a = (xs - xs.mean()) / ((xs - xs.mean()) ** 2).sum()
    r['1억당 기울기'] = f'{a @ est:+.2f} ({a @ est - 1.96 * np.sqrt(a @ C @ a):+.2f} ~ {a @ est + 1.96 * np.sqrt(a @ C @ a):+.2f})'
    return r
vp, vv = verdict(ep, Cp), verdict(ev, Cv)

units = x.groupby('band').kbunit.nunique(); trades = x.groupby('band').size()
T = pd.DataFrame({'줄': [f'{k}억대' for k in BANDS], '집 수': units.reindex(BANDS).values, '거래 수': trades.reindex(BANDS).values,
                  '가격(%p)': np.round(ep, 2), '가격 95%': [f'{a - 1.96 * s:+.1f} ~ {a + 1.96 * s:+.1f}' if s > 0 else '기준' for a, s in zip(ep, np.sqrt(np.diag(Cp)))],
                  '거래량(%)': np.round((np.exp(ev / 100) - 1) * 100, 1),
                  '거래량 95%': [f'{(np.exp((a - 1.96 * s) / 100) - 1) * 100:+.0f} ~ {(np.exp((a + 1.96 * s) / 100) - 1) * 100:+.0f}' if s > 0 else '기준' for a, s in zip(ev, np.sqrt(np.diag(Cv)))]})
print(f'칸 {x.cell.nunique()}, 집 {x.kbunit.nunique()}, 거래 {len(x)}, 거래량 표본 집 {n.kbunit.nunique()}'); print(T.to_string(index=False))
for nm, v in [('가격', vp), ('거래량(로그x100)', vv)]:
    print(f'\n[{nm}] 종합 {v["종합"]} | 주 {v["주"]} 15억 계단 {v["주 15억 계단"]} 순위 {v["주 순위"]} | 보조 {v["보조"]} {v["보조 15억 계단"]} 순위 {v["보조 순위"]} | 기울기 {v["1억당 기울기"]}')
    print(v['주 계단표'].round(2).to_string(index=False))

md = ['# 의심 8 결과 (기준: 의심8_사전기록.md)', '', f'칸 {x.cell.nunique()}, 집 {x.kbunit.nunique()}, 거래 {len(x)}. 거래량 표본 집 {n.kbunit.nunique()}.', '',
      '줄의 값 = 같은 동·평형의 9억대 집과 비교한, 대책 전 반년(2019 하반기) -> 후 반년(2020 상반기) 변화 차이.', '', T.to_markdown(index=False), '']
for nm, v in [('가격', vp), ('거래량 (로그 차이 x100)', vv)]:
    md += [f'## {nm}', '', f'- 종합 판정: **{v["종합"]}**', f'- 주: {v["주"]}, 15억 계단 {v["주 15억 계단"]}, 아래로 큰 순위 {v["주 순위"]}',
           f'- 보조(14억대 건너뛰기): {v["보조"]}, {v["보조 15억 계단"]}, 순위 {v["보조 순위"]}', f'- 1억당 기울기: {v["1억당 기울기"]}', '',
           '이웃 계단(바로 옆 줄과의 차이):', '', v['주 계단표'].assign(to=lambda d: d.to.astype(str) + '억대-' + (d.to - 1).astype(str) + '억대').round(2).to_markdown(index=False), '']
open('kb/의심8_결과.md', 'w', encoding='utf-8').write('\n'.join(md))

# ---------- 그림 ----------
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1, S2 = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#d9822b'
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200); fig.patch.set_facecolor(SURF)
xs = np.arange(len(BANDS))
for ax, est, C, col, ttl, yl, f in [(axs[0], ep, Cp, S1, '가격: 대책 전 반년 -> 후 반년 상승률 차이', '%p', lambda v: v),
                                    (axs[1], ev, Cv, S2, '거래량: 건수 변화 차이 (참고)', '%', lambda v: (np.exp(v / 100) - 1) * 100)]:
    se = np.sqrt(np.diag(C)); ax.set_facecolor(SURF); ax.axhline(0, color=INK2, lw=1)
    ax.axvline(5.5, color=INK2, lw=1, ls=(0, (4, 3))); ax.text(5.6, 0.97, '15억', transform=ax.get_xaxis_transform(), color=INK2, fontsize=8.5, va='top')
    lo, hi = f(est - 1.96 * se), f(est + 1.96 * se); m = f(est)
    ax.errorbar(xs, m, yerr=[m - lo, hi - m], fmt='o', color=col, ecolor=col, elinewidth=2, capsize=0, markersize=6, markeredgecolor=SURF, markeredgewidth=1.2, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([f'{k}' for k in BANDS], color=INK2, fontsize=8.5); ax.set_xlabel('2019.11 KB 시세 (억대)', color=INK2, fontsize=8.5)
    ax.set_ylabel(yl, color=INK2, fontsize=9); ax.set_title(ttl, color=INK, fontsize=10, loc='left')
    ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
fig.text(0.01, 0.01, '각 점 = 같은 동·평형의 9억대 집과 비교한 값, 막대 = 95% 범위. 9억대는 기준(0).', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig('kb/의심8_줄별.png', facecolor=SURF); print('saved')
