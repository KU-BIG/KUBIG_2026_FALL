"""의심 13: 2022.12.1 15억 대출 금지 해제. 기준: kb/의심13_사전기록.md"""
import glob, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from experiments import demean

GU = {'11110': '종로구', '11140': '중구', '11170': '용산구', '11200': '성동구', '11215': '광진구', '11230': '동대문구', '11260': '중랑구',
      '11290': '성북구', '11305': '강북구', '11320': '도봉구', '11350': '노원구', '11380': '은평구', '11410': '서대문구', '11440': '마포구',
      '11470': '양천구', '11500': '강서구', '11530': '구로구', '11545': '금천구', '11560': '영등포구', '11590': '동작구', '11620': '관악구',
      '11650': '서초구', '11680': '강남구', '11710': '송파구', '11740': '강동구'}
GN = ['강남구', '서초구', '송파구', '용산구']

# ---------- 집 목록과 칸 (거래와 무관하게 먼저) ----------
U = pd.read_csv('kb/units.csv', encoding='utf-8-sig').drop_duplicates('unit_id')
S = pd.read_csv('kb/series_2223.csv', encoding='utf-8-sig')
U['kb2211'] = U.kbunit.map(S[S.ym == 202211].set_index('kbunit').sale)
s_ = U.unit_id.str.split('_'); U['gu'] = s_.str[0].map(GU); U['dong'] = s_.str[1]
U['acls2'] = pd.cut(U.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
U['cell'] = U.gu + U.dong + U.acls2
K = U.drop_duplicates('kbunit')[['kbunit', 'kb_complex', 'gu', 'cell', 'kb2211']].copy()   # 분석 단위 = kbunit

def unit_sample(k):
    tr = (k.kb2211 > 15) & (k.kb2211 <= 20); ct = (k.kb2211 > 9) & (k.kb2211 <= 15)
    x = k[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)]
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)].set_index('kbunit')
def band_sample(k):
    x = k[(k.kb2211 > 9) & (k.kb2211 <= 20)].copy(); x['band'] = np.ceil(x.kb2211).astype(int) - 1
    return x[x.cell.map(x.groupby('cell').band.nunique() >= 2)].set_index('kbunit')
UM, UB = unit_sample(K), band_sample(K)

# ---------- 거래 2021~2023 ----------
files = sorted(glob.glob('raw/*_2021*.csv')) + sorted(glob.glob('raw_new/*.csv'))
r = pd.concat([pd.read_csv(f, dtype=str, encoding='utf-8-sig') for f in files], ignore_index=True)
r = r[r.cdealType.fillna('').str.strip().eq('') & ~r.dealingGbn.fillna('').str.contains('직거래')]
d = pd.DataFrame({'year': r.dealYear.astype(int), 'month': r.dealMonth.astype(int), 'floor': r.floor.astype(int),
                  'area': r.excluUseAr.astype(float), 'price': r.dealAmount.str.replace(',', '').astype(float)})
d['unit_id'] = r.sggCd + '_' + r.umdNm + '_' + r.jibun + '_' + r.aptNm + '_' + d.area.round(0).astype(int).astype(str)
d['y'] = np.log(d.price / d.area)
d['kbunit'] = d.unit_id.map(U.set_index('unit_id').kbunit); d = d.dropna(subset=['kbunit'])
m = (d.year - 2021) * 12 + d.month - 1                      # 2021.1 = 0, 2022.11 = 22
d['bin'] = np.where(m <= 21, (m - 22) // 3, np.where(m >= 23, (m - 23) // 3, 99))
d = d[d.bin.between(-7, 3)].copy()                           # 2021.2 ~ 2023.11, 2022.11 제외
d['fb'] = pd.cut(d.floor, [-10, 1, 2, 3, 5, 1000], labels=['f1', 'f2', 'f3', 'f45', 'f6']).astype(str)
BINS = list(range(-7, 4)); OMIT = -1; BASE = [-2, -1]; POST = [0, 1]; SUPP = [2, 3]; PREB = [-7, -6, -5, -4, -3]
def lab(b):
    s = pd.Timestamp('2022-12-01') + pd.DateOffset(months=3 * b) if b >= 0 else pd.Timestamp('2022-11-01') + pd.DateOffset(months=3 * b)
    e = s + pd.DateOffset(months=2); return f"{s.year % 100}.{s.month}~{e.month}"

def cluster_ols(A, y, cl):
    b, *_ = np.linalg.lstsq(A, y, rcond=None); e = y - A @ b; XtXi = np.linalg.pinv(A.T @ A)
    G = len(np.unique(cl)); N, Kk = A.shape; meat = np.zeros((Kk, Kk))
    for g in np.unique(cl):
        mm = cl == g; s = A[mm].T @ e[mm]; meat += np.outer(s, s)
    return b, XtXi @ meat @ XtXi * G / (G - 1) * (N - 1) / max(N - Kk, 1)

def price_fe(x, groups_bins, dummies):
    X = pd.DataFrame(dummies, index=x.index)
    for f in ['f1', 'f2', 'f3', 'f45']: X[f] = (x.fb == f).astype(float)
    D = demean(pd.concat([x.y.rename('y'), X], axis=1), [x.kbunit.values, (x.cell + '|' + x.bin.astype(str)).values])
    Xd = D.drop(columns='y'); keep = Xd.columns[Xd.std() > 1e-9]
    b, V = cluster_ols(Xd[keep].values, D.y.values, x.kb_complex.values)
    return pd.Series(b, keep) * 100, pd.DataFrame(V, keep, keep) * 1e4

def ppml(n, dummies, unit_info):
    Xv = pd.DataFrame(dummies); cb = pd.get_dummies(n.cb).astype(float); un = pd.get_dummies(n.kbunit).astype(float)
    un = un.drop(columns=unit_info.loc[un.columns].groupby('cell').head(1).index)
    Av = np.column_stack([Xv.values, cb.values, un.values]); yv = n.n.values.astype(float)
    mu = yv + .5; eta = np.log(mu)
    for _ in range(300):
        z = eta + (yv - mu) / mu; XtW = Av.T * mu
        be = np.linalg.lstsq(XtW @ Av + 1e-9 * np.eye(Av.shape[1]), XtW @ z, rcond=None)[0]
        new = np.clip(Av @ be, -15, 10); done = np.abs(np.exp(new) - mu).max() < 1e-7; eta = new; mu = np.exp(eta)
        if done: break
    bread = np.linalg.pinv((Av.T * mu) @ Av); clv = n.kb_complex.values; gv = np.unique(clv)
    M = np.array([Av[clv == c].T @ (yv - mu)[clv == c] for c in gv]); VV = bread @ (M.T @ M) @ bread * len(gv) / (len(gv) - 1)
    kv = Xv.shape[1]; return pd.Series(be[:kv], Xv.columns) * 100, pd.DataFrame(VV[:kv, :kv], Xv.columns, Xv.columns) * 1e4

def counts(x, units, bins):
    n = x.groupby(['kbunit', 'bin']).size().unstack(fill_value=0).reindex(index=units.index, columns=bins, fill_value=0).stack().rename('n').reset_index()
    n = n.join(units[['cell', 'kb_complex'] + [c for c in ['treat', 'band'] if c in units]], on='kbunit'); n['cb'] = n.cell + '|' + n.bin.astype(str)
    n = n[n.groupby('cb').n.transform('sum') > 0]; return n[n.groupby('kbunit').n.transform('sum') > 0].reset_index(drop=True)

# ---------- 대비(contrast) ----------
def w_of(names, post, base):
    w = pd.Series(0.0, index=names)
    for p in post:
        if f'T_{p}' in w: w[f'T_{p}'] += 1 / len(post)
    for q in base:
        if f'T_{q}' in w: w[f'T_{q}'] -= 1 / len(base)
    return w
def w_trend(names):
    """2021.2~2022.10 일곱 구간 값(기준 평균 대비)에 직선을 맞춰 후 두 구간으로 늘인 값 → 6개월 격차에서 뺀다."""
    pre = list(range(-7, 0)); L = {k: w_of(names, [k], BASE) for k in pre + POST}
    xs = np.array(pre, float); xc = xs - xs.mean(); a = xc / (xc ** 2).sum()
    slope = sum(a[i] * L[k] for i, k in enumerate(pre)); icpt = sum(L[k] for k in pre) / len(pre)
    ext = sum(icpt + slope * (p - xs.mean()) for p in POST) / len(POST)
    return w_of(names, POST, BASE) - ext
def est(b, V, w):
    w = w.reindex(b.index, fill_value=0.0); return float(w @ b), float(np.sqrt(w @ V.values @ w))
pc = lambda v: (np.exp(v / 100) - 1) * 100
def verdict(a, t, word):
    sig = lambda e: 1 if e[0] - 1.96 * e[1] > 0 else (-1 if e[0] + 1.96 * e[1] < 0 else 0)
    sa, st = sig(a), sig(t)
    if sa == st == 1: return word[0]
    if sa == st == 0: return '반응 안 보임'
    if sa == st == -1: return '반대로 움직임'
    return '흐림'

# ---------- 메인: 가격 ----------
x = d[d.kbunit.isin(UM.index)].join(UM[['cell', 'treat', 'kb_complex', 'gu']], on='kbunit')
def run_price(x):
    b, V = price_fe(x, None, {f'T_{k}': ((x.bin == k) & (x.treat == 1)).astype(float) for k in BINS if k != OMIT})
    return b, V
def run_vol(x, units):
    n = counts(x, units, BINS)
    return ppml(n, {f'T_{k}': ((n.bin == k) & (n.treat == 1)).astype(float) for k in BINS if k != OMIT}, units), n
bp, Vp = run_price(x)
(bv, Vv), nv = run_vol(x, UM)
P6, PT = est(bp, Vp, w_of(bp.index, POST, BASE)), est(bp, Vp, w_trend(bp.index))
PS = est(bp, Vp, w_of(bp.index, SUPP, BASE))
V6, VT = est(bv, Vv, w_of(bv.index, POST, BASE)), est(bv, Vv, w_trend(bv.index))
VS = est(bv, Vv, w_of(bv.index, SUPP, BASE))
rms_p = float(np.sqrt(np.mean([est(bp, Vp, w_of(bp.index, [k], BASE))[0] ** 2 for k in PREB])))
rms_v = float(np.sqrt(np.mean([est(bv, Vv, w_of(bv.index, [k], BASE))[0] ** 2 for k in PREB])))
vp_ = verdict(P6, PT, ['풀리자 15억 위 집이 상대적으로 올랐다']); vv_ = verdict(V6, VT, ['풀리자 15억 위 집 거래가 상대적으로 늘었다'])

# ---------- 보조: KB 시세 ----------
S['pre'] = S.ym.between(202205, 202210); S['post'] = S.ym.between(202212, 202305)
lk = np.log(S.set_index('kbunit').sale)
kchg = (np.log(S[S.post].groupby('kbunit').sale.mean()) - np.log(S[S.pre].groupby('kbunit').sale.mean())) * 100
def kb_main(units):
    z = units.assign(c=kchg.reindex(units.index)).dropna(subset=['c'])
    D = demean(z[['c', 'treat']].astype(float), [z.cell.values])
    b, V = cluster_ols(D[['treat']].values, D.c.values, z.kb_complex.values); return float(b[0]), float(np.sqrt(V[0, 0]))
KB6 = kb_main(UM)

# ---------- 지역 ----------
reg = []
for nm, msk in [('강남3구·용산', UM.gu.isin(GN)), ('나머지', ~UM.gu.isin(GN))]:
    uu = UM[msk]; xx = x[x.kbunit.isin(uu.index)]
    b1, V1 = run_price(xx); (b2, V2), _ = run_vol(xx, uu)
    reg.append({'지역': nm, '칸': uu.cell.nunique(), '풀린 집': int(uu.treat.sum()), '비교 집': int((1 - uu.treat).sum()),
                '가격 6개월(%p)': est(b1, V1, w_of(b1.index, POST, BASE)), '거래량 6개월(%)': est(b2, V2, w_of(b2.index, POST, BASE)),
                'KB 6개월(%p)': kb_main(uu)})

# ---------- 1억 줄 ----------
BANDS = list(range(9, 20)); REF = 9
xb = d[d.kbunit.isin(UB.index) & d.bin.between(-2, 1)].join(UB[['cell', 'band', 'kb_complex']], on='kbunit')
dm = {f'{k}|{q}': ((xb.band == k) & (xb.bin == q)).astype(float) for k in BANDS if k != REF for q in [-2, 0, 1]}
bb, Vb = price_fe(xb, None, dm)
Lb = pd.DataFrame(0.0, index=BANDS, columns=bb.index)
for k in BANDS:
    if k == REF: continue
    for q in POST:
        if f'{k}|{q}' in bb.index: Lb.loc[k, f'{k}|{q}'] += 0.5
    if f'{k}|-2' in bb.index: Lb.loc[k, f'{k}|-2'] -= 0.5          # 기준 = (-2, -1) 평균, -1은 빠진 구간
eb = Lb.values @ bb.values; Cb = Lb.values @ Vb.values @ Lb.values.T
# 거래량 줄: 집 × (전, 후) 건수
ub = UB.copy(); cb_ = xb.assign(per=(xb.bin >= 0).astype(int)).groupby(['kbunit', 'per']).size().unstack(fill_value=0).reindex(ub.index, fill_value=0)
nb = pd.concat([ub.assign(bin=0, n=cb_.get(0, 0)), ub.assign(bin=1, n=cb_.get(1, 0))]).rename_axis('kbunit').reset_index()
nb['cb'] = nb.cell + '|' + nb.bin.astype(str)
nb = nb[nb.groupby('cb').n.transform('sum') > 0]; nb = nb[nb.groupby('kbunit').n.transform('sum') > 0]
nb = nb[nb.groupby('kbunit').bin.transform('nunique') == 2].reset_index(drop=True)
bvb, Vvb = ppml(nb, {f'{k}|post': ((nb.band == k) & (nb.bin == 1)).astype(float) for k in BANDS if k != REF}, ub)
evb = np.r_[0.0, bvb.values]; Cvb = np.zeros((11, 11)); Cvb[1:, 1:] = Vvb.values
# KB 줄
zb = UB.assign(c=kchg.reindex(UB.index)).dropna(subset=['c'])
Xk = pd.DataFrame({f'B{k}': (zb.band == k).astype(float) for k in BANDS if k != REF}, index=zb.index)
Dk = demean(pd.concat([zb.c, Xk], axis=1), [zb.cell.values])
bk, Vk = cluster_ols(Dk.drop(columns='c').values, Dk.c.values, zb.kb_complex.values)
ek = np.r_[0.0, bk]; Ck = np.zeros((11, 11)); Ck[1:, 1:] = Vk

def steps(e, C, gap):
    out = []
    for i in range(gap, len(BANDS)):
        a = np.zeros(len(BANDS)); a[i] += 1; a[i - gap] -= 1; out.append((BANDS[i], float(a @ e), float(np.sqrt(a @ C @ a))))
    return pd.DataFrame(out, columns=['to', 'step', 'se'])
def step_verdict(e, C):
    r = {}
    for gap, nm in [(1, '주'), (2, '보조')]:
        s = steps(e, C, gap); s15 = s[s.to == 15].iloc[0]
        r[nm] = '계단 있음' if (s15.step == s.step.max()) and (s15.step - 1.96 * s15.se > 0) else '비탈'
        r[f'{nm}값'] = f'{s15.step:+.2f} ({s15.step - 1.96 * s15.se:+.2f} ~ {s15.step + 1.96 * s15.se:+.2f}), 위로 큰 순위 {int((s.step > s15.step).sum()) + 1}/{len(s)}'
        r[f'{nm}표'] = s
    r['종합'] = r['주'] if r['주'] == r['보조'] else '흐림(경계 문제)'
    xs = np.array(BANDS, float); a = (xs - xs.mean()) / ((xs - xs.mean()) ** 2).sum()
    r['기울기'] = f'{a @ e:+.2f} ({a @ e - 1.96 * np.sqrt(a @ C @ a):+.2f} ~ {a @ e + 1.96 * np.sqrt(a @ C @ a):+.2f})'
    return r
sv_p, sv_v, sv_k = step_verdict(eb, Cb), step_verdict(evb, Cvb), step_verdict(ek, Ck)

# ---------- 출력 ----------
ci = lambda t: f'{t[0]:+.2f} ({t[0] - 1.96 * t[1]:+.2f} ~ {t[0] + 1.96 * t[1]:+.2f})'
civ = lambda t: f'{pc(t[0]):+.1f}% ({pc(t[0] - 1.96 * t[1]):+.0f} ~ {pc(t[0] + 1.96 * t[1]):+.0f})'
rows = []
for k in BINS:
    p_ = est(bp, Vp, w_of(bp.index, [k], BASE)); v_ = est(bv, Vv, w_of(bv.index, [k], BASE))
    rows.append({'구간': lab(k), '가격(%p)': round(p_[0], 2), '가격 95%': f'{p_[0] - 1.96 * p_[1]:+.1f} ~ {p_[0] + 1.96 * p_[1]:+.1f}',
                 '거래량(%)': round(pc(v_[0]), 1), '거래량 95%': f'{pc(v_[0] - 1.96 * v_[1]):+.0f} ~ {pc(v_[0] + 1.96 * v_[1]):+.0f}',
                 '풀린 집 거래': int(((x.bin == k) & (x.treat == 1)).sum()), '비교 집 거래': int(((x.bin == k) & (x.treat == 0)).sum())})
T = pd.DataFrame(rows)
summ = [f'칸 {UM.cell.nunique()}, 풀린 집 {int(UM.treat.sum())}, 비교 집 {int((1 - UM.treat).sum())}, 거래 {len(x)} (기준 6개월 {int(x.bin.isin(BASE).sum())}, 후 6개월 {int(x.bin.isin(POST).sum())})',
        f'가격 6개월 격차: {ci(P6)}', f'가격 흐름 보정 격차: {ci(PT)}', f'가격 평소 흔들림(앞선 다섯 구간): {rms_p:.2f}', f'가격 보조 2023.6~11: {ci(PS)}',
        f'**가격 판정: {vp_}**',
        f'거래량 6개월: {civ(V6)}', f'거래량 흐름 보정: {civ(VT)}', f'거래량 평소 흔들림(로그x100): {rms_v:.1f}', f'거래량 보조 2023.6~11: {civ(VS)}',
        f'**거래량 판정: {vv_}**',
        f'KB 시세 6개월 격차(보조): {ci(KB6)}']
for nm, v in [('실거래 가격', sv_p), ('KB 시세', sv_k), ('거래량(로그x100)', sv_v)]:
    summ.append(f'15억 계단 [{nm}]: 종합 **{v["종합"]}** | 주 {v["주"]} {v["주값"]} | 보조 {v["보조"]} {v["보조값"]} | 1억당 기울기 {v["기울기"]}')
R = pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, tuple)}, '가격 6개월(%p)': ci(r['가격 6개월(%p)']),
                   '거래량 6개월(%)': civ(r['거래량 6개월(%)']), 'KB 6개월(%p)': ci(r['KB 6개월(%p)'])} for r in reg])
BT = pd.DataFrame({'줄': [f'{k}억대' for k in BANDS], '집 수': UB.groupby('band').size().reindex(BANDS).values,
                   '거래(기준+후)': xb.groupby('band').size().reindex(BANDS).values,
                   '실거래 가격(%p)': np.round(eb, 2), 'KB 시세(%p)': np.round(ek, 2), '거래량(%)': np.round(pc(evb), 1)})
print('\n'.join(summ)); print(T.to_string(index=False)); print(R.to_string(index=False)); print(BT.to_string(index=False))
for nm, v in [('실거래', sv_p), ('KB', sv_k), ('거래량', sv_v)]:
    print(nm); print(v['주표'].round(2).to_string(index=False))
md = ['# 의심 13 결과: 2022.12.1 해제 (기준: 의심13_사전기록.md)', '', *[f'- {s}' for s in summ], '',
      '## 구간별 (각 값 = 그 3개월의 풀린 집 − 비교 집 차이가 해제 전 6개월보다 얼마나 달라졌나)', '', T.to_markdown(index=False), '',
      '## 지역', '', R.to_markdown(index=False), '', '## 1억 줄 (9억대 대비, 해제 전 6개월 → 후 6개월)', '', BT.to_markdown(index=False), '']
for nm, v in [('실거래 가격', sv_p), ('KB 시세', sv_k), ('거래량 (로그x100)', sv_v)]:
    md += [f'### 이웃 계단 [{nm}]', '', v['주표'].assign(to=lambda q: q.to.astype(str) + '억대-' + (q.to - 1).astype(str) + '억대').round(2).to_markdown(index=False), '']
open('kb/의심13_결과.md', 'w', encoding='utf-8').write('\n'.join(md))

# ---------- 그림 ----------
plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK, INK2, GRID, SURF, S1, S2, S3 = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#d9822b', '#3f9d5a'
fig, axs = plt.subplots(2, 2, figsize=(12, 7.5), dpi=200); fig.patch.set_facecolor(SURF)
def style(ax, ttl, yl):
    ax.set_facecolor(SURF); ax.axhline(0, color=INK2, lw=1); ax.set_title(ttl, color=INK, fontsize=10, loc='left'); ax.set_ylabel(yl, color=INK2, fontsize=9)
    ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
for ax, b_, V_, col, ttl, yl, f in [(axs[0, 0], bp, Vp, S1, '가격: 풀린 집 - 비교 집 (해제 전 6개월 대비)', '%p', lambda v: v),
                                     (axs[1, 0], bv, Vv, S2, '거래량: 풀린 집 - 비교 집 (해제 전 6개월 대비)', '%', pc)]:
    vals = [est(b_, V_, w_of(b_.index, [k], BASE)) for k in BINS]; mm = np.array([v[0] for v in vals]); ss = np.array([v[1] for v in vals])
    xs = np.arange(len(BINS)); style(ax, ttl, yl)
    ax.axvline(BINS.index(0) - 0.5, color=INK2, lw=1, ls=(0, (4, 3))); ax.text(BINS.index(0) - 0.45, 0.97, '해제 12.1', transform=ax.get_xaxis_transform(), color=INK2, fontsize=8, va='top')
    m_, lo, hi = f(mm), f(mm - 1.96 * ss), f(mm + 1.96 * ss)
    ax.errorbar(xs, m_, yerr=[m_ - lo, hi - m_], fmt='o', color=col, ecolor=col, elinewidth=2, capsize=0, markersize=5.5, markeredgecolor=SURF, markeredgewidth=1.2, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([lab(k) for k in BINS], color=INK2, fontsize=7.5, rotation=45)
xs = np.arange(len(BANDS))
for ax, e, C, col, ttl, yl, f in [(axs[0, 1], eb, Cb, S1, '1억 줄: 실거래 가격 (9억대 대비)', '%p', lambda v: v),
                                  (axs[1, 1], ek, Ck, S3, '1억 줄: KB 시세 (9억대 대비)', '%p', lambda v: v)]:
    se = np.sqrt(np.diag(C)); style(ax, ttl, yl)
    ax.axvline(5.5, color=INK2, lw=1, ls=(0, (4, 3))); ax.text(5.6, 0.97, '15억', transform=ax.get_xaxis_transform(), color=INK2, fontsize=8.5, va='top')
    m_, lo, hi = f(e), f(e - 1.96 * se), f(e + 1.96 * se)
    ax.errorbar(xs, m_, yerr=[m_ - lo, hi - m_], fmt='o', color=col, ecolor=col, elinewidth=2, capsize=0, markersize=6, markeredgecolor=SURF, markeredgewidth=1.2, zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([str(k) for k in BANDS], color=INK2, fontsize=8.5); ax.set_xlabel('2022.11 KB 시세 (억대)', color=INK2, fontsize=8.5)
fig.text(0.01, 0.005, '풀린 집 = 2022.11 KB 시세 15~20억, 비교 집 = 9~15억, 같은 동·평형 안 비교. 막대 = 95% 범위. 2022.11 거래·직거래 제외.', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig('kb/의심13_해제.png', facecolor=SURF); print('saved')
