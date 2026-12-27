"""의심 5: 15억 금지가 없던 달마다 가짜 대책을 놓고 같은 규칙으로 격차를 잰다. 기준: kb/의심5_사전기록.md"""
import glob, numpy as np, pandas as pd, matplotlib
from concurrent.futures import ThreadPoolExecutor
matplotlib.use('Agg'); import matplotlib.pyplot as plt
def rd(f): return pd.read_csv(f, encoding='utf-8-sig', dtype=str, usecols=['sggCd', 'umdNm', 'jibun', 'aptNm', 'excluUseAr', 'floor', 'dealAmount', 'dealYear', 'dealMonth', 'dealDay'])
with ThreadPoolExecutor(4) as ex: o = pd.concat(list(ex.map(rd, sorted(glob.glob('raw_old/*.csv')))))
o = pd.DataFrame({'sgg': o.sggCd.str[:5], 'dong': o.umdNm.str.strip(), 'cx': o.sggCd.str[:5] + '_' + o.umdNm.str.strip() + '_' + o.jibun.fillna('').str.strip() + '_' + o.aptNm.str.strip(),
                  'area': o.excluUseAr.astype(float), 'floor': pd.to_numeric(o.floor, errors='coerce'), 'price': o.dealAmount.str.replace(',', '').astype(float) / 1e4,
                  'date': pd.to_datetime(o.dealYear + '-' + o.dealMonth.str.zfill(2) + '-' + o.dealDay.str.strip().str.zfill(2))})
n = pd.read_csv('공유/서울아파트매매_2018_2021.csv', dtype={'sgg_code': str, 'jibun': str}, usecols=['sgg_code', 'dong', 'complex_id', 'area_m2', 'floor', 'price_eok', 'date'])
n = pd.DataFrame({'sgg': n.sgg_code, 'dong': n.dong, 'cx': n.complex_id, 'area': n.area_m2, 'floor': n.floor, 'price': n.price_eok, 'date': pd.to_datetime(n.date)})
d = pd.concat([o, n], ignore_index=True)
d['unit'] = d.cx + '_' + d.area.round(0).astype(int).astype(str)
d['m'] = d.date.dt.year * 12 + d.date.dt.month - 1
d['abin'] = pd.cut(d.area, [0, 62, 75, 90, 105, 120, 135, 1e4], labels=False)
fadj = pd.cut(d.floor, [-100, 1, 2, 3, 5, 10, 15, 1000], labels=False).map({0: -7.1, 1: -3.6, 2: -2.7, 3: -1.5, 4: 0, 5: 0.7, 6: 1.7}).fillna(0)
d['y'] = np.log(d.price * 1e4 / d.area) * 100 - fadj
U = d.drop_duplicates('unit').set_index('unit')[['sgg', 'dong', 'cx', 'abin']]; U['cell'] = U.sgg + U.dong + '|' + U.abin.astype(str)
Q = [1 - .293, 1 - .111, 1 - .043]
M = lambda y, mo: y * 12 + mo - 1; CUT = pd.Timestamp('2019-12-17')

def cell_did(ch, val='chg'):
    g = ch.groupby(['cell', 'treat'])[val].agg(['mean', 'size']).unstack('treat').dropna()
    if not len(g): return np.nan, 0
    w = 1 / (1 / g['size'][1] + 1 / g['size'][0]); return float(np.average(g['mean'][1] - g['mean'][0], weights=w)), len(g)

def event(T, real=False):
    c = d[(d.m >= T - 24) & (d.m <= T - 13)]; cut = c.price.quantile(Q).values
    s = c.groupby('unit').price.agg(['mean', 'size']); s = s[s['size'] >= 3]
    tr = s.index[(s['mean'] > cut[1]) & (s['mean'] <= cut[2])]; ct = s.index[(s['mean'] > cut[0]) & (s['mean'] <= cut[1])]
    u = pd.concat([U.loc[tr].assign(treat=1), U.loc[ct].assign(treat=0)])
    tcx = u[u.treat == 1].groupby('cell').cx.apply(set)
    u = u[~((u.treat == 0) & [cx in tcx.get(ce, set()) for cx, ce in zip(u.cx, u.cell)])]
    u = u[u.cell.map(u.groupby('cell').treat.nunique() == 2)]
    x = d[d.unit.isin(u.index) & (d.m >= T - 12) & (d.m <= T + 11)].join(u[['cell', 'treat']], on='unit')
    if real: x = x[~((x.m >= T - 6) & (x.m <= T - 1) & (x.date >= CUT))]
    win = lambda a, b: x[(x.m >= a) & (x.m <= b)]
    out = {'T': T, 'real': real, '실험 단위': int((u.treat == 1).sum()), '대조 단위': int((u.treat == 0).sum()), '15억 자리(억)': round(cut[1], 1)}
    pre = win(T - 6, T - 1).groupby('unit').y.mean()
    for k in (3, 6, 12):
        post = win(T, T + k - 1).groupby('unit').y.mean(); ch = (post - pre).dropna().rename('chg').to_frame().join(u[['cell', 'treat']])
        out[f'가격 {k}개월'], out[f'칸 {k}'] = cell_did(ch)
    a = win(T - 12, T - 7).groupby('unit').y.mean(); ch = (pre - a).dropna().rename('chg').to_frame().join(u[['cell', 'treat']]); out['직전 격차'], _ = cell_did(ch)
    cnt = lambda a, b: win(a, b).groupby('unit').size().reindex(u.index, fill_value=0)
    v = pd.DataFrame({'pre': cnt(T - 6, T - 1), 'post': cnt(T, T + 5)}).join(u[['cell', 'treat']]).groupby(['cell', 'treat'])[['pre', 'post']].sum().unstack('treat')
    v = v[(v['pre'] > 0).all(axis=1)]
    lr = np.log((v['post'] + .5) / (v['pre'] + .5)); w = 1 / (1 / (v['pre'][1] + .5) + 1 / (v['pre'][0] + .5))
    out['거래량 6개월(%)'] = float((np.exp(np.average(lr[1] - lr[0], weights=w)) - 1) * 100) if len(v) else np.nan
    return out

fakes = [M(y, mo) for y in range(2008, 2020) for mo in range(1, 13) if M(2008, 1) <= M(y, mo) <= M(2019, 6)]
R = pd.DataFrame([event(T) for T in fakes] + [event(M(2020, 1), real=True)])
R['달'] = (R['T'] // 12).astype(str) + '.' + (R['T'] % 12 + 1).astype(str).str.zfill(2)
R.to_csv('kb/의심5_가짜대책.csv', index=False, encoding='utf-8-sig')
F, real = R[~R.real], R[R.real].iloc[0]
lim = {'가격 3개월': M(2019, 9), '가격 6개월': M(2019, 6), '가격 12개월': M(2018, 12), '거래량 6개월(%)': M(2019, 6)}
rows = []
for col, last in lim.items():
    f = F[F['T'] <= last][col].dropna(); f6 = F[(F['T'] <= last) & ((F['T'] - M(2008, 1)) % 6 == 0)][col].dropna()
    rows.append({'잰 것': col, '진짜': round(real[col], 2), '가짜 수': len(f), '가짜 중앙': round(f.median(), 2), '가짜 5%': round(f.quantile(.05), 2), '가짜 20%': round(f.quantile(.2), 2),
                 '진짜보다 낮거나 같은 가짜 비율': round((f <= real[col]).mean(), 3), '6개월 간격만: 비율': f'{(f6 <= real[col]).mean():.3f} ({len(f6)}개)'})
T1 = pd.DataFrame(rows); print(T1.to_string(index=False))
f = F[F['T'] <= M(2019, 6)].dropna(subset=['직전 격차', '가격 6개월'])
b1, b0 = np.polyfit(f['직전 격차'], f['가격 6개월'], 1); res = f['가격 6개월'] - (b0 + b1 * f['직전 격차']); rr = real['가격 6개월'] - (b0 + b1 * real['직전 격차'])
print(f"\n직전 격차 보정: 기울기 {b1:.2f}, 진짜 직전 격차 {real['직전 격차']:.2f} → 예측 {b0 + b1 * real['직전 격차']:.2f}, 실제 {real['가격 6개월']:.2f}, 차이 {rr:.2f}, "
      f"가짜 차이 중 낮거나 같은 비율 {(res <= rr).mean():.3f} (가짜 5% {res.quantile(.05):.2f}, 20% {res.quantile(.2):.2f}), 상관 {np.corrcoef(f['직전 격차'], f['가격 6개월'])[0, 1]:.2f}")
print('\n진짜 대책 행:', real.drop(['T', 'real']).to_dict())
print('가짜 대책 규모(중앙): 실험', int(F['실험 단위'].median()), '대조', int(F['대조 단위'].median()), '칸', int(F['칸 6'].median()))
print('가짜 6개월 격차가 가장 낮았던 달 5개:', F.nsmallest(5, '가격 6개월')[['달', '가격 6개월', '거래량 6개월(%)', '직전 격차']].round(2).to_dict('records'))
open('kb/의심5_결과.md', 'w', encoding='utf-8').write('# 의심 5 결과 (기준: 의심5_사전기록.md)\n\n' + T1.to_markdown(index=False) + f'\n\n직전 격차 보정: 예측 {b0 + b1 * real["직전 격차"]:.2f}, 실제 {real["가격 6개월"]:.2f}, 가짜 중 비율 {(res <= rr).mean():.3f}\n')

plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
INK2, GRID, SURF, BLUE, CORAL = '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6', '#d85a30'
fig, axes = plt.subplots(2, 1, figsize=(11, 6.6), dpi=200, sharex=True); fig.patch.set_facecolor(SURF)
for ax, col, lab in [(axes[0], '가격 6개월', '가격 격차 (%p)'), (axes[1], '거래량 6개월(%)', '거래량 격차 (%)')]:
    f = F[F['T'] <= M(2019, 6)]; xs = f['T'] / 12
    ax.set_facecolor(SURF); ax.axhline(0, color=INK2, lw=1)
    ax.plot(xs, f[col], color='#9a9993', lw=1.2); ax.scatter(xs, f[col], s=9, color='#9a9993', zorder=3)
    ax.scatter([real['T'] / 12], [real[col]], s=60, color=CORAL, zorder=4, edgecolor=SURF, linewidth=1.2)
    ax.annotate(f'15억 금지 {real[col]:+.1f}', (real['T'] / 12, real[col]), (-8, 8), textcoords='offset points', ha='right', fontsize=8.5, color=CORAL)
    ax.set_ylabel(lab, fontsize=9, color=INK2); ax.tick_params(colors=INK2, length=0); ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_visible(False)
axes[1].set_xticks(range(2008, 2021)); axes[1].set_xticklabels([str(v) for v in range(2008, 2021)], fontsize=8.5)
axes[0].set_title('가짜 대책을 매달 놓았을 때 6개월 격차 (회색) vs 15억 금지 (주황)', fontsize=10.5, loc='left')
fig.text(.01, .005, '값은 "그 시절 15~20억 자리" - "그 시절 9~15억 자리", 같은 동·평형 안 비교. 가로축은 가짜 대책 달.', fontsize=7.5, color=INK2)
fig.tight_layout(rect=(0, .02, 1, 1)); fig.savefig('kb/의심5_가짜대책.png', facecolor=SURF); print('그림 저장')
