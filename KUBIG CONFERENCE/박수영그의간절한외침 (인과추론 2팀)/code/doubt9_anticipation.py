"""의심 9: 미리 움직였나? 기준: kb/의심9_사전기록.md"""
import numpy as np, pandas as pd
import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)]
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]
x = sample_B2(P)

def contrast(b, V, post, base):
    w = pd.Series(0.0, index=b.index)
    for q in post:
        if f'T_{q}' in w: w[f'T_{q}'] += 1 / len(post)
    for q in base:
        if f'T_{q}' in w: w[f'T_{q}'] -= 1 / len(base)
    return float(w @ b), float(np.sqrt(w @ V.values @ w))

# 가격
b, V = E.event_study(x, x.cell); bp = b * 100; Vp = V * 1e4
PREQ = [q for q in E.QS if q < '2019Q3']
ant_p = contrast(bp, Vp, ['2019Q4'], ['2019Q3'])
six4_p = contrast(bp, Vp, ['2020Q1', '2020Q2'], ['2019Q4'])
six3_p = contrast(bp, Vp, ['2020Q1', '2020Q2'], ['2019Q3'])
rms_p = float(np.sqrt(np.mean([contrast(bp, Vp, [q], ['2019Q3'])[0] ** 2 for q in PREQ])))

# 거래량 (분기, 2018Q1~2020Q4)
QV = [q for q in E.QS if '2018Q1' <= q <= '2020Q4']
u = x.drop_duplicates('kbunit').set_index('kbunit')[['cell', 'treat', 'kb_complex']]
n = x[x.quarter.isin(QV)].groupby(['kbunit', 'quarter']).size().unstack(fill_value=0).reindex(index=u.index, columns=QV, fill_value=0).stack().rename('n').reset_index()
n = n.join(u, on='kbunit'); n['cq'] = n.cell + '|' + n.quarter
n = n[n.groupby('cq').n.transform('sum') > 0]; n = n[n.groupby('kbunit').n.transform('sum') > 0].reset_index(drop=True)
Xv = pd.DataFrame({f'T_{q}': ((n.quarter == q) & (n.treat == 1)).astype(float) for q in QV if q != '2019Q4'})
cq = pd.get_dummies(n.cq).astype(float); un = pd.get_dummies(n.kbunit).astype(float)
un = un.drop(columns=u.loc[un.columns].groupby('cell').head(1).index)
Av = np.column_stack([Xv.values, cq.values, un.values]); yv = n.n.values.astype(float)
mu = yv + .5; eta = np.log(mu)
for _ in range(300):
    z = eta + (yv - mu) / mu; XtW = Av.T * mu
    be = np.linalg.lstsq(XtW @ Av + 1e-9 * np.eye(Av.shape[1]), XtW @ z, rcond=None)[0]
    new = np.clip(Av @ be, -15, 10); done = np.abs(np.exp(new) - mu).max() < 1e-7; eta = new; mu = np.exp(eta)
    if done: break
bread = np.linalg.pinv((Av.T * mu) @ Av); clv = n.kb_complex.values; gv = np.unique(clv)
M = np.array([Av[clv == c].T @ (yv - mu)[clv == c] for c in gv]); VV = bread @ (M.T @ M) @ bread * len(gv) / (len(gv) - 1)
kv = Xv.shape[1]; bv = pd.Series(be[:kv], Xv.columns) * 100; Vv = pd.DataFrame(VV[:kv, :kv], Xv.columns, Xv.columns) * 1e4
ant_v = contrast(bv, Vv, ['2019Q4'], ['2019Q3'])
six4_v = contrast(bv, Vv, ['2020Q1', '2020Q2'], ['2019Q4'])
six3_v = contrast(bv, Vv, ['2020Q1', '2020Q2'], ['2019Q3'])
rms_v = float(np.sqrt(np.mean([contrast(bv, Vv, [q], ['2019Q3'])[0] ** 2 for q in PREQ])))
pc = lambda v: (np.exp(v / 100) - 1) * 100

def verdict(a, rms):
    return '미리 움직인 흔적 없음' if (a[0] - 1.96 * a[1] < 0 < a[0] + 1.96 * a[1]) and abs(a[0]) <= rms else '미리 움직였을 수 있음'
ci = lambda t: f'{t[0]:+.2f} ({t[0] - 1.96 * t[1]:+.2f} ~ {t[0] + 1.96 * t[1]:+.2f})'
civ = lambda t: f'{pc(t[0]):+.1f}% ({pc(t[0] - 1.96 * t[1]):+.0f} ~ {pc(t[0] + 1.96 * t[1]):+.0f})'
qrow = pd.DataFrame({'분기': [q for q in E.QS if '2018Q1' <= q <= '2020Q4'],
                     '가격(%p, 3분기 기준)': [round(contrast(bp, Vp, [q], ['2019Q3'])[0], 2) for q in E.QS if '2018Q1' <= q <= '2020Q4'],
                     '거래량(%, 3분기 기준)': [round(pc(contrast(bv, Vv, [q], ['2019Q3'])[0]), 1) for q in QV]})
summ = [f'칸 {x.cell.nunique()}, 비싼 집 {x[x.treat == 1].kbunit.nunique()}, 덜 비싼 집 {x[x.treat == 0].kbunit.nunique()}, 거래 {len(x)}',
        f'가격 미리 움직임(4분기 − 3분기): {ci(ant_p)}, 평소 흔들림 {rms_p:.2f} → **{verdict(ant_p, rms_p)}**',
        f'가격 6개월 격차: 4분기 기준 {ci(six4_p)}, 3분기 기준 {ci(six3_p)}',
        f'거래량 미리 움직임(4분기 − 3분기): {civ(ant_v)}, 평소 흔들림(로그x100) {rms_v:.1f} → **{verdict(ant_v, rms_v)}**',
        f'거래량 6개월: 4분기 기준 {civ(six4_v)}, 3분기 기준 {civ(six3_v)}']
print('\n'.join(summ)); print(qrow.to_string(index=False))
open('kb/의심9_결과.md', 'w', encoding='utf-8').write('# 의심 9 결과 (기준: 의심9_사전기록.md)\n\n' + '\n'.join(f'- {s}' for s in summ) + '\n\n' + qrow.to_markdown(index=False) + '\n')
