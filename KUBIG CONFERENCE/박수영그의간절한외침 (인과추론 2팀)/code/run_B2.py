"""B2: kb/B2_사전기록.md의 규칙대로 B를 다듬은 버전. 대책 전 진단만 출력."""
import numpy as np, pandas as pd
import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000],
                    labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)

def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    pre_n = x[x.quarter <= E.BASE].groupby('kbunit').size()
    x = x[x.kbunit.map(pre_n).fillna(0) >= 5]                                   # 규칙 3
    x['cell'] = x.gu + x.dong + x.acls2                                          # 규칙 2
    tcx = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    same = x.apply(lambda r: r.treat == 0 and r.kb_complex in tcx.get(r.cell, set()), axis=1)
    x = x[~same]                                                                 # 규칙 1
    both = x.groupby('cell').treat.agg(lambda s: s.nunique() == 2); x = x[x.cell.map(both)]
    return x

def diag(x):
    b, V = E.event_study(x, x.cell)
    pre = pd.Series({q: b.get(f'T_{q}', np.nan) * 100 for q in E.PRE})
    se = pd.Series({q: np.sqrt(V.loc[f'T_{q}', f'T_{q}']) * 100 if f'T_{q}' in b else np.nan for q in E.PRE})
    return pre, se, E.wald(b, V, E.PRE), E.wald(b, V, E.PRE18), E.wald(b, V, E.PRE19)

x = sample_B2(P)
print(f'칸 {x.cell.nunique()}, 실험군 단위 {x[x.treat==1].kbunit.nunique()}, 대조군 단위 {x[x.treat==0].kbunit.nunique()}, 거래 {len(x)}')
pre, se, p, p18, p19 = diag(x)
rms = np.sqrt((pre ** 2).mean())

rng = np.random.default_rng(7); lab = x.drop_duplicates('kbunit')[['kbunit', 'cell', 'treat']]; sims = []
for i in range(100):
    l2 = lab.copy(); l2['treat'] = l2.groupby('cell').treat.transform(lambda s: rng.permutation(s.values))
    y = x.drop(columns='treat').merge(l2[['kbunit', 'treat']], on='kbunit'); y.index = x.index
    b, V = E.event_study(y, y.cell); sims.append({q: b.get(f'T_{q}', np.nan) * 100 for q in E.PRE})
S = pd.DataFrame(sims); srms = np.sqrt((S ** 2).mean(axis=1))
T = pd.DataFrame({'B2': pre.round(2), 'se': se.round(2), '우연 하한': S.quantile(.025).round(2), '우연 상한': S.quantile(.975).round(2)})
print(T.to_string())
print(f'RMS {rms:.2f} (우연 중앙값 {srms.median():.2f}, 95% {srms.quantile(.95):.2f}, 이보다 큰 비율 {(srms >= rms).mean():.2f})')
print(f'p(전부0) {p:.3f}, p(2018) {p18:.3f}, p(2019) {p19:.3f}')
for reg, m in [('강남3구', x.gn3), ('그 외', ~x.gn3)]:
    z = x[m]; z = z[z.cell.map(z.groupby('cell').treat.nunique() == 2)]
    pr, _, pp, pp18, pp19 = diag(z)
    print(f'{reg}: 칸 {z.cell.nunique()}, 실험 {z[z.treat==1].kbunit.nunique()}, 대조 {z[z.treat==0].kbunit.nunique()}, RMS {np.sqrt((pr**2).mean()):.2f}, p {pp:.3f}/{pp18:.3f}/{pp19:.3f}, 분기별 {pr.round(2).to_dict()}')
x.drop_duplicates('kbunit')[['cell', 'treat', 'kbunit', 'apt', 'kb_area_m2', 'build_year', 'kb1911']].to_csv('kb/B2_units.csv', index=False, encoding='utf-8-sig')
