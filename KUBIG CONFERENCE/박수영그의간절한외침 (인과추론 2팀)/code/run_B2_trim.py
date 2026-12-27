"""칸 점검 강건성 (kb/칸점검_사전기록.md 결정 2): 대책 전 KB 흐름이 칸 중앙값에서 10%p 넘게 벗어난 단위를 빼고 B2 재추정."""
import numpy as np, pandas as pd
import experiments as E

P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000],
                    labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)


def sample_B2(df):                                     # run_B2.py와 같은 규칙
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    pre_n = x[x.quarter <= E.BASE].groupby('kbunit').size()
    x = x[x.kbunit.map(pre_n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tcx = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    same = x.apply(lambda r: r.treat == 0 and r.kb_complex in tcx.get(r.cell, set()), axis=1)
    x = x[~same]
    return keep_both(x)


def keep_both(x):
    return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]


def full(x):
    b, V = E.event_study(x, x.cell)
    qs = E.PRE + E.POST
    c = pd.Series({q: b.get(f'T_{q}', np.nan) * 100 for q in qs})
    s = pd.Series({q: np.sqrt(V.loc[f'T_{q}', f'T_{q}']) * 100 if f'T_{q}' in b else np.nan for q in qs})
    m6, s6 = E.lincomb(b, V, E.POST6)
    return c, s, m6 * 100, s6 * 100, E.wald(b, V, E.PRE), E.wald(b, V, E.PRE18), E.wald(b, V, E.PRE19)


def pre_noise(x, n=100, seed=7):
    rng = np.random.default_rng(seed); lab = x.drop_duplicates('kbunit')[['kbunit', 'cell', 'treat']]; sims = []
    for _ in range(n):
        l2 = lab.copy(); l2['treat'] = l2.groupby('cell').treat.transform(lambda s: rng.permutation(s.values))
        y = x.drop(columns='treat').merge(l2[['kbunit', 'treat']], on='kbunit'); y.index = x.index
        b, V = E.event_study(y, y.cell); sims.append({q: b.get(f'T_{q}', np.nan) * 100 for q in E.PRE})
    S = pd.DataFrame(sims)
    return np.sqrt((S ** 2).mean(axis=1))


def cell_spread(x, a='2019Q4', b='2020Q2', n=300, seed=0):
    u = x[x.quarter.isin([a, b])].groupby(['cell', 'kbunit', 'treat', 'quarter']).price_per_m2.mean().unstack('quarter').dropna()
    u['chg'] = np.log(u[b] / u[a]) * 100; u = u.reset_index()[['cell', 'kbunit', 'treat', 'chg']]

    def did(v):
        g = v.groupby(['cell', 'treat']).chg.agg(['mean', 'size']).unstack('treat').dropna()
        d = g['mean'][1] - g['mean'][0]; w = 1 / (1 / g['size'][1] + 1 / g['size'][0])
        m = np.average(d, weights=w)
        return d, w, m, np.sqrt(np.average((d - m) ** 2, weights=w))
    d, w, m, sd = did(u)
    rng = np.random.default_rng(seed); sds = []
    for _ in range(n):
        v = u.copy(); v['treat'] = v.groupby('cell').treat.transform(lambda s: rng.permutation(s.values)); sds.append(did(v)[3])
    se = np.sqrt(np.sum(w ** 2 * (d - m) ** 2)) / w.sum()
    return {'칸 수': len(d), '가중 평균': m, '평균의 95% 범위': f'{m - 1.96 * se:.1f} ~ {m + 1.96 * se:.1f}', '음수인 칸': (d < 0).mean(),
            '칸별 퍼짐': sd, '우연만의 퍼짐': np.median(sds)}


aud = pd.read_csv('kb/cell_audit_units.csv')
flag = set(aud.loc[aud.dev.abs() > 10, 'kbunit'])
x0 = sample_B2(P)
x1 = keep_both(x0[~x0.kbunit.isin(flag)])

rows, cells = [], []
for name, x in [('B2 메인', x0), ('튀는 단위 제외', x1)]:
    c, s, m6, s6, p, p18, p19 = full(x)
    pre = c[E.PRE]; rms = np.sqrt((pre ** 2).mean()); nz = pre_noise(x)
    rows.append({'버전': name, '칸': x.cell.nunique(), '실험 단위': x[x.treat == 1].kbunit.nunique(), '대조 단위': x[x.treat == 0].kbunit.nunique(),
                 '거래': len(x), '대책 전 흔들림(RMS)': round(rms, 2), '우연 95%': round(nz.quantile(.95), 2),
                 'p(전부0)': round(p, 3), 'p(2018)': round(p18, 3), 'p(2019)': round(p19, 3),
                 '6개월 효과': round(m6, 2), '95% 하한': round(m6 - 1.96 * s6, 2), '95% 상한': round(m6 + 1.96 * s6, 2)})
    cells.append({'버전': name, **{k: (round(v, 2) if isinstance(v, float) else v) for k, v in cell_spread(x).items()}})
    print(name, '분기별:', c.round(2).to_dict())

R, C = pd.DataFrame(rows), pd.DataFrame(cells)
print(R.to_string(index=False)); print(C.to_string(index=False))
excl = aud[aud.kbunit.isin(flag)].sort_values('dev')[['cell', 'apt', 'treat', 'by', 'kb', 'g', 'cell_med', 'dev', 'kb_moves', 'rt_g']]
md = ['# 칸 점검 강건성 결과', '', '설계: kb/칸점검_사전기록.md 결정 2. 대책 전 2년 KB 상승률이 칸 중앙값에서 10%p 넘게 벗어난 단위 제외.', '',
      '## 대책 전 진단과 6개월 효과', '', R.to_markdown(index=False), '', '## 칸별 숫자 (2019Q4 → 2020Q2)', '', C.to_markdown(index=False), '',
      f'## 뺀 단위 {len(flag)}개', '', excl.round(1).to_markdown(index=False)]
open('kb/칸점검_결과.md', 'w', encoding='utf-8').write('\n'.join(md))
