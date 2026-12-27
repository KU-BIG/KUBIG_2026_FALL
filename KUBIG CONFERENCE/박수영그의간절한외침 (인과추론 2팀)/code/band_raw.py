"""1억 단위 줄마다 실제 상승률 그대로 (9억대 대비 아님). 표본은 의심 8과 같다. 서술용."""
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): import step15_exposure as X
x = X.x.copy(); H = {'2018H2': ['2018Q3', '2018Q4'], '2019H1': ['2019Q1', '2019Q2'], '2019H2': ['2019Q3', '2019Q4'], '2020H1': ['2020Q1', '2020Q2']}
def levels(d):                                                          # 집 고정효과 + 층 + 분기 → 분기 수준(로그), 반년은 두 분기 평균
    qs = sorted(d.quarter.unique()); Z = pd.concat([d.log_price_per_m2] + [(d.quarter == q).astype(float).rename(q) for q in qs[1:]] + [(d.fb == f).astype(float).rename(f) for f in ['f1', 'f2', 'f3', 'f45']], axis=1)
    Z = Z - Z.groupby(d.kbunit).transform('mean'); b = np.linalg.lstsq(Z.iloc[:, 1:].values, Z.iloc[:, 0].values, rcond=None)[0]
    s = pd.Series(np.append(0, b[:len(qs) - 1]), qs); return {h: s[v].mean() for h, v in H.items()}
pc = lambda a, b: (np.exp(b - a) - 1) * 100
def table(d, col):
    R = []
    for k, g in d.groupby(col):
        v = levels(g); n = g.groupby('quarter').size()
        R.append({'줄': f'{k}억대', '집': g.kbunit.nunique(), '거래 19H2': int(n.reindex(H['2019H2']).sum()), '거래 20H1': int(n.reindex(H['2020H1']).sum()),
                  '19H1→19H2 (전)': pc(v['2019H1'], v['2019H2']), '19H2→20H1 (후)': pc(v['2019H2'], v['2020H1']), '후 − 전': pc(v['2019H2'], v['2020H1']) - pc(v['2019H1'], v['2019H2']), '18H2→19H1': pc(v['2018H2'], v['2019H1'])})
    return pd.DataFrame(R).round(1)
A = table(x, 'band'); print('분류 2019.11 (지금 쓰는 것)\n', A.to_string(index=False))
s = pd.read_csv('kb/series.csv'); s6 = s[s.ym == 201906].set_index('kbunit').sale
P = X.P; y = P[P.kbunit.isin(s6.index)].copy(); y['p6'] = y.kbunit.map(s6); y = y[(y.p6 > 9) & (y.p6 <= 20)]
n = y[y.quarter <= '2019Q4'].groupby('kbunit').size(); y = y[y.kbunit.map(n).fillna(0) >= 5]; y['band6'] = np.ceil(y.p6).astype(int) - 1
B = table(y, 'band6'); print('\n분류 2019.6 (비교용, 칸 조건 없음)\n', B.to_string(index=False))
for lab, d, c in [('2019.11', x, 'band'), ('2019.6', y, 'band6')]:
    d = d.assign(g=np.where(d[c] >= 15, '15~20억', '9~15억')); print('\n', lab, '두 묶음\n', table(d, 'g').to_string(index=False))
m = s.pivot_table(index='kbunit', columns='ym', values='sale'); u = x.drop_duplicates('kbunit').set_index('kbunit').band
k = m.reindex(u.index); print('\nKB 시세 평균 상승률 %, 19.6→19.11 / 19.11→20.6\n', pd.DataFrame({'전': ((k[201911] / k[201906] - 1) * 100).groupby(u).mean(), '후': ((k[202006] / k[201911] - 1) * 100).groupby(u).mean()}).round(1).T.to_string())
open('kb/줄별_실제상승률.md', 'w', encoding='utf-8').write('# 1억 단위 줄별 실제 상승률 (%, 실거래, 집 고정효과·층 보정, band_raw.py)\n\n## 분류: 2019.11 KB 시세\n\n' + A.to_markdown(index=False) + '\n\n## 비교: 2019.6 KB 시세로 분류(칸 조건 없음)\n\n' + B.to_markdown(index=False) + '\n')
