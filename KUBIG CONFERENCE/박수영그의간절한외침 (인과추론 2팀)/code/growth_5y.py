"""가격대별 반년 상승률, 2017 상반기~2021 하반기 (실거래, 집 고정효과·층 보정). 표본·분류는 의심 8과 같다(2019.11 KB 시세). 서술용."""
import io, contextlib, numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()): import scm_real as R, step15_exposure as X
u = X.x.drop_duplicates('kbunit').set_index('kbunit')
d = pd.concat([R.o, R.P])[['date', 'kbunit', 'floor', 'log_price_per_m2']].dropna(); d = d[d.kbunit.isin(u.index)].copy()
d['date'] = pd.to_datetime(d.date); d['h'] = d.date.dt.year.astype(str) + np.where(d.date.dt.month <= 6, 'H1', 'H2'); d['q'] = d.date.dt.year.astype(str) + 'Q' + d.date.dt.quarter.astype(str)
d = d[d.date >= '2016-01-01']; d['fb'] = pd.cut(d.floor, [-10, 1, 2, 3, 5, 1000], labels=False)
d['g'] = pd.cut(d.kbunit.map(u.kb1911), [9, 11, 13, 15, 17, 20], labels=['9~11억', '11~13억', '13~15억', '15~17억', '17~20억']).astype(str)
def growth(x):
    qs = sorted(x.q.unique()); Z = pd.concat([x.log_price_per_m2] + [(x.q == q).astype(float).rename(q) for q in qs[1:]] + [(x.fb == f).astype(float).rename(f'f{f}') for f in range(4)], axis=1)
    Z = Z - Z.groupby(x.kbunit).transform('mean'); b = np.linalg.lstsq(Z.iloc[:, 1:].values, Z.iloc[:, 0].values, rcond=None)[0]
    s = pd.Series(np.append(0, b[:len(qs) - 1]), qs); h = s.groupby([f'{q[:4]}H{(int(q[-1]) + 1) // 2}' for q in s.index]).mean(); return ((np.exp(h.diff()) - 1) * 100).dropna()
if __name__ == '__main__':
    T = pd.DataFrame({k: growth(x) for k, x in d.groupby('g')})[['9~11억', '11~13억', '13~15억', '15~17억', '17~20억']]; T = T.loc['2017H1':'2021H2']
    N = d.groupby(['h', 'g']).size().unstack()[T.columns]; print('집', u.groupby(pd.cut(u.kb1911, [9, 11, 13, 15, 17, 20])).size().tolist()); print(T.round(1).to_string()); print('\n거래 수\n', N.loc['2016H2':].to_string())
    T.round(3).to_csv('kb/가격대별_반년상승률.csv', encoding='utf-8-sig')
