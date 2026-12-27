"""의심 1: 집값은 금액으로 오르나, 비율로 오르나? 대책 전 KB 시세만 사용.
시작 시점 시세로 묶고, 이후 오른 금액과 오른 비율을 비교한다.
표본은 '2019년 평균 거래가 7~25억'으로 뽑혔으므로, 이 조건에 잘리지 않는 시작 가격대만 본다."""
import glob, json, numpy as np, pandas as pd
rows = []
for f in glob.glob('kb/raw_hist/*.json'):
    d = json.load(open(f, encoding='utf-8'))
    rows += [{'kbunit': d['kbunit'], 'ym': int(k), 'sale': v['매매일반거래가'] / 1e4} for k, v in d['series'].items() if v.get('매매일반거래가')]
S = pd.concat([pd.DataFrame(rows), pd.read_csv('kb/series.csv')[['kbunit', 'ym', 'sale']]]).drop_duplicates(['kbunit', 'ym'])
W = S.pivot_table(index='kbunit', columns='ym', values='sale')
for a, b, bins in [(201501, 201911, [5, 6, 7, 8, 10, 13]), (201711, 201911, [7, 8, 9, 10, 12, 15])]:
    z = W[[a, b]].dropna(); z.columns = ['s', 'e']
    print(f'\n== {a} -> {b}, 전체 단위 {len(z)}, 시작가 분포 {z.s.quantile([.05,.5,.95]).round(1).tolist()}')
    z['amt'] = z.e - z.s; z['pct'] = (z.e / z.s - 1) * 100
    z = z[(z.s > bins[0]) & (z.s <= bins[-1])].copy()
    z['bin'] = pd.cut(z.s, bins)
    t = z.groupby('bin', observed=True).agg(n=('s', 'size'), start=('s', 'mean'), amt=('amt', 'mean'), amt_med=('amt', 'median'), pct=('pct', 'mean'), pct_med=('pct', 'median'), end_min=('e', 'min'), end_max=('e', 'max'))
    print(t.round(2).to_string())
    y = np.log(z.amt[z.amt > 0]); x = np.log(z.s[z.amt > 0])
    B = np.polyfit(x, y, 1)
    rng = np.random.default_rng(0); bs = []
    for _ in range(1000):
        i = rng.integers(0, len(x), len(x)); bs.append(np.polyfit(x.values[i], y.values[i], 1)[0])
    print('기울기(0=금액으로, 1=비율로):', round(B[0], 2), '95%', np.quantile(bs, [.025, .975]).round(2), '| 하락 단위 수', int((z.amt <= 0).sum()))
