"""의심 2: 뷰·인테리어·흥정처럼 측정 못 하는 것이 값을 얼마나 벌리나?
같은 단지·평형·같은 달에 팔린 집끼리의 값 차이(대책 전 2018.01~2019.11)로 잰다. 해제 거래 제외."""
import numpy as np, pandas as pd
P = pd.read_csv('kb/panel.csv', dtype={'jibun': str, 'sgg_code': str, 'cancel_date': str}, low_memory=False)
P['ym'] = P.year * 100 + P.month
P = P[(P.ym <= 201911) & (P.cancelled != 1) & (P.kb1911 > 9) & (P.kb1911 <= 20)].copy()
P['y'] = np.log(P.price_per_m2) * 100
P['g'] = P.kbunit + '|' + P.ym.astype(str)
P = P[P.groupby('g').g.transform('size') >= 2].copy()
P['fb'] = pd.cut(P.floor, [-10, 1, 2, 3, 5, 10, 15, 100], labels=['1층 이하', '2층', '3층', '4~5층', '6~10층', '11~15층', '16층+']).astype(str)
n, G = len(P), P.g.nunique()
d = P.y - P.groupby('g').y.transform('mean')
sd = np.sqrt((d ** 2).sum() / (n - G))
F = pd.get_dummies(P.fb).astype(float).drop(columns='6~10층')
Fd = F - F.groupby(P.g).transform('mean')
b, *_ = np.linalg.lstsq(Fd.values, d.values, rcond=None)
e = d - Fd.values @ b
sd2 = np.sqrt((e ** 2).sum() / (n - G - F.shape[1]))
print(f'거래 {n}, 단지·평형·월 묶음 {G}')
print(f'같은 단지·평형·월 안의 흩어짐(표준편차): {sd:.1f}%  | 층 보정 후 {sd2:.1f}%  | 층이 설명하는 비율 {1 - sd2**2 / sd**2:.0%}')
print('6~10층 대비 값 차이(%):', pd.Series(b, F.columns).round(1).to_dict())
r = P.groupby('g').y.agg(lambda s: s.max() - s.min()); k = P.groupby('g').size()
print('한 달 3건 이상 묶음의 최고-최저 차이(%): 중앙값', round(r[k >= 3].median(), 1), '90% 지점', round(r[k >= 3].quantile(.9), 1), '묶음 수', int((k >= 3).sum()))
for m in (1, 4, 9, 25):
    print(f'거래 {m}건 평균의 흔들림 ±{sd2 / np.sqrt(m):.1f}%')
z = P[P.apt.str.contains('잠실엘스') & P.area_m2.between(84, 85.5)]
top = z.groupby('ym').size().sort_values(ascending=False).head(3); print('\n잠실엘스 84㎡ 거래 많은 달', top.to_dict())
for ym in [top.index[0]]:
    print(z[z.ym == ym].sort_values('price_eok')[['date', 'floor', 'price_eok', 'area_m2']].to_string(index=False))
