"""집값 구성 요소 탐색 (2019년, 서울, 해제 제외): 면적·층·단지/연식."""
import numpy as np, pandas as pd, statsmodels.formula.api as smf
df = pd.read_csv('공유/서울아파트매매_2018_2021.csv', dtype={'sgg_code': str, 'jibun': str, 'cancel_date': str})
d = df[(df.year == 2019) & (df.cancelled == 0)].copy()
d['lp'] = np.log(d.price_eok); d['la'] = np.log(d.area_m2)

def within(x, cols, g):
    return x[cols] - x.groupby(g)[cols].transform('mean')

print('== 1. 같은 단지 안에서 면적과 가격 ==')
w = d.groupby('complex_id').area_m2.transform('nunique') > 1
x = d[w].copy(); x['g'] = x.complex_id + '_' + x.quarter
z = within(x, ['lp', 'la'], x.g)
b = np.polyfit(z.la, z.lp, 1)[0]
print(f'면적 1% 커지면 가격 {b:.2f}% (1이면 정비례). 단지 {x.complex_id.nunique()}개, 거래 {len(x)}')
# 대표 예: 같은 단지 59/84㎡ 둘 다 있는 곳의 ㎡당 가격 비
x['ab'] = pd.cut(x.area_m2, [0, 62, 70, 80, 90, 110, 140, 400], labels=['~62', '62-70', '70-80', '80-90', '90-110', '110-140', '140+'])
r = within(x.assign(lppm=np.log(x.price_per_m2)), ['lppm'], x.g).lppm.groupby(x.ab, observed=True).mean()
print('같은 단지·분기 평균 대비 ㎡당 가격 차(%):', (np.exp(r) * 100 - 100).round(1).to_dict())

print('\n== 2. 같은 단지·평형·분기 안에서 층 ==')
x = d.copy(); x['g'] = x.unit_id + '_' + x.quarter
x = x[x.groupby('g').lp.transform('size') > 1]
x['fb'] = pd.cut(x.floor, [-10, 1, 2, 3, 5, 10, 15, 20, 30, 100], labels=['1층', '2층', '3층', '4-5층', '6-10층', '11-15층', '16-20층', '21-30층', '31층+'])
m = smf.ols('lp ~ C(fb, Treatment("6-10층")) + C(g)', data=x).fit() if False else None
z = within(x, ['lp'], x.g)
fb = pd.get_dummies(x.fb).astype(float); fb = fb.drop(columns='6-10층')
fbw = fb - fb.groupby(x.g).transform('mean')
coef = np.linalg.lstsq(fbw.values, z.lp.values, rcond=None)[0]
print('6~10층 대비 가격 차(%):', dict(zip(fb.columns, (np.exp(coef) * 100 - 100).round(1))), f'(거래 {len(x)})')
print('층 구간별 거래 수:', x.fb.value_counts().sort_index().to_dict())

print('\n== 3. 같은 동·같은 평형(전용 84~85㎡), 다른 단지 ==')
x = d[d.area_m2.between(83.5, 85.5)].copy()
c = x.groupby(['gu', 'dong', 'complex_id']).agg(ppm=('price_per_m2', 'median'), n=('price_eok', 'size'), build=('build_year', 'first')).reset_index()
c = c[c.n >= 3]
s = c.groupby(['gu', 'dong']).ppm.agg(['size', 'min', 'max', 'median'])
s = s[s['size'] >= 3]; s['max/min'] = (s['max'] / s['min']).round(2)
print(f'단지 3개 이상인 동 {len(s)}개. 동 안 최고/최저 단지 ㎡당 가격 비: 중앙값 {s["max/min"].median():.2f}배, 상위 25% {s["max/min"].quantile(.75):.2f}배')
c['age'] = 2019 - c.build
c['ab'] = pd.cut(c.age, [-1, 5, 10, 15, 20, 25, 30, 60], labels=['0-5년', '6-10년', '11-15년', '16-20년', '21-25년', '26-30년', '31년+'])
c['lppm'] = np.log(c.ppm); c['dd'] = c.gu + c.dong
c = c[c.groupby('dd').lppm.transform('size') > 1]
zz = c.lppm - c.groupby('dd').lppm.transform('mean')
ab = pd.get_dummies(c.ab).astype(float).drop(columns='16-20년'); abw = ab - ab.groupby(c.dd).transform('mean')
coef = np.linalg.lstsq(abw.values, zz.values, rcond=None)[0]
print('같은 동 안에서 16~20년차 대비 ㎡당 가격 차(%):', dict(zip(ab.columns, (np.exp(coef) * 100 - 100).round(1))))
print('연식 구간별 단지 수:', c.ab.value_counts().sort_index().to_dict())
ex = c[c.dd == '동대문구장안동'].sort_values('ppm')[['complex_id', 'build', 'ppm', 'n']]
ex['complex_id'] = ex.complex_id.str.split('_').str[-1]
print('\n예시: 장안동 84~85㎡ 단지별 ㎡당 중앙값(만원)\n', ex.to_string(index=False))
