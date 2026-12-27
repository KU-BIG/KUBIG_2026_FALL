"""팀 공통 데이터 생성: raw/ → 공유/서울아파트매매_2018_2021.csv
원본 거래는 지우지 않고(해제 거래 포함) 분석에 필요한 열만 덧붙인다."""
import glob, numpy as np, pandas as pd

GU = {'11110': '종로구', '11140': '중구', '11170': '용산구', '11200': '성동구', '11215': '광진구',
      '11230': '동대문구', '11260': '중랑구', '11290': '성북구', '11305': '강북구', '11320': '도봉구',
      '11350': '노원구', '11380': '은평구', '11410': '서대문구', '11440': '마포구', '11470': '양천구',
      '11500': '강서구', '11530': '구로구', '11545': '금천구', '11560': '영등포구', '11590': '동작구',
      '11620': '관악구', '11650': '서초구', '11680': '강남구', '11710': '송파구', '11740': '강동구'}

r = pd.concat([pd.read_csv(f, dtype=str) for f in sorted(glob.glob('raw/*.csv'))], ignore_index=True)
d = pd.DataFrame({
    'gu': r.sggCd.map(GU), 'sgg_code': r.sggCd, 'dong': r.umdNm, 'jibun': r.jibun, 'apt': r.aptNm,
    'area_m2': r.excluUseAr.astype(float), 'floor': r.floor.astype(int), 'build_year': r.buildYear.astype(int),
    'year': r.dealYear.astype(int), 'month': r.dealMonth.astype(int), 'day': r.dealDay.astype(int),
    'price_eok': r.dealAmount.str.replace(',', '').astype(float) / 1e4,
    'cancelled': r.cdealType.fillna('').str.strip().ne('').astype(int),
    'cancel_date': r.cdealDay.fillna(''),
    'land_lease': (r.landLeaseholdGbn == 'Y').astype(int),
})
d['date'] = pd.to_datetime(dict(year=d.year, month=d.month, day=d.day)).dt.strftime('%Y-%m-%d')
d['quarter'] = d.year.astype(str) + 'Q' + ((d.month - 1) // 3 + 1).astype(str)
d['price_per_m2'] = (d.price_eok * 1e4 / d.area_m2).round(1)   # 만원/㎡
d['log_price_per_m2'] = np.log(d.price_per_m2).round(5)
d['age'] = d.year - d.build_year
d['complex_id'] = d.sgg_code + '_' + d.dong + '_' + d.jibun + '_' + d.apt
d['unit_id'] = d.complex_id + '_' + d.area_m2.round(0).astype(int).astype(str)

ym = d.year * 100 + d.month
pre = d[(ym >= 201901) & (ym <= 201911) & (d.cancelled == 0)].groupby('unit_id').price_eok.agg(p0_eok='mean', p0_n='size')
d = d.join(pre, on='unit_id')
d['p0_eok'] = d.p0_eok.round(3); d['p0_n'] = d.p0_n.fillna(0).astype(int)

cols = ['date', 'year', 'month', 'quarter', 'gu', 'sgg_code', 'dong', 'jibun', 'apt', 'complex_id', 'unit_id',
        'area_m2', 'floor', 'build_year', 'age', 'price_eok', 'price_per_m2', 'log_price_per_m2',
        'p0_eok', 'p0_n', 'cancelled', 'cancel_date', 'land_lease']
d = d[cols].sort_values(['date', 'sgg_code', 'apt', 'area_m2', 'floor']).reset_index(drop=True)
d.to_csv('공유/서울아파트매매_2018_2021.csv', index=False, encoding='utf-8-sig')
print('saved', d.shape)
