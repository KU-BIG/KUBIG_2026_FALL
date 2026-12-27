"""대책 전(2018Q1~2019Q4) 상승률 흐름이 집단끼리 나란한가. 같은 단지·평형의 시간 변화만 사용(단위 고정효과 + 층 통제)."""
import numpy as np, pandas as pd
df = pd.read_csv('공유/서울아파트매매_2018_2021.csv', dtype={'sgg_code': str, 'jibun': str, 'cancel_date': str})
d = df[(df.year <= 2019) & (df.cancelled == 0)].copy()
d['lppm'] = d.log_price_per_m2
d['fb'] = pd.cut(d.floor, [-10, 1, 2, 3, 5, 100], labels=['f1', 'f2', 'f3', 'f45', 'f6'])
QS = sorted(d.q.unique()) if 'q' in d else sorted(d.quarter.unique())

def index(x):
    """분기별 지수(%), 2018Q1=0. 단위 내 변화만 사용."""
    x = x[x.groupby('unit_id').lppm.transform('size') > 1]
    X = pd.get_dummies(x.quarter).astype(float).drop(columns='2018Q1')
    X = X.join(pd.get_dummies(x.fb).astype(float).drop(columns='f6'))
    y = x.lppm
    X = X - X.groupby(x.unit_id).transform('mean'); y = y - y.groupby(x.unit_id).transform('mean')
    b = np.linalg.lstsq(X.values, y.values, rcond=None)[0]
    s = pd.Series(b, X.columns)[[q for q in QS if q != '2018Q1']]
    return (np.exp(s) * 100 - 100).round(1), x.unit_id.nunique()

def table(name, groups):
    rows = {}
    for lab, x in groups:
        s, n = index(x); rows[f'{lab} ({n})'] = s
    t = pd.DataFrame(rows).T[['2018Q2', '2018Q3', '2018Q4', '2019Q1', '2019Q2', '2019Q3', '2019Q4']]
    print(f'\n== {name} (2018Q1 대비 누적 상승률 %, 괄호=단지·평형 수) =='); print(t.to_string())

age = 2019 - d.build_year
table('대책 전 가격대(2019 평균가)', [(f'{a}~{b}억', d[(d.p0_eok > a) & (d.p0_eok <= b)]) for a, b in [(0, 6), (6, 9), (9, 12), (12, 15), (15, 18), (18, 25), (25, 100)]])
table('평형', [('~62㎡', d[d.area_m2 <= 62]), ('62~80㎡', d[d.area_m2.between(62, 80, inclusive='right')]),
             ('80~90㎡', d[d.area_m2.between(80, 90, inclusive='right')]), ('90~135㎡', d[d.area_m2.between(90, 135, inclusive='right')]), ('135㎡+', d[d.area_m2 > 135])])
table('연식(2019 기준)', [('0~10년', d[age <= 10]), ('11~20년', d[age.between(11, 20)]), ('21~30년', d[age.between(21, 30)]), ('31년+', d[age >= 31])])
gn = d.gu.isin(['강남구', '서초구', '송파구'])
table('지역', [('강남3구', d[gn]), ('마용성', d[d.gu.isin(['마포구', '용산구', '성동구'])]), ('노도강', d[d.gu.isin(['노원구', '도봉구', '강북구'])]), ('그 외', d[~gn & ~d.gu.isin(['마포구', '용산구', '성동구', '노원구', '도봉구', '강북구'])])])
# 같은 단지 안 작은 평형 vs 국민평형: 둘 다 있는 단지만
cx_small = set(d[d.area_m2 <= 62].complex_id); cx_mid = set(d[d.area_m2.between(80, 90)].complex_id); both = cx_small & cx_mid
b = d[d.complex_id.isin(both)]
table(f'같은 단지 안 평형 비교 (두 평형 다 있는 단지 {len(both)}개)', [('~62㎡', b[b.area_m2 <= 62]), ('80~90㎡', b[b.area_m2.between(80, 90)])])
# 15억 근처, 재건축 연식 여부
near = d[(d.p0_eok > 12) & (d.p0_eok <= 18)]; na = 2019 - near.build_year
table('12~18억 안에서 재건축 연식 여부', [('12~15억, 30년 미만', near[(near.p0_eok <= 15) & (na < 30)]), ('12~15억, 30년+', near[(near.p0_eok <= 15) & (na >= 30)]),
                                     ('15~18억, 30년 미만', near[(near.p0_eok > 15) & (na < 30)]), ('15~18억, 30년+', near[(near.p0_eok > 15) & (na >= 30)])])
