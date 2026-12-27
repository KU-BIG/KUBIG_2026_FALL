"""해제(2022.12.1) 분석용 데이터 준비: raw_new/(2022~2023 실거래) + kb/raw_2223/(KB 시세) → kb/panel_2223.csv, kb/series_2223.csv
분석은 하지 않는다. 거래를 기존 단위(kb/units.csv)에 붙이고, 2022.11 KB 시세로 구간만 달아 둔다."""
import glob, json, numpy as np, pandas as pd

GU = {'11110': '종로구', '11140': '중구', '11170': '용산구', '11200': '성동구', '11215': '광진구',
      '11230': '동대문구', '11260': '중랑구', '11290': '성북구', '11305': '강북구', '11320': '도봉구',
      '11350': '노원구', '11380': '은평구', '11410': '서대문구', '11440': '마포구', '11470': '양천구',
      '11500': '강서구', '11530': '구로구', '11545': '금천구', '11560': '영등포구', '11590': '동작구',
      '11620': '관악구', '11650': '서초구', '11680': '강남구', '11710': '송파구', '11740': '강동구'}

# 1) 실거래 (build_dataset.py와 같은 방식으로 unit_id 생성)
r = pd.concat([pd.read_csv(f, dtype=str, encoding='utf-8-sig') for f in sorted(glob.glob('raw_new/*.csv'))], ignore_index=True)
d = pd.DataFrame({
    'gu': r.sggCd.map(GU), 'sgg_code': r.sggCd, 'dong': r.umdNm, 'jibun': r.jibun, 'apt': r.aptNm,
    'area_m2': r.excluUseAr.astype(float), 'floor': r.floor.astype(int), 'build_year': r.buildYear.astype(int),
    'year': r.dealYear.astype(int), 'month': r.dealMonth.astype(int), 'day': r.dealDay.astype(int),
    'price_eok': r.dealAmount.str.replace(',', '').astype(float) / 1e4,
    'cancelled': r.cdealType.fillna('').str.strip().ne('').astype(int),
    'direct': r.dealingGbn.fillna('').str.contains('직거래').astype(int),
    'buyer': r.buyerGbn.fillna(''), 'seller': r.slerGbn.fillna(''),
})
d['ym'] = d.year * 100 + d.month
d['price_per_m2'] = (d.price_eok * 1e4 / d.area_m2).round(1)
d['log_price_per_m2'] = np.log(d.price_per_m2).round(5)
d['complex_id'] = d.sgg_code + '_' + d.dong + '_' + d.jibun + '_' + d.apt
d['unit_id'] = d.complex_id + '_' + d.area_m2.round(0).astype(int).astype(str)

# 2) KB 시세 2022~2023
rows = []
for f in glob.glob('kb/raw_2223/*.json'):
    j = json.load(open(f, encoding='utf-8'))
    for ym, v in j['series'].items():
        rows.append({'kbunit': j['kbunit'], 'ym': int(ym),
                     'sale': (v.get('매매일반거래가') or 0) / 1e4 or None,
                     'jeonse': (v.get('전세일반거래가') or 0) / 1e4 or None})
S = pd.DataFrame(rows).sort_values(['kbunit', 'ym'])
k2211 = S[S.ym == 202211].set_index('kbunit').sale.rename('kb2211')

U = pd.read_csv('kb/units.csv', encoding='utf-8-sig')
U = U.join(k2211, on='kbunit')

# 3) 거래 ↔ 단위 연결 (unit_id 그대로, 2019 때 만든 단위 목록만 사용)
P = d.merge(U[['unit_id', 'kb_complex', 'kbunit', 'kb_area_m2', 'kb1911', 'kb2211']], on='unit_id', how='inner')
S.to_csv('kb/series_2223.csv', index=False, encoding='utf-8-sig')
P.to_csv('kb/panel_2223.csv', index=False, encoding='utf-8-sig')

# 4) 점검 보고 (분석 아님)
ok = d[d.cancelled == 0]
cut = lambda s: pd.cut(s, [0, 9, 15, 20, 1000], right=False, labels=['~9억', '9~15억', '15~20억', '20억+'])
P0 = P[P.cancelled == 0].copy(); P0['band'] = cut(P0.kb2211)
P0['per'] = np.select([P0.ym.between(202205, 202210), P0.ym == 202211, P0.ym.between(202212, 202305), P0.ym.between(202306, 202311)],
                      ['전 22.5~10', '11월(제외)', '후 22.12~23.5', '보조 23.6~11'], '그밖')
U['band'] = cut(U.kb2211)
rep = ['# 2022~2023 데이터 준비 보고 (분석 아님)', '',
       f'- 실거래 {len(d)}행, 해제 신고 {d.cancelled.sum()}건 → 정상 거래 {len(ok)}건',
       f'- 그중 기존 단위(2019년 7~25억 단지·평형 {U.unit_id.nunique()}개)에 붙은 거래 {len(P0)}건 ({len(P0) / len(ok):.1%})',
       f'- KB 2022.11 시세 있는 단위 {U.kb2211.notna().sum()}개', '',
       '## 2022.11 KB 시세 구간별 단위 수', '', U.band.value_counts().sort_index().to_frame('단위 수').to_markdown(), '',
       '## 구간 × 기간 거래 건수 (정상 거래, 괄호 안은 직거래 포함 전체)', '',
       pd.crosstab(P0[P0.direct == 0].band, P0[P0.direct == 0].per).to_markdown(), '',
       pd.crosstab(P0.band, P0.per).to_markdown(), '',
       '## 직거래 비율 (붙은 거래 기준)', '',
       P0.groupby('per').direct.mean().round(3).to_frame('직거래 비율').to_markdown()]
open('kb/build_2223_report.md', 'w', encoding='utf-8').write('\n'.join(rep))
print('\n'.join(rep))
