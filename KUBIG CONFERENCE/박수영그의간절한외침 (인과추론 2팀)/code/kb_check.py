"""KB 수집 결과 점검: 연결률, 실거래 평균 vs KB 2019.11 시세 분류 비교."""
import glob, json, pandas as pd
recs = [json.load(open(f, encoding='utf-8')) for f in glob.glob('kb/raw/*.json')]
cx = pd.DataFrame([{'apt': r['apt'], 'matched': r['matched'], 'kb_name': r.get('kb_name'), 'search': r['search']} for r in recs])
rows = []
for r in recs:
    for u in r.get('units', []):
        s = u['series'].get('201911', {})
        rows.append({'unit_id': u['unit_id'], 'apt': r['apt'], 'kb_name': r.get('kb_name'), 'area': u['area_m2'], 'kb_area': u['kb_area_m2'],
                     'months': len(u['series']), 'kb1911': (s.get('매매일반거래가') or 0) / 1e4 or None,
                     'jeonse1911': (s.get('전세일반거래가') or 0) / 1e4 or None})
u = pd.DataFrame(rows)
df = pd.read_csv('공유/서울아파트매매_2018_2021.csv', usecols=['unit_id', 'p0_eok', 'p0_n']).drop_duplicates('unit_id')
u = u.merge(df, on='unit_id', how='left')
print(f'단지 연결: {cx.matched.sum()}/{len(cx)}')
nm = sum(len(r.get('units', [])) for r in recs) if False else None
print(f'단지·평형: 연결된 단지 안 {len(u)}개 중 KB 면적 매칭 {u.kb_area.notna().sum()}, 2019.11 시세 있음 {u.kb1911.notna().sum()}')
print('\n연결 실패 단지:'); print(cx[~cx.matched][['apt', 'search']].to_string(index=False))
print('\n면적 매칭 실패:'); print(u[u.kb_area.isna()][['apt', 'kb_name', 'area']].to_string(index=False))
v = u.dropna(subset=['kb1911'])
v['ratio'] = (v.kb1911 / v.p0_eok).round(3)
print('\nKB 2019.11 시세 / 2019 실거래 평균:', v.ratio.describe().round(3).to_dict())
cut = lambda s: pd.cut(s, [0, 9, 15, 20, 100], labels=['~9', '9~15', '15~20', '20+'])
print('\n분류 비교 (행=실거래 평균, 열=KB 2019.11)'); print(pd.crosstab(cut(v.p0_eok), cut(v.kb1911)))
print('\n예시'); print(v.sample(min(12, len(v)), random_state=0)[['apt', 'kb_name', 'area', 'kb_area', 'p0_eok', 'p0_n', 'kb1911', 'jeonse1911', 'months']].to_string(index=False))
