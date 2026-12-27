"""KB 수집 결과(kb/raw) → 단위 매핑, 월별 시세, 실거래 패널.
단위 = KB 단지 × KB 면적(kbunit). 국토부에서 84.4㎡/84.9㎡로 쪼개졌던 평형이 여기서 하나로 합쳐짐."""
import glob, json, re, pandas as pd

def clean(n):
    return re.sub(r'\(.*?\)|아파트|\s|[^\w]', '', str(n))

def sim(a, b):
    a, b = set(clean(a)), set(clean(b))
    return round(len(a & b) / max(1, len(a | b)), 2)

recs = [json.load(open(f, encoding='utf-8')) for f in glob.glob('kb/raw/*.json')]
maps, series = [], []
for r in recs:
    for u in r.get('units', []):
        if not u.get('kb_area_id'):
            continue
        kbunit = f"{r['kb_complex']}_{u['kb_area_id']}"
        maps.append({'unit_id': u['unit_id'], 'kb_complex': r['kb_complex'], 'kb_name': r.get('kb_name'), 'apt': r['apt'],
                     'name_sim': sim(r['apt'], r.get('kb_name')), 'kb_area_id': u['kb_area_id'], 'kb_area_m2': u['kb_area_m2'], 'kbunit': kbunit})
        for ym, v in u['series'].items():
            series.append({'kbunit': kbunit, 'ym': int(ym), 'sale': (v.get('매매일반거래가') or 0) / 1e4 or None,
                           'sale_hi': (v.get('매매상한가') or 0) / 1e4 or None, 'sale_lo': (v.get('매매하한가') or 0) / 1e4 or None,
                           'jeonse': (v.get('전세일반거래가') or 0) / 1e4 or None})
M = pd.DataFrame(maps)
S = pd.DataFrame(series).drop_duplicates(['kbunit', 'ym']).sort_values(['kbunit', 'ym'])
k1911 = S[S.ym == 201911].set_index('kbunit')[['sale', 'jeonse']].rename(columns={'sale': 'kb1911', 'jeonse': 'jeonse1911'})
M = M.join(k1911, on='kbunit')

df = pd.read_csv('공유/서울아파트매매_2018_2021.csv', dtype={'sgg_code': str, 'jibun': str, 'cancel_date': str})
df = df[df.cancelled == 0]
P = df.merge(M[['unit_id', 'kb_complex', 'kbunit', 'kb_area_m2', 'kb1911', 'jeonse1911', 'name_sim']], on='unit_id', how='inner')
M.to_csv('kb/units.csv', index=False, encoding='utf-8-sig')
S.to_csv('kb/series.csv', index=False, encoding='utf-8-sig')
P.to_csv('kb/panel.csv', index=False, encoding='utf-8-sig')

n_cx = len(recs); n_cx_ok = sum(r['matched'] for r in recs)
n_u = sum(len(r.get('units', [])) for r in recs) + sum(0 for r in recs)
tgt = df[df.p0_eok.between(7, 25, inclusive='right')]
cut = lambda s: pd.cut(s, [0, 9, 15, 20, 1000], labels=['~9억', '9~15억', '15~20억', '20억+'])
u1 = M.drop_duplicates('unit_id').merge(df.drop_duplicates('unit_id')[['unit_id', 'p0_eok']], on='unit_id')
rep = [f'# KB 연결 보고서', '',
       f'- 대상 단지 {n_cx}개 중 KB 단지 연결 {n_cx_ok}개 ({n_cx_ok / max(1, n_cx):.1%})',
       f'- 대상 단지·평형(국토부 기준) {tgt.unit_id.nunique()}개 중 KB 시세 연결 {M.unit_id.nunique()}개 ({M.unit_id.nunique() / max(1, tgt.unit_id.nunique()):.1%})',
       f'- KB 단위(kbunit) {M.kbunit.nunique()}개, 2019.11 시세 있는 단위 {M.dropna(subset=["kb1911"]).kbunit.nunique()}개',
       f'- 대상 거래 {len(df[df.unit_id.isin(tgt.unit_id)])}건 중 패널에 들어간 거래 {len(P)}건',
       f'- 이름 유사도 0.3 미만(지번으로만 연결, 확인 필요): {(M.drop_duplicates("kb_complex").name_sim < 0.3).sum()}개 단지', '',
       '## 분류 비교 (행 = 2019 실거래 평균, 열 = KB 2019.11 시세)', '',
       pd.crosstab(cut(u1.p0_eok), cut(u1.kb1911)).to_markdown(), '',
       f'KB 2019.11 / 2019 실거래 평균: 중앙값 {(u1.kb1911 / u1.p0_eok).median():.3f}, 표준편차 {(u1.kb1911 / u1.p0_eok).std():.3f}', '',
       '## 이름 유사도 낮은 연결 (상위 20)', '',
       M.drop_duplicates('kb_complex').sort_values('name_sim').head(20)[['apt', 'kb_name', 'name_sim']].to_markdown(index=False)]
open('kb/build_report.md', 'w', encoding='utf-8').write('\n'.join(rep))
print('\n'.join(rep[:8]))
