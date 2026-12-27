"""칸 전수조사: 대책 전 정보만 사용.
(1) 연식대를 칸에 추가하면 칸 안의 대책 전 흐름이 더 고르게 되는가 (무작위로 쪼갠 것과 비교)
(2) 대책 전 흐름이 칸에서 크게 벗어난 단위 사례
(3) 칸별 숫자의 퍼짐 vs 평균의 불확실성"""
import glob, json, io, contextlib, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    from run_B2 import sample_B2, P
    x = sample_B2(P)

# KB 월별 시세 (2015~2021)
rows = []
for f in glob.glob('kb/raw_hist/*.json'):
    d = json.load(open(f, encoding='utf-8'))
    rows += [{'kbunit': d['kbunit'], 'ym': int(k), 'sale': v['매매일반거래가'] / 1e4} for k, v in d['series'].items() if v.get('매매일반거래가')]
S = pd.concat([pd.DataFrame(rows), pd.read_csv('kb/series.csv')[['kbunit', 'ym', 'sale']]]).drop_duplicates(['kbunit', 'ym'])
W = S.pivot_table(index='kbunit', columns='ym', values='sale')

u = x.groupby('kbunit').agg(cell=('cell', 'first'), treat=('treat', 'first'), apt=('apt', 'first'), dong=('dong', 'first'),
                            area=('kb_area_m2', 'first'), by=('build_year', 'min'), kb=('kb1911', 'first')).reset_index()
u['g'] = (np.log(W[201911] / W[201711]) * 100).reindex(u.kbunit).values          # 대책 전 2년 KB 상승률
win = [m for m in W.columns if 201711 <= m <= 201911]
u['kb_moves'] = (W[win].diff(axis=1).abs() > 0).sum(axis=1).reindex(u.kbunit).values  # 25개월 중 시세가 바뀐 달 수
u = u.dropna(subset=['g'])
u['era'] = pd.cut(u.by, [0, 1989, 1999, 2009, 3000], labels=['~1989', '1990s', '2000s', '2010~']).astype(str)


def audit(df, key):
    """key로 정의한 칸에서: 쓸 수 있는 칸(실험·대조 둘 다), 남는 단위, 단위의 칸 중앙값 대비 편차, 칸의 대책 전 실험-대조 차이."""
    df = df.copy(); df['k'] = key
    both = df.groupby('k').treat.transform(lambda s: s.nunique() == 2)
    d = df[both]
    dev = d.g - d.groupby('k').g.transform('median')
    m = d.groupby(['k', 'treat']).g.agg(['mean', 'size']).unstack('treat')
    gap = m['mean'][1] - m['mean'][0]
    w = 1 / (1 / m['size'][1] + 1 / m['size'][0])
    return {'쓸 수 있는 칸': d.k.nunique(), '남는 단위': len(d), '편차 평균(절댓값)': dev.abs().mean(),
            '편차 10%p 넘는 단위': int((dev.abs() > 10).sum()), '칸 안 대책 전 실험-대조 차이(RMS)': np.sqrt(np.average(gap ** 2, weights=w))}


base = audit(u, u.cell)
era = audit(u, u.cell + '|' + u.era)
rng = np.random.default_rng(1)
rand = pd.DataFrame([audit(u, u.cell + '|' + u.groupby('cell').era.transform(lambda s: rng.permutation(s.values))) for _ in range(300)])
T = pd.DataFrame({'지금 칸(동·평형)': base, '연식대 추가': era, '무작위로 같은 크기로 쪼갬(중앙값)': rand.median(),
                  '무작위 5%': rand.quantile(.05)}).T
print('== (1) 연식대(~1989, 1990년대, 2000년대, 2010~)를 칸에 추가하면 ==')
print(T.round(2).to_string())

# 같은 단위만 놓고 비교 (연식대 추가 후에도 남는 단위)
keep = u[(u.cell + '|' + u.era).map((u.assign(k=u.cell + '|' + u.era).groupby('k').treat.nunique() == 2))]
print(f"\n연식대 추가 후에도 남는 단위 {len(keep)}개만 놓고: 지금 칸 {audit(keep, keep.cell)['칸 안 대책 전 실험-대조 차이(RMS)']:.2f}"
      f" → 연식대 추가 {audit(keep, keep.cell + '|' + keep.era)['칸 안 대책 전 실험-대조 차이(RMS)']:.2f}")

# (2) 사례
u['dev'] = u.g - u.groupby('cell').g.transform('median')
u['cell_med'] = u.groupby('cell').g.transform('median')
rt = x[x.quarter.isin(['2017Q4', '2018Q1', '2018Q2', '2018Q3', '2018Q4', '2019Q1', '2019Q2', '2019Q3', '2019Q4'])]
rt = x.assign(y=x.quarter.str[:4]).groupby(['kbunit', 'y']).price_per_m2.agg(['mean', 'size']).unstack('y')
u['rt_n'] = rt['size'].reindex(u.kbunit)[['2018', '2019']].sum(axis=1).values
u['rt_g'] = (np.log(rt['mean']['2019'] / rt['mean']['2018']) * 100).reindex(u.kbunit).values
print(f"\n== (2) 대책 전 2년(2017.11→2019.11) KB 상승률이 칸 중앙값에서 벗어난 정도 ==")
for th in (10, 15, 20):
    print(f'  {th}%p 넘게: {(u.dev.abs() > th).sum()}개 / {len(u)}개')
print(f'  25개월 중 KB 시세가 바뀐 달: 전체 중앙값 {u.kb_moves.median():.0f}, 크게 벗어난 단위(15%p+) 중앙값 {u[u.dev.abs() > 15].kb_moves.median():.0f}')
cols = ['cell', 'apt', 'treat', 'by', 'kb', 'g', 'cell_med', 'dev', 'kb_moves', 'rt_n', 'rt_g']
print(u.reindex(u.dev.abs().sort_values(ascending=False).index).head(14)[cols].round(1).to_string(index=False))
u.to_csv('kb/cell_audit_units.csv', index=False, encoding='utf-8-sig')

# (3) 칸별 퍼짐 vs 평균의 불확실성
pd_ = pd.read_csv('kb/cell_did_post.csv')
m = np.average(pd_.did, weights=pd_.w)
se = np.sqrt(np.sum(pd_.w ** 2 * (pd_.did - m) ** 2)) / pd_.w.sum()
print(f'\n== (3) 대책 후 칸 {len(pd_)}개: 평균 {m:.2f}, 칸별 퍼짐 {pd_.did.std():.2f}, 평균의 표준오차 {se:.2f} → 95% 범위 {m - 1.96 * se:.1f} ~ {m + 1.96 * se:.1f}')
