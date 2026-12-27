"""통제집단합성법 (kb/SCM_사전기록.md 설계대로).
실험 단위 = 구별 15~20억 지수, 도너 = 구 × (9~12, 12~15억) 지수. KB 월별 시세, 2019.11 = 0."""
import glob, json, numpy as np, pandas as pd
from scipy.optimize import minimize

# ---------- 데이터: 2015~2017 + 2018~2021 시세 ----------
S1 = pd.read_csv('kb/series.csv')[['kbunit', 'ym', 'sale']]
rows = []
for f in glob.glob('kb/raw_hist/*.json'):
    d = json.load(open(f, encoding='utf-8'))
    for ym, v in d['series'].items():
        if v.get('매매일반거래가'):
            rows.append({'kbunit': d['kbunit'], 'ym': int(ym), 'sale': v['매매일반거래가'] / 1e4})
S = pd.concat([pd.DataFrame(rows), S1]).dropna().drop_duplicates(['kbunit', 'ym'])
W = S.pivot_table(index='kbunit', columns='ym', values='sale')
months = [m for m in W.columns if 201501 <= m <= 202112]
W = W[months]
need = [m for m in months if m <= 202006]
W = W[W[need].notna().all(axis=1)]
L = np.log(W).sub(np.log(W[201911]), axis=0) * 100           # 2019.11 = 0, 단위 %

info = pd.read_csv('kb/panel.csv', usecols=['kbunit', 'gu', 'kb1911']).drop_duplicates('kbunit').set_index('kbunit')
info = info.loc[info.index.intersection(L.index)]
band = pd.cut(info.kb1911, [9, 12, 15, 20], labels=['9-12', '12-15', '15-20'])
info['grp'] = info.gu + '|' + band.astype(str)
info = info[band.notna()]

def index_of(g):
    u = info.index[info.grp == g]
    return L.loc[u].mean(), len(u)

groups = {}
for g in info.grp.unique():
    s, n = index_of(g)
    if n >= 10:
        groups[g] = s
G = pd.DataFrame(groups).T                                   # 행 = 집단, 열 = 월
treated = [g for g in G.index if g.endswith('15-20')]
donors_all = [g for g in G.index if not g.endswith('15-20')]
PRE = [m for m in months if m <= 201911]
FIT = [m for m in months if m <= 201812]
VAL = [m for m in months if 201901 <= m <= 201911]
POST6 = [m for m in months if 201912 <= m <= 202006]
POST = [m for m in months if m >= 201912]


def weights(y, X, fit):
    """y: (월,) 실험, X: (도너, 월). 0 이상·합 1 제약 하 제곱오차 최소."""
    A = X[fit].values.T; b = y[fit].values; k = A.shape[1]
    obj = lambda w: ((A @ w - b) ** 2).sum()
    r = minimize(obj, np.ones(k) / k, method='SLSQP', bounds=[(0, 1)] * k,
                 constraints=[{'type': 'eq', 'fun': lambda w: w.sum() - 1}], options={'maxiter': 500, 'ftol': 1e-12})
    return pd.Series(r.x, X.index)


def run(y, X):
    w_fit = weights(y, X, FIT)
    syn_fit = (X.T @ w_fit)
    w = weights(y, X, PRE)
    syn = (X.T @ w); gap = y - syn
    rm = lambda m, g: float(np.sqrt((g[m] ** 2).mean()))
    return {'w': w, 'gap': gap, 'pre_rmse': rm(PRE, gap), 'post6': float(gap[POST6].mean()),
            'fit_rmse': rm(FIT, y - syn_fit), 'val_rmse': rm(VAL, y - syn_fit), 'ratio': rm(POST6, gap) / rm(PRE, gap)}


out = []
for donor_set, dname in [(donors_all, '도너 전체(9~15억)'), ([d for d in donors_all if d.endswith('9-12')], '도너 9~12억만')]:
    X = G.loc[donor_set]
    res = {t: run(G.loc[t], X) for t in treated}
    plac = {d: run(G.loc[d], G.loc[[e for e in donor_set if e != d]]) for d in donor_set}
    ratios = pd.Series({**{k: v['ratio'] for k, v in res.items()}, **{k: v['ratio'] for k, v in plac.items()}})
    for t, r in res.items():
        p = (ratios >= r['ratio']).mean()
        top = r['w'][r['w'] > 0.05].sort_values(ascending=False).round(2).to_dict()
        out.append({'도너': dname, '실험 단위': t.split('|')[0], '단위 수': int((info.grp == t).sum()),
                    '대책 전 오차(RMSE)': round(r['pre_rmse'], 2), '검증: 맞춤 구간 오차': round(r['fit_rmse'], 2),
                    '검증: 2019 구간 오차': round(r['val_rmse'], 2), '6개월 효과(%p)': round(r['post6'], 2),
                    '공간 플라시보 p': round(p, 3), '주요 가중치': top})
    gaps = pd.DataFrame({t: r['gap'] for t, r in res.items()})
    pgaps = pd.DataFrame({d: r['gap'] for d, r in plac.items()})
    pre_p = pd.Series({d: r['pre_rmse'] for d, r in plac.items()})
    pgaps_good = pgaps.loc[:, pre_p <= 2 * max(r['pre_rmse'] for r in res.values())]
    tag = 'all' if dname.startswith('도너 전체') else '912'
    gaps.to_csv(f'kb/scm_gaps_{tag}.csv'); pgaps_good.to_csv(f'kb/scm_placebo_gaps_{tag}.csv')

T = pd.DataFrame(out)
pooled = T.groupby('도너').apply(lambda d: pd.Series({'실험 단위 수': len(d), '6개월 효과 평균': round(d['6개월 효과(%p)'].mean(), 2),
                                                    '대책 전 오차 평균': round(d['대책 전 오차(RMSE)'].mean(), 2)}))
md = ['# 통제집단합성법 결과', '', f'실험 단위 {len(treated)}개 구, 도너 {len(donors_all)}개(구 × 가격대), 대책 전 {len(PRE)}개월.', '',
      '## 구별 결과', '', T.drop(columns='주요 가중치').to_markdown(index=False), '', '## 평균', '', pooled.to_markdown(), '',
      '## 주요 가중치 (도너 전체)', ''] + [f"- {r['실험 단위']}: {r['주요 가중치']}" for r in out if r['도너'].startswith('도너 전체')]
open('kb/scm_results.md', 'w', encoding='utf-8').write('\n'.join(md))
print('\n'.join(md))
