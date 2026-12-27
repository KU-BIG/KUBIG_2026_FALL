"""칸별 이중차분을 하나하나 보면 무엇이 보이나: 칸별 숫자의 퍼짐이 우연보다 큰가, 구별 차이가 대책 전에도 있었나."""
import numpy as np, pandas as pd
from run_B2 import sample_B2, P

x = sample_B2(P)
cell_gu = x.groupby('cell').gu.first()


def unit_change(z, a, b):
    u = z[z.quarter.isin([a, b])].groupby(['cell', 'kbunit', 'treat', 'quarter']).price_per_m2.mean().unstack('quarter').dropna()
    u['chg'] = np.log(u[b] / u[a]) * 100
    return u.reset_index()[['cell', 'kbunit', 'treat', 'chg']]


def cell_did(u):
    g = u.groupby(['cell', 'treat']).chg.agg(['mean', 'size']).unstack('treat').dropna()
    g.columns = [f'{s}{t}' for s, t in g.columns]
    out = pd.DataFrame({'did': g.mean1 - g.mean0, 'nt': g.size1, 'nc': g.size0})
    out['w'] = 1 / (1 / out.nt + 1 / out.nc)
    return out


W = {'대책 전 ① 18Q4→19Q2': ('2018Q4', '2019Q2'), '대책 전 ② 19Q2→19Q4': ('2019Q2', '2019Q4'),
     '대책 후 19Q4→20Q2': ('2019Q4', '2020Q2')}
rng = np.random.default_rng(0)
rows, res = [], {}
for name, (a, b) in W.items():
    u = unit_change(x, a, b)
    g = cell_did(u); res[name] = g
    sds = []
    for _ in range(300):                                  # 칸 안에서 실험·대조 표시를 섞음 → 효과 0, 흔들림만 남음
        v = u.copy(); v['treat'] = v.groupby('cell').treat.transform(lambda s: rng.permutation(s.values))
        h = cell_did(v); sds.append(np.sqrt(np.average((h.did - np.average(h.did, weights=h.w)) ** 2, weights=h.w)))
    sd = np.sqrt(np.average((g.did - np.average(g.did, weights=g.w)) ** 2, weights=g.w))
    rows.append({'구간': name, '칸 수': len(g), '가중 평균': round(np.average(g.did, weights=g.w), 2),
                 '칸별 퍼짐(표준편차)': round(sd, 2), '우연만의 퍼짐(중앙값)': round(np.median(sds), 2),
                 '우연 95%': round(np.quantile(sds, .95), 2), '음수인 칸 비율': round((g.did < 0).mean(), 2)})
print(pd.DataFrame(rows).to_string(index=False))

pre, post = res['대책 전 ① 18Q4→19Q2'], res['대책 후 19Q4→20Q2']
both = pre[['did']].join(post[['did']], lsuffix='_pre', rsuffix='_post', how='inner')
print(f'\n같은 칸의 대책 전①과 대책 후 숫자의 상관: {both.corr().iloc[0, 1]:.2f} (칸 {len(both)}개)')

print('\n구별 (칸 가중 평균, 칸 수):')
t = []
for name, g in res.items():
    g = g.assign(gu=cell_gu.reindex(g.index).values)
    s = g.groupby('gu').apply(lambda d: pd.Series({'v': np.average(d.did, weights=d.w), 'n': len(d)}), include_groups=False)
    t.append(s.v.round(1).astype(str) + ' (' + s.n.astype(int).astype(str) + ')')
T = pd.concat(t, axis=1, keys=list(res)).fillna('-')
print(T.to_string())

post.assign(gu=cell_gu.reindex(post.index).values).sort_values('did').round(2).to_csv('kb/cell_did_post.csv', encoding='utf-8-sig')
