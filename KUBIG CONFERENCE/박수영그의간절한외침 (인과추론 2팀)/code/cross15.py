"""15억 선을 넘나든 집: 달마다 KB 시세로 다시 나눈 불연속 비교. 기준: kb/넘나든집_사전기록.md"""
import numpy as np, pandas as pd, scipy.sparse as sp

# ---------- 자료 ----------
S = pd.concat([pd.read_csv('kb/series.csv')[['kbunit', 'ym', 'sale']],
               pd.read_csv('kb/series_2223.csv', encoding='utf-8-sig')[['kbunit', 'ym', 'sale']]]).dropna().drop_duplicates(['kbunit', 'ym'])
P = pd.read_csv('kb/panel.csv', low_memory=False); P = P[P.cancelled == 0]
Q = pd.read_csv('kb/panel_2223.csv', encoding='utf-8-sig', low_memory=False); Q = Q[(Q.cancelled == 0) & (Q.direct == 0)]
c_ = ['kbunit', 'kb_complex', 'gu', 'year', 'month', 'floor', 'log_price_per_m2']
D = pd.concat([P[c_], Q[c_]]).dropna(subset=['kbunit'])
D['t'] = (D.year.astype(int) - 2018) * 12 + D.month.astype(int) - 1            # 2018.1 = 0
S['t'] = (S.ym // 100 - 2018) * 12 + S.ym % 100 - 1
INFO = D.drop_duplicates('kbunit').set_index('kbunit')[['kb_complex', 'gu']]
N = D.groupby(['kbunit', 't']).size().rename('n')
SER = S.set_index(['kbunit', 't']).sale
PER = {'금지 전': (1, 22), '금지 중': (24, 58), '해제 뒤': (59, 71)}              # 2018.2~2019.11 / 2020.1~2022.11 / 2022.12~2023.12

def grid(lag):
    g = S[['kbunit', 't', 'sale']].copy(); g['t'] += lag; g = g[g.t.between(0, 71)]
    g = g.join(N, on=['kbunit', 't']); g['n'] = g.n.fillna(0.0)
    return g.join(INFO, on='kbunit').dropna(subset=['gu'])                      # 거래가 한 번도 없던 집은 뺌(포아송 고정효과에서 어차피 빠짐)
G = {k: grid(k) for k in (0, 1, 2)}

# ---------- 추정 ----------
def dm(M, w, fs):
    """가중 고정효과 빼기. 첫 고정효과는 식으로 없애고, 두 번째는 연립방정식으로 한 번에 푼다(번갈아 빼기와 같은 답)."""
    one = lambda Z, g, s: Z - (np.column_stack([np.bincount(g, w * Z[:, j]) for j in range(Z.shape[1])]) / s[:, None])[g]
    u = fs[0]; su = np.bincount(u, w); M1 = one(M, u, su)
    if len(fs) == 1: return M1
    v = fs[1]; n, k, q = len(u), len(su), v.max() + 1
    Wuv = sp.csr_matrix((w, (u, v)), shape=(k, q)); sv = np.bincount(v, w)
    A = np.diag(sv) - (Wuv.T @ sp.diags(1 / su) @ Wuv).toarray()
    B = np.column_stack([np.bincount(v, w * M1[:, j]) for j in range(M.shape[1])])
    g = np.linalg.pinv(A, hermitian=True) @ B                                    # 구마다 한 달씩 겹쳐서 특이행렬 → pinv
    return one(M - g[v], u, su)
def codes(x, cols): return [pd.factorize(x[c])[0] for c in cols]
def design(x, c):
    r = (x.sale - c).values; up = (x.sale > c + 1e-9).values.astype(float)
    return np.column_stack([up, r, r * up])
def infl(Xd, w, res, x):
    H = np.linalg.inv((Xd.T * w) @ Xd); s = pd.DataFrame(Xd * res[:, None]).groupby(x.kb_complex.values).sum()
    m = len(s); return pd.Series(s.values @ H[0] * np.sqrt(m / (m - 1)), s.index)
def ppml(x, c, unit_fe=True):
    fc = (['kbunit'] if unit_fe else []) + ['gm']; x = x.assign(gm=x.gu + x.t.astype(str))
    while True:                                                                  # 거래가 0건뿐인 집·달은 식에서 저절로 빠지는 칸
        k = np.logical_and.reduce([x.groupby(f).n.transform('sum').values > 0 for f in fc])
        if k.all(): break
        x = x[k]
    y = x.n.values; X = design(x, c); fs = codes(x, fc); mu = (y + y.mean()) / 2; eta = np.log(mu); old = np.inf
    for _ in range(200):
        z = eta + (y - mu) / mu; R = dm(np.column_stack([z, X]), mu, fs); zd, Xd = R[:, 0], R[:, 1:]
        b = np.linalg.solve((Xd.T * mu) @ Xd, (Xd.T * mu) @ zd); eta = z - (zd - Xd @ b); eta = np.clip(eta, -20, 6); mu = np.exp(eta)
        if np.abs(b - old).max() < 1e-8: break
        old = b
    Xd = dm(X, mu, fs); return b[0], infl(Xd, mu, y - mu, x), x
def price(x, c):
    x = x.assign(gm=x.gu + x.t.astype(str)); fl = np.column_stack([(x.floor == 1), (x.floor == 2), (x.floor == 3), x.floor.between(4, 5)]).astype(float)
    y = x.log_price_per_m2.values; X = np.column_stack([design(x, c), fl]); w = np.ones(len(x)); fs = codes(x, ['kbunit', 'gm'])
    R = dm(np.column_stack([y, X]), w, fs); b = np.linalg.lstsq(R[:, 1:], R[:, 0], rcond=None)[0]
    return b[0], infl(R[:, 1:], w, R[:, 0] - R[:, 1:] @ b, x), x
se = lambda i: float(np.sqrt((i ** 2).sum()))
pc = lambda v: (np.exp(v) - 1) * 100
f = lambda b, s: f'{pc(b):+.1f} ({pc(b - 1.96 * s):+.1f} ~ {pc(b + 1.96 * s):+.1f})'
def cut(per, c=15., bw=1., lag=1, donut=0.):
    g = G[lag]; a, z = PER[per]; r = (g.sale - c).abs()
    return g[g.t.between(a, z) & (r <= bw + 1e-9) & (r >= donut - 1e-9)]
def desc(x, c):
    u = x.sale > c + 1e-9; both = u.groupby(x.kbunit).transform('nunique').eq(2)
    return {'집': x.kbunit.nunique(), '선을 넘나든 집': int(x[both].kbunit.nunique()), '아래 거래': int(x[~u].n.sum()), '위 거래': int(x[u].n.sum()),
            '아래 100집·달당': round(100 * x[~u].n.mean(), 1), '위 100집·달당': round(100 * x[u].n.mean(), 1)}

if __name__ == '__main__':
    rows, main = [], {}
    for p in PER:
        b, i, x = ppml(cut(p), 15.); main[p] = (b, i); rows.append({'기간': p, '점프 %': f(b, se(i)), **desc(x, 15.)})
    T1 = pd.DataFrame(rows)
    b = {p: main[p][0] for p in PER}; I = pd.concat({p: main[p][1] for p in PER}, axis=1).fillna(0)
    d = b['금지 중'] - (b['금지 전'] + b['해제 뒤']) / 2; ds = se(I['금지 중'] - (I['금지 전'] + I['해제 뒤']) / 2)
    fake = []
    for c in (13., 14., 15., 16., 17.):
        for p in PER:
            bb, ii, x = ppml(cut(p, c), c); fake.append({'선': f'{c:.0f}억', '기간': p, 'b': bb, '점프 %': f(bb, se(ii))})
    F = pd.DataFrame(fake); T2 = F.pivot(index='선', columns='기간', values='점프 %')[list(PER)]
    ban = F[F.기간 == '금지 중'].set_index('선').b
    lo = lambda q: main[q][0] - 1.96 * se(main[q][1]); hi = lambda q: main[q][0] + 1.96 * se(main[q][1])
    c1 = hi('금지 중') < 0; c2 = all(lo(q) <= 0 <= hi(q) for q in ('금지 전', '해제 뒤')) and d + 1.96 * ds < 0; c3 = ban.idxmin() == '15억'
    if c1: v = '금지가 15억 위 거래를 직접 막았다' if (c2 and c3) else '흐림'
    elif lo('금지 중') > 0: v = '반대'
    else: v = '판별 불가' if lo('금지 중') <= np.log(.8) else '있어도 작다'
    aux = []
    def add(nm, x, **k):
        bb, ii, _ = ppml(x, 15., **k); aux.append({'보조(금지 중)': nm, '점프 %': f(bb, se(ii))})
    for w in (.5, 1.5, 2.): add(f'폭 ±{w}억', cut('금지 중', bw=w))
    add('15억 ±0.1억 뺌', cut('금지 중', donut=.1 + 1e-6)); add('집 고정효과 없이', cut('금지 중'), unit_fe=False)
    add('같은 달 시세', cut('금지 중', lag=0)); add('두 달 전 시세', cut('금지 중', lag=2))
    T3 = pd.DataFrame(aux)
    den = pd.DataFrame([{'기간': p, '14.8~14.9': int(g.sale.between(14.8 + 1e-6, 14.9 + 1e-6).sum()), '14.9~15.0 (15.0 포함)': int(g.sale.between(14.9 + 1e-6, 15 + 1e-6).sum()),
                         '15.0~15.1': int(g.sale.between(15 + 1e-6, 15.1 + 1e-6).sum()), '15.1~15.2': int(g.sale.between(15.1 + 1e-6, 15.2 + 1e-6).sum())} for p in PER for g in [cut(p)]])
    pr = []
    for p in PER:
        k = cut(p)[['kbunit', 't', 'sale']].merge(D[['kbunit', 't', 'floor', 'log_price_per_m2', 'kb_complex', 'gu']], on=['kbunit', 't'])
        bb, ii, _ = price(k, 15.); pr.append({'기간': p, '가격 점프 %': f'{100 * bb:+.2f} ({100 * (bb - 1.96 * se(ii)):+.2f} ~ {100 * (bb + 1.96 * se(ii)):+.2f})', '거래': len(k)})
    T4 = pd.DataFrame(pr)
    out = ['# 15억 선을 넘나든 집 결과 (기준: 넘나든집_사전기록.md)', '', f'- 기준 1 금지 중 점프 < 0: {"맞음" if c1 else "틀림"} | {f(b["금지 중"], se(main["금지 중"][1]))}',
           f'- 기준 2 금지 전·해제 뒤엔 없음 + 금지 중이 더 작음: {"맞음" if c2 else "틀림"} | 금지 중 − 나머지 평균 {f(d, ds)}', f'- 기준 3 가짜 선 중 15억이 가장 작음: {"맞음" if c3 else "틀림"} | 가장 작은 선 {ban.idxmin()}, 15억 순위 {int(ban.rank()["15억"])}/5',
           f'- **판정: {v}**', '', '## 15억에서의 점프', '', T1.to_markdown(index=False), '', '## 가짜 선', '', T2.to_markdown(), '', '## 보조', '', T3.to_markdown(index=False), '',
           '## 15억 근처에 몰렸나 (집·달 수)', '', den.to_markdown(index=False), '', '## 가격 (참고)', '', T4.to_markdown(index=False), '']
    open('kb/넘나든집_결과.md', 'w', encoding='utf-8').write('\n'.join(out)); print('\n'.join(out))
