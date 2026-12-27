"""15억 계단 시험: 비탈(β) + 노출(γ). 기준: kb/15억계단_사전기록.md"""
import io, contextlib
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import doubt12_ladder as D
E = D.E; P = D.P; QS, BASE = D.QS, D.BASE
POST_H, PRE_H, PLA_PRE = ['2020Q1', '2020Q2'], ['2019Q3', '2019Q4'], ['2019Q1', '2019Q2']

# ---------- 표본 (의심 8과 같음) ----------
x = P[(P.kb1911 > 9) & (P.kb1911 <= 20)].copy()
x['band'] = np.ceil(x.kb1911).astype(int) - 1
pre_n = x[x.quarter <= BASE].groupby('kbunit').size(); x = x[x.kbunit.map(pre_n).fillna(0) >= 5]
x['cell'] = x.gu + x.dong + x.acls2
x = x[x.cell.map(x.groupby('cell').band.nunique() >= 2)].copy()

# ---------- 노출: 줄 평균 (2020.1~6 KB 시세 > 15억인 달 비율) ----------
s = pd.read_csv('kb/series.csv')
h = s[(s.ym >= 202001) & (s.ym <= 202006) & s.kbunit.isin(x.kbunit.unique())]
ex_unit = h.assign(b=h.sale > 15).groupby('kbunit').b.mean()
U = x.drop_duplicates('kbunit')[['kbunit', 'band', 'kb1911', 'cell']].copy(); U['ex_unit'] = U.kbunit.map(ex_unit)
ex_band = U.groupby('band').ex_unit.mean()
x['expo'] = x.band.map(ex_band); x['z'] = x.kb1911 - 9
x['step15'] = (x.kb1911 > 15).astype(float); x['ltvcut'] = 0.2 - 1.8 / x.kb1911


def fit(x, vars_):
    cols, names = [], []
    for v in vars_:
        for q in QS:
            if q != BASE:
                cols.append((x[v] * (x.quarter == q)).values.astype(float)); names.append(f'{v}|{q}')
    for f in ['f1', 'f2', 'f3', 'f45']:
        cols.append((x.fb == f).values.astype(float)); names.append(f)
    X = np.column_stack(cols); g = D.codes(x.kbunit.values, (x.cell + '|' + x.quarter).values)
    M = D.wdemean(np.column_stack([x.log_price_per_m2.values, X]), g, np.ones(len(x)))
    yd, Xd = M[:, 0], M[:, 1:]; keep = Xd.std(axis=0) > 1e-9; Xd = Xd[:, keep]; nm = np.array(names)[keep]
    b = np.linalg.lstsq(Xd, yd, rcond=None)[0]; e = yd - Xd @ b
    XtXi = np.linalg.pinv(Xd.T @ Xd); cl = pd.factorize(x.kb_complex.values)[0]; G = cl.max() + 1
    S = np.zeros((G, Xd.shape[1])); np.add.at(S, cl, Xd * e[:, None]); N, K = Xd.shape
    V = XtXi @ (S.T @ S) @ XtXi * (G / (G - 1)) * ((N - 1) / (N - K))
    return pd.Series(b, nm), pd.DataFrame(V, nm, nm)


def window(b, V, v, post, pre):
    w = pd.Series(0.0, index=b.index)
    for q in post:
        if f'{v}|{q}' in w: w[f'{v}|{q}'] += 1 / len(post)
    for q in pre:
        if f'{v}|{q}' in w: w[f'{v}|{q}'] -= 1 / len(pre)
    m = float(w @ b) * 100; s = float(np.sqrt(w @ V @ w)) * 100
    return m, s


def ci(m, s):
    return f'{m:+.2f} ({m - 1.96 * s:+.2f} ~ {m + 1.96 * s:+.2f})'


def judge(real, fake):
    (m, s), (mf, sf) = real, fake
    if mf + 1.96 * sf < 0 or mf - 1.96 * sf > 0:
        return '원래 있던 차이(가짜 시점에서도 0 아님)'
    if m + 1.96 * s < 0:
        return '있다'
    if m - 1.96 * s > 0:
        return '반대 방향으로 있다'
    return '가려내지 못함'


out = ['# 15억 계단 시험 결과 (기준: kb/15억계단_사전기록.md, 코드: step15_exposure.py)', '',
       f'칸 {x.cell.nunique()}, 집 {x.kbunit.nunique()}, 거래 {len(x)}.', '',
       '## 줄별 노출 (2020.1~6 중 KB 시세 15억 초과인 달 비율, 줄 평균)', '',
       pd.DataFrame({'집 수': U.groupby('band').size(), '노출': ex_band.round(3)}).rename(index=lambda k: f'{k}억대').T.to_markdown(), '']
rows = []
models = [('주: 비탈 + 노출', ['z', 'expo']), ('참고: 비탈 + 15억에서 딱 계단', ['z', 'step15']), ('참고: 대출 축소율 + 노출', ['ltvcut', 'expo'])]
fits = {}
for mn, vs in models:
    b, V = fit(x, vs); fits[mn] = (b, V)
    for v in vs:
        r = window(b, V, v, POST_H, PRE_H); f = window(b, V, v, PRE_H, PLA_PRE)
        if v == 'ltvcut':   # 축소율 1%p당으로 바꿔 적기
            r, f = (r[0] / 100, r[1] / 100), (f[0] / 100, f[1] / 100)
        lab = {'z': 'β 1억당 비탈', 'expo': 'γ 15억 몫(노출 0→1)', 'step15': '15억 초과면 1', 'ltvcut': '대출 축소율 1%p당'}[v]
        rows.append({'모형': mn, '항': lab, '진짜(2019H2→2020H1)': ci(*r), '가짜(2019H1→2019H2)': ci(*f), '판정': judge(r, f)})
out += ['## 계수 (단위 %p)', '', pd.DataFrame(rows).to_markdown(index=False), '']
corr = float(np.corrcoef(U.kb1911, U.band.map(ex_band))[0, 1])
out += [f'- 집 단위 상관(시세, 노출) = {corr:.2f}. 높을수록 비탈과 계단을 가르기 어렵다.', '']

# ---------- B2 −3.5 나누기 ----------
b2 = D.b2_sample(P).copy(); b2['band'] = np.ceil(b2.kb1911).astype(int) - 1; b2['expo'] = b2.band.map(ex_band)
cs = []
for c, g in b2.groupby('cell'):
    n = len(g); p = (g.treat == 1).mean(); u = g.drop_duplicates('kbunit')
    t, k = u[u.treat == 1], u[u.treat == 0]
    cs.append({'w': n * p * (1 - p), 'dz': t.kb1911.mean() - k.kb1911.mean(), 'de': t.expo.mean() - k.expo.mean()})
cs = pd.DataFrame(cs); dz = float(np.average(cs.dz, weights=cs.w)); de = float(np.average(cs.de, weights=cs.w))
b, V = fits['주: 비탈 + 노출']
bz, _ = window(b, V, 'z', POST_H, PRE_H); be, _ = window(b, V, 'expo', POST_H, PRE_H)
out += ['## B2 −3.5 나누기 (근사)', '',
        f'- 칸 안 실험 − 대조 평균 시세 차이 = {dz:.2f}억, 노출 차이 = {de:.2f}',
        f'- 비탈 몫 = {bz:+.2f} × {dz:.2f} = {bz * dz:+.2f}',
        f'- 15억 몫 = {be:+.2f} × {de:.2f} = {be * de:+.2f}',
        f'- 합 = {bz * dz + be * de:+.2f} (B2 실제 −3.50; 창이 다름: B2는 2019Q4 기준, 여기는 2019 하반기 기준)', '']
open('kb/15억계단_결과.md', 'w', encoding='utf-8').write('\n'.join(out))
print('saved')
