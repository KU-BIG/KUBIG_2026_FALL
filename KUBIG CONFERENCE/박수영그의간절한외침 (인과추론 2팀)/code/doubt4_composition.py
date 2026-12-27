"""의심 4(급매·저층)와 2-b(한강뷰 유행) 시험. 기준: kb/의심2_4_사전기록.md"""
import numpy as np, pandas as pd, re
import experiments as E
P = E.P.copy()
P['acls2'] = pd.cut(P.kb_area_m2, [0, 62, 75, 90, 105, 120, 135, 1000], labels=['~62', '62-75', '75-90', '90-105', '105-120', '120-135', '135+']).astype(str)
def keep_both(x): return x[x.cell.map(x.groupby('cell').treat.nunique() == 2)]
def sample_B2(df):
    tr = (df.kb1911 > 15) & (df.kb1911 <= 20); ct = (df.kb1911 > 9) & (df.kb1911 <= 15)
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    n = x[x.quarter <= E.BASE].groupby('kbunit').size(); x = x[x.kbunit.map(n).fillna(0) >= 5]
    x['cell'] = x.gu + x.dong + x.acls2
    tc = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
    return keep_both(x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in tc.get(r.cell, set()), axis=1)])
def six(x):
    b, V = E.event_study(x, x.cell); m, s = E.lincomb(b, V, E.POST6)
    return m * 100, s * 100, E.wald(b, V, E.PRE)
x = sample_B2(P); m, s, p = six(x)
print(f'메인 재현: {m:.2f} ({m-1.96*s:.2f} ~ {m+1.96*s:.2f}), 단위 {x.kbunit.nunique()}')

# 층별 값 차이: 대책 전 자료, 같은 단지·평형·월 안에서
x['y'] = x.log_price_per_m2 * 100; x['ym'] = x.year * 100 + x.month
lab = ['1층 이하', '2층', '3층', '4~5층', '6~10층', '11~15층', '16층+']
x['f7'] = pd.cut(x.floor, [-10, 1, 2, 3, 5, 10, 15, 100], labels=lab).astype(str)
h = x[x.ym <= 201911]; g = h.kbunit + '|' + h.ym.astype(str)
F = pd.get_dummies(h.f7).astype(float).drop(columns='6~10층'); Fd = F - F.groupby(g).transform('mean'); yd = h.y - h.groupby(g).y.transform('mean')
co = pd.Series(np.linalg.lstsq(Fd.values, yd.values, rcond=None)[0], F.columns); x['fp'] = x.f7.map(co).fillna(0)
print('\n층별 값 차이(6~10층 대비 %):', co.round(1).to_dict())

# 칸 구성을 같게: 네 묶음(실험/대조 × 전/후)에 모두 거래가 있는 칸, 가중치 = 대책 전 실험군 거래 비중
z = x[x.quarter.isin([E.BASE] + E.POST6)].copy(); z['post'] = (z.quarter != E.BASE).astype(int)
z['r'] = (np.log(z.price_eok / z.kb1911) * 100) - z.fp
def prep(z):
    z = z[z.cell.map(z.groupby('cell').apply(lambda d: d.groupby(['treat', 'post']).ngroups == 4))].copy()
    wc = z[(z.treat == 1) & (z.post == 0)].groupby('cell').size(); wc = wc / wc.sum()
    z['w'] = z.cell.map(wc) / z.groupby(['cell', 'treat', 'post']).cell.transform('size'); return z
def wq(v, w, q):
    i = np.argsort(v); v, w = v[i], w[i]; c = np.cumsum(w) - w / 2; return np.interp(np.array(q) * w.sum(), c, v)
QS = [.10, .25, .50, .75, .90]
def did(z):
    t = {}
    for (a, b), d in z.groupby(['treat', 'post']):
        t[a, b] = np.r_[np.average(d.fp, weights=d.w), np.average(d.floor <= 3, weights=d.w) * 100, np.average(d.r, weights=d.w), wq(d.r.values, d.w.values, QS)]
    return (t[1, 1] - t[1, 0]) - (t[0, 1] - t[0, 0]), t
z = prep(z); est, t = did(z)
print(f'\n쓴 칸 {z.cell.nunique()}, 거래 {len(z)}', z.groupby(["treat", "post"]).size().to_dict())
rng = np.random.default_rng(0); cx = z.kb_complex.unique(); idx = {c: np.flatnonzero(z.kb_complex.values == c) for c in cx}; bs = []
for _ in range(500):
    d = z.iloc[np.concatenate([idx[c] for c in rng.choice(cx, len(cx))])].drop(columns='w')
    try: bs.append(did(prep(d))[0])
    except Exception: pass
lo, hi = np.nanpercentile(bs, [2.5, 97.5], axis=0)
names = ['A. 층 구성이 만든 가짜 효과(%p)', '3층 이하 비중 변화 차(%p)', '평균', '10% 지점(싸게 팔린 쪽)', '25%', '50%', '75%', '90% 지점(비싸게 팔린 쪽)']
print(f'부트스트랩 {len(bs)}회'); print(pd.DataFrame({'추정': est, '하한': lo, '상한': hi}, names).round(2).to_string())
print('3층 이하 비중(%): 실험 전/후', t[1, 0][1].round(1), t[1, 1][1].round(1), '| 대조 전/후', t[0, 0][1].round(1), t[0, 1][1].round(1))

R = ['압구정', '청담', '삼성', '잠실', '신천', '풍납', '반포', '잠원', '흑석', '본', '노량진', '여의도', '당산', '양화', '양평', '이촌', '서빙고', '동빙고', '보광', '한남', '옥수', '금호동4가', '성수동1가', '성수동2가', '자양', '구의', '광장', '합정', '망원', '상암', '마포', '용강', '토정', '현석', '신수', '염창', '가양', '방화', '암사', '천호']
river = x.dong.map(lambda s: any(re.fullmatch(re.escape(r) + r'(동(\d가)?)?', s) for r in R))
print('\n한강변으로 잡힌 동:', sorted(x.dong[river].unique())); print('나머지 동:', sorted(x.dong[~river].unique()))
for nm, d in [('한강변 제외', x[~river]), ('한강변만', x[river])]:
    d = keep_both(d); m, s, p = six(d)
    print(f'{nm}: 칸 {d.cell.nunique()}, 실험 {d[d.treat==1].kbunit.nunique()}, 대조 {d[d.treat==0].kbunit.nunique()}, 6개월 {m:.2f} ({m-1.96*s:.2f} ~ {m+1.96*s:.2f}), 대책 전 p {p:.3f}')
