"""반사실 예측 실험: 모델 사다리(M0~M4)로 실험 집의 '대책이 없었다면' 가격을 예측. 기준: kb/반사실예측_사전기록.md"""
import io, contextlib, time, warnings
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
warnings.filterwarnings('ignore')
with contextlib.redirect_stdout(io.StringIO()):
    import doubt12_ladder as D
P = D.P; QS = D.QS; N_PERM = 200
QI = {q: i for i, q in enumerate(QS)}
WIN = {'가짜 1': dict(cut='2019Q1', target=['2019Q1', '2019Q2'], last='2019Q2', cm=201812),
       '가짜 2': dict(cut='2019Q3', target=['2019Q3', '2019Q4'], last='2019Q4', cm=201906),
       '진짜': dict(cut='2020Q1', target=['2020Q1', '2020Q2'], last='2020Q2', cm=201911)}
MODELS = ['M0', 'M1', 'M2', 'M3', 'M4']
FLOORS = ['f1', 'f2', 'f3', 'f45']
GB = dict(max_depth=3, learning_rate=0.05, max_iter=300, min_samples_leaf=40, early_stopping=False, random_state=0)

S = pd.read_csv('kb/series.csv').set_index(['kbunit', 'ym'])


def m_minus(ym, k):
    y, m = divmod(ym, 100); t = y * 12 + (m - 1) - k; return (t // 12) * 100 + t % 12 + 1


def kb_feats(units, cm):
    a = S.sale.reindex(pd.MultiIndex.from_product([units, [cm]])).values
    b = S.sale.reindex(pd.MultiIndex.from_product([units, [m_minus(cm, 6)]])).values
    j = S.jeonse.reindex(pd.MultiIndex.from_product([units, [cm]])).values
    return pd.DataFrame({'mom': np.log(a / b) * 100, 'jr': j / a}, index=units)


def fe_fit(tr, gcol):
    """y = 집 + 묶음×분기 + 층. 반환: 층 계수, 집 값, 묶음×분기 값."""
    F = np.column_stack([(tr.fb == f).values.astype(float) for f in FLOORS])
    cu, uu = pd.factorize(tr.kbunit); cg, gg = pd.factorize(tr[gcol] + '|' + tr.quarter)
    M = D.wdemean(np.column_stack([tr.log_price_per_m2.values, F]), [cu, cg], np.ones(len(tr)))
    keep = M[:, 1:].std(0) > 1e-9; bf = np.zeros(F.shape[1])
    bf[keep] = np.linalg.lstsq(M[:, 1:][:, keep], M[:, 0], rcond=None)[0]
    r = tr.log_price_per_m2.values - F @ bf
    nu, ng = cu.max() + 1, cg.max() + 1; nu_c = np.bincount(cu, minlength=nu); ng_c = np.bincount(cg, minlength=ng)
    a = np.zeros(nu); l = np.zeros(ng)
    for _ in range(5000):
        a_new = np.bincount(cu, r - l[cg], nu) / nu_c
        l_new = np.bincount(cg, r - a_new[cu], ng) / ng_c
        d = max(np.abs(a_new - a).max(), np.abs(l_new - l).max()); a, l = a_new, l_new
        if d < 1e-11: break
    return bf, pd.Series(a, uu), pd.Series(l, gg)


def fe_pred(df, gcol, fit):
    bf, a, l = fit
    F = np.column_stack([(df.fb == f).values.astype(float) for f in FLOORS])
    return a.reindex(df.kbunit).values + l.reindex((df[gcol] + '|' + df.quarter)).values + F @ bf


def feats(df, kf, extra=None):
    X = pd.DataFrame({'t': df.quarter.map(QI).values, 'by': df.build_year.values, 'area': df.kb_area_m2.values,
                      'floor': df.floor.values, 'mom': kf.mom.reindex(df.kbunit).values, 'jr': kf.jr.reindex(df.kbunit).values})
    if extra is not None:
        for k, v in extra.items(): X[k] = v
    return X


def window(x, w):
    d = x[x.quarter <= w['last']].copy(); d['all'] = 'all'
    is_t = (d.treat == 1) & (d.quarter >= w['cut'])
    tr, tg = d[~is_t], d[is_t & d.quarter.isin(w['target'])]
    kf = kb_feats(d.kbunit.unique(), w['cm'])
    preds = {}
    for m, g in [('M0', 'all'), ('M1', 'gu'), ('M2', 'cell')]:
        fit = fe_fit(tr, g); preds[m] = fe_pred(tg, g, fit)
        if m == 'M2':
            fit2, res_tr = fit, tr.log_price_per_m2.values - fe_pred(tr, g, fit)
    gb = HistGradientBoostingRegressor(**GB).fit(feats(tr, kf), res_tr)
    preds['M3'] = preds['M2'] + gb.predict(feats(tg, kf))
    um = tr.groupby('kbunit').log_price_per_m2.mean()
    gcode = {k: i for i, k in enumerate(sorted(x.gu.unique()))}; ccode = {k: i for i, k in enumerate(sorted(x.cell.unique()))}
    ex = lambda df: {'um': um.reindex(df.kbunit).values, 'gu': df.gu.map(gcode).values, 'cell': df.cell.map(ccode).values}
    Xtr, Xtg = feats(tr, kf, ex(tr)), feats(tg, kf, ex(tg))
    cat = [list(Xtr.columns).index(c) for c in ['gu', 'cell']]
    gb4 = HistGradientBoostingRegressor(**GB, categorical_features=cat).fit(Xtr, tr.log_price_per_m2.values)
    p4 = gb4.predict(Xtg); p4[np.isnan(Xtg.um.values)] = np.nan; preds['M4'] = p4
    out = {}
    for m in MODELS:
        p = preds[m]; ok = ~np.isnan(p); r = (tg.log_price_per_m2.values - p) * 100
        qm = [r[ok & (tg.quarter.values == q)].mean() for q in w['target']]
        out[m] = {'eff': float(np.mean(qm)), 'rmse': float(np.sqrt(np.mean(r[ok] ** 2))), 'n': int(ok.sum()), 'miss': int((~ok).sum())}
    return out


def all_windows(x):
    return {wn: window(x, w) for wn, w in WIN.items()}


def perm_job(args):
    seed, n = args
    D.rng = np.random.default_rng(seed); x = D.b2_sample(P); return [all_windows(D.shuffle(x)) for _ in range(n)]


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time(); x = D.b2_sample(P); real = all_windows(x)
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = list(ex.map(perm_job, [(20261227 + j, N_PERM // 10) for j in range(10)]))
    perms = sum(res, [])
    rows = []
    for m in MODELS:
        r = {'모델': m}
        passed = True
        for wn in WIN:
            v = real[wn][m]; s = np.array([p[wn][m]['eff'] for p in perms])
            lo, hi = np.nanquantile(s, [.025, .975]); inside = lo <= v['eff'] <= hi
            r[f'{wn} 평균 오차' if wn != '진짜' else '진짜 효과'] = round(v['eff'], 2)
            r[f'{wn} 섞기 폭'] = f'{lo:+.2f} ~ {hi:+.2f}'
            r[f'{wn} 개별 오차(RMSE)'] = round(v['rmse'], 2)
            r[f'{wn} 예측 못 한 거래'] = v['miss']
            if wn != '진짜': passed &= inside
        r['가짜 시험'] = '통과' if passed else '실패'
        rows.append(r)
    T = pd.DataFrame(rows).set_index('모델')
    ok = T[T['가짜 시험'] == '통과']
    lines = []
    if len(ok):
        within = ok['진짜 효과'].between(-4.5, -2.5).all()
        lines.append(f'- 가짜 시험 통과 모델: {", ".join(ok.index)}. 진짜 효과 {", ".join(f"{m} {v:+.2f}" for m, v in ok["진짜 효과"].items())}.')
        lines.append('- 판정: ' + ('**예측 방법을 바꿔도 효과는 같다** (모두 −3.5 ± 1 안)' if within else '통과 모델끼리 1%p 넘게 다르다 → 이유를 따진다'))
    rm = T[['가짜 1 개별 오차(RMSE)', '가짜 2 개별 오차(RMSE)']].mean(1); bi = T[['가짜 1 평균 오차', '가짜 2 평균 오차']].abs().mean(1)
    lines.append(f'- 개별 오차(가짜 두 창 평균)가 가장 작은 모델: {rm.idxmin()} ({rm.min():.2f}). 평균 오차 크기(가짜 두 창 평균)가 가장 작은 모델: {bi.idxmin()} ({bi.min():.2f}).')
    md = ['# 반사실 예측 실험 결과 (기준: kb/반사실예측_사전기록.md, 코드: cf_predict.py)', '',
          f'B2 표본: 칸 {x.cell.nunique()}, 실험 {x[x.treat == 1].kbunit.nunique()}, 대조 {x[x.treat == 0].kbunit.nunique()}, 거래 {len(x)}. 섞기 {len(perms)}번.', '',
          T.T.to_markdown(), '', *lines, '']
    open('kb/반사실예측_결과.md', 'w', encoding='utf-8').write('\n'.join(md))
    open('kb/대책전지도_log.txt', 'a', encoding='utf-8').write(f'cf saved {time.time() - t0:.0f}s\n')
