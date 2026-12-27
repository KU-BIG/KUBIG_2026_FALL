"""대책 전 나란함: B2 안의 작은 묶음(구별, 동별, 거래 많은 칸/적은 칸). pretrend_map.py의 C를 다시 계산.
작은 묶음은 단지 수가 적어 군집 p값·기울기 신뢰구간을 믿기 어렵다 → 판정은 이름표 섞기(200번)만으로:
  ① 흔들림 ≤ 우연 95%,  ③ 기울기가 섞기 기울기의 95% 폭 안.  둘 다 통과 = 나란함, 하나 = 약하게, 둘 다 실패 = 안 나란함.
분기에 실험 거래가 0이라 빠진 분기는 빼고 흔들림을 잰다(빠진 분기 수를 적는다)."""
import sys, io, contextlib, time
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import pretrend_map as M
D = M.D; P = M.P; PRE = M.PRE; TIDX = D.TIDX; N_PERM = 200
PCOL = [f'T_{q}' for q in PRE]


def vec(b, scale=100):
    return np.array([b.get(c, np.nan) * scale for c in PCOL])


def rms(v):
    return float(np.sqrt(np.nanmean(v ** 2)))


def slope(v):
    t = np.array([TIDX[q] for q in PRE] + [0.0]); y = np.append(v, 0.0); m = ~np.isnan(y)
    t, y = t[m], y[m]; return float(((t - t.mean()) * (y - y.mean())).sum() / ((t - t.mean()) ** 2).sum())


def judge(v, perms):
    perms = [p for p in perms if np.isfinite(p).sum() >= 4]
    pr = np.array([rms(p) for p in perms]); ps = np.array([slope(p) for p in perms])
    r, s = rms(v), slope(v); band = float(np.quantile(pr, .95)); lo, hi = np.quantile(ps, [.025, .975])
    fails = [r > band, not (lo <= s <= hi)]
    return {'빠진 분기': int(np.isnan(v).sum()), '흔들림': round(r, 2), '우연 95%': round(band, 2), '흔들림/우연95': round(r / band, 2),
            '우연보다 큰 비율': round(float((pr >= r).mean()), 3), '기울기': round(s, 2),
            '섞기 기울기 95%': f'{lo:+.2f} ~ {hi:+.2f}', '판정': ['나란함', '약하게 나란함', '안 나란함'][sum(fails)]}


def price(x):
    b = D.price_coef_fast(x); perms = [vec(D.price_coef_fast(D.shuffle(x))) for _ in range(N_PERM)]
    return judge(vec(b), perms)


def volume(x):
    def one(y):
        v = vec(D.ppml(D.vol_panel(y), se=False)[0]); return v, np.nanmax(np.abs(v)) > 400   # 로그×100이 400 넘으면(55배) 계산이 터진 것
    v, bad = one(x)
    perms, nbad = [], 0
    for _ in range(N_PERM):
        p, pb = one(D.shuffle(x)); nbad += pb
        if not pb: perms.append(p)
    if bad or nbad > 0.05 * N_PERM:
        return {'판정': f'계산 불가 (분기 거래 0인 칸이 많음, 섞기 {nbad}/{N_PERM}번 터짐)'}
    return judge(v, perms)


def groups():
    b2 = D.b2_sample(P)
    gc = b2.groupby('gu').cell.nunique().sort_values(ascending=False)
    small = list(gc.index[4:])
    pre_n = b2[b2.quarter < M.BASE].groupby('cell').size()
    big_cells = set(pre_n[pre_n >= pre_n.median()].index)
    dn = b2.assign(gd=b2.gu + ' ' + b2.dong).groupby('gd').size().sort_values(ascending=False)
    G = [('구', g, b2[b2.gu == g], g in gc.index[:4]) for g in gc.index]
    G += [('구', f'작은 5개 구 합침({",".join(s[:-1] for s in small)})', b2[b2.gu.isin(small)], True),
          ('구', '큰 4개 구 합침(강남·서초·송파·양천)', b2[~b2.gu.isin(small)], True)]
    G += [('칸 거래량', f'대책 전 거래 많은 칸 절반 (칸당 {int(pre_n.median())}건 이상)', b2[b2.cell.isin(big_cells)], True),
          ('칸 거래량', '대책 전 거래 적은 칸 절반', b2[~b2.cell.isin(big_cells)], True)]
    G += [('동', d, b2[(b2.gu + ' ' + b2.dong) == d], False) for d in dn.index[:10]]
    return G


def job(args):
    i, kind, name, x, do_vol = args
    D.rng = np.random.default_rng(20261225 + i)
    r = {'묶음': kind, '이름': name, **M.info(x), '대책 전 거래': int((x.quarter < M.BASE).sum())}
    r.update({f'가격 {k}': v for k, v in price(x).items()})
    if do_vol:
        r.update({f'거래량 {k}': v for k, v in volume(x).items()})
    return i, r


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    G = groups(); t0 = time.time()
    with ProcessPoolExecutor(max_workers=12) as ex:
        res = dict(ex.map(job, [(i, *g) for i, g in enumerate(G)]))
    T = pd.DataFrame([res[i] for i in sorted(res)])
    md = ['# 대책 전 나란함: 작은 묶음 (코드: pretrend_small.py, 판정은 이름표 섞기 200번 기준, 대책 전 7개 분기만)', '']
    for kind in ['구', '칸 거래량', '동']:
        md += [f'## {kind}', '', T[T['묶음'] == kind].drop(columns='묶음').set_index('이름').T.to_markdown(), '']
    open('kb/대책전지도_작은묶음.md', 'w', encoding='utf-8').write('\n'.join(md))
    open('kb/대책전지도_log.txt', 'a', encoding='utf-8').write(f'small saved {time.time() - t0:.0f}s\n')
