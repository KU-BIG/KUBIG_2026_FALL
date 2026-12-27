"""대책 후 지도: 대책 전 지도와 같은 묶음·같은 섞기(같은 씨앗)로 대책 뒤 가격 격차. 기준: kb/대책후지도_사전기록.md"""
import io, contextlib, time
import numpy as np, pandas as pd
with contextlib.redirect_stdout(io.StringIO()):
    import pretrend_map as M
    import pretrend_small as S
D = M.D; P = M.P; PRE = M.PRE; N_PERM = 200
POST6 = ['2020Q1', '2020Q2']; H2 = ['2020Q3', '2020Q4']
POSTQ = [q for q in M.QS if q > M.BASE]


def lc(b, w):
    w = pd.Series(w).reindex(b.index).fillna(0).values; return float(w @ b.values) * 100


def post_stats(b, perms, V=None):
    w6, wa, wh = D.wvec(POST6, []), D.trend_adj(POST6, []), D.wvec(H2, [])
    e6, ea, eh = lc(b, w6), lc(b, wa), lc(b, wh)
    s6 = np.array([lc(p, w6) for p in perms]); sa = np.array([lc(p, wa) for p in perms])
    out = {'6개월': round(e6, 2), '섞기 폭': f'{np.quantile(s6, .025):+.2f} ~ {np.quantile(s6, .975):+.2f}',
           '섞기 p': round(float((np.abs(s6) >= abs(e6)).mean()), 3),
           '추세 보정 6개월': round(ea, 2), '추세 보정 섞기 p': round(float((np.abs(sa) >= abs(ea)).mean()), 3),
           '하반기(참고)': round(eh, 2)}
    if V is not None:
        _, s = D.lin(b, V, w6); out['6개월 95% CI'] = f'{e6 - 196 * s:+.2f} ~ {e6 + 196 * s:+.2f}'
        out['_ci0'] = (e6 - 196 * s > 0) or (e6 + 196 * s < 0)
    out['_var'] = float(s6.var())
    return out


def verdict(pre_v, ps):
    if pre_v == '안 나란함':
        return '판별 불가'
    ok6 = ps['섞기 p'] < 0.05 and ps.get('_ci0', True)
    if pre_v == '나란함':
        return '벌어졌다' if ok6 else '가려내지 못함'
    oka = ps['추세 보정 섞기 p'] < 0.05 and np.sign(ps['6개월']) == np.sign(ps['추세 보정 6개월'])
    return '벌어졌다' if (ok6 and oka) else ('흐림' if (ok6 or oka) else '가려내지 못함')


def big_job(args):
    i, name = args
    D.rng = np.random.default_rng(20261224 + i)
    x = D.b2_sample(P) if name == 'B2' else M.subset('B', name)
    b, V = M.price_fit(x)
    perms = [D.price_coef_fast(D.shuffle(x)) for _ in range(N_PERM)]
    par = D.parallel(b, V, np.array([D.rms(p) for p in perms]))
    ps = post_stats(b, perms, V)
    r = {'이름': name, **M.info(x), '대책 전 흔들림': par['흔들림'], '대책 전 우연 95%': par['우연 95%'], '대책 전 판정': par['나란함 판정'],
         **ps, '6개월 ÷ 대책 전 흔들림': round(abs(ps['6개월']) / par['흔들림'], 1)}
    r['판정'] = verdict(par['나란함 판정'], ps)
    q = None
    if name == 'B2':
        sd = np.sqrt(np.diag(V.values)) * 100; se = pd.Series(sd, V.index)
        Q = pd.DataFrame([p.reindex([f'T_{q}' for q in POSTQ]) * 100 for p in perms])
        q = pd.DataFrame({'격차(%p)': [b[f'T_{q}'] * 100 for q in POSTQ],
                          '95% CI': [f"{b[f'T_{q}'] * 100 - 1.96 * se[f'T_{q}']:+.2f} ~ {b[f'T_{q}'] * 100 + 1.96 * se[f'T_{q}']:+.2f}" for q in POSTQ],
                          '섞기 폭': [f'{Q[f"T_{q}"].quantile(.025):+.2f} ~ {Q[f"T_{q}"].quantile(.975):+.2f}' for q in POSTQ]}, index=POSTQ).round(2)
    return i, r, q


def small_job(args):
    i, kind, name, x = args
    D.rng = np.random.default_rng(20261225 + i)
    b = D.price_coef_fast(x)
    perms = [D.price_coef_fast(D.shuffle(x)) for _ in range(N_PERM)]
    pj = S.judge(S.vec(b), [S.vec(p) for p in perms])
    ps = post_stats(b, perms)
    r = {'묶음': kind, '이름': name, **M.info(x), '대책 전 거래': int((x.quarter < M.BASE).sum()),
         '대책 전 흔들림': pj['흔들림'], '대책 전 우연 95%': pj['우연 95%'], '대책 전 판정': pj['판정'], **ps,
         '6개월 ÷ 대책 전 흔들림': round(abs(ps['6개월']) / pj['흔들림'], 1)}
    r['판정'] = verdict(pj['판정'], ps)
    return 100 + i, r, None


if __name__ == '__main__':
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    big = [(0, 'B2')] + [(i + 1, n) for i, (n, _) in enumerate(M.LEVELS)]
    small = [(i, k, n, x) for i, (k, n, x, _) in enumerate(S.groups())]
    with ProcessPoolExecutor(max_workers=12) as ex:
        fb = [ex.submit(big_job, a) for a in big]; fs = [ex.submit(small_job, a) for a in small]
        res = [f.result() for f in fb + fs]
    R = {i: r for i, r, _ in res}; Qb2 = [q for _, _, q in res if q is not None][0]
    clean = lambda rows: pd.DataFrame(rows).drop(columns=[c for c in ['_ci0', '_var', '묶음'] if c in pd.DataFrame(rows)])
    ladder = [R[i] for i in range(1, 7)] + [{**R[0], '이름': '구×동×평형 + 같은 단지 대조 제외 (=B2)'}]
    sm = [R[100 + i] for i in range(len(small))]
    md = ['# 대책 후 지도 (기준: kb/대책후지도_사전기록.md, 코드: post_map.py, 가격만)', '',
          '## B2 분기별 (2019Q4 = 0, 2020Q3부터는 참고)', '', Qb2.to_markdown(), '',
          '## 칸 사다리', '', clean(ladder).set_index('이름').T.to_markdown(), '']
    for kind in ['구', '칸 거래량', '동']:
        md += [f'## {kind}', '', clean([r for r in sm if r['묶음'] == kind]).set_index('이름').T.to_markdown(), '']
    # 묶음끼리 차이
    md += ['## 묶음끼리 차이 (차이 ÷ √(섞기 분산 합), 1.96 넘어야 "다르다")', '']
    byname = {r['이름']: r for r in sm}
    for a, c in [('큰 4개 구', '작은 5개 구'), ('대책 전 거래 많은 칸', '대책 전 거래 적은 칸')]:
        ra = [r for n, r in byname.items() if n.startswith(a)][0]; rc = [r for n, r in byname.items() if n.startswith(c)][0]
        d = ra['6개월'] - rc['6개월']; z = d / np.sqrt(ra['_var'] + rc['_var'])
        md.append(f'- {a} {ra["6개월"]:+.2f} − {c} {rc["6개월"]:+.2f} = {d:+.2f}, z = {z:+.2f} → {"다르다" if abs(z) > 1.96 else "다르다고 말할 수 없다"}')
    open('kb/대책후지도_결과.md', 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    open('kb/대책전지도_log.txt', 'a', encoding='utf-8').write(f'post saved {time.time() - t0:.0f}s\n')
