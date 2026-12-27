"""본 설계(B2)의 세팅을 하나씩 바꿔 6개월 효과를 다시 계산. 기준: kb/세팅바꾸기_사전기록.md
사용: python code/spec_curve.py  → kb/세팅바꾸기_결과.csv, kb/세팅바꾸기.png"""
import os
for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(k, '1')
from concurrent.futures import ProcessPoolExecutor
import numpy as np, pandas as pd, pretrend_map as M
D = M.D; P = M.P; W6 = ['T_2020Q1', 'T_2020Q2']
CAP = {'강남구': '개포동 대치동 도곡동 삼성동 압구정동 역삼동 일원동 청담동', '서초구': '잠원동 반포동 방배동 서초동',
       '송파구': '잠실동 가락동 마천동 송파동 신천동 문정동 방이동 오금동', '강동구': '길동 둔촌동', '영등포구': '여의도동',
       '마포구': '아현동', '용산구': '한남동 보광동', '성동구': '성수동1가'}          # 2019.11.6 지정 27개 동
CAP = {f'{g} {d}' for g, ds in CAP.items() for d in ds.split()}


def sample(df, n=5, lo=9, mid=15, hi=20, size=None, same=False, c_lo=None, c_hi=None):
    tr = (df.kb1911 > mid) & (df.kb1911 <= hi); ct = (df.kb1911 > (c_lo or lo)) & (df.kb1911 <= (c_hi or mid))
    x = df[tr | ct].copy(); x['treat'] = tr[tr | ct].astype(int)
    k = x[x.quarter <= '2019Q4'].groupby('kbunit').size(); x = x[x.kbunit.map(k).fillna(0) >= n]
    x['cell'] = x.gu + x.dong + (x.acls2 if size is None else pd.cut(x.kb_area_m2, size).astype(str))
    if not same:
        c = x[x.treat == 1].groupby('cell').kb_complex.apply(set)
        x = x[~x.apply(lambda r: r.treat == 0 and r.kb_complex in c.get(r.cell, set()), axis=1)]
    return D.keep_both(x)


dong = P.gu + ' ' + P.dong
S = {'본 설계': lambda: sample(P),
     '대책 전 거래 3건 이상': lambda: sample(P, n=3),
     '대책 전 거래 10건 이상': lambda: sample(P, n=10),
     '평형 3단계': lambda: sample(P, size=[0, 60, 85, 1000]),
     '평형 10㎡ 간격': lambda: sample(P, size=[0, *range(40, 171, 10), 1000]),
     '대조군 9~12억': lambda: sample(P, c_hi=12),
     '대조군 12~15억': lambda: sample(P, c_lo=12),
     '실험군 15~17억': lambda: sample(P, hi=17),
     '실험군 17~20억': lambda: sample(P[(P.kb1911 <= 15) | (P.kb1911 > 17)]),
     '실험군 15~25억': lambda: sample(P, hi=25),
     '같은 단지끼리도 비교': lambda: sample(P, same=True),
     '5층 이하 거래 빼기': lambda: sample(P[P.floor > 5]),
     '1989년 이전 준공 빼기': lambda: sample(P[P.build_year > 1989]),
     '분양가 상한제 동 빼기': lambda: sample(P[~dong.isin(CAP)]),
     '분양가 상한제 동만': lambda: sample(P[dong.isin(CAP)]),
     '2019년 자료부터': lambda: sample(P[P.quarter >= '2019Q1'])}


def fit(x, cl='kb_complex'):
    y = x if cl == 'kb_complex' else x.assign(kb_complex=x.gu + x.dong)
    return M.price_fit(y)


def eff(b, V, base=()):
    w = pd.Series(0., b.index); w[W6] = .5
    for q in base:
        if f'T_{q}' in w: w[f'T_{q}'] -= 1 / len(base)
    m = float(w @ b) * 100; s = float(np.sqrt(w @ V.loc[w.index, w.index] @ w)) * 100
    return m, m - 1.96 * s, m + 1.96 * s


def info(nm, x, r, pre=np.nan, p95=np.nan):
    u = x.drop_duplicates('kbunit')
    return dict(세팅=nm, 효과=r[0], 하한=r[1], 상한=r[2], 대책전차이=pre, 우연95=p95, 칸=x.cell.nunique(), 실험=int(u.treat.sum()), 대조=int((1 - u.treat).sum()), 거래=len(x))


def rms(b):
    v = [b.get(f'T_{q}', np.nan) for q in M.PRE]; return float(np.sqrt(np.nanmean(np.square(v)))) * 100   # 자료에 없는 분기는 뺀다


def job(nm):
    D.rng = np.random.default_rng(20261227); x = S[nm](); b, V = fit(x)
    s = [rms(D.price_coef_fast(D.shuffle(x))) for _ in range(200)]
    return info(nm, x, eff(b, V), rms(b), np.quantile(s, .95))


if __name__ == '__main__':
    with ProcessPoolExecutor(12) as ex: R = list(ex.map(job, list(S)))
    x = S['본 설계'](); b, V = fit(x)
    R.append(info('기준: 2019년 하반기 평균', x, eff(b, V, ['2019Q3', '2019Q4'])))
    R.append(info('기준: 2019년 전체 평균', x, eff(b, V, ['2019Q1', '2019Q2', '2019Q3', '2019Q4'])))
    b2, V2 = fit(x, 'dong'); R.append(info('95% 범위를 동 단위로', x, eff(b2, V2)))
    T = pd.DataFrame(R); T['나란함'] = np.where(T.우연95.isna(), '', np.where(T.대책전차이 <= T.우연95, '○', '×'))
    T.to_csv('kb/세팅바꾸기_결과.csv', index=False, encoding='utf-8-sig'); print(T.round(3).to_string())

    # 그림
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': ['Malgun Gothic', 'DejaVu Sans'], 'axes.unicode_minus': False})
    INK, INK2, GRID, SURF, BLUE = '#0b0b0b', '#52514e', '#e6e5e0', '#fcfcfb', '#2a78d6'
    fig, ax = plt.subplots(figsize=(9.5, 7.6), dpi=170); fig.patch.set_facecolor(SURF); ax.set_facecolor(SURF)
    y = np.arange(len(T))[::-1]; r0 = T.iloc[0]
    ax.axvspan(r0.하한, r0.상한, color='#eef3fb', zorder=0); ax.axvline(0, color=INK2, lw=1); ax.axvline(r0.효과, color=BLUE, lw=1, ls=(0, (4, 3)))
    for yi, (_, r) in zip(y, T.iterrows()):
        bad = r.나란함 == '×'; c = '#8a8984' if bad else BLUE
        ax.plot([r.하한, r.상한], [yi, yi], color=c, lw=2.4, solid_capstyle='round', zorder=2)
        ax.plot(r.효과, yi, 'o', ms=8.5, mfc=SURF if bad else c, mec=c, mew=2, zorder=3)
        ax.text(0.25, yi, f'{r.효과:.1f}'.replace('-', '−'), va='center', fontsize=10, color=INK, fontweight='bold' if yi == y[0] else None)
        ax.text(1.05, yi, f'{r.실험}곳 / {r.대조}곳', va='center', fontsize=8.5, color=INK2)
    ax.text(1.05, len(T) - .35, '실험군 / 대조군', fontsize=8.5, color=INK2); ax.set_yticks(y, T.세팅, fontsize=10, color=INK)
    ax.get_yticklabels()[0].set_fontweight('bold'); ax.set_xlim(-6, 2.6); ax.set_ylim(-.7, len(T) + .1); ax.set_xticks(range(-6, 1), [str(v).replace('-', '−') for v in range(-6, 1)])
    ax.tick_params(length=0, colors=INK2); ax.tick_params(axis='y', labelcolor=INK); ax.xaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
    for sp in ax.spines.values(): sp.set_visible(False)
    ax.set_xlabel('6개월 효과 (%p)', fontsize=9.5, color=INK2); ax.set_title('세팅을 하나씩 바꿨을 때의 6개월 효과', loc='left', fontsize=13, color=INK, fontweight='bold')
    fig.text(.01, .012, '점 = 효과, 막대 = 95% 범위, 옅은 띠 = 본 설계의 95% 범위. 회색 빈 점 = 대책 전부터 나란하지 않아 믿기 어려운 세팅.', fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, .035, 1, 1)); fig.savefig('kb/세팅바꾸기.png', facecolor=SURF)
