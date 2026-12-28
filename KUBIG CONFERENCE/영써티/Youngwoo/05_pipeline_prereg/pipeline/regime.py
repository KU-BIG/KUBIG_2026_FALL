"""z 조정, volscale, 국면 특징, 2국면 jump model, 국면 예상치.
식과 연산 순서는 work/code/run_mvp.py, run_mvp_p0.py 와 같다(결과 비트 동일을 목표로 함).
"""
import numpy as np
import pandas as pd


# ---------- 시장 조정 ----------
def adjust(ls, mkt, train_idx):
    """학습창에서 β, 잔차 sd (run_mvp.adjust 와 같은 연산)."""
    y, x = ls.loc[train_idx], mkt.loc[train_idx]
    beta = y.apply(lambda c: np.cov(c, x)[0, 1] / x.var())
    res = y - np.outer(x, beta)
    return beta, res.std()


def zscore(ls, mkt, idx, beta, sd):
    return (ls.loc[idx] - np.outer(mkt.loc[idx], beta)) / sd


# ---------- 변동성 조정과 특징 ----------
VS_WARMUP = ("bfill", "drop")


def volscale(z, halflife=63, min_periods=21, warmup="bfill"):
    """z̃_τ = z_τ / √EWMA_h(z²)_{τ−1}.
    warmup = "bfill": 앞쪽 결측(첫 min_periods 일)의 분모를 뒤 값으로 채움 (0~3c단계와 같음, 이전 기준 재현용).
    warmup = "drop" : [P4] 첫 min_periods 일을 버린다 (프로토콜 v1 후보 3절). 반환 길이 = len(z) − min_periods."""
    den = np.sqrt((z ** 2).ewm(halflife=halflife, min_periods=min_periods).mean().shift(1))
    if warmup == "bfill":
        return z / den.bfill()
    if warmup == "drop":
        zs = (z / den).iloc[min_periods:]
        assert not den.iloc[min_periods:].isna().any() and den.iloc[:min_periods].isna().all(), "volscale drop: 결측 위치가 예상과 다름"
        return zs
    raise ValueError(f"vs_warmup = {warmup!r}")


def features_base5(z, feat_hl=(8, 21, 63), dd_hl=(21, 63)):
    f = {f"r{h}": z.ewm(halflife=h).mean() for h in feat_hl}
    neg = np.minimum(z, 0) ** 2
    f.update({f"dd{h}": np.sqrt(neg.ewm(halflife=h).mean()) for h in dd_hl})
    return pd.DataFrame(f)


def features_sym7(z, feat_hl=(8, 21, 63), dd_hl=(21, 63)):
    f = features_base5(z, feat_hl, dd_hl)
    pos = np.maximum(z, 0) ** 2
    for h in dd_hl:
        f[f"du{h}"] = np.sqrt(pos.ewm(halflife=h).mean())
    return f


FEATURES = {"base5": features_base5, "symfeat7": features_sym7}


# ---------- jump model ----------
def _dp(L, lam):
    """V[t,s] = L[t,s] + min(V[t-1,s], V[t-1,1-s] + λ), 동점이면 유지. 반환: 경로, 최솟값."""
    T = L.shape[0]
    L0, L1 = L[:, 0].tolist(), L[:, 1].tolist()
    B0, B1 = bytearray(T), bytearray(T)
    v0, v1 = L0[0], L1[0]
    for t in range(1, T):
        s0, s1 = v1 + lam, v0 + lam
        if v0 <= s0:
            n0 = L0[t] + v0
        else:
            n0 = L0[t] + s0; B0[t] = 1
        if v1 <= s1:
            n1 = L1[t] + v1; B1[t] = 1
        else:
            n1 = L1[t] + s1
        v0, v1 = n0, n1
    new = np.empty(T, dtype=int)
    cur = 0 if v0 <= v1 else 1
    new[-1] = cur
    for t in range(T - 1, 0, -1):
        cur = (B0[t] if cur == 0 else B1[t])
        new[t - 1] = cur
    return new, (v0 if v0 <= v1 else v1)


def _loss(X, th):
    return 0.5 * ((X[:, None, :] - th[None]) ** 2).sum(-1)


def _loss_dp_python(X, th, lam):
    return _dp(_loss(X, th), lam)


JM_ENGINES = ("python", "numba")


def _loss_dp_fn(engine):
    """[P4] 거리 행렬 L 과 DP 를 계산할 함수. "numba": jm_numba.loss_dp (같은 연산 순서, fastmath 없음)."""
    if engine == "python":
        return _loss_dp_python
    if engine == "numba":
        from .jm_numba import loss_dp
        return loss_dp
    raise ValueError(f"jm_engine = {engine!r}")


def jm_fit(X, lam, init_labels, rng=None, cnt=None, engine="python"):
    """[P4] engine: "python"(이전 코드) | "numba"(L 과 DP 만 컴파일, 국면 평균·빈 국면 대체·수렴 판정은 그대로 numpy)."""
    loss_dp = _loss_dp_fn(engine)
    s = init_labels.copy()
    for _ in range(30):
        th = []
        for k in (0, 1):
            if (s == k).any():
                th.append(X[s == k].mean(0))
            else:
                if cnt is not None:
                    cnt[0] += 1
                th.append(X[(np.random.randint(len(X)) if rng is None else rng.integers(len(X)))])
        th = np.stack(th)
        new, obj = loss_dp(X, th, lam)
        if (new == s).all():
            break
        s = new
    return s, obj


def jm_best(X, lam, seed=None, cnt=None, ncand=10, engine="python"):
    """반환: (best 라벨, 목적함수, 앞 2개 후보 중 best 라벨, 그 목적함수).
    ncand == 2: random_state (2S, 2S+1), 빈 국면 대체 default_rng(S) (S 없으면 전역 np.random).
    그 밖   : random_state ncand·S .. ncand·S+ncand−1, 빈 국면 대체 default_rng(S or 0)."""
    from sklearn.cluster import KMeans
    if ncand == 2:
        base = 0 if seed is None else 2 * seed
        rng = None if seed is None else np.random.default_rng(seed)
    else:
        base = 0 if seed is None else ncand * seed
        rng = np.random.default_rng(0 if seed is None else seed)
    inits = [KMeans(2, n_init=3, random_state=base + i).fit(X).labels_ for i in range(ncand)]
    fits = [jm_fit(X, lam, i, rng, cnt, engine) for i in inits]
    best = min(fits, key=lambda r: r[1])
    best2 = min(fits[:2], key=lambda r: r[1])
    return best[0], best[1], best2[0], best2[1]


def _summ(zz, s):
    m01 = [zz[s == k].mean() if (s == k).any() else np.nan for k in (0, 1)]
    cur = zz[s == s[-1]].mean()
    other = m01[1 - s[-1]]
    return cur, m01, bool(np.isnan(other) or cur > other)


def regime_params(spec, want_s=False):
    """작업자 프로세스로 넘길 작은 튜플 (pickle 가능). [P4] vs_warmup, jm_engine 추가."""
    return (spec.lam, spec.volscale, spec.vs_halflife, spec.vs_minp, spec.seed, spec.ncand, want_s,
            spec.features, tuple(spec.feat_hl), tuple(spec.dd_hl), spec.vs_warmup, spec.jm_engine)


def regime_view(args):
    """한 팩터의 학습창 z → 현재 국면 평균(일 단위) 등. args = (z Series, regime_params).
    [P4] vs_warmup = "drop" 이면 학습창의 첫 vs_minp 일을 버린다: 특징·jump model·국면 평균(v, m01, bull)은 나머지 날로.
    want_s 일 때 돌려주는 s 는 z 와 길이가 같고, 버린 날은 −1 이다."""
    z, (lam, vs, hl, minp, seed, ncand, want_s, feats, feat_hl, dd_hl, warm, engine) = args
    if vs:
        zf = volscale(z, hl, minp, warm)
        n_drop = len(z) - len(zf)
    else:
        zf, n_drop = z, 0
    X = FEATURES[feats](zf, feat_hl, dd_hl).values
    X = (X - X.mean(0)) / X.std(0)
    cnt = [0]
    s, obj, s2, obj2 = jm_best(X, lam, seed=seed, cnt=cnt, ncand=ncand, engine=engine)
    zz = z.values[n_drop:]
    cur, m01, bull = _summ(zz, s)
    cur2, _, bull2 = _summ(zz, s2)
    if want_s and n_drop:
        s = np.r_[np.full(n_drop, -1, dtype=s.dtype), s]
    return dict(v=cur, s_last=int(s[-1]), m01=m01, n_fb=cnt[0], obj=obj, obj2=obj2, v2=cur2, bull=bull, bull2=bull2,
                s=(s if want_s else None), n_drop=n_drop)
