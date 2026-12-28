"""프로토콜 4절 추정량.
- 4.1 MZ 순위별 절편: 축(순위)마다 f, y 의 기간 평균을 빼고 풀링. 그룹 b, 그룹 상호작용 b_D − b_R.
- 4.2 η 달 고정효과: 달마다 log λ, log e² 의 축 평균을 빼고 풀링. 차이 η_X − η_Y 는 log e_X² − log e_Y² 로 직접.
- 표준오차: Driscoll–Kraay, Bartlett 지연 L (달 단위 점수 합). L = 0 은 달 군집.
"""
import numpy as np


def dk_ols(X, y, L):
    """풀링 OLS. X: (T, m, p) (상수항 포함해서 넘김), y: (T, m). 반환: β (p,), 공분산 (p, p).
    Driscoll–Kraay: 달마다 점수 g_t = Σ_i x_ti e_ti, S = Σ_l w_l (Γ_l + Γ_l′), w_l = 1 − l/(L+1)."""
    Tn, mm, p = X.shape
    Xf = X.reshape(-1, p); yy = y.ravel()
    XtX = Xf.T @ Xf
    beta = np.linalg.solve(XtX, Xf.T @ yy)
    e = yy - Xf @ beta
    g = (Xf * e[:, None]).reshape(Tn, mm, p).sum(1)
    S = g.T @ g
    for l in range(1, L + 1):
        G = g[l:].T @ g[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    V = np.linalg.solve(XtX, np.linalg.solve(XtX, S).T)
    return beta, V


def dk_reg(f, y, L):
    """y = a + b f (f, y: (T, m)), 반환 (b, t). 1b·1c 의 dk_reg 와 같은 연산."""
    Tn, mm = f.shape
    X = np.stack([np.ones(f.size), f.ravel()], 1); yy = y.ravel()
    XtX = X.T @ X
    beta = np.linalg.solve(XtX, X.T @ yy)
    e = yy - X @ beta
    g = (X * e[:, None]).reshape(Tn, mm, 2).sum(1)
    S = g.T @ g
    for l in range(1, L + 1):
        G = g[l:].T @ g[:-l]
        S += (1 - l / (L + 1)) * (G + G.T)
    Vb = np.linalg.solve(XtX, np.linalg.solve(XtX, S).T)
    return beta[1], beta[1] / np.sqrt(Vb[1, 1])


# ---------- 4.1 MZ 순위별 절편 ----------
def rank_fe(a):
    """축(열)마다 기간 평균 제거."""
    return a - a.mean(0)


def mz_group(f, y, idx, L=6):
    """그룹 idx 축의 순위별 절편 MZ 기울기. 반환 (b, t)."""
    idx = list(idx)
    return dk_reg(rank_fe(f[:, idx]), rank_fe(y[:, idx]), L)


def mz_interaction(f, y, D_idx, R_idx, L=6):
    """H1′: D ∪ R 축을 풀링, 순위별 절편, y = a + b f + δ (f·1[R]). b_D = b, b_R = b + δ, b_D − b_R = −δ.
    반환 dict(b_D, b_R, diff, t_diff, t_D, t_R)."""
    idx = list(D_idx) + list(R_idx)
    ff, yy = rank_fe(f[:, idx]), rank_fe(y[:, idx])
    dR = np.r_[np.zeros(len(D_idx)), np.ones(len(R_idx))][None, :] * np.ones((f.shape[0], 1))
    X = np.stack([np.ones_like(ff), ff, ff * dR], -1)
    b, V = dk_ols(X, yy, L)
    cR = np.array([0, 1, 1.0])
    seR = np.sqrt(cR @ V @ cR)
    return dict(b_D=b[1], b_R=b[1] + b[2], diff=-b[2], t_diff=-b[2] / np.sqrt(V[2, 2]),
                t_D=b[1] / np.sqrt(V[1, 1]), t_R=(b[1] + b[2]) / seR)


# ---------- 4.2 η 달 고정효과 ----------
def month_fe(a):
    """달(행)마다 축 평균 제거."""
    return a - a.mean(1, keepdims=True)


def eta_fe(loglam, logt, L=6):
    """log e² (logt) 를 log λ 에 달 고정효과로 회귀. 반환 (η, t)."""
    return dk_reg(month_fe(loglam), month_fe(logt), L)


def eta_diff(loglam, logA, logB, L=6):
    """η_A − η_B: log e_A² − log e_B² 를 같은 식으로 회귀. 반환 (차이, t)."""
    return dk_reg(month_fe(loglam), month_fe(logA - logB), L)


def month_slopes(loglam, logt):
    """달별 η̂ (달 안 OLS 기울기)."""
    xc = month_fe(loglam)
    return (xc * month_fe(logt)).sum(1) / (xc ** 2).sum(1)


def hac_mean(x, L=3):
    """평균과 NW(L) t."""
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    n = len(x); g = x - x.mean()
    S = (g @ g) / n
    for l in range(1, L + 1):
        S += 2 * (1 - l / (L + 1)) * (g[l:] @ g[:-l]) / n
    return x.mean(), x.mean() / np.sqrt(S / n)


def acf(x, k):
    g = np.asarray(x, float) - np.mean(x)
    return (g[k:] @ g[:-k]) / (g @ g)


# =====================================================================
# [P3] SJY 진단 (SJY diagnose.py, 설계 문서 2.3절)을 이 추정량 체계로 옮긴 것.
# 표준오차: 월 군집, statsmodels cov_type="cluster" 의 기본 소표본 보정
#   V ×= G/(G−1) · (n−1)/(n−K)   (G = 달 수, n = 관측 수, K = 회귀계수 수: 흡수한 축 절편 포함)
# 축 절편(순위별 절편)은 축마다 기간 평균을 빼서 흡수한다(FWL). 기울기는 C(axis) 더미 회귀와 같다.
# =====================================================================
def sjy_bins(N):
    """[P5] SJY 축 순위 구간 (1부터, 양 끝 포함). 마지막 구간은 PC31~N (프로토콜 v1.1 6.1: 44 자리를 N 으로)."""
    assert N >= 31, f"SJY 구간에는 팩터가 31개 이상 필요 (N = {N})"
    return ((1, 5), (6, 15), (16, 30), (31, N))


SJY_BINS = sjy_bins(44)      # 축 순위 구간 (1부터, 양 끝 포함). 한국(N = 44) 값. compute_stats 는 sjy_bins(N) 을 쓴다


def cluster_ols(X, y, n_absorbed=0, correction=True):
    """풀링 OLS, 달(첫 축) 군집. X: (T, m, p), y: (T, m). n_absorbed: 미리 흡수한 고정효과 수(보정의 K 에 더함).
    반환: β (p,), 공분산 (p, p). correction=False 이면 dk_ols(L=0) 과 같다."""
    Tn, mm, p = X.shape
    Xf = X.reshape(-1, p); yy = y.ravel()
    XtX = Xf.T @ Xf
    beta = np.linalg.solve(XtX, Xf.T @ yy)
    e = yy - Xf @ beta
    g = (Xf * e[:, None]).reshape(Tn, mm, p).sum(1)
    V = np.linalg.solve(XtX, np.linalg.solve(XtX, g.T @ g).T)
    if correction:
        n, K = Tn * mm, p + n_absorbed
        V = V * (Tn / (Tn - 1)) * ((n - 1) / (n - K))
    return beta, V


def axis_slopes(e, y, groups, correction=True, fe="axis"):
    """y_{t,i} = a_i + Σ_g b_g e_{t,i} 1[i ∈ g] (축 절편, 월 군집). e, y: (T, N) PC 좌표.
    groups: {이름: (lo, hi)} 1부터 세는 축 순위 구간(양 끝 포함, 서로 겹치지 않음). 구간 밖 축은 회귀에서 뺀다.
    [P3b] fe="none": 절편 없는 풀링 회귀 y_{t,i} = Σ_g b_g e_{t,i} 1[i ∈ g] (부호 규약 무관, 보정의 K 에 흡수 없음).
    반환: {이름: dict(b, se, t, lo95, hi95)} (CI = b ± 1.96 se, SJY 와 같음)."""
    N = e.shape[1]
    ax = np.arange(1, N + 1)
    used = np.zeros(N, bool)
    for lo, hi in groups.values():
        used |= (ax >= lo) & (ax <= hi)
    if fe == "axis":
        ee, yy, nabs = rank_fe(e[:, used]), rank_fe(y[:, used]), int(used.sum())
    elif fe == "none":
        ee, yy, nabs = e[:, used], y[:, used], 0
    else:
        raise ValueError(fe)
    axu = ax[used]
    X = np.stack([ee * ((axu >= lo) & (axu <= hi))[None, :] for lo, hi in groups.values()], -1)
    b, V = cluster_ols(X, yy, n_absorbed=nabs, correction=correction)
    out = {}
    for j, g in enumerate(groups):
        se = float(np.sqrt(V[j, j]))
        out[g] = dict(b=float(b[j]), se=se, t=float(b[j] / se), lo95=float(b[j] - 1.96 * se), hi95=float(b[j] + 1.96 * se))
    return out


def big_small_slopes(e, y, k=5, correction=True, fe="axis"):
    """SJY ② (H1′): 큰 축(1~k), 작은 축(k+1~N) 기울기 b_D, b_R 과 95% CI. fe: "axis"(SJY) 또는 "none"(절편 없음)."""
    N = e.shape[1]
    r = axis_slopes(e, y, {"big": (1, k), "small": (k + 1, N)}, correction, fe)
    return dict(D=r["big"], R=r["small"])


def bin_table(e, y, lam, bins=SJY_BINS, correction=True, fe="axis"):
    """SJY ③ (H3′): 축 순위 구간별 베팅 크기 |e/λ| 평균, 부호 적중률(e ≠ 0 인 칸), 기울기(구간을 한 회귀에 함께).
    |e/λ| 와 적중률은 e, y 를 함께 뒤집어도 그대로라 부호 규약과 무관하다. fe 는 기울기에만 쓰인다.
    반환: {"PC{lo}-{hi}": dict(bet, hit, b, se, t, n)}."""
    groups = {f"PC{lo}-{hi}": (lo, hi) for lo, hi in bins}
    sl = axis_slopes(e, y, groups, correction, fe)
    out = {}
    for g, (lo, hi) in groups.items():
        ee, yy, ll = e[:, lo - 1:hi], y[:, lo - 1:hi], lam[:, lo - 1:hi]
        nz = ee != 0
        out[g] = dict(bet=float(np.abs(ee / ll)[nz].mean()), hit=float((np.sign(ee) == np.sign(yy))[nz].mean()),
                      b=sl[g]["b"], se=sl[g]["se"], t=sl[g]["t"], n=int(nz.sum()))
    return out


def static_timing_panel(y, vS, vT, correction=True):
    """SJY ④ (H2′): y_{j,t+1} = a + γ v^S_{j,t} + η v^T_{j,t} (팩터 × 월 풀링, 월 군집). 입력 (T, N) 팩터 좌표.
    반환 dict(gamma, eta, t_gamma, t_eta, diff = η − γ, t_diff, n)."""
    X = np.stack([np.ones_like(vS), vS, vT], -1)
    b, V = cluster_ols(X, y, 0, correction)
    c = np.array([0.0, -1.0, 1.0])
    d = float(c @ b)
    return dict(gamma=float(b[1]), eta=float(b[2]), t_gamma=float(b[1] / np.sqrt(V[1, 1])), t_eta=float(b[2] / np.sqrt(V[2, 2])),
                diff=d, t_diff=float(d / np.sqrt(c @ V @ c)), n=int(y.size))


def risk_share_bins(e, lam, bins=SJY_BINS):
    """SJY ①: 축 구간별 사전 위험 비중 e²/λ 의 월 평균."""
    q = e ** 2 / lam
    sh = (q / q.sum(1, keepdims=True)).mean(0)
    return {f"PC{lo}-{hi}": float(sh[lo - 1:hi].sum()) for lo, hi in bins}


# =====================================================================
# [P3b] 절편 없는 풀링 MZ 회귀와 고유벡터 부호 규약 (3단계 Q1 답: (c) 기본, (b) 견고성)
# - 절편 없는 회귀 y_{t,i} = b e_{t,i}: 열 부호를 달마다 어떻게 뒤집어도 e·y, e² 가 그대로라 b 와 표준오차가 바뀌지 않는다.
#   b = 1 이면 예상치가 편향 없이 맞고, b = 0 이면 예측력이 없다(정적 프리미엄을 맞히는 부분도 b 에 들어간다).
# - 부호 규약(순위별 절편 회귀의 비교 열용):
#     "eigh"   : eigh 출력 그대로
#     "prev"   : 전달(정렬된) 고유벡터와의 내적이 음이면 열을 뒤집는다 (align_signs_prev). 첫 달은 그대로.
#     "sjy"    : 달마다 각 열의 최대 절댓값 원소를 양수로 (SJY run_mvp.py)
#   부호 s (T, N) 를 PC 좌표에 곱해서 쓴다: e_{t,j} → s_{t,j} e_{t,j} (y 좌표도 같은 s).
# =====================================================================
def mz_origin_group(e, y, idx, L=6):
    """절편 없는 풀링 MZ: 그룹 idx 축에서 y = b e. 반환 (b, DK t)."""
    idx = list(idx)
    b, V = dk_ols(e[:, idx][..., None], y[:, idx], L)
    return float(b[0]), float(b[0] / np.sqrt(V[0, 0]))


def mz_origin_interaction(e, y, D_idx, R_idx, L=6):
    """절편 없는 풀링: D ∪ R 축에서 y = b_D e 1[D] + b_R e 1[R]. 차이 b_D − b_R 과 DK t.
    반환 dict(b_D, b_R, diff, t_diff, t_D, t_R) (mz_interaction 과 같은 키)."""
    idx = list(D_idx) + list(R_idx)
    ee, yy = e[:, idx], y[:, idx]
    dD = np.r_[np.ones(len(D_idx)), np.zeros(len(R_idx))][None, :]
    X = np.stack([ee * dD, ee * (1 - dD)], -1)
    b, V = dk_ols(X, yy, L)
    c = np.array([1.0, -1.0])
    d = float(c @ b)
    return dict(b_D=float(b[0]), b_R=float(b[1]), diff=d, t_diff=d / float(np.sqrt(c @ V @ c)),
                t_D=float(b[0] / np.sqrt(V[0, 0])), t_R=float(b[1] / np.sqrt(V[1, 1])))


def align_signs_prev(Q):
    """전달 정렬 부호 s (T, N) ∈ {+1, −1}. Q: (T, N, N), 열 = 고유벡터(순위 순).
    s_0 = 1, s_t,j = sign(q_t,j′ (s_{t−1,j} q_{t−1,j})) (내적이 0 이면 +1). 같은 입력이면 같은 출력(결정적).
    입력 열 부호를 달마다 바꿔도 결과 열(s·q)은 열마다 전체 부호 하나만 다르다(내적 0 인 경우 제외)."""
    T, N = Q.shape[0], Q.shape[2]
    s = np.ones((T, N))
    for t in range(1, T):
        dot = np.einsum("ij,ij->j", Q[t], Q[t - 1]) * s[t - 1]
        s[t] = np.where(dot < 0, -1.0, 1.0)
    return s


def signs_max_abs(Q):
    """SJY 규칙 부호 s (T, N): 달마다 각 열의 최대 절댓값 원소(동률이면 앞 원소)가 양수가 되게."""
    idx = np.abs(Q).argmax(1)                                         # (T, N)
    v = np.take_along_axis(Q, idx[:, None, :], 1)[:, 0, :]
    return np.where(v < 0, -1.0, 1.0)


def sign_convention(Q, conv):
    """부호 규약 이름 → 부호 s (T, N). conv ∈ {"eigh", "prev", "sjy"}."""
    if conv == "eigh":
        return np.ones((Q.shape[0], Q.shape[2]))
    if conv == "prev":
        return align_signs_prev(Q)
    if conv == "sjy":
        return signs_max_abs(Q)
    raise ValueError(conv)


# =====================================================================
# [P3c] 프로토콜 v0.3 6.1·6.3 보조 함수
# - origin_decomp: 절편 없는 b 의 항등식 분해  b = (1 − w) b_순위별 + w b_축평균  (부호 s 를 곱한 좌표에서)
#     w = T Σ_i ē_i² / Σ e²,  b_축평균 = Σ ē_i ȳ_i / Σ ē_i²,  b_순위별 = Σ (e − ē)(y − ȳ) / Σ (e − ē)²
# - align_lowdot: 전달 정렬에서 |q_t,j′ q_{t−1,j}| < thr 인 (달, 순위) 칸 수 (같은 순위 짝짓기가 약한 칸)
# =====================================================================
def origin_decomp(e, y, idx):
    """e, y: (T, N) 좌표(부호 규약을 이미 곱한 것), idx: 축 번호들. 반환 dict(b_origin, w, b_axismean, b_rankfe)."""
    idx = list(idx)
    eg, yg = e[:, idx], y[:, idx]
    T = eg.shape[0]
    em, ym = eg.mean(0), yg.mean(0)
    sxx = float((eg ** 2).sum())
    bxx, bxy = T * float((em ** 2).sum()), T * float((em * ym).sum())
    wxx, wxy = float(((eg - em) ** 2).sum()), float(((eg - em) * (yg - ym)).sum())
    return dict(b_origin=float((eg * yg).sum()) / sxx, w=bxx / sxx,
                b_axismean=bxy / bxx if bxx > 0 else np.nan, b_rankfe=wxy / wxx if wxx > 0 else np.nan)


def align_lowdot(Q, thr=0.5, k=5):
    """|q_t,j′ q_{t−1,j}| < thr 인 칸 수 (t = 2..T). 반환 dict(n, n_D (순위 1~k), n_R, cells, share)."""
    dots = np.abs(np.einsum("tij,tij->tj", Q[1:], Q[:-1]))
    low = dots < thr
    return dict(n=int(low.sum()), n_D=int(low[:, :k].sum()), n_R=int(low[:, k:].sum()),
                cells=int(low.size), share=float(low.mean()))
