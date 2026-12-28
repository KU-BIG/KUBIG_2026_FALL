"""PCA, D/R 분해, 비중과 정규화, 회전율(z, 금액), 손익분기 비용, 위험 몫."""
import numpy as np


def pca(C):
    """고윳값 내림차순 (λ, Q)."""
    lam_e, Q = np.linalg.eigh(C)
    return lam_e[::-1], Q[:, ::-1]


def split_views(v, Q, K_LIST):
    """D_k = P_k v, R_k = v − D_k (팩터 좌표). run_mvp_p0.step 과 같은 연산."""
    out = {}
    for kk in K_LIST:
        P = Q[:, :kk] @ Q[:, :kk].T
        out[f"D_k{kk}"] = P @ v
        out[f"R_k{kk}"] = v - P @ v
    return out


def weights(views, Q, lam_e, C):
    """w_raw = Σ⁻¹X (PC 공간), w = w_raw / √(w_raw′ C w_raw) (사전 변동성 1)."""
    w_raw = {n: Q @ ((Q.T @ vw) / lam_e) for n, vw in views.items()}
    w = {n: wr / np.sqrt(wr @ C @ wr) for n, wr in w_raw.items()}
    return w_raw, w


# ---------- 덤프 후처리 (PC 좌표, 월 × 축 배열) ----------
def pc_coords(Q, x):
    """e_t = Q_t′ x_t. Q: (T, N, N), x: (T, N)."""
    return np.einsum("tij,ti->tj", Q, x)


def axis_mask(N, proj, k=None):
    if proj == "full":
        return np.ones(N, bool)
    return np.arange(N) < k if proj == "D" else np.arange(N) >= k


def build(e, lam, Q, y, proj="full", k=None):
    """PC 좌표 예상치 e 로 전략 만들기 (p1b_analysis.build 와 같은 식). 반환: w, w_raw, 사전 분산 var, z 단위 월수익 r."""
    mask = axis_mask(e.shape[1], proj, k)
    ee = e * mask
    var = (ee ** 2 / lam).sum(1)
    w_raw = np.einsum("tij,tj->ti", Q, ee / lam)
    w = w_raw / np.sqrt(var)[:, None]
    return dict(w=w, w_raw=w_raw, var=var, r=(w * y).sum(1))


def risk_share_R(e, lam, k):
    """사전 위험 중 R 몫 B_k/(A_k + B_k), q_i = e_i²/λ_i."""
    q = e ** 2 / lam
    return q[:, k:].sum(1) / q.sum(1)


def turnover_z(W):
    """Σ|w_t − w_{t−1}| (첫 달 0; 0~1단계 strategy_returns 의 to_ 열과 같음)."""
    return np.r_[0.0, np.abs(np.diff(W, axis=0)).sum(1)]


def money_legs(w, beta, sd):
    """u = w/(σ√21) 팩터 롱숏 명목 금액, h = −Σβu 시장 헤지."""
    u = w / (sd * np.sqrt(21))
    return u, -(beta * u).sum(1)


def money_turnover(u, h):
    """TO_b = Σ|Δu| + |Δh| (첫 달 nan)."""
    return np.r_[np.nan, np.abs(np.diff(u, axis=0)).sum(1) + np.abs(np.diff(h))]


def breakeven_bp(money_ret, to_b):
    """손익분기 편도 비용 = 평균 금액 수익 ÷ 평균 회전율 × 1e4 (팩터 내 재구성을 뺀 상한)."""
    return np.nanmean(money_ret) / np.nanmean(to_b) * 1e4


def sr_stats(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    m, s = x.mean(), x.std(ddof=1)
    return dict(mean=m, sd=s, SR=m / s * np.sqrt(12), t=m / s * np.sqrt(len(x)), n=len(x))
