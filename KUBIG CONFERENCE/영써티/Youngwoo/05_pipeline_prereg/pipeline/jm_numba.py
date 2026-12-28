"""[P4] jump model 가속: 거리 행렬 L 과 DP (regime._loss, regime._dp) 를 numba 로 컴파일한 것.

연산 순서는 numpy 코드와 같게 둔다(fastmath 없음 → LLVM 이 곱셈·덧셈을 FMA 로 합치거나 순서를 바꾸지 않는다).
- L[t, k] = 0.5 · Σ_j (X[t, j] − θ[k, j])²  : numpy 의 .sum(-1) 은 7개 항을 앞에서부터 차례로 더한다(P4 보고서 5번: 무작위 입력
  수백 개에서 비트 단위로 확인). 여기서도 j = 0 항에서 시작해 j = 1, …, p−1 을 차례로 더한다. (x − θ)**2 는 numpy 에서 x·x 와 같다.
- DP: regime._dp 와 같은 식·같은 동점 규칙(값이 같으면 유지). 경로 dtype int64.
국면 평균 θ, 빈 국면 대체(난수), 수렴 판정, KMeans 초기화는 regime.jm_fit 에서 그대로 numpy·sklearn 으로 한다.
"""
import numpy as np
from numba import njit


@njit(cache=True, fastmath=False)
def loss_matrix(X, th):
    T, p = X.shape
    K = th.shape[0]
    L = np.empty((T, K))
    for t in range(T):
        for k in range(K):
            d = X[t, 0] - th[k, 0]
            acc = d * d
            for j in range(1, p):
                d = X[t, j] - th[k, j]
                acc = acc + d * d
            L[t, k] = 0.5 * acc
    return L


@njit(cache=True, fastmath=False)
def dp(L, lam):
    T = L.shape[0]
    B0 = np.zeros(T, dtype=np.uint8)
    B1 = np.zeros(T, dtype=np.uint8)
    v0 = L[0, 0]
    v1 = L[0, 1]
    for t in range(1, T):
        s0 = v1 + lam
        s1 = v0 + lam
        if v0 <= s0:
            n0 = L[t, 0] + v0
        else:
            n0 = L[t, 0] + s0
            B0[t] = 1
        if v1 <= s1:
            n1 = L[t, 1] + v1
            B1[t] = 1
        else:
            n1 = L[t, 1] + s1
        v0 = n0
        v1 = n1
    new = np.empty(T, dtype=np.int64)
    cur = 0 if v0 <= v1 else 1
    new[T - 1] = cur
    for t in range(T - 1, 0, -1):
        cur = B0[t] if cur == 0 else B1[t]
        new[t - 1] = cur
    obj = v0 if v0 <= v1 else v1
    return new, obj


@njit(cache=True, fastmath=False)
def _loss_dp(X, th, lam):
    return dp(loss_matrix(X, th), lam)


def loss_dp(X, th, lam):
    """regime._loss_dp_python 과 같은 반환 (경로 int64 배열, 목적함수 float)."""
    new, obj = _loss_dp(np.ascontiguousarray(X, dtype=np.float64), np.ascontiguousarray(th, dtype=np.float64), float(lam))
    return new, float(obj)
