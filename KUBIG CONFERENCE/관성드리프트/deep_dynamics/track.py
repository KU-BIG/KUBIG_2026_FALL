"""썬더힐 West 트랙의 공통 계산: 기하(방향·곡률·법선·투영), 목표 속도, 가장 빠른 기록 랩 찾기.

트랙 파일은 track_osm.py (OSM 노면 중앙선 ± 실측 폭, GPS 고도 경사 지도) 가 만들고, 이 파일의 함수를 쓴다.
[12/17] 이전 방식 (기록 주행선 ± 고정 폭, --method recorded) 은 삭제 (11/19 팀 결정으로 안 씀).

python -m deep_dynamics.track [--out data/tracks]     # = track_osm.build_all
"""
import argparse
import json

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.spatial import cKDTree

from . import data as D

G = 9.81
MU0, AX_ACC0, AX_DEC0 = 1.2, 4.3, -5.1  # 데이터에서 잰 기준값 (문서 5-5)


# ---------------------------------------------------------------- 기하
def heading_curv(p, smooth=15):
    d = np.gradient(p, axis=0)
    psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    dd = np.gradient(d, axis=0)
    kappa = (d[:, 0] * dd[:, 1] - d[:, 1] * dd[:, 0]) / np.hypot(*d.T) ** 3
    if smooth:
        kappa = uniform_filter1d(kappa, smooth, mode="wrap")
    return psi, kappa


def closed_grad(p):
    """닫힌 곡선의 중앙 차분 (wrap)."""
    return 0.5 * (np.roll(p, -1, 0) - np.roll(p, 1, 0))


def normals(p):
    d = closed_grad(p)
    t = d / np.linalg.norm(d, axis=1, keepdims=True)
    return np.stack([-t[:, 1], t[:, 0]], 1)  # 왼쪽 법선


def project(path, pts):
    """pts (M,2) → 가장 가까운 경로 점 인덱스, 횡위치 (왼쪽 +)."""
    idx = cKDTree(path).query(pts)[1]
    nrm = normals(path)
    ey = np.einsum("ij,ij->i", pts - path[idx], nrm[idx])
    return idx, ey


# ---------------------------------------------------------------- 목표 속도
def speed_profile(kappa, ds=1.0, mu=MU0, ax_acc=AX_ACC0, ax_dec=AX_DEC0, vmax=None, closed=True):
    """코너 한계 √(μg/|κ|) → 앞→뒤로 가속 한계 → 뒤→앞으로 감속 한계. 닫힌 트랙은 두 바퀴 돌려 이음매를 맞춤."""
    vlim = np.sqrt(mu * G / np.maximum(np.abs(kappa), 1e-6))
    if vmax is not None:
        vlim = np.minimum(vlim, vmax)
    n = len(vlim)
    reps = 3 if closed else 1
    v = np.tile(vlim, reps)
    for i in range(1, len(v)):
        v[i] = min(v[i], np.sqrt(v[i - 1] ** 2 + 2 * ax_acc * ds))
    for i in range(len(v) - 2, -1, -1):
        v[i] = min(v[i], np.sqrt(v[i + 1] ** 2 + 2 * abs(ax_dec) * ds))
    return v[(reps // 2) * n:(reps // 2 + 1) * n] if closed else v


# ---------------------------------------------------------------- 데이터에서 트랙 만들기
def complete_laps(sg, min_len=2000.0, close_tol=5.0):
    """한 구간에서 출발점으로 돌아오는 완전한 바퀴들 [(평균속도, i0, k)]."""
    x, y = sg["x"], sg["y"]
    d = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    laps, i0 = [], 0
    while True:
        far = np.where(d - d[i0] > min_len)[0]
        if len(far) == 0:
            break
        j = far[0]
        k = np.where(np.hypot(x[j:] - x[i0], y[j:] - y[i0]) < close_tol)[0]
        if len(k) == 0:
            break
        k = j + k[0]
        laps.append((float(sg["s"][i0:k, 0].mean()), i0, k))
        i0 = k
    return laps


def best_lap(runs):
    best = None
    for r in runs:
        for sg in D.load_run(r):
            for v, i0, k in complete_laps(sg):
                if best is None or v > best[0]:
                    best = (v, r, sg, i0, k)
    v, r, sg, i0, k = best
    return dict(run=r, v_mean=v, x=sg["x"][i0:k], y=sg["y"][i0:k], s=sg["s"][i0:k], u=sg["u"][i0:k],
                t0=float(sg["t"][i0]), t1=float(sg["t"][k]), lap_time=float(sg["t"][k] - sg["t"][i0]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/tracks")
    a = ap.parse_args()
    from .track_osm import build_all
    _, info, _ = build_all(out_dir=a.out)
    print(json.dumps(info, indent=1, ensure_ascii=False))
