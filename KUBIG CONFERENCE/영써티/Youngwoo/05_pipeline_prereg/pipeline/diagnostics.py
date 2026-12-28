"""덤프 하나(run.run 결과)에서 프로토콜 통계 묶음을 계산한다 (시뮬레이션용).
- η_S, η_M, η_T, η_y (4.2, 달 고정효과), 차이 T − S, M − S, M − y 와 DK t (지연 0, 3, 6)
- H1′: b_D, b_R (예상치 M, D = PC1~5, R = PC6~N), b_D − b_R 과 DK t (지연 0, 3, 6)
- 그룹 MZ b (순위별 절편; PC1-5, 6-10, 11-20, 21-N; 예상치 M)
- [P5] 축 묶음은 덤프의 팩터 수 N 으로 만든다(axis_groups, axis_split, estimators.sjy_bins; 프로토콜 v1.1 6.1).
  N = 44 이면 이전 묶음·키 이름과 같다. 미국 HKS(N = 50)는 키가 "PC21-50", "PC31-50" 이 된다.
- 사전 위험 중 R 몫 (k = 5) 평균: S, M, T
- SR: {S, M, T} × {full, D_k5, R_k5}
- 실시간·사후 κ, (참 국면이 있으면) 참 국면과의 κ
- [P3] SJY 진단 (estimators 의 SJY 절): b_D, b_R 과 95% CI(월 군집), 축 순위 구간별 |e/λ|·부호 적중률·기울기,
  정적 평균 대 타이밍 성분 패널 회귀(γ, η), 구간별 사전 위험 비중. 접두어 "{기간}.sjy."
- [P3b] MZ 기울기(H1 b_D·b_R·차이, 그룹 MZ, SJY ②·③ 기울기)의 기본 정의 = 절편 없는 풀링 회귀 y = b e (부호 규약 무관).
  이전 정의(순위별·축 절편 회귀)는 부호 규약별 비교 열로 함께 낸다: 키 끝(또는 통계 이름 끝)에
  "_rankfe_eigh"(eigh 그대로), "_rankfe_prevalign"(전달 정렬), "_rankfe_sjy"(SJY 규칙).
- [P3c] 프로토콜 v0.3 6.1 결합 통계 (타이밍 성분 기준): f = Q′(v − μ̄), 목표 = Q′(y − μ̄), 절편 없는 풀링 회귀.
  키 "{기간}.H1T.*" 와 묶음 "{기간}.joint.{bT_diff, bT_R, dR5, SR_T_D5}". M 기준 "{기간}.H1.*" 은 기술통계로 남긴다.
  안전장치: joint_T=None(기본)이면 truth 가 있을 때(시뮬레이션)만 계산한다. 한국 자료는 확정 뒤 최종 실행에서
  joint_T=True 로 명시해야 계산된다.
- [P3c] 6.3 기술통계: 절편 없는 b 의 분해(전달 정렬 부호) "{기간}.decM.{D,R}.{w, b_axismean, b_rankfe}"
  (T 기준을 계산할 때는 "decT" 도), 전달 정렬의 약한 짝 "align.lowdot05.{n, n_D, n_R, cells, share}" (|내적| < 0.5).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from .config import PERIODS
from .estimators import (align_lowdot, big_small_slopes, bin_table, eta_diff, eta_fe, mz_group,
                         mz_interaction, mz_origin_group, mz_origin_interaction, origin_decomp, risk_share_bins,
                         sign_convention, sjy_bins, static_timing_panel)
from .portfolio import build, pc_coords, risk_share_R, sr_stats

LAGS = (0, 3, 6)
K_D = 5                                                                # D = PC1~5


def axis_groups(N):
    """[P5] 그룹 MZ 의 축 묶음 (0부터 세는 열 번호). 마지막 묶음은 PC21~N, 이름 "PC21-{N}" (N = 44 이면 이전 이름 그대로)."""
    assert N > 20, f"축 묶음에는 팩터가 21개 이상 필요 (N = {N})"
    return {"PC1-5": range(0, 5), "PC6-10": range(5, 10), "PC11-20": range(10, 20), f"PC21-{N}": range(20, N)}


def axis_split(N):
    """[P5] 결합 통계의 큰 축 D = PC1~5, 작은 축 R = PC6~N (0부터 세는 열 번호)."""
    assert N > K_D, N
    return range(0, K_D), range(K_D, N)


# 한국(N = 44) 값. 외부 스크립트 호환용. compute_stats 와 joint_T_regression 은 자료의 N 에서 다시 만든다.
GROUPS = axis_groups(44)
D_IDX, R_IDX = axis_split(44)
RANKFE_CONV = {"eigh": "_rankfe_eigh", "prev": "_rankfe_prevalign", "sjy": "_rankfe_sjy"}   # [P3b] 부호 규약 → 접미어


def period_masks(t_next, names=("full", "pre2026")):
    tn = pd.to_datetime(t_next)
    return {p: np.asarray((tn >= PERIODS[p][0]) & (tn <= PERIODS[p][1])) for p in names}


def coords(dump):
    Q = dump["Q"]
    E = {"S": pc_coords(Q, dump["mu"]), "M": pc_coords(Q, dump["v"])}
    E["T"] = E["M"] - E["S"]
    E["y"] = pc_coords(Q, dump["y"])
    return E


def eta_block(ll, logs, mk, pairs, singles, prefix, out):
    for a in singles:
        b, t = eta_fe(ll[mk], logs[a][mk], 6)
        out[f"{prefix}.eta.{a}"] = b
        out[f"{prefix}.eta.{a}.t6"] = t
    for a, b_ in pairs:
        for L in LAGS:
            d, t = eta_diff(ll[mk], logs[a][mk], logs[b_][mk], L)
            out[f"{prefix}.eta.{a}-{b_}"] = d
            out[f"{prefix}.eta.{a}-{b_}.t{L}"] = t


def kappa_mean(a, b):
    ks = []
    for j in range(a.shape[1]):
        if len(np.unique(np.r_[a[:, j], b[:, j]])) == 2:
            ks.append(cohen_kappa_score(a[:, j], b[:, j]))
    return float(np.mean(ks)) if ks else np.nan, float((a == b).mean())


def timing_coords(Q, v, mu, y):
    """[P3c] 6.1 의 회귀 좌표: f_{t,i} = (Q_t′(v_t − μ̄_t))_i, 목표 (Q_t′(y_{t+1} − μ̄_t))_i. 입력은 팩터 좌표 (T, N)."""
    return pc_coords(Q, v - mu), pc_coords(Q, y - mu)


def joint_T_regression(fT, yT, L=6):
    """[P3c] 절편 없는 풀링: yT = b_D fT 1[D] + b_R fT 1[R]. mz_origin_interaction 과 같은 반환.
    [P5] D = PC1~5, R = PC6~N (N = fT 의 열 수)."""
    d_idx, r_idx = axis_split(fT.shape[1])
    return mz_origin_interaction(fT, yT, d_idx, r_idx, L)


def sjy_block(E, lam, D, mk, prefix, out, k=5, signs=None):
    """[P3] SJY 진단 묶음 (예상치 M). E: coords(D), mk: 기간 마스크.
    [P3b] 기울기 기본 = 절편 없음. signs: {규약: 부호 (T, N)} 이면 축 절편 기울기를 규약별 접미어 키로 함께 낸다.
    [P5] 축 순위 구간의 마지막은 PC31~N (N = 팩터 수)."""
    e, y, la = E["M"][mk], E["y"][mk], lam[mk]
    bins = sjy_bins(e.shape[1])
    bs = big_small_slopes(e, y, k, fe="none")
    for g, r in bs.items():
        for key in ("b", "se", "t", "lo95", "hi95"):
            out[f"{prefix}.sjy.b{g}.{key}"] = r[key]
    for g, r in bin_table(e, y, la, bins, fe="none").items():
        for key in ("bet", "hit", "b", "t"):
            out[f"{prefix}.sjy.bin.{g}.{key}"] = r[key]
    for conv, s in (signs or {}).items():
        sx, es, ys = RANKFE_CONV[conv], e * s[mk], y * s[mk]
        for g, r in big_small_slopes(es, ys, k, fe="axis").items():
            for key in ("b", "se", "t", "lo95", "hi95"):
                out[f"{prefix}.sjy.b{g}{sx}.{key}"] = r[key]
        for g, r in bin_table(es, ys, la, bins, fe="axis").items():
            out[f"{prefix}.sjy.bin.{g}.b{sx}"], out[f"{prefix}.sjy.bin.{g}.t{sx}"] = r["b"], r["t"]
    pn = static_timing_panel(D["y"][mk], D["mu"][mk], D["v"][mk] - D["mu"][mk])
    for key in ("gamma", "t_gamma", "eta", "t_eta", "diff", "t_diff"):
        out[f"{prefix}.sjy.panel.{key}"] = pn[key]
    for g, v in risk_share_bins(e, la, bins).items():
        out[f"{prefix}.sjy.share.{g}"] = v


def compute_stats(out, truth=None, extra_eta=None, periods=("full", "pre2026"), sjy=True, rankfe=("eigh", "prev", "sjy"),
                  joint_T=None):
    """out: run.run 의 반환. truth: simulate 의 truth (없으면 참 국면 κ 생략).
    extra_eta: {이름: (로그 e_A², 로그 e_B²)} 추가 η 차이 (위약용).
    periods: PERIODS 의 이름들 ("y2026" 은 10개월, 기술통계용). sjy: SJY 진단 포함 여부.
    rankfe: 비교 열로 낼 순위별 절편 회귀의 부호 규약 ("eigh", "prev", "sjy"; 빈 튜플이면 생략).
    joint_T: 6.1 T 기준 예측 회귀 계산 여부. None 이면 truth 가 있을 때만(시뮬레이션)."""
    D = out["dump"]
    E = coords(D)
    N = E["M"].shape[1]                                                 # [P5] 축 묶음은 팩터 수 N 에서 (한국 44, 미국 HKS 50)
    GROUPS, (D_IDX, R_IDX) = axis_groups(N), axis_split(N)
    signs = {c: sign_convention(D["Q"], c) for c in rankfe}
    s_prev = signs["prev"] if "prev" in signs else sign_convention(D["Q"], "prev")
    do_T = (truth is not None) if joint_T is None else bool(joint_T)
    if do_T:
        fT, yT = timing_coords(D["Q"], D["v"], D["mu"], D["y"])
    lam = D["lam_e"]; ll = np.log(lam)
    logs = {k: np.log(v ** 2) for k, v in E.items()}
    res = {}
    for p, mk in period_masks(D["t_next"], periods).items():
        eta_block(ll, logs, mk, [("T", "S"), ("M", "S"), ("M", "y")], ["S", "M", "T", "y"], p, res)
        if extra_eta:
            for name, (la, lb) in extra_eta.items():
                for L in LAGS:
                    d, t = eta_diff(ll[mk], la[mk], lb[mk], L)
                    res[f"{p}.{name}"] = d
                    res[f"{p}.{name}.t{L}"] = t
        eM, ey = E["M"][mk], E["y"][mk]
        for L in LAGS:                                                  # [P3b] 기본: 절편 없음
            h = mz_origin_interaction(eM, ey, D_IDX, R_IDX, L)
            res[f"{p}.H1.b_D"], res[f"{p}.H1.b_R"], res[f"{p}.H1.diff"] = h["b_D"], h["b_R"], h["diff"]
            res[f"{p}.H1.diff.t{L}"] = h["t_diff"]
        for g, idx in GROUPS.items():
            b, t = mz_origin_group(eM, ey, idx, 6)
            res[f"{p}.mzM.{g}"], res[f"{p}.mzM.{g}.t6"] = b, t
        for conv, s in signs.items():                                    # 이전 정의(순위별 절편) × 부호 규약
            sx, es, ys = RANKFE_CONV[conv], eM * s[mk], ey * s[mk]
            for L in LAGS:
                h = mz_interaction(es, ys, D_IDX, R_IDX, L)
                res[f"{p}.H1.b_D{sx}"], res[f"{p}.H1.b_R{sx}"], res[f"{p}.H1.diff{sx}"] = h["b_D"], h["b_R"], h["diff"]
                res[f"{p}.H1.diff{sx}.t{L}"] = h["t_diff"]
            for g, idx in GROUPS.items():
                b, t = mz_group(es, ys, idx, 6)
                res[f"{p}.mzM.{g}{sx}"], res[f"{p}.mzM.{g}{sx}.t6"] = b, t
        for x in ("S", "M", "T"):
            res[f"{p}.Rshare5.{x}"] = float(risk_share_R(E[x][mk], lam[mk], 5).mean())
            for proj, k in (("full", None), ("D", 5), ("R", 5)):
                r = build(E[x], lam, D["Q"], D["y"], proj, k)["r"][mk]
                res[f"{p}.SR.{x}.{proj if proj == 'full' else proj + '_k5'}"] = sr_stats(r)["SR"]
        res[f"{p}.dR5"] = res[f"{p}.Rshare5.M"] - res[f"{p}.Rshare5.S"]
        # [P3c] 6.3: 절편 없는 b 의 분해 (M 기준, 전달 정렬 부호)
        sp = s_prev[mk]
        for g, idx in (("D", D_IDX), ("R", R_IDX)):
            dc = origin_decomp(eM * sp, ey * sp, idx)
            for key in ("w", "b_axismean", "b_rankfe"):
                res[f"{p}.decM.{g}.{key}"] = dc[key]
        # [P3c] 6.1: 타이밍 성분 기준 결합 통계
        if do_T:
            f, yy = fT[mk], yT[mk]
            for L in LAGS:
                h = joint_T_regression(f, yy, L)
                res[f"{p}.H1T.b_D"], res[f"{p}.H1T.b_R"], res[f"{p}.H1T.diff"] = h["b_D"], h["b_R"], h["diff"]
                res[f"{p}.H1T.diff.t{L}"], res[f"{p}.H1T.b_D.t{L}"], res[f"{p}.H1T.b_R.t{L}"] = h["t_diff"], h["t_D"], h["t_R"]
            for g, idx in (("D", D_IDX), ("R", R_IDX)):
                dc = origin_decomp(f * sp, yy * sp, idx)
                for key in ("w", "b_axismean", "b_rankfe"):
                    res[f"{p}.decT.{g}.{key}"] = dc[key]
            res[f"{p}.joint.bT_diff"], res[f"{p}.joint.bT_R"] = res[f"{p}.H1T.diff"], res[f"{p}.H1T.b_R"]
            res[f"{p}.joint.dR5"], res[f"{p}.joint.SR_T_D5"] = res[f"{p}.dR5"], res[f"{p}.SR.T.D_k5"]
        if sjy:
            sjy_block(E, lam, D, mk, p, res, signs=signs)
    # [P3c] 전달 정렬의 약한 짝 (88개월 전체, |q_t,j′ q_(t−1),j| < 0.5)
    for key, v in align_lowdot(D["Q"], 0.5).items():
        res[f"align.lowdot05.{key}"] = v
    # κ (88개월 전체)
    rt = D["bull"].astype(int)
    IS = out.get("is_")
    if IS is not None:
        days = pd.DatetimeIndex(IS["days"])
        pos = days.searchsorted(pd.DatetimeIndex(D["t"]), side="right") - 1
        bull_state = np.nanargmax(IS["m01"], axis=1)
        is_bull = (IS["S_all"][pos] == bull_state[None, :]).astype(int)
        res["kappa.rt_is"], res["agree.rt_is"] = kappa_mean(is_bull, rt)
        res["bull_share.rt"], res["bull_share.is"] = float(rt.mean()), float(is_bull.mean())
        if truth is not None and truth.get("states") is not None:
            st = truth["states"][pos]
            tb = ((st * truth["q"][None, :]) > 0).astype(int) if truth["scenario"] == 2 else (st > 0).astype(int)
            res["kappa.rt_true"], res["agree.rt_true"] = kappa_mean(tb, rt)
            res["kappa.is_true"], res["agree.is_true"] = kappa_mean(tb, is_bull)
    return res
