"""A-2.4 추정량.
- MZ 순위별 절편: 고유벡터 열 하나의 부호를 (모든 달에서) 뒤집어도 b, t 가 같은지 (가상 자료).
- MZ 상호작용 b_D − b_R: 같은 부호 불변성 (가상 자료). 한국 자료로는 계산하지 않는다.
- MZ 그룹 b(순위별 절편): 1c-2 (b) 표 재현 (이미 본 값).
- η 차이 회귀: 1c Q1 표(A_s0, B_s0, CA_s0 의 M − S, T − S, 지연 0/3/6) 재현.
- [P3] SJY 진단: 고유벡터 열 부호를 뒤집어도 b_D, b_R(95% CI 포함)과 구간별 |e/λ|·부호 적중률·기울기가 같은지
  (가상 자료 + v4 기준 덤프). SJY diagnose.txt 재현(4가지 가중, 반올림 자리까지).
- [P3b] 절편 없는 풀링 MZ: 열 부호를 달마다 무작위로 뒤집어도 b(그리고 se, t, CI)가 1e-12 안에서 같다.
  전달 정렬(align_signs_prev): 같은 입력 → 같은 출력, 달마다 뒤집은 입력 → 열마다 전체 부호 하나만 다름.
  compute_stats: Q 의 열 부호를 달마다 뒤집은 덤프에서 기본(절편 없음)·_rankfe_prevalign 키가 그대로인지.
- [P3c] 6.1 타이밍 성분 결합 통계(가상 자료만; 한국 자료로는 계산하지 않는다):
  달마다 부호를 무작위로 뒤집어도 H1T·joint·분해·정렬 칸 수 차이 0, 심은 타이밍 신호를 b^T 가 되찾는지,
  정적 평균만 있는 세계에서 b^T ≈ 0 (M 기준 b 는 양수로 치우침), truth 없으면 T 기준을 계산하지 않는 안전장치.
이전 기준(p1, p1b, p1c)이 없으면 해당 재현 테스트는 건너뛴다.
"""
import numpy as np
import pandas as pd

from common import BASE_V4, OLD, ROOT, record, require
from pipeline.estimators import (SJY_BINS, align_signs_prev, big_small_slopes, bin_table, dk_reg, eta_diff, mz_group,
                                 mz_interaction, mz_origin_group, mz_origin_interaction, signs_max_abs,
                                 static_timing_panel)
from pipeline.portfolio import pc_coords

GROUPS = {"PC1-5": range(0, 5), "PC6-10": range(5, 10), "PC11-20": range(10, 20), "PC21-44": range(20, 44)}
P1C = ROOT / "work/results/p1c"


def _synthetic(seed=7, T=88, N=44):
    rng = np.random.default_rng(seed)
    f = rng.standard_normal((T, N)) * np.linspace(2, 0.2, N) + rng.standard_normal(N)        # 축마다 평균이 다름
    y = 0.3 * f + rng.standard_normal((T, N)) + rng.standard_normal(N)
    return f, y


def test_mz_sign_invariance():
    f, y = _synthetic()
    rows = []
    for col in (0, 3, 7, 30):
        s = np.ones(f.shape[1]); s[col] = -1
        f2, y2 = f * s, y * s
        for g, idx in GROUPS.items():
            for L in (0, 3, 6):
                b1, t1 = mz_group(f, y, idx, L); b2, t2 = mz_group(f2, y2, idx, L)
                bc1, _ = dk_reg(f[:, list(idx)], y[:, list(idx)], L); bc2, _ = dk_reg(f2[:, list(idx)], y2[:, list(idx)], L)
                rows.append({"test": "group b (rank FE)", "flipped_col": col, "group": g, "lag": L,
                             "max_abs_diff_b": abs(b1 - b2), "max_abs_diff_t": abs(t1 - t2),
                             "ref_common_intercept_b_diff": abs(bc1 - bc2)})
        for L in (0, 3, 6):
            a = mz_interaction(f, y, range(5), range(5, 44), L); b = mz_interaction(f2, y2, range(5), range(5, 44), L)
            rows.append({"test": "interaction b_D − b_R (rank FE)", "flipped_col": col, "group": "PC1-5 vs PC6-44", "lag": L,
                         "max_abs_diff_b": max(abs(a[k] - b[k]) for k in ("b_D", "b_R", "diff")),
                         "max_abs_diff_t": max(abs(a[k] - b[k]) for k in ("t_diff", "t_D", "t_R"))})
    for r in rows:
        r["pass"] = r["max_abs_diff_b"] <= 1e-12 and r["max_abs_diff_t"] <= 1e-9
    record(rows, "estimators_sign_invariance.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_mz_interaction_matches_groups():
    """상호작용 회귀의 b_D 는 PC1-5 만, b_R 은 PC6-44 만 따로 넣은 순위별 절편 회귀와 같아야 한다 (가상 자료)."""
    f, y = _synthetic(seed=11)
    a = mz_interaction(f, y, range(5), range(5, 44), 6)
    bD, _ = mz_group(f, y, range(5), 6); bR, _ = mz_group(f, y, range(5, 44), 6)
    rows = [{"test": "interaction b_D vs separate group", "abs_diff": abs(a["b_D"] - bD)},
            {"test": "interaction b_R vs separate group", "abs_diff": abs(a["b_R"] - bR)}]
    for r in rows:
        r["pass"] = r["abs_diff"] <= 1e-12
    record(rows, "estimators_interaction_consistency.csv")
    assert all(r["pass"] for r in rows), rows
    return rows


def _load(name):
    require(OLD[name] / "oos_dump.npz")
    D = np.load(OLD[name] / "oos_dump.npz", allow_pickle=True)
    Q, lam = D["Q"], D["lam_e"]
    eS, eM = pc_coords(Q, D["mu"]), pc_coords(Q, D["v"])
    tn = pd.to_datetime(D["t_next"])
    per = {"full": np.ones(len(tn), bool), "pre2026": np.asarray(tn <= "2025-12-31")}
    return dict(lam=lam, S=eS, M=eM, T=eM - eS, Ypc=pc_coords(Q, D["y"])), per


def test_eta_diff_repro():
    require(P1C / "p1c_q1_eta_diff_fe.csv", P1C / "p1c_q1b_dk6.csv")
    ref = pd.read_csv(P1C / "p1c_q1_eta_diff_fe.csv")
    ref6 = pd.read_csv(P1C / "p1c_q1b_dk6.csv")
    rows = []
    for name in ("A_s0", "B_s0", "CA_s0"):
        r, per = _load(name)
        ll = np.log(r["lam"])
        for p, mk in per.items():
            for lab, a in (("M - S", "M"), ("T - S", "T")):
                for L in (0, 3, 6):
                    b, t = eta_diff(ll[mk], np.log(r[a][mk] ** 2), np.log(r["S"][mk] ** 2), L)
                    if L == 6:
                        rr = ref6[(ref6.run == name) & (ref6.period == p) & (ref6["diff"] == lab)].iloc[0]
                    else:
                        rr = ref[(ref.run == name) & (ref.period == p) & (ref.target == lab)].iloc[0]
                    rows.append({"run": name, "period": p, "diff": lab, "lag": L, "b_new": b, "b_ref": rr["b_FE"],
                                 "t_new": t, "t_ref": rr[f"t_DK{L}"], "abs_diff_b": abs(b - rr["b_FE"]), "abs_diff_t": abs(t - rr[f"t_DK{L}"])})
    for r in rows:
        r["pass"] = r["abs_diff_b"] <= 1e-12 and r["abs_diff_t"] <= 1e-10
    record(rows, "estimators_eta_repro.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_mz_group_repro():
    require(P1C / "p1c_2_mz_variants.csv")
    ref = pd.read_csv(P1C / "p1c_2_mz_variants.csv")
    ref = ref[ref.variant == "b_rankFE"]
    rows = []
    for name in ("A_s0", "B_s0", "CA_s0", "CB_s0"):
        r, per = _load(name)
        for view in ("M", "T"):
            f, y = (r["M"], r["Ypc"]) if view == "M" else (r["T"], r["Ypc"] - r["S"])
            for p, mk in per.items():
                for g, idx in GROUPS.items():
                    b, t = mz_group(f[mk], y[mk], idx, 3)
                    rr = ref[(ref.run == name) & (ref.view == view) & (ref.period == p) & (ref.group == g)].iloc[0]
                    rows.append({"run": name, "view": view, "period": p, "group": g, "abs_diff_b": abs(b - rr.MZ_b),
                                 "abs_diff_t": abs(t - rr.t_NW3)})
    for r in rows:
        r["pass"] = r["abs_diff_b"] <= 1e-12 and r["abs_diff_t"] <= 1e-10
    record(rows, "estimators_mz_group_repro.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


# ---------------- [P3] SJY 진단 ----------------
def _sjy_vals(e, y, lam):
    out = {}
    for g, r in big_small_slopes(e, y, 5).items():
        out.update({f"b{g}.{k}": r[k] for k in ("b", "se", "t", "lo95", "hi95")})
    for g, r in bin_table(e, y, lam, SJY_BINS).items():
        out.update({f"bin.{g}.{k}": r[k] for k in ("bet", "hit", "b", "se", "t", "n")})
    return out


def _flip_check(label, e, y, lam, rng):
    """열 부호 반전(모든 달 같게): 불변이어야 함 (pass 판정).
    달마다 다른 부호 반전: 순위별 절편(축 평균 제거)이 부호에 의존하므로 불변이 아님 — 기록만 (expected_invariant False)."""
    rows = []
    base = _sjy_vals(e, y, lam)
    for trial in range(5):
        per_month = trial >= 3
        s = np.where(rng.random(e.shape[1]) < 0.5, -1.0, 1.0)
        sm = np.where(rng.random(e.shape) < 0.5, -1.0, 1.0) if per_month else s[None, :]
        new = _sjy_vals(e * sm, y * sm, lam)
        d = max(abs(base[k] - new[k]) for k in base)
        dmax = {k: abs(base[k] - new[k]) for k in ("bD.b", "bR.b")}
        rows.append({"data": label, "trial": trial, "per_month_signs": per_month, "expected_invariant": not per_month,
                     "max_abs_diff": d, "absdiff_bD": dmax["bD.b"], "absdiff_bR": dmax["bR.b"],
                     "pass": (d <= 1e-10) if not per_month else True})
    return rows


def test_sjy_sign_invariance():
    rng = np.random.default_rng(3)
    f, y = _synthetic(seed=5)
    lam = np.tile(np.linspace(3, 0.05, f.shape[1]), (f.shape[0], 1))
    rows = _flip_check("synthetic", f, y, lam, rng)
    ref = BASE_V4 / "capw_nc2" / "oos_dump.npz"
    if ref.exists():
        D = np.load(ref, allow_pickle=True)
        rows += _flip_check("baseline_v4 capw_nc2", pc_coords(D["Q"], D["v"]), pc_coords(D["Q"], D["y"]), D["lam_e"], rng)
    record(rows, "estimators_sjy_sign_invariance.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_sjy_diagnose_repro():
    """SJY 04_결과/{scheme}/ 의 pc_panel, factor_panel 로 우리 구현을 돌려 diagnose.txt 숫자(표시 자리까지)와 비교."""
    import sys
    sys.path.insert(0, str(ROOT / "work/code"))
    sjy = ROOT / "team/SJY/SJY_작업결과_2026-12-10/04_결과"
    require(*(sjy / s / "diagnose.txt" for s in ("capw", "base", "ex2", "capshare")))
    from p3_part2_sjy_diag_check import ndig, ours, parse_txt
    rows = []
    for s in ("capw", "base", "ex2", "capshare"):
        o, txt = ours(sjy / s), parse_txt((sjy / s / "diagnose.txt").read_text(encoding="utf-8"))
        for k, v in txt.items():
            rows.append({"scheme": s, "item": k, "sjy": v, "ours": o[k], "pass": bool(np.isclose(round(o[k], ndig(k)), v, atol=1e-12, rtol=0))})
    record(rows, "estimators_sjy_diagnose_repro.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


# ---------------- [P3b] 절편 없는 풀링 MZ, 전달 정렬 ----------------
def _origin_vals(e, y, lam):
    out = {}
    for L in (0, 3, 6):
        h = mz_origin_interaction(e, y, range(5), range(5, 44), L)
        out.update({f"H1.{k}.L{L}": h[k] for k in ("b_D", "b_R", "diff", "t_diff", "t_D", "t_R")})
    for g, idx in GROUPS.items():
        b, t = mz_origin_group(e, y, idx, 6)
        out[f"grp.{g}.b"], out[f"grp.{g}.t"] = b, t
    for g, r in big_small_slopes(e, y, 5, fe="none").items():
        out.update({f"sjy.b{g}.{k}": r[k] for k in ("b", "se", "t", "lo95", "hi95")})
    for g, r in bin_table(e, y, lam, SJY_BINS, fe="none").items():
        out.update({f"sjy.bin.{g}.{k}": r[k] for k in ("bet", "hit", "b", "se", "t")})
    return out


def test_origin_sign_invariance():
    """열 부호를 달마다 무작위로 뒤집어도(5회) 절편 없는 b, se, t, CI 가 같다. 기준: b·CI 1e-12, t 1e-10 (절대)."""
    rng = np.random.default_rng(17)
    data = []
    f, y = _synthetic(seed=5)
    data.append(("synthetic", f, y, np.tile(np.linspace(3, 0.05, f.shape[1]), (f.shape[0], 1))))
    ref = BASE_V4 / "capw_nc2" / "oos_dump.npz"
    if ref.exists():
        D = np.load(ref, allow_pickle=True)
        data.append(("baseline_v4 capw_nc2", pc_coords(D["Q"], D["v"]), pc_coords(D["Q"], D["y"]), D["lam_e"]))
    rows = []
    for label, e, yy, lam in data:
        base = _origin_vals(e, yy, lam)
        for trial in range(5):
            sm = np.where(rng.random(e.shape) < 0.5, -1.0, 1.0)
            new = _origin_vals(e * sm, yy * sm, lam)
            db = max(abs(base[k] - new[k]) for k in base if not (k.endswith(".t") or ".t_" in k or k.endswith(".se")))
            dt = max(abs(base[k] - new[k]) for k in base if (k.endswith(".t") or ".t_" in k or k.endswith(".se")))
            rows.append({"data": label, "trial": trial, "share_flipped": float((sm < 0).mean()),
                         "max_abs_diff_b_ci": db, "max_abs_diff_t_se": dt, "pass": db <= 1e-12 and dt <= 1e-10})
    record(rows, "estimators_origin_sign_invariance.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_align_prev():
    """(ii) 전달 정렬은 결정적이다(같은 입력 두 번 → 같은 부호). 덧붙여: 달마다 뒤집은 입력을 정렬하면
    원래 입력을 정렬한 것과 열마다 전체 부호 하나만 다르고, 그래서 정렬 뒤 순위별 절편 b 가 같다(1e-12)."""
    require(BASE_V4 / "capw_nc2" / "oos_dump.npz")
    rng = np.random.default_rng(29)
    rows = []
    for name in ("capw_nc2", "base_nc2"):
        D = np.load(BASE_V4 / name / "oos_dump.npz", allow_pickle=True)
        Q = D["Q"]
        s1, s2 = align_signs_prev(Q), align_signs_prev(Q.copy())
        rows.append({"data": name, "check": "deterministic (same input twice)", "value": float(np.abs(s1 - s2).max()),
                     "pass": bool(np.array_equal(s1, s2))})
        ss = signs_max_abs(Q)
        rows.append({"data": name, "check": "sjy rule deterministic", "value": float(np.abs(ss - signs_max_abs(Q.copy())).max()),
                     "pass": bool(np.array_equal(ss, signs_max_abs(Q.copy())))})
        dots = np.abs(np.einsum("tij,tij->tj", Q[1:], Q[:-1]))
        rows.append({"data": name, "check": "min |q_t'q_(t-1)| (0 이면 정렬이 모호)", "value": float(dots.min()), "pass": True})
        e, yy = pc_coords(Q, D["v"]), pc_coords(Q, D["y"])
        b0 = mz_interaction(e * s1, yy * s1, range(5), range(5, 44), 6)
        for trial in range(3):
            sm = np.where(rng.random((Q.shape[0], Q.shape[2])) < 0.5, -1.0, 1.0)
            Qf = Q * sm[:, None, :]
            sf = align_signs_prev(Qf)
            ratio = sm * sf * s1                                   # 열마다 상수여야 함
            const = bool((ratio == ratio[:1]).all())
            b1 = mz_interaction(e * sm * sf, yy * sm * sf, range(5), range(5, 44), 6)
            d = max(abs(b0[k] - b1[k]) for k in ("b_D", "b_R", "diff"))
            rows.append({"data": name, "check": f"per-month flipped input trial {trial}: aligned = original up to column sign",
                         "value": float((ratio != ratio[:1]).mean()), "pass": const})
            rows.append({"data": name, "check": f"per-month flipped input trial {trial}: rank-FE b after alignment",
                         "value": d, "pass": d <= 1e-12})
    record(rows, "estimators_align_prev.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_compute_stats_sign_flip():
    """v4 기준 덤프의 Q 열 부호를 달마다 무작위로 뒤집어(v, y 등 팩터 좌표는 그대로) compute_stats 를 다시 계산.
    기본 키(절편 없음)와 _rankfe_prevalign 키는 같아야 하고(1e-12, t 는 1e-10), _rankfe_eigh 는 달라질 수 있다(기록만)."""
    from pipeline.diagnostics import compute_stats
    require(BASE_V4 / "capw_nc2" / "oos_dump.npz")
    Dz = np.load(BASE_V4 / "capw_nc2" / "oos_dump.npz", allow_pickle=True)
    D = {k: Dz[k] for k in Dz.files}
    rng = np.random.default_rng(31)
    sm = np.where(rng.random((D["Q"].shape[0], D["Q"].shape[2])) < 0.5, -1.0, 1.0)
    D2 = dict(D, Q=D["Q"] * sm[:, None, :])
    a = compute_stats({"dump": D}, periods=("full", "pre2026", "y2026"))
    b = compute_stats({"dump": D2}, periods=("full", "pre2026", "y2026"))
    rows = []
    for k in a:
        kind = ("rankfe_eigh" if "_rankfe_eigh" in k else "rankfe_sjy" if "_rankfe_sjy" in k
                else "rankfe_prevalign" if "_rankfe_prevalign" in k else "default")
        if not any(x in k for x in (".H1.", ".mzM.", ".sjy.b", ".sjy.bin.")):
            kind = "other (sign-free)"
        d = abs(a[k] - b[k])
        last = k.split(".")[-1]
        tol = 1e-10 if (last.startswith("t") or last == "se") else 1e-12
        must = kind in ("default", "rankfe_prevalign", "other (sign-free)")
        rows.append({"key": k, "kind": kind, "abs_diff": d, "must_be_invariant": must, "pass": (d <= tol) if must else True})
    record(rows, "estimators_compute_stats_sign_flip.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad[:10]
    return rows


# ---------------- [P3c] 6.1 타이밍 성분 결합 통계 (가상 자료) ----------------
def _rand_orth(rng, N):
    q, r = np.linalg.qr(rng.standard_normal((N, N)))
    return q * np.sign(np.diag(r))[None, :]


def _synthetic_dump(seed, T=88, N=44, bD=0.0, bR=0.0, static=0.0, f_scale=0.3, drift=0.05):
    """가상 덤프. Q_t 는 천천히 움직이는 직교행렬에 달마다 무작위 열 부호(eigh 처럼). λ_i = 10 e^(−0.12 i).
    PC 좌표 타이밍 f ~ N(0, (f_scale √λ)²), 목표 (Q′(y − μ̄))_g = b_g f + N(0, λ). μ̄_t = Q_t (static √λ ⊙ p0) (p0 고정)."""
    rng = np.random.default_rng(seed)
    lam = 10 * np.exp(-0.12 * np.arange(N))
    Q = np.empty((T, N, N)); Qc = _rand_orth(rng, N)
    p0 = rng.standard_normal(N)
    mu, v, y = np.empty((T, N)), np.empty((T, N)), np.empty((T, N))
    bvec = np.r_[np.full(5, bD), np.full(N - 5, bR)]
    for t in range(T):
        Qc, _ = np.linalg.qr(Qc + drift * rng.standard_normal((N, N)))
        Q[t] = Qc * np.where(rng.random(N) < 0.5, -1.0, 1.0)[None, :]
        f = f_scale * np.sqrt(lam) * rng.standard_normal(N)
        m = Q[t] @ (static * np.sqrt(lam) * p0)
        mu[t] = m
        v[t] = m + Q[t] @ f
        y[t] = m + Q[t] @ (bvec * f + np.sqrt(lam) * rng.standard_normal(N))
    tn = pd.date_range("2019-07-31", periods=T, freq="ME" if T <= 600 else "D")     # 긴 표본은 날짜를 쓰지 않음(범위만 피함)
    return dict(Q=Q, lam_e=np.tile(lam, (T, 1)), mu=mu, v=v, y=y, t_next=np.array(tn, dtype="datetime64[ns]"),
                t=np.array(tn - pd.Timedelta(days=1), dtype="datetime64[ns]"), bull=np.zeros((T, N), dtype=int))


def _se(b, t):
    return abs(b / t) if t != 0 else np.inf


def test_timing_sign_invariance():
    """가상 덤프(88개월, 타이밍 신호 b_D 0.5, b_R 0.2)의 Q 열 부호를 달마다 무작위로 뒤집고 compute_stats(joint_T=True).
    H1T, joint, decM, decT, align.lowdot05, H1(M) 키 차이 ≤ 1e-12 (t 는 1e-10). 3회."""
    from pipeline.diagnostics import compute_stats
    rng = np.random.default_rng(41)
    D = _synthetic_dump(5, bD=0.5, bR=0.2, static=0.3)
    a = compute_stats({"dump": D}, periods=("full", "pre2026"), joint_T=True)
    rows = []
    for trial in range(3):
        sm = np.where(rng.random((D["Q"].shape[0], D["Q"].shape[2])) < 0.5, -1.0, 1.0)
        b = compute_stats({"dump": dict(D, Q=D["Q"] * sm[:, None, :])}, periods=("full", "pre2026"), joint_T=True)
        for k in a:
            if not any(x in k for x in (".H1T.", ".joint.", ".decM.", ".decT.", "align.lowdot05", ".H1.b_", ".H1.diff")) or "_rankfe" in k:
                continue
            last = k.split(".")[-1]
            tol = 1e-10 if last.startswith("t") else 1e-12
            d = abs(a[k] - b[k])
            rows.append({"trial": trial, "key": k, "abs_diff": d, "pass": d <= tol})
    need = [f"{p}.joint.{x}" for p in ("full", "pre2026") for x in ("bT_diff", "bT_R", "dR5", "SR_T_D5")]
    rows.append({"trial": -1, "key": "joint keys present", "abs_diff": 0.0, "pass": all(k in a for k in need)})
    record(rows, "estimators_timing_sign_invariance.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad[:10]
    return rows


def test_timing_signal_recovery():
    """긴 가상 표본(3,000개월)에서 timing_coords + joint_T_regression(DK 지연 6):
    (a) 심은 신호 b_D 0.8, b_R 0.3 → |b̂ − b| < 4 se (D, R, 차이)
    (b) 신호 없음 → |b̂| < 4 se
    (c) 정적 평균만 크고 타이밍 신호 없음 → b^T 는 |t| < 4, 같은 자료의 M 기준 절편 없는 b_D 는 t > 4 (정적 평균을 맞히는 부분)
    (d) 88개월 덤프에서 compute_stats 의 H1T = 같은 배열로 직접 계산한 값 (차이 0), 심은 신호와의 거리 기록
    (e) 안전장치: truth 없고 joint_T 미지정이면 H1T 키 없음, truth 가 있으면 있음.
    (f) 24개 시드 × 1,500개월: b̂ 의 z 평균이 0 근처(|평균| < 4/√24), z 의 sd 0.6~1.4 (편향 없음, DK se 크기 적절)."""
    from pipeline.diagnostics import compute_stats, joint_T_regression, period_masks, timing_coords
    rows = []

    def est(D):
        f, yy = timing_coords(D["Q"], D["v"], D["mu"], D["y"])
        return joint_T_regression(f, yy, 6)

    def chk(label, h, bD, bR):
        for name, b, t, true in (("b_D", h["b_D"], h["t_D"], bD), ("b_R", h["b_R"], h["t_R"], bR),
                                 ("diff", h["diff"], h["t_diff"], bD - bR)):
            se = _se(b - 0.0, t) if b != 0 else np.inf
            z = (b - true) / se
            rows.append({"case": label, "stat": name, "true": true, "estimate": b, "se_dk6": se, "z": z, "pass": abs(z) < 4})

    chk("(a) planted bD 0.8, bR 0.3", est(_synthetic_dump(11, T=3000, bD=0.8, bR=0.3)), 0.8, 0.3)
    chk("(b) no signal", est(_synthetic_dump(12, T=3000)), 0.0, 0.0)
    Ds = _synthetic_dump(13, T=3000, static=1.0, f_scale=0.3)
    chk("(c) static only: b^T", est(Ds), 0.0, 0.0)
    eM, ey = pc_coords(Ds["Q"], Ds["v"]), pc_coords(Ds["Q"], Ds["y"])
    hM = mz_origin_interaction(eM, ey, range(5), range(5, 44), 6)
    rows.append({"case": "(c) static only: M-based b_D (reference)", "stat": "b_D", "true": np.nan, "estimate": hM["b_D"],
                 "se_dk6": _se(hM["b_D"], hM["t_D"]), "z": hM["t_D"], "pass": hM["t_D"] > 4})
    D88 = _synthetic_dump(14, bD=0.8, bR=0.3, static=0.2)        # μ̄ = 0 이면 SJY 패널 회귀의 v^S 열이 0 이 된다
    st = compute_stats({"dump": D88}, periods=("full",), joint_T=True)
    mk = period_masks(D88["t_next"], ("full",))["full"]
    f, yy = timing_coords(D88["Q"], D88["v"], D88["mu"], D88["y"])
    h = joint_T_regression(f[mk], yy[mk], 6)
    d = max(abs(st["full.H1T.b_D"] - h["b_D"]), abs(st["full.H1T.b_R"] - h["b_R"]), abs(st["full.H1T.diff"] - h["diff"]),
            abs(st["full.H1T.diff.t6"] - h["t_diff"]))
    rows.append({"case": "(d) compute_stats H1T = direct (88 months)", "stat": "max abs diff", "true": 0.0, "estimate": d,
                 "se_dk6": np.nan, "z": np.nan, "pass": d == 0.0})
    chk("(d) 88 months planted bD 0.8, bR 0.3", h, 0.8, 0.3)
    # (f) 여러 시드: 24개 × 1,500개월, 심은 신호. 평균 b 와 z 의 평균·sd (편향 없음: |평균 z| < 4/√24 ≈ 0.82, sd 0.6~1.4)
    zs, bs = [], []
    for sd in range(100, 124):
        hh = est(_synthetic_dump(sd, T=1500, bD=0.8, bR=0.3))
        zs.append([(hh["b_D"] - 0.8) / _se(hh["b_D"], hh["t_D"]), (hh["b_R"] - 0.3) / _se(hh["b_R"], hh["t_R"])])
        bs.append([hh["b_D"], hh["b_R"]])
    zs, bs = np.array(zs), np.array(bs)
    for j, (name, true) in enumerate((("b_D", 0.8), ("b_R", 0.3))):
        mz, sz = float(zs[:, j].mean()), float(zs[:, j].std(ddof=1))
        rows.append({"case": "(f) 24 seeds x 1500 months planted bD 0.8, bR 0.3", "stat": f"{name} mean (z mean, z sd)",
                     "true": true, "estimate": float(bs[:, j].mean()), "se_dk6": np.nan, "z": f"{mz:.2f}, {sz:.2f}",
                     "pass": abs(mz) < 4 / np.sqrt(24) and 0.6 < sz < 1.4})
    s0 = compute_stats({"dump": D88}, periods=("full",))
    s1 = compute_stats({"dump": D88}, truth={"states": None}, periods=("full",))
    rows.append({"case": "(e) guard: no truth, joint_T unset -> no H1T", "stat": "", "true": np.nan, "estimate": np.nan,
                 "se_dk6": np.nan, "z": np.nan, "pass": not any(".H1T." in k or ".joint." in k for k in s0)})
    rows.append({"case": "(e) guard: truth given -> H1T computed", "stat": "", "true": np.nan, "estimate": np.nan,
                 "se_dk6": np.nan, "z": np.nan, "pass": "full.joint.bT_diff" in s1})
    record(rows, "estimators_timing_signal_recovery.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_align_lowdot():
    """align_lowdot 손 계산 예 (3개월, 2축, k = 1): 2월 |내적| = (1, 0.3), 3월 = (0.6, 0.94) → thr 0.5 에서 칸 1개(순위 2, 2월).
    origin_decomp 항등식 b = (1 − w) b_순위별 + w b_축평균 (작은 예)."""
    from pipeline.estimators import align_lowdot, origin_decomp
    c = 0.3; s_ = np.sqrt(1 - c ** 2)
    Q = np.stack([np.eye(2), np.array([[1.0, s_], [0.0, c]]), np.array([[0.6, 0.8], [0.8, 0.6]])])
    r = align_lowdot(Q, 0.5, k=1)
    dots = np.abs(np.einsum("tij,tij->tj", Q[1:], Q[:-1]))
    rows = [{"check": "lowdot counts", "value": str(r), "dots": str(dots.round(3).tolist()),
             "pass": r["n"] == 1 and r["n_D"] == 0 and r["n_R"] == 1 and r["cells"] == 4}]
    e = np.array([[1.0, 2.0], [3.0, -1.0], [2.0, 0.5]]); y = np.array([[0.5, 1.0], [2.0, 0.0], [1.0, 1.5]])
    dc = origin_decomp(e, y, [0, 1])
    recon = (1 - dc["w"]) * dc["b_rankfe"] + dc["w"] * dc["b_axismean"]
    rows.append({"check": "origin_decomp identity", "value": f"{dc['b_origin']:.15f} vs {recon:.15f}", "dots": "",
                 "pass": abs(dc["b_origin"] - recon) < 1e-14})
    record(rows, "estimators_align_lowdot.csv")
    assert all(r["pass"] for r in rows), rows
    return rows
