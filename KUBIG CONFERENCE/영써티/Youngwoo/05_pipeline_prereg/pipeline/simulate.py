"""시뮬레이션 자료 생성 (프로토콜 8절, p2prep Part B).

- 달력: 한국 자료의 실제 거래일(2,533일)과 월 인덱스(124개월).
- 일별 z_τ ~ N(μ_τ, C), C = 한국 전체 기간 z(사양 A, 전체 기간 β·σ)의 상관행렬.
- 롱숏 F = z, 시장 Rm ~ N(0, 0.01²) 독립. 월별 F, Rm = 그달 일별 값의 합.
- 월 프리미엄 p(월 z 단위) → 일별 평균 μ = p/√21.
Sc1: p = Q⁰ p⁰, p⁰_i = c λ⁰_i ξ_i,  √12 √(p′C⁻¹p) = 1.
Sc2: μ_τ = (p + s_τ q)/√21, s_τ ∈ {±1} 공통 마르코프(하루 유지 확률 1 − 1/105), q = Q⁰ q⁰, q⁰_i = c_q λ⁰_i ζ_i (i ≤ 5), √12 √(q′C⁻¹q) = 1.
Sc3: μ_{j,τ} = (p_j + s_{j,τ} δ)/√21, 팩터마다 독립 마르코프, √12 δ = 0.5.
"""
import numpy as np
import pandas as pd

from .config import ROOT, SPEC_A
from .data import Data, load_korea
from .portfolio import pca
from .regime import adjust

STAY = 1 - 1 / 105
SIM_DIR = ROOT / "work/results/p2sim"


def korea_corr(save=True):
    """한국 전체 기간 z 상관행렬 C 와 고윳값·고유벡터, 그리고 달력."""
    d = load_korea(SPEC_A)
    beta, sd = adjust(d.ls_d, d.mkt_d, d.ls_d.index)
    Z = (d.ls_d - np.outer(d.mkt_d, beta)) / sd
    C = Z.corr().values
    lam0, Q0 = pca(C)
    out = dict(C=C, lam0=lam0, Q0=Q0, factors=np.array(d.ls_d.columns),
               days=np.array(d.ls_d.index, dtype="datetime64[ns]"), months=np.array(d.ls_m.index, dtype="datetime64[ns]"))
    if save:
        SIM_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(SIM_DIR / "C_korea.npz", **out)
    return out


def _markov(rng, T, n, stay=STAY):
    """±1 사슬 n 개 (T 일). 시작은 반반, 매일 1 − stay 확률로 전환 (기본 1/105). [v3] stay 인자 추가, 난수 소비는 같음."""
    s = np.empty((T, n))
    s[0] = np.where(rng.random(n) < 0.5, 1.0, -1.0)
    flip = rng.random((T - 1, n)) < (1 - stay)
    for t in range(1, T):
        s[t] = np.where(flip[t - 1], -s[t - 1], s[t - 1])
    return s


def scale_to_sr(x_pc, lam0, sr=1.0):
    """PC 좌표 벡터 x 를 √12 √(Σ x_i²/λ_i) = sr 이 되게 스케일."""
    return x_pc * (sr / (np.sqrt(12) * np.sqrt((x_pc ** 2 / lam0).sum())))


def simulate(scn, seed, base):
    """scn ∈ {1, 2, 3}. 반환 (Data, truth). truth: p, q, delta, states(일 × 팩터 또는 일 × 1), seed."""
    C, lam0, Q0 = base["C"], base["lam0"], base["Q0"]
    days, months = pd.DatetimeIndex(base["days"]), pd.DatetimeIndex(base["months"])
    T, N = len(days), len(lam0)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    p = Q0 @ scale_to_sr(lam0 * xi, lam0)                          # Sc1 상수 프리미엄 (η₀ = 2)
    q, delta, states = np.zeros(N), 0.0, None
    mu = np.tile(p, (T, 1))
    if scn == 2:
        zeta = rng.standard_normal(5)
        q0 = np.zeros(N); q0[:5] = lam0[:5] * zeta
        q = Q0 @ scale_to_sr(q0, lam0)
        states = _markov(rng, T, 1)
        mu = mu + states * q[None, :]
    elif scn == 3:
        delta = 0.5 / np.sqrt(12)
        states = _markov(rng, T, N)
        mu = mu + states * delta
    Lc = np.linalg.cholesky(C)
    z = mu / np.sqrt(21) + rng.standard_normal((T, N)) @ Lc.T
    rm = rng.standard_normal(T) * 0.01
    fac = list(base["factors"])
    ls_d = pd.DataFrame(z, index=days, columns=fac)
    mkt_d = pd.Series(rm, index=days)
    per = days.to_period("M")
    ls_m = ls_d.groupby(per).sum(); ls_m.index = ls_m.index.to_timestamp()
    mkt_m = mkt_d.groupby(per).sum(); mkt_m.index = mkt_m.index.to_timestamp()
    assert (ls_m.index == months).all()
    truth = dict(p=p, q=q, delta=delta, states=states, seed=seed, scenario=scn,
                 sr_static=float(np.sqrt(12) * np.sqrt(p @ np.linalg.solve(C, p))),
                 sr_timing=float(np.sqrt(12) * np.sqrt(q @ np.linalg.solve(C, q))) if scn == 2 else (0.5 if scn == 3 else 0.0))
    return Data(ls_d, mkt_d, ls_m, mkt_m, None, source=f"sim:Sc{scn}:seed{seed}"), truth


def odd_even_hooks():
    """η 위약용: 확장창의 홀수 날(1, 3, 5, …번째 거래일)과 짝수 날의 정적 평균 (√21 × z 평균)."""
    return {"mu_odd": lambda Z, **k: Z.iloc[0::2].mean().values * np.sqrt(21),
            "mu_even": lambda Z, **k: Z.iloc[1::2].mean().values * np.sqrt(21)}


# =====================================================================
# [P2sim v2] 자료 생성 두 가지(N, BB), 정적 프리미엄 격자(SR, η₀), Sc2 타이밍 강도, 빠른 모드 작업자
# =====================================================================
V2_DIR = ROOT / "work/results/p2sim_v2"
SCN_V2 = {"sc1": (1, 0.0), "sc2w": (2, 0.5), "sc2s": (2, 1.0), "sc3": (3, 0.5)}   # 이름: (구조, 타이밍 SR)


def korea_base_v2(save=True):
    """C, λ⁰, Q⁰ (korea_corr 와 같음) + BB 용 한국 일별 z(사양 A, 전체 기간 β·σ, 팩터별 평균 제거)와 같은 날 Rm."""
    d = load_korea(SPEC_A)
    beta, sd = adjust(d.ls_d, d.mkt_d, d.ls_d.index)
    Z = (d.ls_d - np.outer(d.mkt_d, beta)) / sd
    C = Z.corr().values
    lam0, Q0 = pca(C)
    out = dict(C=C, lam0=lam0, Q0=Q0, factors=np.array(d.ls_d.columns),
               days=np.array(d.ls_d.index, dtype="datetime64[ns]"), months=np.array(d.ls_m.index, dtype="datetime64[ns]"),
               zK=(Z - Z.mean()).values, rmK=d.mkt_d.values)
    if save:
        V2_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(V2_DIR / "base_korea.npz", **out)
    return out


def load_base_v2():
    f = V2_DIR / "base_korea.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    return korea_base_v2(save=True)


def stationary_bootstrap_idx(rng, T, n_src, mean_block=63):
    """Politis–Romano stationary bootstrap: 시작은 무작위, 매일 1/mean_block 확률로 새 시작점, 아니면 다음 날(원형)."""
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(n_src)
    new = rng.random(T) < 1.0 / mean_block
    starts = rng.integers(n_src, size=T)
    for t in range(1, T):
        idx[t] = starts[t] if new[t] else (idx[t - 1] + 1) % n_src
    return idx


def scn_spec(scn):
    """[v3] 시나리오 이름 → (구조, 타이밍 SR, 평균 지속 거래일). SCN_V2 이름(지속 105) 또는 "c_t{SR}_d{지속}" (Sc2 구조)."""
    if scn in SCN_V2:
        return (*SCN_V2[scn], 105)
    t, d = scn[2:].split("_")                                       # "c_t2_d252" → "t2", "d252"
    return 2, float(t[1:]), int(d[1:])


def simulate_v2(scn, seed, base, gen="N", sr_static=1.0, eta0=2, mean_block=63):
    """scn ∈ SCN_V2. gen: "N" (iid N(0, C)) | "BB" (한국 z 행 단위 stationary bootstrap, 같은 날 Rm).
    정적 프리미엄 p⁰_i = c λ⁰_i^{η₀/2} ξ_i, √12 √(p′C⁻¹p) = sr_static.
    Sc2: q⁰_i = c_q λ⁰_i ζ_i (i ≤ 5; B-2 와 같은 구조), √12 √(q′C⁻¹q) = 타이밍 SR. Sc3: √12 δ = 타이밍 SR."""
    struct, sr_t, dur = scn_spec(scn)
    C, lam0, Q0 = base["C"], base["lam0"], base["Q0"]
    days, months = pd.DatetimeIndex(base["days"]), pd.DatetimeIndex(base["months"])
    T, N = len(days), len(lam0)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    p = Q0 @ scale_to_sr(lam0 ** (eta0 / 2) * xi, lam0, sr_static)
    q, delta, states = np.zeros(N), 0.0, None
    mu = np.tile(p, (T, 1))
    if struct == 2:
        zeta = rng.standard_normal(5)
        q0 = np.zeros(N); q0[:5] = lam0[:5] * zeta
        q = Q0 @ scale_to_sr(q0, lam0, sr_t)
        states = _markov(rng, T, 1, 1 - 1 / dur)
        mu = mu + states * q[None, :]
    elif struct == 3:
        delta = sr_t / np.sqrt(12)
        states = _markov(rng, T, N, 1 - 1 / dur)
        mu = mu + states * delta
    if gen == "NV":                                                 # [v3] 국면 없는 한국형 변동성 + t5 꼬리
        h = base["hNV"]
        eps = rng.standard_normal((T, N)) @ np.linalg.cholesky(C).T
        eps = eps * np.sqrt(3 / 5) / np.sqrt(rng.chisquare(5, T) / 5)[:, None]
        eps = eps * h[:, None]
        rm = h * rng.standard_normal(T) * 0.01
    elif gen == "N":
        eps = rng.standard_normal((T, N)) @ np.linalg.cholesky(C).T
        rm = rng.standard_normal(T) * 0.01
    else:
        idx = stationary_bootstrap_idx(rng, T, len(base["zK"]), mean_block)
        eps, rm = base["zK"][idx], base["rmK"][idx]
    z = mu / np.sqrt(21) + eps
    fac = list(base["factors"])
    ls_d = pd.DataFrame(z, index=days, columns=fac)
    mkt_d = pd.Series(rm, index=days)
    per = days.to_period("M")
    ls_m = ls_d.groupby(per).sum(); ls_m.index = ls_m.index.to_timestamp()
    mkt_m = mkt_d.groupby(per).sum(); mkt_m.index = mkt_m.index.to_timestamp()
    assert (ls_m.index == months).all()
    truth = dict(p=p, q=q, delta=delta, states=states, seed=seed, scenario=struct, scn=scn, gen=gen,
                 sr_static=float(np.sqrt(12) * np.sqrt(p @ np.linalg.solve(C, p))), eta0=eta0,
                 sr_timing=float(np.sqrt(12) * np.sqrt(q @ np.linalg.solve(C, q))) if struct == 2 else (sr_t if struct == 3 else 0.0),
                 dur=dur)
    return Data(ls_d, mkt_d, ls_m, mkt_m, None, source=f"simv2:{gen}:{scn}:seed{seed}"), truth


FAST_LAGS = (0, 3, 6, 12, 24)


def fast_static_rep(args):
    """빠른 모드 작업자 (국면 모형 없음): 자료 생성 → 정적 루프 → η 위약·η_S·η_y·S 의 R 몫.
    args = (scn, seed, gen, sr_static, eta0, spec)."""
    from .diagnostics import period_masks
    from .estimators import eta_diff, eta_fe, month_slopes
    from .portfolio import pc_coords, risk_share_R
    from .run import run_static
    scn, seed, gen, sr_static, eta0, spec = args
    base = _BASE_CACHE.get("b") or _BASE_CACHE.setdefault("b", load_base_v3())
    data, truth = simulate_v2(scn, seed, base, gen, sr_static, eta0)
    D = run_static(spec, data, hooks=odd_even_hooks())
    ll = np.log(D["lam_e"])
    eS, ey = pc_coords(D["Q"], D["mu"]), pc_coords(D["Q"], D["y"])
    lo, le = np.log(pc_coords(D["Q"], D["mu_odd"]) ** 2), np.log(pc_coords(D["Q"], D["mu_even"]) ** 2)
    res = dict(seed=seed, gen=gen, scn=scn, sr_static=sr_static, eta0=eta0, sr_static_true=truth["sr_static"])
    for p, mk in period_masks(D["t_next"]).items():
        res[f"{p}.eta.S"] = eta_fe(ll[mk], np.log(eS[mk] ** 2), 0)[0]
        res[f"{p}.eta.y"] = eta_fe(ll[mk], np.log(ey[mk] ** 2), 0)[0]
        res[f"{p}.Rshare5.S"] = float(risk_share_R(eS[mk], D["lam_e"][mk], 5).mean())
        for L in FAST_LAGS:
            b, t = eta_diff(ll[mk], lo[mk], le[mk], L)
            res[f"{p}.etaP"] = b; res[f"{p}.etaP.t{L}"] = t
    res["slopediff"] = month_slopes(ll, lo) - month_slopes(ll, le)           # 달별 위약 기울기 차이 (88)
    return res


_BASE_CACHE = {}


# =====================================================================
# [P2sim v3] NV 생성기용 변동성 경로
# =====================================================================
V3_DIR = ROOT / "work/results/p2sim_v3"
NV_HALFLIFE = 21


def korea_base_v3(save=True):
    """base_korea.npz(v2) + hNV: 한국 일별 z(사양 A, 전체 기간 β·σ)의 팩터 평균 z² 를 EWMA(반감기 21일)한 값의 제곱근,
    전체 기간 평균 h² = 1 로 나눔. 모든 반복에서 같은 경로."""
    out = dict(load_base_v2())
    d = load_korea(SPEC_A)
    beta, sd = adjust(d.ls_d, d.mkt_d, d.ls_d.index)
    Z = (d.ls_d - np.outer(d.mkt_d, beta)) / sd
    h2 = (Z ** 2).mean(axis=1).ewm(halflife=NV_HALFLIFE).mean().values
    out["hNV"] = np.sqrt(h2 / h2.mean())
    if save:
        V3_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(V3_DIR / "base_korea_v3.npz", **out)
    return out


def load_base_v3():
    f = V3_DIR / "base_korea_v3.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    return korea_base_v3(save=True)


# =====================================================================
# [P3] 생성기의 한국 기준을 사양 객체에서 고른다 (기본: 주 자료 v4 + capw, Rm = base size VW).
#   C, λ⁰, Q⁰ : 전체 기간 z(전체 기간 β·σ)의 상관행렬과 고유분해
#   zK, rmK   : BB·BB-dm 재표집 원천 (zK 는 전체 기간 평균 제거)
#   hNV       : NV 변동성 경로 (팩터 평균 z² 의 EWMA 반감기 21일, 평균 h² = 1)
# spec.scheme == "orig" 이면 이전 기준(load_base_v3, 원본 csv)을 그대로 쓴다.
# BB-dm (프로토콜 v0.2 4.1): 날짜 단위 stationary bootstrap(평균 블록 63일), 블록마다 블록 안 평균을 빼고 이어 붙임.
# [P3b] (3단계 Q2 답) 길이 1 블록은 바로 뒤 블록에 붙인다(마지막 블록이면 앞 블록에). 블록 안 평균을 뺀 뒤
#       √(L/(L−1)) 을 곱해 블록 안 분산을 보정한다(L = 합친 뒤 블록 길이). z 와 Rm 모두. 난수 소비는 그대로.
# =====================================================================
P3_SIM_DIR = ROOT / "work/results/p3/sim_base"
BBDM_DEMEAN_RM = True        # BB-dm 에서 Rm 도 블록 안 평균을 뺄지 (프로토콜 문구 "z와 Rm을 … 블록 안 평균을 빼고"를 그대로 따름)
BBDM_VAR_CORRECT = True      # [P3b] 블록 안 평균을 뺀 뒤 √(L/(L−1)) 보정
BBDM_MIN_BLOCK = 2           # [P3b] 이보다 짧은 블록은 뒤(마지막이면 앞) 블록에 붙인다


def _base_name(spec):
    return f"base_{spec.scheme}_rm{spec.rm}.npz"


def korea_base(spec=None, save=True):
    """spec 의 자료(load_data)로 생성기 기준을 만든다. flip 은 무시한다(국면 없는 기준이므로 부호 규약은 C 의 부호에만 영향)."""
    from .config import SPEC_MAIN
    from .data import load_data
    spec = (spec or SPEC_MAIN).with_(flip=())
    d = load_data(spec)
    beta, sd = adjust(d.ls_d, d.mkt_d, d.ls_d.index)
    Z = (d.ls_d - np.outer(d.mkt_d, beta)) / sd
    C = Z.corr().values
    lam0, Q0 = pca(C)
    h2 = (Z ** 2).mean(axis=1).ewm(halflife=NV_HALFLIFE).mean().values
    out = dict(C=C, lam0=lam0, Q0=Q0, factors=np.array(d.ls_d.columns),
               days=np.array(d.ls_d.index, dtype="datetime64[ns]"), months=np.array(d.ls_m.index, dtype="datetime64[ns]"),
               zK=(Z - Z.mean()).values, rmK=d.mkt_d.values, hNV=np.sqrt(h2 / h2.mean()),
               scheme=np.array(spec.scheme), rm=np.array(spec.rm), source=np.array(d.source))
    if save:
        P3_SIM_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(P3_SIM_DIR / _base_name(spec), **out)
    return out


def load_base(spec=None):
    """사양의 생성기 기준 (파일 캐시). spec None = SPEC_MAIN (v4 + capw)."""
    from .config import SPEC_MAIN
    spec = spec or SPEC_MAIN
    if spec.scheme == "orig":
        return load_base_v3()
    f = P3_SIM_DIR / _base_name(spec)
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    return korea_base(spec, save=True)


def stationary_bootstrap_blocks(rng, T, n_src, mean_block=63):
    """stationary_bootstrap_idx 와 같은 난수 소비·같은 인덱스 + 블록 번호(0부터, 새 시작점마다 1 증가)."""
    idx = np.empty(T, dtype=int)
    idx[0] = rng.integers(n_src)
    new = rng.random(T) < 1.0 / mean_block
    starts = rng.integers(n_src, size=T)
    for t in range(1, T):
        idx[t] = starts[t] if new[t] else (idx[t - 1] + 1) % n_src
    new[0] = False
    return idx, np.cumsum(new)


def merge_short_blocks(bid, min_len=BBDM_MIN_BLOCK):
    """[P3b] 블록 번호 bid (0부터, 시간 순으로 증가)에서 길이가 min_len 보다 짧은 블록을 바로 뒤 블록에 붙인다.
    합쳐서도 짧으면 계속 뒤로 붙이고, 끝에 남은 짧은 묶음은 앞 블록에 붙인다. 번호를 0부터 다시 매겨 돌려준다."""
    bid = np.asarray(bid)
    cnt = np.bincount(bid)
    nb = len(cnt)
    grp = np.empty(nb, dtype=int)
    g, acc = 0, 0
    for b in range(nb):
        grp[b] = g
        acc += cnt[b]
        if acc >= min_len:
            g, acc = g + 1, 0
    if acc > 0 and g > 0:                       # 끝에 남은 짧은 묶음 → 앞 블록
        grp[grp == g] = g - 1
    return grp[bid]


def block_demean(x, bid, var_correct=False):
    """x: (T,) 또는 (T, N). 블록(bid)마다 블록 안 평균을 뺀다.
    [P3b] var_correct: 블록 길이 L 에서 √(L/(L−1)) 을 곱한다(블록 안 표본분산 ddof=1 = 결과의 ddof=0 분산). L ≥ 2 여야 한다."""
    x2 = x.reshape(len(x), -1).astype(float)
    nb = int(bid.max()) + 1
    s = np.zeros((nb, x2.shape[1]))
    np.add.at(s, bid, x2)
    cnt = np.bincount(bid, minlength=nb)
    out = x2 - (s / cnt[:, None])[bid]
    if var_correct:
        L = cnt[bid].astype(float)
        assert (L >= 2).all(), "길이 1 블록에는 분산 보정을 할 수 없다 (merge_short_blocks 먼저)"
        out = out * np.sqrt(L / (L - 1))[:, None]
    return out.reshape(x.shape)


def bbdm_eps(rng, base, T, mean_block=63, demean_rm=None, var_correct=None, min_block=None):
    """BB-dm 잡음: (eps (T, N), rm (T,), 블록 번호(합친 뒤)).
    [P3b] 길이 1 블록을 합치고(min_block), 블록 안 평균 제거 뒤 분산 보정(var_correct). 난수 소비는 3단계와 같다."""
    demean_rm = BBDM_DEMEAN_RM if demean_rm is None else demean_rm
    var_correct = BBDM_VAR_CORRECT if var_correct is None else var_correct
    min_block = BBDM_MIN_BLOCK if min_block is None else min_block
    idx, bid = stationary_bootstrap_blocks(rng, T, len(base["zK"]), mean_block)
    if min_block > 1:
        bid = merge_short_blocks(bid, min_block)
    eps = block_demean(base["zK"][idx], bid, var_correct)
    rm = base["rmK"][idx]
    if demean_rm:
        rm = block_demean(rm, bid, var_correct)
    return eps, rm, bid


def simulate_p3(scn, seed, base, gen="NV", sr_static=1.0, eta0=2, mean_block=63):
    """simulate_v2 와 같은 평균 구조(정적 프리미엄, Sc2, Sc3)에 생성기 "BBdm" 을 더한 것.
    gen ∈ {"NV", "BBdm", "BB", "N"}. NV, BB, N 은 simulate_v2 와 같은 난수 소비로 같은 결과를 낸다(같은 base 일 때)."""
    if gen != "BBdm":
        return simulate_v2(scn, seed, base, gen, sr_static, eta0, mean_block)
    struct, sr_t, dur = scn_spec(scn)
    C, lam0, Q0 = base["C"], base["lam0"], base["Q0"]
    days, months = pd.DatetimeIndex(base["days"]), pd.DatetimeIndex(base["months"])
    T, N = len(days), len(lam0)
    rng = np.random.default_rng(seed)
    xi = rng.standard_normal(N)
    p = Q0 @ scale_to_sr(lam0 ** (eta0 / 2) * xi, lam0, sr_static)
    q, delta, states = np.zeros(N), 0.0, None
    mu = np.tile(p, (T, 1))
    if struct == 2:
        zeta = rng.standard_normal(5)
        q0 = np.zeros(N); q0[:5] = lam0[:5] * zeta
        q = Q0 @ scale_to_sr(q0, lam0, sr_t)
        states = _markov(rng, T, 1, 1 - 1 / dur)
        mu = mu + states * q[None, :]
    elif struct == 3:
        delta = sr_t / np.sqrt(12)
        states = _markov(rng, T, N, 1 - 1 / dur)
        mu = mu + states * delta
    eps, rm, bid = bbdm_eps(rng, base, T, mean_block)
    z = mu / np.sqrt(21) + eps
    fac = list(base["factors"])
    ls_d = pd.DataFrame(z, index=days, columns=fac)
    mkt_d = pd.Series(rm, index=days)
    per = days.to_period("M")
    ls_m = ls_d.groupby(per).sum(); ls_m.index = ls_m.index.to_timestamp()
    mkt_m = mkt_d.groupby(per).sum(); mkt_m.index = mkt_m.index.to_timestamp()
    assert (ls_m.index == months).all()
    truth = dict(p=p, q=q, delta=delta, states=states, seed=seed, scenario=struct, scn=scn, gen=gen,
                 sr_static=float(np.sqrt(12) * np.sqrt(p @ np.linalg.solve(C, p))), eta0=eta0,
                 sr_timing=float(np.sqrt(12) * np.sqrt(q @ np.linalg.solve(C, q))) if struct == 2 else (sr_t if struct == 3 else 0.0),
                 dur=dur, n_blocks=int(bid.max()) + 1)
    return Data(ls_d, mkt_d, ls_m, mkt_m, None, source=f"simp3:{gen}:{scn}:seed{seed}"), truth


def fast_static_rep_p3(args):
    """fast_static_rep 와 같은 통계, 생성기 기준을 사양(args[5])의 자료에서 고른다. args = (scn, seed, gen, sr_static, eta0, spec)."""
    from .diagnostics import period_masks
    from .estimators import eta_diff, eta_fe, month_slopes
    from .portfolio import pc_coords, risk_share_R
    from .run import run_static
    scn, seed, gen, sr_static, eta0, spec = args
    key = (spec.scheme, spec.rm)
    base = _BASE_CACHE.get(key) or _BASE_CACHE.setdefault(key, load_base(spec))
    data, truth = simulate_p3(scn, seed, base, gen, sr_static, eta0)
    D = run_static(spec, data, hooks=odd_even_hooks())
    ll = np.log(D["lam_e"])
    eS, ey = pc_coords(D["Q"], D["mu"]), pc_coords(D["Q"], D["y"])
    lo, le = np.log(pc_coords(D["Q"], D["mu_odd"]) ** 2), np.log(pc_coords(D["Q"], D["mu_even"]) ** 2)
    res = dict(seed=seed, gen=gen, scn=scn, sr_static=sr_static, eta0=eta0, sr_static_true=truth["sr_static"],
               base_scheme=spec.scheme, base_rm=spec.rm)
    for p, mk in period_masks(D["t_next"]).items():
        res[f"{p}.eta.S"] = eta_fe(ll[mk], np.log(eS[mk] ** 2), 0)[0]
        res[f"{p}.eta.y"] = eta_fe(ll[mk], np.log(ey[mk] ** 2), 0)[0]
        res[f"{p}.Rshare5.S"] = float(risk_share_R(eS[mk], D["lam_e"][mk], 5).mean())
        for L in FAST_LAGS:
            b, t = eta_diff(ll[mk], lo[mk], le[mk], L)
            res[f"{p}.etaP"] = b; res[f"{p}.etaP.t{L}"] = t
    res["slopediff"] = month_slopes(ll, lo) - month_slopes(ll, le)
    return res
