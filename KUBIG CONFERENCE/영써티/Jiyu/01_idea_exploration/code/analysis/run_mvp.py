"""허위 국면 진단 MVP: anomaly별 jump model 국면 view를 상위 PC(D)와 잔여(R)로 나눠 OOS 성과·R²를 비교한다.

사용: python3 code/analysis/run_mvp.py [--lam 50] [--k 5]   (프로젝트 루트에서 실행)
출력: results/mvp_lam{lam}/ 에 summary.txt, strategy_returns.csv, pc_r2.csv, pc_r2.png

설계 (제안서 v2 5~7절의 최소 버전)
- 대상: sue 제외 44개 anomaly, long-short = p10 - p1, 2016-07 ~ 2026-10.
- 시장 조정: 학습창 일별 데이터로 시장 beta 추정 후 잔차, 학습창 표준편차로 표준화 (HKS 방식).
  시장 = size 10분위의 시총가중 합(전체 투자 대상).
- 매월 말 t: t까지의 일별 데이터만 사용(확장창). PCA는 일별 공분산, 국면 모형은 2-state jump model.
  view v_j = 현재 국면의 학습창 평균 일수익 x sqrt(21) (월 수익, 월 표준편차 단위). 포트폴리오 w = Sigma^-1 v (PC 공간), 다음 달 수익으로 평가.
- OOS 시작 2019-07 (학습 최소 36개월). 첫 판단 2019-06 말 → 첫 채점 2019-07, 88개월.
- 국면 특징: r8, r21, r63, dd21, dd63 + du21, du63 (symfeat, 주 사양. --ddonly 로 끈다). jump model 초기값 --ncand 개 (기본 2 = 프로토콜 추론용, 민감도 10).
shortcut: 하이퍼파라미터 CV, HMM, BL long-only, bootstrap, 1일 실행 지연, 거래비용 없음. 본 분석 때 추가.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
F = ROOT / "data" / "04_factors"
OOS_START = "2019-07"
FEAT_HL = (8, 21, 63)   # Shu & Mulvey의 EWMA 반감기
LONG = None             # --long: 가중 방식별 44개 long 파일 경로 (없으면 data/04_factors wide)


# ---------- 데이터 ----------
def load(freq):
    fmt = "%m/%d/%Y" if freq == "daily" else "%m/%Y"
    names = [n for n in pd.read_csv(F / "name_map.csv").short_name if n != "sue"]

    def rd(p, f):
        d = pd.read_csv(F / freq / f"{p}_{f}.csv", index_col="date")
        d.index = pd.to_datetime(d.index, format=fmt)
        return d.sort_index()

    r, me = rd("ret10", "size"), rd("totalme10", "size")
    mkt = (r * me).sum(axis=1) / me.sum(axis=1)        # 시장은 가중 방식과 무관하게 기존 시총 가중 size 로 만든다
    if LONG:    # 가중 방식별 44개 long 파일 (code/trans/make_factor_long.py)
        L = pd.read_csv(LONG)
        L = L[L.frequency == ("D" if freq == "daily" else "M")]
        L.index = pd.to_datetime(L.date)
        ls = L.pivot(columns="factor", values="ls_return_p10_minus_p1")[names]
        bm = (np.log(L.pivot(columns="factor", values="bm_p10")) - np.log(L.pivot(columns="factor", values="bm_p1")))[names]
    else:
        ls = pd.concat({f: rd("ret10", f).eval("p10 - p1") for f in names}, axis=1)
        bm = pd.concat({f: np.log(rd("bmc10", f)).eval("p10 - p1") for f in names}, axis=1) if freq == "monthly" else None
    out = {"ls": ls.loc["2016-07":], "mkt": mkt.reindex(ls.index).loc["2016-07":]}
    if freq == "monthly":
        out["bm"] = bm.loc["2016-07":]
    return out


# ---------- jump model ----------
def jm_fit(X, lam, init_labels):
    """2-state jump model: min sum 0.5||x_t - theta_s||^2 + lam * #switch. 좌표하강 (centroid <-> DP)."""
    s = init_labels.copy()
    for _ in range(30):
        th = np.stack([X[s == k].mean(0) if (s == k).any() else X[np.random.randint(len(X))] for k in (0, 1)])
        L = 0.5 * ((X[:, None, :] - th[None]) ** 2).sum(-1)              # T x 2
        V = np.empty_like(L); V[0] = L[0]; B = np.zeros(L.shape, dtype=np.int8)
        for t in range(1, len(X)):
            stay, sw = V[t - 1], V[t - 1, ::-1] + lam
            B[t] = np.where(stay <= sw, [0, 1], [1, 0])
            V[t] = L[t] + np.minimum(stay, sw)
        new = np.empty(len(X), dtype=int); new[-1] = V[-1].argmin()
        for t in range(len(X) - 1, 0, -1):
            new[t - 1] = B[t, new[t]]
        if (new == s).all():
            break
        s = new
    return s, V[-1].min()


def jm_best(X, lam, prev=None, ncand=2):
    from sklearn.cluster import KMeans
    inits = [KMeans(2, n_init=3, random_state=i).fit(X).labels_ for i in range(ncand)]   # 프로토콜: 추론 2, 민감도 10 (2개면 시드만 바꿔도 M1 SR이 0.08 움직임)
    if prev is not None:
        inits.append(prev)
    return min((jm_fit(X, lam, i) for i in inits), key=lambda r: r[1])[0]


def features(z, sym=True):
    """z: 일별 수익률 Series → EWMA 수익률 3개 + EWMA 하방편차 2개 (+ sym: 상방편차 2개) (모두 과거 정보만).
    sym: z → -z 이면 dd ↔ du 가 자리만 바뀌어 국면 결과가 롱숏 부호와 무관해진다 (symfeat, 주 사양)."""
    f = {f"r{h}": z.ewm(halflife=h).mean() for h in FEAT_HL}
    neg = np.minimum(z, 0) ** 2
    f.update({f"dd{h}": np.sqrt(neg.ewm(halflife=h).mean()) for h in (21, 63)})
    if sym:
        pos = np.maximum(z, 0) ** 2
        f.update({f"du{h}": np.sqrt(pos.ewm(halflife=h).mean()) for h in (21, 63)})
    return pd.DataFrame(f)


def regime_view(args):
    """한 anomaly의 표준화 일수익 z(학습창) → 현재 국면 평균(일) 및 국면 열."""
    z, lam, vs, sym, ncand = args
    zf = z / np.sqrt((z ** 2).ewm(halflife=63, min_periods=21).mean().shift(1)).bfill() if vs else z   # --volscale: 전날까지 최근 변동성으로 나눈 값으로 국면 판정
    X = features(zf, sym).values
    X = (X - X.mean(0)) / X.std(0)
    s = jm_best(X, lam, ncand=ncand)
    zz = z.values
    return zz[s == s[-1]].mean(), s


# ---------- 유틸 ----------
def adjust(ls, mkt, train_idx):
    """학습창에서 beta, std 추정 → (전체 기간에 적용하는 함수의 파라미터)."""
    y, x = ls.loc[train_idx], mkt.loc[train_idx]
    beta = y.apply(lambda c: np.cov(c, x)[0, 1] / x.var())
    res = y - np.outer(x, beta)
    return beta, res.std()


def stats(r):
    r = r.dropna()
    sr = r.mean() / r.std() * np.sqrt(12)
    return pd.Series({"ann_SR": sr, "t": r.mean() / r.std() * np.sqrt(len(r)), "n": len(r)})


def oos_r2(y, f, bench):
    return 1 - ((y - f) ** 2).sum() / ((y - bench) ** 2).sum()


# ---------- 메인 ----------
def main(lam, k, vs=False, sym=True, ncand=2):
    out = ROOT / "results" / (f"mvp_lam{int(lam)}" + ("_vs" if vs else "") + ("_sym" if sym else "") + (f"_nc{ncand}" if ncand != 2 else "")
                              + (f"_{Path(LONG).stem.replace('korea_data_factor_', '')}" if LONG else ""))
    out.mkdir(parents=True, exist_ok=True)
    d, m = load("daily"), load("monthly")
    N = d["ls"].shape[1]
    months = m["ls"].index
    oos_months = months[months.searchsorted(pd.Timestamp(OOS_START)) - 1:]   # 판단 월: OOS_START 전달 말부터 → 첫 채점 = OOS_START (88개월)
    K_LIST = sorted({1, 3, k, 10})

    rows, r2rows, fprows, wprev = [], [], [], {}
    pool = ProcessPoolExecutor()
    for i, t in enumerate(oos_months[:-1]):
        t_end = t + pd.offsets.MonthEnd(0)
        t_next = oos_months[i + 1]
        tr = d["ls"].index[d["ls"].index <= t_end]
        beta, sd = adjust(d["ls"], d["mkt"], tr)
        Z = (d["ls"].loc[tr] - np.outer(d["mkt"].loc[tr], beta)) / sd              # 표준화 일수익
        lam_e, Q = np.linalg.eigh(Z.cov().values)
        lam_e, Q = lam_e[::-1], Q[:, ::-1]                                          # 내림차순 (월 단위)
        Q = Q * np.sign(Q[np.abs(Q).argmax(0), np.arange(N)])                      # 부호 고정 (축별 절편 회귀용, 다른 결과와 무관)

        # 국면 view (월 단위, 표준화 수익 단위)
        res = list(pool.map(regime_view, [(Z[c], lam, vs, sym, ncand) for c in Z.columns]))
        v = np.array([r[0] for r in res]) * np.sqrt(21)   # 월 수익을 월 표준편차 단위로: 21*mu_d / (sqrt(21)*sd)
        mu = Z.mean().values * np.sqrt(21)                                                  # 정적 벤치마크

        # 다음 달 실현 수익 (월별, 같은 beta·sd로 조정; 월 sd = 일 sd * sqrt(21))
        y = ((m["ls"].loc[t_next] - beta * m["mkt"].loc[t_next]) / (sd * np.sqrt(21))).values

        # valuation 신호: 학습창 월별 PC 수익을 자기 bm으로 회귀 (상위 k개), 나머지는 평균
        mtr = months[(months <= t) & (months >= months[0])]
        Zm = ((m["ls"].loc[mtr] - np.outer(m["mkt"].loc[mtr], beta)) / (sd.values * np.sqrt(21))).values
        PCm, BMm = Zm @ Q, m["bm"].loc[mtr].values @ Q
        eV = PCm.mean(0).copy()
        for j in range(k):
            xb, yb = BMm[:-1, j], PCm[1:, j]
            b = np.polyfit(xb, yb, 1)
            eV[j] = np.polyval(b, BMm[-1, j])
        vV = Q @ eV

        def w_of(view):
            w = Q @ ((Q.T @ view) / lam_e)
            return w / np.sqrt(w @ Z.cov().values @ w)                       # 사전 변동성 1로 정규화

        views = {"M0_static": mu, "M1_full": v, "V_valuation": vV}
        for kk in K_LIST:
            P = Q[:, :kk] @ Q[:, :kk].T
            views[f"D_k{kk}"] = P @ v
            views[f"R_k{kk}"] = v - P @ v
        row = {"month": t_next}
        for name, vw in views.items():
            w = w_of(vw)
            row[name] = w @ y
            row[f"to_{name}"] = np.abs(w - wprev.get(name, w)).sum()
            wprev[name] = w
        rows.append(row)
        r2rows.append({"month": t_next, **{f"f{j}": (Q.T @ v)[j] for j in range(N)},
                       **{f"y{j}": (Q.T @ y)[j] for j in range(N)}, **{f"b{j}": (Q.T @ mu)[j] for j in range(N)},
                       **{f"lam{j}": lam_e[j] for j in range(N)}})
        fprows.append(pd.DataFrame({"month": t_next, "factor": Z.columns, "v": v, "mu": mu, "y": y}))   # H2' 진단용
        print(f"{t_next:%Y-%m} done", flush=True)

    R = pd.DataFrame(rows).set_index("month")
    R.to_csv(out / "strategy_returns.csv")
    strat = [c for c in R.columns if not c.startswith("to_")]
    S = R[strat].apply(stats).T
    S["turnover_mo"] = [R[f"to_{c}"].iloc[1:].mean() for c in strat]

    # 표본 내(IS) 버전: 전체 기간으로 한 번 적합 (미래 정보 사용) → PC별 IS R²
    beta, sd = adjust(d["ls"], d["mkt"], d["ls"].index)
    Z = (d["ls"] - np.outer(d["mkt"], beta)) / sd
    lam_f, Qf = np.linalg.eigh(Z.cov().values); lam_f, Qf = lam_f[::-1], Qf[:, ::-1]
    res = list(pool.map(regime_view, [(Z[c], lam, vs, sym, ncand) for c in Z.columns]))
    S_all = np.column_stack([r[1] for r in res])                                    # 일별 국면 (smoothed)
    means = np.array([[Z.iloc[:, j].values[S_all[:, j] == s].mean() * np.sqrt(21) for s in (0, 1)] for j in range(N)])
    me_idx = Z.groupby(Z.index.to_period("M")).tail(1).index                       # 월말 일자
    pos = Z.index.get_indexer(me_idx)
    Ym = ((m["ls"] - np.outer(m["mkt"], beta)) / (sd.values * np.sqrt(21))).values @ Qf
    fIS = np.stack([means[np.arange(N), S_all[p]] for p in pos])[:-1] @ Qf          # 월말 국면 → 다음 달
    yIS = Ym[1:len(pos)]
    is_mask = m["ls"].index[1:len(pos)] >= oos_months[1]                              # OOS와 같은 기간에서 비교

    G = pd.DataFrame(r2rows).set_index("month")
    G.to_csv(out / "pc_panel.csv")                                   # 진단용: 월 x PC 의 예측 f=Q'v, 실현 y=Q'y, 정적 b=Q'mu, 고유값 lam
    pd.concat(fprows).to_csv(out / "factor_panel.csv", index=False)  # 진단용: 월 x 팩터 의 국면 view v, 정적 평균 mu, 실현 y
    pc = pd.DataFrame({
        "eig_share": lam_f / lam_f.sum(),
        "R2_IS": [oos_r2(yIS[is_mask, j], fIS[is_mask, j], 0 * fIS[is_mask, j] + yIS[:, j].mean()) for j in range(N)],
        "R2_OOS": [oos_r2(G[f"y{j}"], G[f"f{j}"], G[f"b{j}"]) for j in range(N)],
    }, index=[f"PC{j+1}" for j in range(N)])
    pc["SR2_contrib_OOS"] = pc.R2_OOS.clip(lower=0) / (1 - pc.R2_OOS.clip(lower=0))
    pc.to_csv(out / "pc_r2.csv")

    # IS 전략 성과 (같은 OOS 기간, 미래 정보 사용) → H3: IS-OOS 하락 폭
    Fm = ((m["ls"] - np.outer(m["mkt"], beta)) / (sd.values * np.sqrt(21))).values
    vIS = np.stack([means[np.arange(N), S_all[p]] for p in pos])[:-1]
    Cf = Z.cov().values
    is_ret = {}
    for name, fn in {"M1_full": lambda v: v, **{f"D_k{kk}": (lambda v, kk=kk: Qf[:, :kk] @ Qf[:, :kk].T @ v) for kk in K_LIST},
                     **{f"R_k{kk}": (lambda v, kk=kk: v - Qf[:, :kk] @ Qf[:, :kk].T @ v) for kk in K_LIST}}.items():
        rr = []
        for tt in range(len(vIS)):
            w = Qf @ ((Qf.T @ fn(vIS[tt])) / lam_f); w /= np.sqrt(w @ Cf @ w)
            rr.append(w @ Fm[tt + 1])
        is_ret[name] = pd.Series(rr, index=m["ls"].index[1:len(pos)])[is_mask]
    S["IS_ann_SR"] = pd.Series({n: stats(r)["ann_SR"] for n, r in is_ret.items()})

    with open(out / "summary.txt", "w") as fo:
        fo.write(f"lam={lam}, k={k}, OOS {R.index[0]:%Y-%m} ~ {R.index[-1]:%Y-%m}, N={N}\n\n")
        fo.write("== 전략 성과 (월별, 사전변동성 정규화, 거래비용 없음) ==\n")
        fo.write(S.round(3).to_string() + "\n\n")
        fo.write("== PC별 R² (IS: 전체기간 적합·같은 기간 평가 / OOS: 확장창 실시간) ==\n")
        fo.write(pc.round(4).to_string() + "\n")
        g = lambda a, b: pc.iloc[a:b][["R2_IS", "R2_OOS"]].mean().round(4).to_dict()
        fo.write(f"\n평균 R²  PC1-{k}: {g(0, k)} | PC{k+1}-{N}: {g(k, N)}\n")
    print(open(out / "summary.txt").read())

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, N + 1), pc.R2_IS, "o-", label="in-sample", color="#888")
    ax.plot(range(1, N + 1), pc.R2_OOS, "o-", label="out-of-sample", color="#1f6feb")
    ax.axhline(0, color="k", lw=.5); ax.axvline(k + .5, ls="--", color="#c00", lw=.8)
    ax.set_xlabel("PC (eigenvalue rank, large → small)"); ax.set_ylabel("R² of regime forecast")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "pc_r2.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--volscale", action="store_true", help="국면 특징을 최근 변동성으로 나눈 값으로 만든다 (view 와 PCA 는 원래 z)")
    ap.add_argument("--ddonly", action="store_true", help="symfeat 끄기: 특징에서 상방편차(du21, du63)를 뺀다 (예전 사양)")
    ap.add_argument("--ncand", type=int, default=2, help="jump model KMeans 초기값 개수 (프로토콜: 추론 2, 민감도 10)")
    ap.add_argument("--long", help="가중 방식별 long 파일 (예: data/04_factors_long/korea_data_factor_capw.csv)")
    a = ap.parse_args()
    LONG = a.long
    main(a.lam, a.k, a.volscale, not a.ddonly, a.ncand)
