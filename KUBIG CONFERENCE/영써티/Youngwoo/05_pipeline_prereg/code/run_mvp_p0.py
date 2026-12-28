"""[P0/P1] run_mvp.py 의 점검용 사본. 옵션을 모두 끄면 work/code/run_mvp.py(=원본 식)와 월수익까지 같다.

원본(SJY/국면탐색_분석/code/run_mvp.py)과 다른 점:
[P0]
- load(): long csv 어댑터 (run_mvp 에서 import)
- --seed S : (ncand=2 일 때) KMeans random_state (2S, 2S+1), 빈 국면 대체 np.random 시드 고정. 없으면 원본과 같음
- 루프 본문을 step() 으로 분리(식 동일), 중간값 저장(oos_dump/is_dump/r2rows/is_strategy_returns)
- --flip : 진단용, FLIP17 팩터 롱숏 부호 반전 (ls, bm)
[P1] (모두 기본 꺼짐)
- --start88 (D1): 첫 리밸런싱을 OOS_START 의 전달 말(2019-06-30)로, 채점 2019-07~2026-10 (88개월)
- --ncand 10 (D2): jump model 초기값 후보를 KMeans random_state base..base+9 (각 n_init=3), base = 10S (S 없으면 0).
                   빈 국면 대체도 default_rng(S or 0) 로 고정. 후보 2개(앞 두 개)만 썼을 때의 결과도 진단용으로 함께 저장
- --bmlag (D3): bm 신호 log(bm_p10)-log(bm_p1) 을 팩터 안에서 한 달 지연 (V 전략에만 쓰임). 지연으로 생긴 결측 쌍은 회귀에서 뺀다
- --outdir : 출력 폴더 지정
[P1b]
- --symfeat : 국면 특징에 du21, du63(상방 반편차) 추가 → 7개. 롱숏 부호를 바꾸면 r 은 부호만, dd↔du 는 자리만 바뀐다
- 속도: DP 를 파이썬 실수 연산으로 바꿈(같은 IEEE 연산 순서 → 결과 비트 동일), 모든 (월, 팩터) 작업을 한 번에 병렬 제출

사용: python work/code/run_mvp_p0.py --lam 10 --volscale [--seed S] [--flip] [--start88] [--ncand 10] [--bmlag] [--no-is] [--outdir DIR]
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_mvp import FEAT_HL, OOS_START, ROOT, adjust, features, load, oos_r2, stats  # noqa: E402,F401


# ---------- jump model ----------
def _dp(L, lam):
    """원본 DP 와 같은 연산: V[t,s] = L[t,s] + min(V[t-1,s], V[t-1,1-s] + lam), 동점이면 유지. 반환: 경로, 최솟값"""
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
    cur = 0 if v0 <= v1 else 1                                   # argmin: 동점이면 0
    new[-1] = cur
    for t in range(T - 1, 0, -1):
        cur = (B0[t] if cur == 0 else B1[t])
        new[t - 1] = cur
    return new, (v0 if v0 <= v1 else v1)


def jm_fit(X, lam, init_labels, rng=None, cnt=None):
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
        L = 0.5 * ((X[:, None, :] - th[None]) ** 2).sum(-1)
        new, obj = _dp(L, lam)
        if (new == s).all():
            break
        s = new
    return s, obj


def jm_best(X, lam, prev=None, seed=None, cnt=None, ncand=2):
    """반환: (best 라벨, best 목적함수, 앞 2개 후보 중 best 라벨, 그 목적함수)"""
    from sklearn.cluster import KMeans
    if ncand == 2:
        base = 0 if seed is None else 2 * seed
        rng = None if seed is None else np.random.default_rng(seed)
    else:                                                            # [P1] D2
        base = 0 if seed is None else ncand * seed
        rng = np.random.default_rng(0 if seed is None else seed)
    inits = [KMeans(2, n_init=3, random_state=base + i).fit(X).labels_ for i in range(ncand)]
    if prev is not None:
        inits.append(prev)
    fits = [jm_fit(X, lam, i, rng, cnt) for i in inits]
    best = min(fits, key=lambda r: r[1])                             # 원본 min(...): 동점이면 앞 후보
    best2 = min(fits[:2], key=lambda r: r[1])
    return best[0], best[1], best2[0], best2[1]


def _summ(zz, s):
    m01 = [zz[s == k].mean() if (s == k).any() else np.nan for k in (0, 1)]
    cur = zz[s == s[-1]].mean()
    other = m01[1 - s[-1]]
    return cur, m01, bool(np.isnan(other) or cur > other)


def features_sym(z):
    """[P1b] 부호 대칭 특징: 기존 5개 + du21, du63 = √EWMA_h(max(z,0)²) (dd 와 같은 방식)"""
    f = features(z)
    pos = np.maximum(z, 0) ** 2
    for h in (21, 63):
        f[f"du{h}"] = np.sqrt(pos.ewm(halflife=h).mean())
    return f


def regime_view(args):
    z, lam, vs, seed, ncand, want_s = args[:6]
    symfeat = args[6] if len(args) > 6 else False                  # [P1b]
    zf = z / np.sqrt((z ** 2).ewm(halflife=63, min_periods=21).mean().shift(1)).bfill() if vs else z
    X = (features_sym(zf) if symfeat else features(zf)).values
    X = (X - X.mean(0)) / X.std(0)
    cnt = [0]
    s, obj, s2, obj2 = jm_best(X, lam, seed=seed, cnt=cnt, ncand=ncand)
    zz = z.values
    cur, m01, bull = _summ(zz, s)
    cur2, _, bull2 = _summ(zz, s2)
    return dict(v=cur, s_last=int(s[-1]), m01=m01, n_fb=cnt[0], obj=obj, obj2=obj2, v2=cur2, bull=bull, bull2=bull2,
                s=(s if want_s else None))


def prep(d, t):
    t_end = t + pd.offsets.MonthEnd(0)
    tr = d["ls"].index[d["ls"].index <= t_end]
    beta, sd = adjust(d["ls"], d["mkt"], tr)
    Z = (d["ls"].loc[tr] - np.outer(d["mkt"].loc[tr], beta)) / sd
    return t_end, tr, beta, sd, Z


# ---------- 한 리밸런싱 시점 (원본 루프 본문과 같은 식) ----------
def step(d, m, t, t_next, lam, k, vs, pool, seed=None, K_LIST=None, ncand=2, res=None, pre=None, symfeat=False):
    months = m["ls"].index
    N = d["ls"].shape[1]
    t_end, tr, beta, sd, Z = pre if pre is not None else prep(d, t)
    lam_e, Q = np.linalg.eigh(Z.cov().values)
    lam_e, Q = lam_e[::-1], Q[:, ::-1]

    if res is None:
        mapper = pool.map if pool is not None else map
        res = list(mapper(regime_view, [(Z[c], lam, vs, seed, ncand, False, symfeat) for c in Z.columns]))
    v = np.array([r["v"] for r in res]) * np.sqrt(21)
    mu = Z.mean().values * np.sqrt(21)

    y = ((m["ls"].loc[t_next] - beta * m["mkt"].loc[t_next]) / (sd * np.sqrt(21))).values if t_next is not None else np.full(N, np.nan)

    mtr = months[(months <= t) & (months >= months[0])]
    Zm = ((m["ls"].loc[mtr] - np.outer(m["mkt"].loc[mtr], beta)) / (sd.values * np.sqrt(21))).values
    PCm, BMm = Zm @ Q, m["bm"].loc[mtr].values @ Q
    eV = PCm.mean(0).copy()
    for j in range(k):
        xb, yb = BMm[:-1, j], PCm[1:, j]
        ok = np.isfinite(xb) & np.isfinite(yb)                       # [P1] bmlag 일 때 첫 달 결측 제외 (결측 없으면 원본과 같음)
        b = np.polyfit(xb[ok], yb[ok], 1)
        eV[j] = np.polyval(b, BMm[-1, j])
    vV = Q @ eV

    C = Z.cov().values
    views = {"M0_static": mu, "M1_full": v, "V_valuation": vV}
    for kk in K_LIST:
        P = Q[:, :kk] @ Q[:, :kk].T
        views[f"D_k{kk}"] = P @ v
        views[f"R_k{kk}"] = v - P @ v
    w_raw = {n: Q @ ((Q.T @ vw) / lam_e) for n, vw in views.items()}
    w = {n: wr / np.sqrt(wr @ C @ wr) for n, wr in w_raw.items()}
    return dict(t=t_end, t_next=t_next, beta=beta.values, sd=sd.values, Q=Q, lam_e=lam_e, v=v, mu=mu, vV=vV, y=y,
                views=views, w_raw=w_raw, w=w, s_last=np.array([r["s_last"] for r in res]),
                m01=np.array([r["m01"] for r in res]), n_fallback=sum(r["n_fb"] for r in res), n_train=len(tr),
                obj=np.array([r["obj"] for r in res]), obj2=np.array([r["obj2"] for r in res]),
                v2=np.array([r["v2"] for r in res]) * np.sqrt(21),
                bull=np.array([r["bull"] for r in res]), bull2=np.array([r["bull2"] for r in res]))


FLIP17 = ["growth", "igrowth", "noa", "indrrev", "inv", "invcap", "betaarb", "shvol", "size",
          "strev", "momrev", "indrrevlv", "sgrowth", "lrrev", "accruals", "ivol", "ciss"]   # [P0] SJY 자료와 부호가 반대로 보이는 팩터


def main(lam, k, vs=False, seed=None, do_is=True, flip=False, start88=False, ncand=2, bmlag=False, outdir=None, symfeat=False):
    tag = f"p0_mvp_lam{int(lam)}" + ("_vs" if vs else "") + (f"_seed{seed}" if seed is not None else "") + ("_flip17" if flip else "")
    out = Path(outdir) if outdir else ROOT / "work" / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    d, m = load("daily"), load("monthly")
    if flip:
        for x in (d["ls"], m["ls"], m["bm"]):
            x[FLIP17] = -x[FLIP17]
    if bmlag:                                                        # [P1] D3
        m["bm"] = m["bm"].shift(1)
    N = d["ls"].shape[1]
    months = m["ls"].index
    first = pd.Timestamp(OOS_START) - pd.offsets.MonthBegin(1) if start88 else pd.Timestamp(OOS_START)   # [P1] D1
    oos_months = months[months >= first]
    K_LIST = sorted({1, 3, k, 10})

    rows, r2rows, wprev, dump = [], [], {}, []
    pool = ProcessPoolExecutor()
    t0 = time.time()
    reb = list(oos_months[:-1])
    pres = [prep(d, t) for t in reb]
    jobs = [(p[4][c], lam, vs, seed, ncand, False, symfeat) for p in pres for c in p[4].columns]
    allres = list(pool.map(regime_view, jobs, chunksize=4))
    nfb = 0
    for i, t in enumerate(reb):
        t_next = oos_months[i + 1]
        st = step(d, m, t, t_next, lam, k, vs, pool, seed, K_LIST, ncand, res=allres[i * N:(i + 1) * N], pre=pres[i], symfeat=symfeat)
        nfb += st["n_fallback"]
        row = {"month": t_next}
        for name in st["views"]:
            w = st["w"][name]
            row[name] = w @ st["y"]
            row[f"to_{name}"] = np.abs(w - wprev.get(name, w)).sum()
            wprev[name] = w
        rows.append(row)
        Q, v, y, mu, lam_e = st["Q"], st["v"], st["y"], st["mu"], st["lam_e"]
        r2rows.append({"month": t_next, **{f"f{j}": (Q.T @ v)[j] for j in range(N)},
                       **{f"y{j}": (Q.T @ y)[j] for j in range(N)}, **{f"b{j}": (Q.T @ mu)[j] for j in range(N)},
                       **{f"lam{j}": lam_e[j] for j in range(N)}})
        dump.append(st)
    t_oos = time.time() - t0
    print(f"OOS {len(reb)} rebalances in {t_oos:.1f}s", flush=True)

    R = pd.DataFrame(rows).set_index("month")
    R.to_csv(out / "strategy_returns.csv")
    strat = [c for c in R.columns if not c.startswith("to_")]
    S = R[strat].apply(stats).T
    S["turnover_mo"] = [R[f"to_{c}"].iloc[1:].mean() for c in strat]
    G = pd.DataFrame(r2rows).set_index("month")
    G.to_csv(out / "r2rows.csv")
    names = list(dump[0]["views"])
    np.savez_compressed(out / "oos_dump.npz",
                        t=np.array([x["t"] for x in dump], dtype="datetime64[ns]"),
                        t_next=np.array([x["t_next"] for x in dump], dtype="datetime64[ns]"),
                        factors=np.array(d["ls"].columns), names=np.array(names),
                        mkt_next=np.array([m["mkt"].loc[x["t_next"]] for x in dump]),
                        **{key: np.stack([x[key] for x in dump]) for key in
                           ("beta", "sd", "Q", "lam_e", "v", "mu", "vV", "y", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2")},
                        W=np.stack([np.stack([x["w"][n] for n in names]) for x in dump]),
                        W_raw=np.stack([np.stack([x["w_raw"][n] for n in names]) for x in dump]))

    if do_is:
        beta, sd = adjust(d["ls"], d["mkt"], d["ls"].index)
        Z = (d["ls"] - np.outer(d["mkt"], beta)) / sd
        lam_f, Qf = np.linalg.eigh(Z.cov().values); lam_f, Qf = lam_f[::-1], Qf[:, ::-1]
        res = list(pool.map(regime_view, [(Z[c], lam, vs, seed, ncand, True, symfeat) for c in Z.columns]))
        S_all = np.column_stack([r["s"] for r in res])
        means = np.array([[Z.iloc[:, j].values[S_all[:, j] == s].mean() * np.sqrt(21) for s in (0, 1)] for j in range(N)])
        me_idx = Z.groupby(Z.index.to_period("M")).tail(1).index
        pos = Z.index.get_indexer(me_idx)
        Ym = ((m["ls"] - np.outer(m["mkt"], beta)) / (sd.values * np.sqrt(21))).values @ Qf
        fIS = np.stack([means[np.arange(N), S_all[p]] for p in pos])[:-1] @ Qf
        yIS = Ym[1:len(pos)]
        is_mask = m["ls"].index[1:len(pos)] >= oos_months[1]
        pc = pd.DataFrame({
            "eig_share": lam_f / lam_f.sum(),
            "R2_IS": [oos_r2(yIS[is_mask, j], fIS[is_mask, j], 0 * fIS[is_mask, j] + yIS[:, j].mean()) for j in range(N)],
            "R2_OOS": [oos_r2(G[f"y{j}"], G[f"f{j}"], G[f"b{j}"]) for j in range(N)],
        }, index=[f"PC{j+1}" for j in range(N)])
        pc["SR2_contrib_OOS"] = pc.R2_OOS.clip(lower=0) / (1 - pc.R2_OOS.clip(lower=0))
        pc.to_csv(out / "pc_r2.csv")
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
        pd.DataFrame(is_ret).to_csv(out / "is_strategy_returns.csv")
        np.savez_compressed(out / "is_dump.npz", S_all=S_all, means=means, Qf=Qf, lam_f=lam_f, pos=pos, Ym=Ym,
                            Fm=Fm, beta=beta.values, sd=sd.values, is_mask=is_mask,
                            days=np.array(Z.index, dtype="datetime64[ns]"), months=np.array(m["ls"].index, dtype="datetime64[ns]"),
                            m01=np.array([r["m01"] for r in res]))
        nfb += sum(r["n_fb"] for r in res)

    S.to_csv(out / "summary_table.csv")
    with open(out / "summary.txt", "w", encoding="utf-8") as fo:
        fo.write(f"lam={lam}, k={k}, vs={vs}, seed={seed}, flip={flip}, start88={start88}, ncand={ncand}, bmlag={bmlag}, symfeat={symfeat}, "
                 f"OOS {R.index[0]:%Y-%m} ~ {R.index[-1]:%Y-%m} ({len(R)}), N={N}, empty-state fallbacks={nfb}, oos_seconds={t_oos:.1f}\n\n")
        fo.write(S.round(3).to_string() + "\n")
    print(open(out / "summary.txt", encoding="utf-8").read())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=50)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--volscale", action="store_true")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-is", action="store_true")
    ap.add_argument("--flip", action="store_true", help="[P0 진단] FLIP17 팩터 부호 반전")
    ap.add_argument("--start88", action="store_true", help="[P1 D1] 첫 리밸런싱 2019-06-30, 88개월")
    ap.add_argument("--ncand", type=int, default=2, help="[P1 D2] 초기값 후보 수 (2 = 원본, 10 = D2)")
    ap.add_argument("--bmlag", action="store_true", help="[P1 D3] bm 신호 한 달 지연")
    ap.add_argument("--outdir", type=str, default=None)
    ap.add_argument("--symfeat", action="store_true", help="[P1b] du21, du63 추가 (7개 특징)")
    a = ap.parse_args()
    main(a.lam, a.k, a.volscale, a.seed, not a.no_is, a.flip, a.start88, a.ncand, a.bmlag, a.outdir, a.symfeat)
