"""설정 하나로 OOS 루프 전체를 돌리고 덤프를 저장한다 (oos_dump.npz, is_dump.npz, strategy_returns.csv, summary.txt).
연산 순서는 work/code/run_mvp_p0.py 의 prep/step/main 과 같다.

사용 예:
    from pipeline.config import SPEC_CA
    from pipeline.data import load_korea
    from pipeline.run import run
    out = run(SPEC_CA, load_korea(SPEC_CA), outdir="work/results/xxx")
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .portfolio import pca, split_views, weights
from .regime import adjust, regime_params, regime_view

DUMP_KEYS = ("beta", "sd", "Q", "lam_e", "v", "mu", "vV", "y", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2")


def rebalance_months(spec, data):
    months = data.ls_m.index
    first = pd.Timestamp(spec.oos_start) - pd.offsets.MonthBegin(1) if spec.start88 else pd.Timestamp(spec.oos_start)
    return months[months >= first]


def prep(data, t, window=None):
    """리밸런싱 t (월 첫날 인덱스): 그달 말까지의 일별 자료로 β, σ, z.
    [P4] window(거래일 수)가 있으면 그달 말까지의 최근 window 거래일만 쓴다(쌓인 날이 그보다 적으면 확장창과 같음)."""
    t_end = t + pd.offsets.MonthEnd(0)
    tr = data.ls_d.index[data.ls_d.index <= t_end]
    if window is not None:
        tr = tr[-int(window):]
    beta, sd = adjust(data.ls_d, data.mkt_d, tr)
    Z = (data.ls_d.loc[tr] - np.outer(data.mkt_d.loc[tr], beta)) / sd
    return t_end, tr, beta, sd, Z


def step(data, spec, t, t_next, res, pre=None, hooks=None):
    """한 리밸런싱 시점. res = 팩터별 regime_view 결과 목록."""
    months = data.ls_m.index
    N = data.ls_d.shape[1]
    t_end, tr, beta, sd, Z = pre if pre is not None else prep(data, t, spec.window_days)
    lam_e, Q = pca(Z.cov().values)
    v = np.array([r["v"] for r in res]) * np.sqrt(21)
    mu = Z.mean().values * np.sqrt(21)
    y = ((data.ls_m.loc[t_next] - beta * data.mkt_m.loc[t_next]) / (sd * np.sqrt(21))).values if t_next is not None else np.full(N, np.nan)

    views = {"M0_static": mu, "M1_full": v}
    if data.bm_m is not None:                                       # V 전략 (bm 신호가 있을 때만)
        # [P4] 이동창이면 학습창 첫날이 속한 달부터 (확장창이면 months[0] 부터, 이전과 같음)
        m0 = months[0] if spec.window_days is None else tr[0].to_period("M").to_timestamp()
        mtr = months[(months <= t) & (months >= m0)]
        Zm = ((data.ls_m.loc[mtr] - np.outer(data.mkt_m.loc[mtr], beta)) / (sd.values * np.sqrt(21))).values
        PCm, BMm = Zm @ Q, data.bm_m.loc[mtr].values @ Q
        eV = PCm.mean(0).copy()
        for j in range(spec.k_main):
            xb, yb = BMm[:-1, j], PCm[1:, j]
            ok = np.isfinite(xb) & np.isfinite(yb)
            b = np.polyfit(xb[ok], yb[ok], 1)
            eV[j] = np.polyval(b, BMm[-1, j])
        vV = Q @ eV
        views["V_valuation"] = vV
    else:
        vV = np.full(N, np.nan)
    C = Z.cov().values
    views.update(split_views(v, Q, spec.K_LIST))
    w_raw, w = weights(views, Q, lam_e, C)
    st = dict(t=t_end, t_next=t_next, beta=beta.values, sd=sd.values, Q=Q, lam_e=lam_e, v=v, mu=mu, vV=vV, y=y,
              views=views, w_raw=w_raw, w=w, s_last=np.array([r["s_last"] for r in res]),
              m01=np.array([r["m01"] for r in res]), n_fallback=sum(r["n_fb"] for r in res), n_train=len(tr),
              obj=np.array([r["obj"] for r in res]), obj2=np.array([r["obj2"] for r in res]),
              v2=np.array([r["v2"] for r in res]) * np.sqrt(21),
              bull=np.array([r["bull"] for r in res]), bull2=np.array([r["bull2"] for r in res]))
    for name, fn in (hooks or {}).items():                         # 추가 진단 (예: 홀짝 날 정적 평균)
        st[name] = fn(Z=Z, Q=Q, lam_e=lam_e, tr=tr)
    return st


def fit_views(data, spec, ts, pool):
    """여러 리밸런싱 시점의 (시점 × 팩터) 국면 작업을 한 번에 병렬 제출."""
    pres = [prep(data, t, spec.window_days) for t in ts]
    par = regime_params(spec)
    jobs = [(p[4][c], par) for p in pres for c in p[4].columns]
    mapper = pool.map if pool is not None else (lambda f, it, chunksize=1: map(f, it))
    return pres, list(mapper(regime_view, jobs, chunksize=4))


def run(spec, data, outdir=None, pool=None, hooks=None, save=True, verbose=True):
    """OOS 루프 전체. 반환 dict: dump(키별 배열), returns(DataFrame), is_(dict 또는 None), seconds."""
    own_pool = pool is None
    if own_pool:
        pool = ProcessPoolExecutor()
    try:
        N = data.ls_d.shape[1]
        oos_months = rebalance_months(spec, data)
        reb = list(oos_months[:-1])
        t0 = time.time()
        pres, allres = fit_views(data, spec, reb, pool)
        rows, wprev, dump = [], {}, []
        nfb = 0
        for i, t in enumerate(reb):
            t_next = oos_months[i + 1]
            st = step(data, spec, t, t_next, allres[i * N:(i + 1) * N], pre=pres[i], hooks=hooks)
            nfb += st["n_fallback"]
            row = {"month": t_next}
            for name in st["views"]:
                w = st["w"][name]
                row[name] = w @ st["y"]
                row[f"to_{name}"] = np.abs(w - wprev.get(name, w)).sum()
                wprev[name] = w
            rows.append(row)
            dump.append(st)
        t_oos = time.time() - t0
        R = pd.DataFrame(rows).set_index("month")
        names = list(dump[0]["views"])
        D = dict(t=np.array([x["t"] for x in dump], dtype="datetime64[ns]"),
                 t_next=np.array([x["t_next"] for x in dump], dtype="datetime64[ns]"),
                 factors=np.array(data.ls_d.columns), names=np.array(names),
                 mkt_next=np.array([data.mkt_m.loc[x["t_next"]] for x in dump]),
                 **{key: np.stack([x[key] for x in dump]) for key in DUMP_KEYS},
                 W=np.stack([np.stack([x["w"][n] for n in names]) for x in dump]),
                 W_raw=np.stack([np.stack([x["w_raw"][n] for n in names]) for x in dump]))
        for name in (hooks or {}):
            D[name] = np.stack([x[name] for x in dump])
        IS = fit_is(data, spec, pool) if spec.do_is else None
        if IS is not None:
            nfb += IS.pop("n_fb")
        if verbose:
            print(f"OOS {len(reb)} rebalances in {t_oos:.1f}s", flush=True)
    finally:
        if own_pool:
            pool.shutdown()
    out = dict(dump=D, returns=R, is_=IS, seconds=t_oos, n_fallback=nfb)
    if save and outdir is not None:
        save_run(out, spec, outdir, data)
    return out


def fit_is(data, spec, pool):
    """전체 기간 z 로 사후 국면 적합 (0~1단계 is_dump 의 S_all, m01, means, Qf, lam_f, pos 와 같은 연산)."""
    ls, mkt = data.ls_d, data.mkt_d
    beta, sd = adjust(ls, mkt, ls.index)
    Z = (ls - np.outer(mkt, beta)) / sd
    lam_f, Qf = pca(Z.cov().values)
    par = regime_params(spec, want_s=True)
    res = list(pool.map(regime_view, [(Z[c], par) for c in Z.columns]))
    N = ls.shape[1]
    S_all = np.column_stack([r["s"] for r in res])
    means = np.array([[Z.iloc[:, j].values[S_all[:, j] == s].mean() * np.sqrt(21) for s in (0, 1)] for j in range(N)])
    me_idx = Z.groupby(Z.index.to_period("M")).tail(1).index
    pos = Z.index.get_indexer(me_idx)
    return dict(S_all=S_all, means=means, Qf=Qf, lam_f=lam_f, pos=pos, beta=beta.values, sd=sd.values,
                days=np.array(Z.index, dtype="datetime64[ns]"), months=np.array(data.ls_m.index, dtype="datetime64[ns]"),
                m01=np.array([r["m01"] for r in res]), n_fb=sum(r["n_fb"] for r in res))


def save_run(out, spec, outdir, data):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / "oos_dump.npz", **out["dump"])
    out["returns"].to_csv(outdir / "strategy_returns.csv")
    if out["is_"] is not None:
        np.savez_compressed(outdir / "is_dump.npz", **out["is_"])
    with open(outdir / "summary.txt", "w", encoding="utf-8") as fo:
        fo.write(json.dumps({**spec.to_dict(), "source": data.source, "oos_seconds": round(out["seconds"], 1),
                             "n_fallback": out["n_fallback"], "months": len(out["returns"])}, ensure_ascii=False, default=str) + "\n")


def run_static(spec, data, hooks=None):
    """[P2sim v2] 빠른 모드: 국면 모형 없이 정적 부분만 (β, σ, Q, λ, μ̄, y, hooks). run() 과 같은 prep·pca 를 쓴다."""
    oos_months = rebalance_months(spec, data)
    reb = list(oos_months[:-1])
    out = {k: [] for k in ("t", "t_next", "beta", "sd", "Q", "lam_e", "mu", "y", *(hooks or {}))}
    for i, t in enumerate(reb):
        t_next = oos_months[i + 1]
        t_end, tr, beta, sd, Z = prep(data, t, spec.window_days)
        lam_e, Q = pca(Z.cov().values)
        out["t"].append(t_end); out["t_next"].append(t_next)
        out["beta"].append(beta.values); out["sd"].append(sd.values); out["Q"].append(Q); out["lam_e"].append(lam_e)
        out["mu"].append(Z.mean().values * np.sqrt(21))
        out["y"].append(((data.ls_m.loc[t_next] - beta * data.mkt_m.loc[t_next]) / (sd * np.sqrt(21))).values)
        for name, fn in (hooks or {}).items():
            out[name].append(fn(Z=Z, Q=Q, lam_e=lam_e, tr=tr))
    D = {k: np.stack(v) if k not in ("t", "t_next") else np.array(v, dtype="datetime64[ns]") for k, v in out.items()}
    return D
