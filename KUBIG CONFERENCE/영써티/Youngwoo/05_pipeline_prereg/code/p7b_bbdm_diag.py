r"""[P7 B] BB-dm 기준 분포 치우침 진단 — 탐색적 (한국 판정을 본 뒤에 하는 분석, 한국 자료만).
판정(6e)과 미국 확증 규칙에 쓰지 않는다(부속 결정 A4). 파이프라인(work/pipeline)은 고치지 않고 불러 쓴다.

모드
  b1 : 기계적 관계 확인 (jump model 없이). 팩터별 "지난 h일 누적 수익률"과 "다음 21거래일 누적 수익률"의 상관을
       월말마다(다음 21일 창은 달마다 겹치지 않음) 구해 팩터·경로에 걸쳐 평균. h ∈ {8, 21, 63}.
       대상: 기준 생성기 NV·BB·BB-dm(L=63)·N (기준 분포와 같은 시드 = 그 경로 그대로, rep 0~19),
             BB-dm L ∈ {21, 126, 252}, 위약(N 경로 → BB-dm 재표집), 대조(N 경로 → BB 재표집, 평균 제거 없음),
             한국 실제 자료(재표집 원천 zK), 이론 근사(블록 구조 기대값).
  b2 : 판정 통계로 확인 (전체 파이프라인). BB-dm L=21, L=252, 위약 각 20회 → results/p7/b2/stats_<설정>.csv
       --limit 으로 처음 몇 회만 돌려 시간을 잴 수 있다. 이어 돌리기 된다.
  b3 : 요약 표와 그림은 code/p7b3_summary.py 가 낸다 (reports/p7_fig/bbdm_bias.png, bbdm_b2_joint.png).

시드 (탐색적 진단 전용): 97,000,000 + 1,000,000·g + 10,000·c + rep. 칸 c:
  c0 BB-dm L=21 (g 2) | c1 BB-dm L=126 (g 2) | c2 BB-dm L=252 (g 2)
  c3 위약: N 경로 → BB-dm 재표집 L=63 (g 4) | c4 대조: N 경로 → BB 재표집 L=63, 블록 평균 제거 없음 (g 4)
  위약·대조의 원천 N 경로는 default_rng(SeedSequence([seed, 1]))로 만든다(재표집·프리미엄은 seed 로).
  정적 프리미엄은 모두 BB-dm 선택점(SR 3, η₀ 1). 기준 생성기는 각자의 선택점.
출력: work/results/p7/{b1,b2}/ (b3 은 p7b3_summary.py)
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
sys.path.insert(0, str(ROOT / "work/code"))
from pipeline.config import SPEC_MAIN  # noqa: E402
from pipeline.simulate import (load_base, merge_short_blocks, simulate_p3,  # noqa: E402
                               stationary_bootstrap_blocks)

OUT = ROOT / "work/results/p7"
FIG = ROOT / "work/reports/p7_fig"
GEN_ID = {"NV": 1, "BBdm": 2, "BB": 3, "N": 4}
HS = (8, 21, 63)
FWD = 21
NREP = 20
SEL = json.load(open(ROOT / "work/results/p6/calib/selection.json"))
# 칸 c → (이름, g, 원천, 재표집 생성기, 평균 블록)
CELLS = {0: ("BBdm_L21", 2, "korea", "BBdm", 21), 1: ("BBdm_L126", 2, "korea", "BBdm", 126),
         2: ("BBdm_L252", 2, "korea", "BBdm", 252), 3: ("placebo_N_to_BBdm", 4, "N", "BBdm", 63),
         4: ("control_N_to_BB", 4, "N", "BB", 63)}
REF = {"NV": "NV", "BB": "BB", "BBdm_L63": "BBdm", "N": "N"}     # 기준 생성기 (기준 분포 시드 90M, Sc1)
LABEL = {"NV": "NV", "BB": "BB", "N": "N", "BBdm_L21": "BB-dm L=21", "BBdm_L63": "BB-dm L=63 (기준)",
         "BBdm_L126": "BB-dm L=126", "BBdm_L252": "BB-dm L=252", "placebo_N_to_BBdm": "위약: N → BB-dm 재표집",
         "control_N_to_BB": "대조: N → BB 재표집", "korea": "한국 실제 자료"}
B2_CELLS = (0, 2, 3)
_BASE = {}


def base():
    if "b" not in _BASE:
        _BASE["b"] = load_base(SPEC_MAIN)
    return _BASE["b"]


def seed_of(c, rep):
    return 97_000_000 + 1_000_000 * CELLS[c][1] + 10_000 * c + rep


def make_path(name, rep):
    """(설정 이름, rep) → (Data, truth, seed). 기준 생성기는 기준 분포와 같은 시드·같은 경로."""
    b = base()
    if name in REF:
        g = REF[name]
        seed = 90_000_000 + 1_000_000 * GEN_ID[g] + rep
        d, t = simulate_p3("sc1", seed, b, g, SEL[g]["sr"], SEL[g]["eta0"])
        return d, t, seed
    c = next(k for k, v in CELLS.items() if v[0] == name)
    _, _, src, gen, L = CELLS[c]
    seed = seed_of(c, rep)
    if src == "korea":
        bb = b
    else:                                           # 위약·대조: 시간 의존 없는 N(0, C) 경로를 재표집 원천으로
        rs = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        T, N = len(b["days"]), len(b["lam0"])
        eps = rs.standard_normal((T, N)) @ np.linalg.cholesky(b["C"]).T
        rm = rs.standard_normal(T) * 0.01
        bb = dict(b, zK=eps - eps.mean(axis=0), rmK=rm)
    d, t = simulate_p3("sc1", seed, bb, gen, SEL["BBdm"]["sr"], SEL["BBdm"]["eta0"], mean_block=L)
    return d, t, seed


# ------------------------------------------------------------------ B1
def month_end_pos(days):
    s = pd.Series(np.arange(len(days)), index=pd.DatetimeIndex(days))
    return s.groupby(s.index.to_period("M")).max().values


def lead_lag_corr(z, pos, h, fwd=FWD):
    """z (T, N). 월말 위치 pos 마다 x = 지난 h일 합(그날 포함), y = 다음 fwd일 합. 팩터별 상관 (N,)."""
    cs = np.vstack([np.zeros((1, z.shape[1])), np.cumsum(z, axis=0)])
    p = pos[(pos - h + 1 >= 0) & (pos + fwd < len(z))]
    x = cs[p + 1] - cs[p + 1 - h]
    y = cs[p + 1 + fwd] - cs[p + 1]
    x, y = x - x.mean(0), y - y.mean(0)
    return (x * y).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum(0)), len(p)


def theory_blocks(L, hs=HS, fwd=FWD, ndraw=400, seed=12345):
    """이론 근사: 원천이 iid(분산 1)일 때 BB-dm 블록 구조만으로 생기는 상관의 기대값.
    블록 안 평균 제거 + √(L_k/(L_k−1)) 보정 뒤 같은 블록의 두 시점 공분산 = −1/(L_k−1), 다른 블록 0, 같은 시점 1.
    월말 위치마다 Cov(Σ_A, Σ_B), Var(Σ_A), Var(Σ_B)를 블록 구조(stationary bootstrap + 길이 1 블록 합치기)에 대해 평균하고
    그 비율을 상관 근사로 쓴다(비율의 기대값이 아니라 기대값의 비율. 표본 상관의 작은 표본 편향은 넣지 않음)."""
    b = base()
    T = len(b["days"])
    pos = month_end_pos(b["days"])
    rng = np.random.default_rng(seed)
    acc = {h: np.zeros(3) for h in hs}
    for _ in range(ndraw):
        _, bid = stationary_bootstrap_blocks(rng, T, 10 ** 6, L)
        bid = merge_short_blocks(bid, 2)
        Lk = np.bincount(bid)
        w = -1.0 / (Lk - 1.0)
        for h in hs:
            p = pos[(pos - h + 1 >= 0) & (pos + fwd < T)]
            for t in p:
                a = np.bincount(bid[t - h + 1:t + 1], minlength=len(Lk))
                bb = np.bincount(bid[t + 1:t + 1 + fwd], minlength=len(Lk))
                acc[h] += (np.sum(w * a * bb), h + np.sum(w * a * (a - 1)), fwd + np.sum(w * bb * (bb - 1)))
    return {h: v[0] / np.sqrt(v[1] * v[2]) for h, v in acc.items()}


def theory_fixed(L, h, fwd=FWD):
    """길이 L 블록 하나 안에 두 창이 모두 들어갈 때(h + fwd ≤ L): 상관 = −√(h·fwd / ((L−h)(L−fwd)))."""
    return -np.sqrt(h * fwd / ((L - h) * (L - fwd))) if h + fwd <= L else np.nan


def b1_one(args):
    name, rep = args
    d, _, seed = make_path(name, rep)
    z = d.ls_d.values
    pos = month_end_pos(d.ls_d.index)
    r = dict(setting=name, rep=rep, seed=seed)
    for h in HS:
        c, n = lead_lag_corr(z, pos, h)
        r[f"h{h}"], r[f"n{h}"] = float(c.mean()), n
    return r


def mode_b1(workers):
    od = OUT / "b1"; od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    names = ["NV", "BB", "N", "BBdm_L21", "BBdm_L63", "BBdm_L126", "BBdm_L252", "placebo_N_to_BBdm", "control_N_to_BB"]
    tasks = [(n, r) for n in names for r in range(NREP)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(b1_one, tasks, chunksize=4))
    P = pd.DataFrame(rows)
    P.to_csv(od / "b1_paths.csv", index=False, float_format="%.10g")
    # 한국 실제 자료 (재표집 원천 zK: 시장 조정·표준화·전체 기간 평균 제거 z. 상관은 평균에 불변)
    b = base()
    pos = month_end_pos(b["days"])
    kr = dict(setting="korea", rep=0, seed=np.nan)
    kfac = {}
    for h in HS:
        c, n = lead_lag_corr(b["zK"], pos, h)
        kr[f"h{h}"], kr[f"n{h}"] = float(c.mean()), n
        kfac[h] = c
    # 이론
    th = []
    for L in (21, 63, 126, 252):
        tb = theory_blocks(L)
        th.append(dict(L=L, **{f"blocks_h{h}": tb[h] for h in HS}, **{f"fixed_h{h}": theory_fixed(L, h) for h in HS},
                       pair=-1.0 / (L - 1)))
    TH = pd.DataFrame(th)
    TH.to_csv(od / "b1_theory.csv", index=False, float_format="%.6g")
    S = []
    for n, d in P.groupby("setting", sort=False):
        r = dict(setting=n, label=LABEL[n], n_paths=len(d))
        for h in HS:
            r[f"h{h}.mean"], r[f"h{h}.se"] = d[f"h{h}"].mean(), d[f"h{h}"].std(ddof=1) / np.sqrt(len(d))
            r[f"h{h}.months"] = int(d[f"n{h}"].iloc[0])
        S.append(r)
    r = dict(setting="korea", label=LABEL["korea"], n_paths=1)
    for h in HS:
        r[f"h{h}.mean"], r[f"h{h}.se"], r[f"h{h}.months"] = kr[f"h{h}"], kfac[h].std(ddof=1) / np.sqrt(len(kfac[h])), kr[f"n{h}"]
    S.append(r)
    S = pd.DataFrame(S)
    S.to_csv(od / "b1_summary.csv", index=False, float_format="%.6g")
    pd.set_option("display.width", 250)
    print(S.round(4).to_string(index=False))
    print(TH.round(4).to_string(index=False))
    print(f"b1: {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ B2
def b2_rep(args):
    from p6_run import PER_S, SerialPool
    from pipeline.diagnostics import compute_stats
    from pipeline.run import run
    c, rep = args
    t0 = time.time()
    data, truth, seed = make_path(CELLS[c][0], rep)
    out = run(SPEC_MAIN, data, pool=SerialPool(), save=False, verbose=False)
    st = compute_stats(out, truth, periods=PER_S, joint_T=True)
    return dict(kind="p7b2_exploratory", setting=CELLS[c][0], cell=c, rep=rep, seed=seed, sr=SEL["BBdm"]["sr"],
                eta0=SEL["BBdm"]["eta0"], mean_block=CELLS[c][4], n_blocks=truth.get("n_blocks"), n_fallback=out["n_fallback"],
                sec_total=time.time() - t0, pid=os.getpid(), **st)


def mode_b2(workers, limit=None):
    from p6_run import read_csv_checked, run_settings, save_csv
    od = OUT / "b2"; od.mkdir(parents=True, exist_ok=True)
    st = run_settings("REF-5600H", workers)
    rows, todo = {}, []
    for c in B2_CELLS:
        f = od / f"stats_{CELLS[c][0]}.csv"
        old = read_csv_checked(f) if f.exists() else None
        rows[c] = [] if old is None else old.to_dict("records")
        done = set() if old is None else set(old.rep.astype(int))
        todo += [(c, r) for r in range(NREP) if r not in done]
    todo.sort(key=lambda x: (x[1], x[0]))                   # rep 순서로 세 설정을 번갈아
    if limit is not None:
        todo = todo[:limit]
    print(f"b2: {len(todo)} reps to run, {workers} workers, {st}", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(b2_rep, t) for t in todo]
        for fu in as_completed(futs):
            r = {**fu.result(), **st}
            c = r["cell"]
            rows[c].append(r)
            save_csv(pd.DataFrame(sorted(rows[c], key=lambda x: x["rep"])), od / f"stats_{CELLS[c][0]}.csv", float_format="%.17g")
            n += 1
            el = time.time() - t0
            print(f"  {n}/{len(todo)} {CELLS[c][0]} rep {r['rep']} ({r['sec_total']:.0f}s), {el / 60:.1f} min elapsed, "
                  f"ETA {el / n * (len(todo) - n) / 60:.1f} min", flush=True)
    el = time.time() - t0
    pd.DataFrame([dict(reps=n, workers=workers, wall_sec=el, reps_per_hour=3600 * n / max(el, 1e-9), **st)]).to_csv(
        od / f"timing_{int(time.time())}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["b1", "b2", "theory"])
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.mode == "b1":
        mode_b1(a.workers)
    elif a.mode == "b2":
        mode_b2(a.workers, a.limit)
