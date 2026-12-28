"""[P2prep B] 시뮬레이션 실행. 시나리오 하나, 반복 구간 하나. 반복마다 통계 한 행을 csv 에 쌓는다 (중단 후 이어 돌리기 가능).

사용: python work/code/p2sim_run.py --scn 1 --reps 0 100 --ncand 2 --tag main
- 자료 시드 = 1000·scn + rep. jump model 시드 = 0 (주 사양).
- 사양: SPEC_CA (symfeat7, λ = 10, volscale 63/21, start88) 에서 ncand 만 인자로. 시뮬레이션에는 bm 이 없어 V 전략은 없다.
출력: work/results/p2sim/runs/{tag}/sc{scn}_r{rep:03d}.npz (작은 덤프), work/results/p2sim/stats_{tag}_sc{scn}.csv

[P2sim v2] 추가 모드 (출력 work/results/p2sim_v2/):
- 빠른 모드(국면 모형 없음, 반복을 프로세스 병렬로):
    python work/code/p2sim_run.py --mode fast --part 1      # η 위약 크기: N, BB 각 200회 (Sc1, SR 1.0, η₀ 2)
    python work/code/p2sim_run.py --mode fast --part 2      # 보정 격자: SR {0.25,0.5,1,1.5} × η₀ {1,2} × {N,BB}, 칸마다 50회
  시드: part 1 = 10,000,000 + 100,000·g + rep, part 2 = 20,000,000 + 100,000·g + rep (격자 칸끼리 같은 시드), g: N=1, BB=2
- 전체 모드(국면 모형 포함):
    python work/code/p2sim_run.py --mode v2 --gen N --scn sc1 --reps 0 50 --sr 1.0 --eta0 2 --ncand 2
  시드: 30,000,000 + 100,000·g + rep (시나리오끼리 같은 시드)
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.config import SPEC_CA  # noqa: E402
from pipeline.diagnostics import compute_stats  # noqa: E402
from pipeline.portfolio import pc_coords  # noqa: E402
from pipeline.run import run  # noqa: E402
from pipeline.simulate import (SIM_DIR, SCN_V2, V2_DIR, fast_static_rep, korea_corr, load_base_v2,  # noqa: E402
                               odd_even_hooks, simulate, simulate_v2)

GEN_ID = {"N": 1, "BB": 2}


def base_C():
    f = SIM_DIR / "C_korea.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        return {k: z[k] for k in z.files}
    return korea_corr(save=True)


def main(scn, r0, r1, ncand, tag):
    base = base_C()
    spec = SPEC_CA.with_(ncand=ncand, bmlag=False)
    odir = SIM_DIR / "runs" / tag; odir.mkdir(parents=True, exist_ok=True)
    fcsv = SIM_DIR / f"stats_{tag}_sc{scn}.csv"
    rows = pd.read_csv(fcsv).to_dict("records") if fcsv.exists() else []
    done = {int(r["rep"]) for r in rows}
    pool = ProcessPoolExecutor()
    try:
        for rep in range(r0, r1):
            if rep in done:
                continue
            t0 = time.time()
            seed = 1000 * scn + rep
            data, truth = simulate(scn, seed, base)
            hooks = odd_even_hooks() if scn == 1 else None
            out = run(spec, data, pool=pool, hooks=hooks, save=False, verbose=False)
            D = out["dump"]
            extra = None
            if scn == 1:
                eo, ee = pc_coords(D["Q"], D["mu_odd"]), pc_coords(D["Q"], D["mu_even"])
                extra = {"etaP.odd-even": (np.log(eo ** 2), np.log(ee ** 2))}
            st = compute_stats(out, truth, extra)
            keep = dict(t_next=D["t_next"], lam_e=D["lam_e"], v=D["v"], mu=D["mu"], y=D["y"], bull=D["bull"])
            if scn == 1:
                keep.update(Q=D["Q"], mu_odd=D["mu_odd"], mu_even=D["mu_even"])
            np.savez_compressed(odir / f"sc{scn}_r{rep:03d}.npz", **keep)
            rows.append({"scenario": scn, "rep": rep, "seed": seed, "ncand": ncand, "jm_seed": spec.seed,
                         "sr_static_true": truth["sr_static"], "sr_timing_true": truth["sr_timing"],
                         "n_fallback": out["n_fallback"], "oos_seconds": out["seconds"], "total_seconds": time.time() - t0, **st})
            pd.DataFrame(rows).to_csv(fcsv, index=False)
            print(f"sc{scn} rep {rep} seed {seed} ncand {ncand}: {time.time() - t0:.1f}s "
                  f"(T-S {st['full.eta.T-S']:.3f}, M-y {st['full.eta.M-y']:.3f}, H1 {st['full.H1.diff']:.3f})", flush=True)
    finally:
        pool.shutdown()


def main_fast(part):
    """빠른 모드: 작업(반복) 단위로 프로세스 병렬. 이미 있는 (gen, sr, eta0, seed) 행은 건너뛴다."""
    load_base_v2()                                                     # base_korea.npz 준비
    spec = SPEC_CA.with_(ncand=2, bmlag=False)
    odir = V2_DIR / f"part{part}"; odir.mkdir(parents=True, exist_ok=True)
    fcsv = odir / "stats.csv"
    if part == 1:
        tasks = [("sc1", 10_000_000 + 100_000 * GEN_ID[g] + r, g, 1.0, 2, spec) for g in ("N", "BB") for r in range(200)]
    else:
        tasks = [("sc1", 20_000_000 + 100_000 * GEN_ID[g] + r, g, sr, e0, spec)
                 for g in ("N", "BB") for sr in (0.25, 0.5, 1.0, 1.5) for e0 in (1, 2) for r in range(50)]
    old = pd.read_csv(fcsv) if fcsv.exists() else None
    done = set() if old is None else set(zip(old.gen, old.sr_static, old.eta0, old.seed))
    todo = [t for t in tasks if (t[2], t[3], t[4], t[1]) not in done]
    print(f"part {part}: {len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0 = time.time()
    rows = [] if old is None else old.to_dict("records")
    slopes = {}
    with ProcessPoolExecutor() as pool:
        for i, r in enumerate(pool.map(fast_static_rep, todo, chunksize=2)):
            sd_ = r.pop("slopediff")
            slopes[f"{r['gen']}_{r['sr_static']}_{r['eta0']}_{r['seed']}"] = sd_
            rows.append(r)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                pd.DataFrame(rows).to_csv(fcsv, index=False)
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    if slopes:
        f = odir / "slopediff.npz"
        prev = dict(np.load(f)) if f.exists() else {}
        np.savez_compressed(f, **prev, **slopes)
    print(f"part {part} done in {time.time() - t0:.0f}s", flush=True)


def main_v2(gen, scn, r0, r1, sr, eta0, ncand):
    """전체 모드 (Part 3). 반복마다 행을 쌓고, 끊기면 이어 돌린다."""
    base = load_base_v2()
    spec = SPEC_CA.with_(ncand=ncand, bmlag=False)
    odir = V2_DIR / "part3" / "runs"; odir.mkdir(parents=True, exist_ok=True)
    fcsv = V2_DIR / "part3" / f"stats_{gen}_{scn}.csv"
    rows = pd.read_csv(fcsv).to_dict("records") if fcsv.exists() else []
    done = {int(r["rep"]) for r in rows}
    pool = ProcessPoolExecutor()
    try:
        for rep in range(r0, r1):
            if rep in done:
                continue
            t0 = time.time()
            seed = 30_000_000 + 100_000 * GEN_ID[gen] + rep
            data, truth = simulate_v2(scn, seed, base, gen, sr, eta0)
            out = run(spec, data, pool=pool, save=False, verbose=False)
            D = out["dump"]
            st = compute_stats(out, truth)
            keep = dict(t_next=D["t_next"], lam_e=D["lam_e"], v=D["v"], mu=D["mu"], y=D["y"], bull=D["bull"])
            if scn == "sc1":
                keep["Q"] = D["Q"]
            np.savez_compressed(odir / f"{gen}_{scn}_r{rep:03d}.npz", **keep)
            rows.append({"gen": gen, "scn": scn, "rep": rep, "seed": seed, "ncand": ncand, "jm_seed": spec.seed,
                         "sr_static": sr, "eta0": eta0, "sr_static_true": truth["sr_static"], "sr_timing_true": truth["sr_timing"],
                         "n_fallback": out["n_fallback"], "oos_seconds": out["seconds"], "total_seconds": time.time() - t0, **st})
            pd.DataFrame(rows).to_csv(fcsv, index=False)
            print(f"{gen} {scn} rep {rep}: {time.time() - t0:.1f}s (T-S {st['full.eta.T-S']:.3f}, M-y {st['full.eta.M-y']:.3f}, "
                  f"H1 {st['full.H1.diff']:.3f})", flush=True)
    finally:
        pool.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="v1", choices=["v1", "fast", "v2"])
    ap.add_argument("--part", type=int, default=1)
    ap.add_argument("--gen", default="N")
    ap.add_argument("--sr", type=float, default=1.0)
    ap.add_argument("--eta0", type=int, default=2)
    ap.add_argument("--scn", default="1")
    ap.add_argument("--reps", type=int, nargs=2, default=[0, 100])
    ap.add_argument("--ncand", type=int, default=2)
    ap.add_argument("--tag", type=str, default="main")
    a = ap.parse_args()
    if a.mode == "fast":
        main_fast(a.part)
    elif a.mode == "v2":
        main_v2(a.gen, a.scn, a.reps[0], a.reps[1], a.sr, a.eta0, a.ncand)
    else:
        main(int(a.scn), a.reps[0], a.reps[1], a.ncand, a.tag)
