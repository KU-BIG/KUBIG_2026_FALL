"""[P2sim v3] 시뮬레이션 실행. 출력: work/results/p2sim_v3/

- Part A (빠른 모드, 국면 모형 없음): 보정 격자 SR {0.25,0.5,1,1.5,2,3} × η₀ {0,0.5,1,2} × {N, NV, BB}, 칸마다 50회
    python work/code/p2sim_v3_run.py --mode fast
  시드: 20,000,000 + 100,000·g + rep (v2 Part 2 와 같은 식; 격자 칸끼리 같은 시드), g: N=1, BB=2, NV=3
- Part B, C (전체 모드, ncand 2):
    python work/code/p2sim_v3_run.py --mode full --part B --gen NV --scn sc1 --reps 0 50 --sr 1.0 --eta0 0
    python work/code/p2sim_v3_run.py --mode full --part C --gen NV --scn c_t2_d252 --reps 0 25 --sr 1.0 --eta0 0
  시드: 30,000,000 + 100,000·g + rep (v2 Part 3 와 같은 식; 시나리오·칸끼리 같은 시드)
반복마다 csv 에 한 행을 쌓으므로 끊기면 같은 명령으로 이어 돌린다.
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
from pipeline.run import run  # noqa: E402
from pipeline.simulate import V3_DIR, fast_static_rep, load_base_v3, simulate_v2  # noqa: E402

GEN_ID = {"N": 1, "BB": 2, "NV": 3}
SR_GRID = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)
ETA_GRID = (0.0, 0.5, 1.0, 2.0)


def main_fast():
    load_base_v3()
    spec = SPEC_CA.with_(ncand=2, bmlag=False)
    odir = V3_DIR / "partA"; odir.mkdir(parents=True, exist_ok=True)
    fcsv = odir / "stats.csv"
    tasks = [("sc1", 20_000_000 + 100_000 * GEN_ID[g] + r, g, sr, e0, spec)
             for g in ("N", "NV", "BB") for sr in SR_GRID for e0 in ETA_GRID for r in range(50)]
    old = pd.read_csv(fcsv) if fcsv.exists() else None
    done = set() if old is None else set(zip(old.gen, old.sr_static.astype(float), old.eta0.astype(float), old.seed))
    todo = [t for t in tasks if (t[2], t[3], t[4], t[1]) not in done]
    print(f"part A: {len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0 = time.time()
    rows = [] if old is None else old.to_dict("records")
    with ProcessPoolExecutor() as pool:
        for i, r in enumerate(pool.map(fast_static_rep, todo, chunksize=2)):
            r.pop("slopediff")
            rows.append(r)
            if (i + 1) % 100 == 0 or i + 1 == len(todo):
                pd.DataFrame(rows).to_csv(fcsv, index=False)
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"part A done in {time.time() - t0:.0f}s", flush=True)


def main_full(part, gen, scn, r0, r1, sr, eta0, ncand):
    base = load_base_v3()
    spec = SPEC_CA.with_(ncand=ncand, bmlag=False)
    odir = V3_DIR / f"part{part}" / "runs"; odir.mkdir(parents=True, exist_ok=True)
    fcsv = V3_DIR / f"part{part}" / f"stats_{gen}_{scn}.csv"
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
                         "dur": truth["dur"], "n_fallback": out["n_fallback"], "oos_seconds": out["seconds"],
                         "total_seconds": time.time() - t0, **st})
            pd.DataFrame(rows).to_csv(fcsv, index=False)
            print(f"{part} {gen} {scn} rep {rep}: {time.time() - t0:.1f}s (T-S {st['full.eta.T-S']:.3f}, "
                  f"M-y {st['full.eta.M-y']:.3f}, H1 {st['full.H1.diff']:.3f}, k_rt {st.get('kappa.rt_true', np.nan):.3f})", flush=True)
    finally:
        pool.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="fast", choices=["fast", "full"])
    ap.add_argument("--part", default="B", choices=["B", "C"])
    ap.add_argument("--gen", default="NV")
    ap.add_argument("--scn", default="sc1")
    ap.add_argument("--reps", type=int, nargs=2, default=[0, 50])
    ap.add_argument("--sr", type=float, default=1.0)
    ap.add_argument("--eta0", type=float, default=1.0)
    ap.add_argument("--ncand", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "fast":
        main_fast()
    else:
        main_full(a.part, a.gen, a.scn, a.reps[0], a.reps[1], a.sr, a.eta0, a.ncand)
