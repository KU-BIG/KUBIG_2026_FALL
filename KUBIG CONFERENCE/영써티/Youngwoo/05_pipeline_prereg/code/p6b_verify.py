r"""[P6b] 실행 방식 검증. 스레드·CBWR 설정을 바꿔도 결과가 비트 단위로 같은지.

검사 대상 (설정마다 프로세스 하나에서 차례로)
  ① baseline_v5 capw_nc2 를 다시 만들어 덤프 전 항목 비교 (최대 절대 차이)
  ② 저장된 기준 분포 NV Sc1 rep 0, 17, 35 를 다시 돌려 모든 통계 비교 (최대 절대 차이)

사용
  python code\p6b_verify.py launch --sets S0 S1 S2 S3 S4     # 설정별 하위 프로세스를 동시에 띄우고 표로 모음
  python code\p6b_verify.py job --label S1                    # (launch 가 부른다) 현재 환경변수 그대로 한 설정 실행
출력: work/results/p6b/verify/{label}.json, verify_summary.csv
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify_grade import baseline_categorical  # noqa: E402  [P6d]
WORK = HERE.parent
OUT = WORK / "results/p6b/verify"
REF_REPS = WORK / "results/p6b/ref/dist_NV_c0_sc1_rep_0_17_35.csv"   # 고정 사본 (원본: results/p6/dist/stats_NV_c0_sc1.csv)
REPS = (0, 17, 35)
SKIP = {"sec_generate", "sec_total", "pid", "machine", "n_conc", "threads", "cbwr", "kind"}

ONE = {"MKL_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
SETS = {
    "S0": ("기본 (스레드 고정 없음, CBWR 없음) — 지금까지의 방식", {}),
    "S1": ("단일 스레드 (MKL·OMP·NUMBA = 1)", dict(ONE)),
    "S2": ("단일 스레드 + MKL_CBWR=AVX2", dict(ONE, MKL_CBWR="AVX2")),
    "S3": ("기본 스레드 + MKL_CBWR=AVX2", {"MKL_CBWR": "AVX2"}),
    "S4": ("MKL 4 스레드 (참고: 스레드 수 의존 확인)", {"MKL_NUM_THREADS": "4"}),
    "S5": ("단일 스레드 + MKL_CBWR=AVX2,STRICT", dict(ONE, MKL_CBWR="AVX2,STRICT")),
    "S6": ("MKL 4 스레드 + MKL_CBWR=AVX2", {"MKL_NUM_THREADS": "4", "MKL_CBWR": "AVX2"}),
    "S7": ("기준 스레드 수 명시 고정 (MKL 6, OpenMP·numba 12) = p6_run --threads-ref",
           {"MKL_NUM_THREADS": "6", "OMP_NUM_THREADS": "12", "NUMBA_NUM_THREADS": "12", "P6_THREADS_REF": "1"}),
    "S8": ("MKL 6 스레드만 명시 고정 (OpenMP·numba 는 기본)", {"MKL_NUM_THREADS": "6", "P6_MKL_ONLY": "1"}),
}
ENV_KEYS = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_CBWR")


def _maxabs(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return float("inf")
    if a.dtype.kind not in "fc" or b.dtype.kind not in "fc":
        return 0.0 if np.array_equal(a, b) else float("inf")
    na, nb = np.isnan(a), np.isnan(b)
    if not np.array_equal(na, nb):
        return float("inf")
    if not na.all() and np.array_equal(a[~na], b[~nb]):
        return 0.0
    return float(np.max(np.abs(a[~na] - b[~nb]))) if (~na).any() else 0.0


def dump_maxdiff(out, ref_dir):
    """p6_run.dump_equal 과 같은 항목. 항목별 최대 절대 차이 (0 = 비트 단위로 같음)."""
    D = np.load(ref_dir / "oos_dump.npz", allow_pickle=True)
    IS = np.load(ref_dir / "is_dump.npz", allow_pickle=True)
    Rr = pd.read_csv(ref_dir / "strategy_returns.csv", index_col=0, parse_dates=True, float_precision="round_trip")
    d = {}
    for k in (*DUMP_KEYS, "W", "W_raw", "mkt_next", "t", "t_next"):
        d[k] = _maxabs(out["dump"][k], D[k])
    for k in IS.files:
        d["is." + k] = _maxabs(out["is_"][k], IS[k])
    r = out["returns"]
    d["returns"] = _maxabs(r.values, Rr.values) if list(r.columns) == list(Rr.columns) else float("inf")
    return d


def stats_maxdiff(r, ref):
    d = {}
    for k, v in ref.items():
        if k in SKIP or k not in r:
            continue
        x = r[k]
        if isinstance(v, str) or isinstance(x, str):
            d[k] = 0.0 if str(x) == str(v) else float("inf")
            continue
        x, v = float(x), float(v)
        if np.isnan(x) and np.isnan(v):
            d[k] = 0.0
        elif np.isnan(x) or np.isnan(v):
            d[k] = float("inf")
        else:
            d[k] = abs(x - v)
    return d


def job(label, out_json=None):
    t0 = time.time()
    from threadpoolctl import threadpool_info
    tp = [(x["internal_api"], x["num_threads"]) for x in threadpool_info()]
    res = dict(label=label, desc=SETS.get(label, (label,))[0], env={k: os.environ.get(k, "") for k in ENV_KEYS}, threadpools=tp,
               machine=platform.node(), cpu=platform.processor())
    # ① baseline_v5 capw_nc2
    out = run(SPEC_MAIN, load_data(SPEC_MAIN), pool=SerialPool(), save=False, verbose=False)
    bd = dump_maxdiff(out, BASE_V5 / "capw_nc2")
    res["baseline_max"] = max(bd.values())
    res["baseline_diff_keys"] = {k: v for k, v in bd.items() if v != 0}
    res["baseline_all"] = bd                                            # [P6d] 항목별 차이 전부 (0 포함)
    res["baseline_categorical"] = baseline_categorical(BASE_V5 / "capw_nc2")
    res["sec_baseline"] = time.time() - t0
    # ② NV Sc1 rep 0, 17, 35
    ref = pd.read_csv(REF_REPS, float_precision="round_trip")
    sel = json.load(open(OUT_P6 / "calib/selection.json"))
    tasks = {t["rep"]: t for t in dist_tasks(sel) if t["gen"] == "NV" and t["cell"] == 0}
    res["reps"] = {}
    for rep in REPS:
        t1 = time.time()
        r = full_rep(tasks[rep])
        refrow = ref[ref.rep == rep].iloc[0].to_dict()
        sd = stats_maxdiff(r, refrow)
        res["reps"][str(rep)] = dict(max=max(sd.values()), n_stats=len(sd), n_diff=sum(v != 0 for v in sd.values()),
                                    worst=sorted(((v, k) for k, v in sd.items() if v != 0), reverse=True)[:5], sec=time.time() - t1,
                                    diffs=sd,                            # [P6d] 통계별 차이 전부
                                    int_cols=sorted(k for k in sd if ref[k].dtype.kind not in "fc"))  # [P6d] 정수·문자 열
    res["reps_max"] = max(v["max"] for v in res["reps"].values())
    res["bit_equal"] = res["baseline_max"] == 0 and res["reps_max"] == 0
    res["sec_total"] = time.time() - t0
    out_json = Path(out_json) if out_json else OUT / f"{label}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("label", "baseline_max", "reps_max", "bit_equal", "sec_total")}, default=str), flush=True)


def launch(sets):
    OUT.mkdir(parents=True, exist_ok=True)
    procs = {}
    for s in sets:
        env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS and k != "P6_PIN1"}
        env.update(SETS[s][1])
        env["PYTHONIOENCODING"] = "utf-8"
        log = open(OUT / f"{s}.log", "w", encoding="utf-8")
        procs[s] = (subprocess.Popen([sys.executable, "-W", "ignore", __file__, "job", "--label", s], env=env, stdout=log, stderr=subprocess.STDOUT), log)
    t0 = time.time()
    for s, (p, log) in procs.items():
        p.wait()
        log.close()
    rows = []
    for s in sets:
        f = OUT / f"{s}.json"
        if not f.exists():
            rows.append(dict(set=s, desc=SETS[s][0], error="결과 없음 (로그 확인)"))
            continue
        r = json.load(open(f, encoding="utf-8"))
        rows.append(dict(set=s, desc=r["desc"], env=";".join(f"{k}={v}" for k, v in r["env"].items() if v), threadpools=str(r["threadpools"]),
                         baseline_max=r["baseline_max"], baseline_diff_keys=";".join(r["baseline_diff_keys"]),
                         rep0_max=r["reps"]["0"]["max"], rep17_max=r["reps"]["17"]["max"], rep35_max=r["reps"]["35"]["max"],
                         n_stats=r["reps"]["0"]["n_stats"], bit_equal=r["bit_equal"], sec=round(r["sec_total"])))
    df = pd.DataFrame(rows)
    f = OUT / "verify_summary.csv"
    old = pd.read_csv(f) if f.exists() else None
    if old is not None:
        df = pd.concat([old[~old.set.isin(sets)], df]).sort_values("set")
    df.to_csv(f, index=False, encoding="utf-8")
    print(df.to_string(index=False))
    print(f"wall {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["launch", "job"])
    ap.add_argument("--label")
    ap.add_argument("--out-json")
    ap.add_argument("--sets", nargs="*", default=["S0", "S1", "S2", "S3"])
    a = ap.parse_args()
    if a.mode == "launch":
        import pandas as pd
        launch(a.sets)
    else:
        sys.path.insert(0, str(HERE))
        import numpy as np
        import pandas as pd
        from p6_run import BASE_V5, OUT as OUT_P6, SerialPool, dist_tasks, full_rep  # noqa: E402
        from pipeline.config import SPEC_MAIN  # noqa: E402
        from pipeline.data import load_data  # noqa: E402
        from pipeline.run import DUMP_KEYS, run  # noqa: E402
        job(a.label, a.out_json)
