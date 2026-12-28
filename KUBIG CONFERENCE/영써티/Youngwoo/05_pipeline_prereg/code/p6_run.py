r"""[P6] 프로토콜 v1 확정 뒤 한국 최종 실행. 파이프라인(work/pipeline)은 고정본 그대로 쓰고 고치지 않는다.
출력: work/results/p6/

모드
  korea  : 한국 점추정치 (주 사양 SPEC_MAIN = v5 ncand 2, ncand 10, 견고성 사양). compute_stats(joint_T=True) 처음 계산.
           주 사양·ncand 10 은 baseline_v5 덤프와 비트 단위로 같은지 먼저 확인.
  check  : 보정 목표값(η_S 1.111, η_y 0.971, S 의 R 몫 0.948) 재계산 대조, 생성기 기준 캐시 = 새로 만든 기준 대조. 다르면 멈춤.
  calib  : 4.2 보정, 빠른 모드. SR {1,2,3} × η₀ {0,0.5,1} × {NV, BB-dm, BB, N} × 200회. 선택점 결정.
  time1  : 기준 분포 1회 시간 측정 (작업자 하나, 1회 직렬).
  dist   : 기준 분포. {NV, BB-dm} × {Sc1, Sc2 8칸, Sc3} × 100회 + {BB, N} × Sc1 × 100회.
  sens   : 민감도 기준 분포. 정적 SR 1.0 (NV, BB-dm × Sc1 × 100), λ × 반감기 (NV Sc1 × 50).
실행 방식(시뮬레이션): 반복 하나를 작업자 프로세스 하나가 직렬로 돌린다(run 의 pool 자리에 직렬 map). --workers 개 반복을 동시에.
  스레드는 기본(고정 없음). 이 방식이 baseline_v5 를 비트 단위로 재현하는지 mode=verify / verify12 로 확인했다.
반복마다 csv 한 행. 끊기면 같은 명령으로 이어 돈다(이미 있는 rep 는 건너뜀).

[P6b] 추가
  dist/sens 의 칸 고르기: --gen NV BBdm  --scen 0-8   (scen: 시나리오 번호 s, "0-8", "9", "0,3,5" 꼴)
          기본 순서: NV·BB-dm × Sc1·Sc2 8칸(1,800회) → Sc3 → BB·N Sc1.
  --machine 이름 (기본: 컴퓨터 이름), --threads1, --cbwr AVX2 : 결과 행에 machine, n_conc, threads, cbwr 를 적는다.
  bench  : 동시 회차 수 --conc 4 6 8 12 마다 남은 기준 분포 회차를 그 수만큼 한 번 돌려 시간당 처리 회차를 잰다(결과는 정식 회차로 저장).
  dist/sens/bench 는 시작 전에 verify_inputs.py 의 입력 해시 확인을 통과해야 한다.

[P6c] 추가 (부속 결정 A2)
  --reps "8-99" : rep 번호 고르기 (데스크톱이 NV Sc2 칸 1 의 저장된 8회를 건너뛸 때).
  판정 칸(NV·BB-dm × 시나리오 0~8)은 results/verify_machine 에 같은 --machine 이름·같은 스레드 옵션의 "통과" 기록이 있어야 돈다.
  결과 행에 verify 열("통과:<파일>" / "불통과:<파일>" / "없음")을 적는다. 불통과·없음 컴퓨터는 보조 칸만 돌 수 있다.

[P6d] 추가 (부속 결정 A3)
  재현 확인 등급: 통과(비트) / 통과(허용 오차) / 불통과 (code/verify_grade.py). 판정 칸은 앞의 둘이면 돈다.
  verify 열: "통과(비트):<파일>" / "통과(허용오차):<파일>" / "불통과:<파일>" / "없음".
  허용 오차 통과 컴퓨터는 판정 칸 전에 겹침 대조 8회를 먼저 계산한다(NV 를 맡으면 NV Sc2 칸 1 rep 0~7, 아니면 NV Sc1 rep 36~43).
  그 행은 overlap_check=True. p6_merge.py 가 기준 컴퓨터 값과 대조한다.
"""
import os
import sys

# 스레드 고정은 기본으로 하지 않는다: MKL 스레드를 1로 두면 eigh(PCA)가 기본 스레드 결과와 마지막 자리에서 달라
# baseline_v5 를 비트 단위로 재현하지 못했다(6단계 확인, Q·λ·W·월수익만 다르고 국면은 같음). P6_PIN1=1 일 때만 고정.
# [P6b] --threads1 (= P6_PIN1=1), --cbwr X (= MKL_CBWR) 옵션. numpy 를 불러오기 전에 환경변수로 넣어야 하므로 여기서 먼저 읽는다.
#       작업자 프로세스(spawn)는 이 환경변수를 물려받는다.
if "--threads1" in sys.argv:
    os.environ["P6_PIN1"] = "1"
# [P6b] --threads-ref: 기준 컴퓨터(Ryzen 5 5600H, 6코어 12스레드)의 MKL 기본 스레드 수 6을 명시적으로 고정한다.
#       이 컴퓨터에서는 기본값과 같다(6b 검증 S8: baseline_v5·저장 회차 차이 0). MKL 스레드 수가 바뀌면 결과가 마지막 자리에서
#       달라지므로(S1·S4), 코어 수가 다른 컴퓨터에서 같은 결과를 기대하려면 이 옵션을 쓴다. 통과 여부는 verify_machine.py 로 판정한다.
#       처음 판(S7: OpenMP·numba 도 12로 고정)은 결과는 같았지만 12회 동시 실행에서 1.7배 느려(51초 대 30초/회) MKL 만 고정한다.
THREADS_REF = {"MKL_NUM_THREADS": "6"}
if "--threads-ref" in sys.argv:
    os.environ.update(THREADS_REF)
    os.environ["P6_THREADS_REF"] = "1"
if "--mkl6" in sys.argv:                       # [P6b] 비교용: MKL 스레드 6만 고정 (OpenMP·numba 기본)
    os.environ["MKL_NUM_THREADS"] = "6"
    os.environ["P6_MKL_ONLY"] = "1"
if "--cbwr" in sys.argv:
    os.environ["MKL_CBWR"] = sys.argv[sys.argv.index("--cbwr") + 1]
if os.environ.get("P6_PIN1") == "1":
    for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_k] = "1"

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import FLIP18, SPEC_BY_SCHEME, SPEC_MAIN, SPEC_MAIN_NC10  # noqa: E402
from pipeline.data import Data, _korea_freq, load_data, long_path  # noqa: E402
from pipeline.diagnostics import compute_stats  # noqa: E402
from pipeline.run import DUMP_KEYS, run  # noqa: E402
from pipeline.simulate import korea_base, load_base, simulate_p3  # noqa: E402

OUT = ROOT / "work/results/p6"
BASE_V5 = ROOT / "work/results/baseline_v5"
PER_K = ("full", "pre2026", "y2026")
PER_S = ("full", "pre2026")
GEN_ID = {"NV": 1, "BBdm": 2, "BB": 3, "N": 4}
SR_GRID, ETA_GRID = (1.0, 2.0, 3.0), (0.0, 0.5, 1.0)
SCN = ["sc1", "c_t0.5_d105", "c_t1_d105", "c_t2_d105", "c_t4_d105", "c_t0.5_d252", "c_t1_d252", "c_t2_d252", "c_t4_d252", "sc3"]
TARGET = {"eta.S": 1.111, "eta.y": 0.971, "Rshare5.S": 0.948}
SJY5 = ("age", "roa", "roe", "rome", "valuem")
SENS_LH = {1: (5.0, 63), 2: (5.0, 126), 3: (10.0, 63), 4: (10.0, 126), 5: (20.0, 63), 6: (20.0, 126)}


def save_csv(df, f, **kw):
    """전원이 꺼져도 깨지지 않게: 임시 파일에 쓰고 디스크에 확정(fsync)한 뒤 이름을 바꾼다.
    (6단계 첫 보정 실행 중 전원이 꺼져 stats.csv 가 0 바이트로만 채워진 일이 있었다.)"""
    f = Path(f)
    tmp = f.with_name(f.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as fo:
        df.to_csv(fo, index=False, **kw)
        fo.flush()
        os.fsync(fo.fileno())
    os.replace(tmp, f)


def read_csv_checked(f):
    """이어 돌리기용 읽기. 파일이 깨져 있으면 덮어쓰지 않고 멈춘다."""
    try:
        d = pd.read_csv(f, float_precision="round_trip")
    except Exception as e:                                             # noqa: BLE001
        raise SystemExit(f"읽을 수 없는 결과 파일: {f} ({type(e).__name__}) — 옮겨 두고 다시 실행") from e
    if "rep" not in d.columns and "run" not in d.columns:
        raise SystemExit(f"형식이 맞지 않는 결과 파일: {f} — 옮겨 두고 다시 실행")
    return d


class SerialPool:
    """run() 의 pool 자리: 같은 프로세스에서 차례로 (fit_views, fit_is 가 pool.map 만 쓴다)."""
    def map(self, f, it, chunksize=1):
        return map(f, it)


# ------------------------------------------------------------------ 한국 자료·사양
def load_firstfiled():
    """정정공시 이전 값 capw 39개 + 주 자료의 SJY 5개(원래 값). load_long 과 같은 처리(Rm = base size VW, bm 한 달 지연)."""
    ff = ROOT / "work/data/factors_39_capw_firstfiled.csv"
    d39, m39 = _korea_freq("daily", ff), _korea_freq("monthly", ff)
    d44, m44 = _korea_freq("daily", long_path("capw")), _korea_freq("monthly", long_path("capw"))
    db, mb = _korea_freq("daily", long_path("base")), _korea_freq("monthly", long_path("base"))
    s5 = list(SJY5)
    assert sorted(set(d39["ls"].columns) | set(s5)) == list(d44["ls"].columns) and not set(d39["ls"].columns) & set(s5)
    names = list(d44["ls"].columns)
    ls_d = pd.concat([d39["ls"], d44["ls"][s5]], axis=1)[names]
    ls_m = pd.concat([m39["ls"], m44["ls"][s5]], axis=1)[names]
    bm = pd.concat([m39["bm"], m44["bm"][s5]], axis=1)[names].shift(1)
    assert ls_d.index.equals(d44["ls"].index) and ls_m.index.equals(m44["ls"].index)
    assert not ls_d.isna().any().any() and not ls_m.isna().any().any()
    assert db["mkt"].index.equals(ls_d.index) and mb["mkt"].index.equals(ls_m.index)
    return Data(ls_d, db["mkt"], ls_m, mb["mkt"], bm, source="firstfiled:capw39+SJY5(capw):rm=base")


def korea_specs():
    """이름 → (사양, 자료 불러오기). 견고성 사양은 주 사양에서 한 가지만 바꾼다."""
    S = {"main": SPEC_MAIN, "nc10": SPEC_MAIN_NC10,
         "A_base5": SPEC_MAIN.with_(features="base5"),                     # 사양 A: 원래 특징, 자료 부호 그대로(v4 방향)
         "B_base5_flip18": SPEC_MAIN.with_(features="base5", flip=FLIP18),  # 사양 B: 원래 특징, 원본 csv 방향(18개 반전)
         "w_base": SPEC_BY_SCHEME["base"], "w_ex2": SPEC_BY_SCHEME["ex2"], "w_capshare": SPEC_BY_SCHEME["capshare"],
         "firstfiled": SPEC_MAIN}
    for c, (lam, hl) in SENS_LH.items():
        if (lam, hl) != (10.0, 63):
            S[f"lam{lam:g}_hl{hl}"] = SPEC_MAIN.with_(lam=lam, vs_halflife=hl)
    return S


def korea_data(name, spec):
    return load_firstfiled() if name == "firstfiled" else load_data(spec)


def dump_equal(out, ref_dir):
    """baseline 덤프와 비트 단위 비교 (DUMP_KEYS, W, W_raw, mkt_next, IS 전 항목, 월수익)."""
    D = np.load(ref_dir / "oos_dump.npz", allow_pickle=True)
    IS = np.load(ref_dir / "is_dump.npz", allow_pickle=True)
    R = pd.read_csv(ref_dir / "strategy_returns.csv", index_col=0, parse_dates=True, float_precision="round_trip")
    bad = []
    for k in (*DUMP_KEYS, "W", "W_raw", "mkt_next", "t", "t_next"):
        if not np.array_equal(np.asarray(out["dump"][k]), D[k], equal_nan=k not in ("t", "t_next")):
            bad.append(k)
    for k in IS.files:
        a, b = np.asarray(out["is_"][k]), IS[k]
        if not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            bad.append("is." + k)
    r = out["returns"]
    if not (list(r.columns) == list(R.columns) and np.array_equal(r.values, R.values, equal_nan=True)):
        bad.append("returns")
    return bad


def mode_korea(names=None):
    from p6_tables import korea_extra
    odir = OUT / "korea"
    odir.mkdir(parents=True, exist_ok=True)
    specs = korea_specs()
    names = names or list(specs)
    rows, chk = [], []
    f_long = odir / "korea_stats_long.csv"
    old = read_csv_checked(f_long) if f_long.exists() else None
    done = set() if old is None else set(old.run)
    if old is not None:
        rows = old.to_dict("records")
    pool = ProcessPoolExecutor()
    try:
        for name in names:
            if name in done:
                continue
            spec = specs[name]
            t0 = time.time()
            data = korea_data(name, spec)
            out = run(spec, data, outdir=odir / "runs" / name, pool=pool, verbose=False)
            if name in ("main", "nc10"):
                ref = BASE_V5 / ("capw_nc2" if name == "main" else "capw_nc10")
                bad = dump_equal(out, ref)
                chk.append(dict(run=name, baseline=str(ref.relative_to(ROOT)), bit_equal=not bad, differing=";".join(bad)))
                pd.DataFrame(chk).to_csv(odir / f"repro_check_{name}.csv", index=False)
                if bad:
                    raise SystemExit(f"{name}: baseline_v5 와 다름 {bad} — 멈춤")
            st = compute_stats(out, periods=PER_K, joint_T=True)
            st.update(korea_extra(out, PER_K))
            st["source"], st["n_fallback"], st["seconds"] = data.source, out["n_fallback"], round(time.time() - t0, 1)
            rows += [dict(run=name, stat=k, value=v) for k, v in st.items()]
            save_csv(pd.DataFrame(rows), f_long, float_format="%.17g")
            print(f"korea {name}: {time.time() - t0:.0f}s  joint full = "
                  f"{st['full.joint.bT_diff']:.4f}, {st['full.joint.bT_R']:.4f}, {st['full.joint.dR5']:.4f}, {st['full.joint.SR_T_D5']:.4f}",
                  flush=True)
    finally:
        pool.shutdown()


def korea_values():
    L = pd.read_csv(OUT / "korea/korea_stats_long.csv", float_precision="round_trip")
    L = L[~L.stat.isin(["source"])]
    return L.pivot(index="stat", columns="run", values="value").apply(pd.to_numeric, errors="coerce")


# ------------------------------------------------------------------ 점검
def mode_check():
    K = korea_values()["main"]
    rows = []
    for k, tgt in TARGET.items():
        v = float(K[f"full.{k}"])
        rows.append(dict(stat=f"full.{k}", korea_now=v, record=tgt, rounded=round(v, 3), equal_3dp=round(v, 3) == tgt))
    a, b = load_base(SPEC_MAIN), korea_base(SPEC_MAIN, save=False)
    for k in ("C", "lam0", "Q0", "hNV", "zK", "rmK", "days", "months", "factors"):
        rows.append(dict(stat=f"base.{k}", korea_now="", record="cache", rounded="", equal_3dp=bool(np.array_equal(a[k], b[k]))))
    df = pd.DataFrame(rows)
    (OUT / "calib").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "calib/target_check.csv", index=False)
    print(df.to_string(index=False))
    if not df.equal_3dp.all():
        raise SystemExit("보정 목표값 또는 생성기 기준이 기록과 다름 — 멈춤")


# ------------------------------------------------------------------ 보정
def calib_rep(args):
    from pipeline.simulate import fast_static_rep_p3
    g, c, rep, sr, e0 = args
    seed = 80_000_000 + 1_000_000 * GEN_ID[g] + 10_000 * c + rep
    r = fast_static_rep_p3(("sc1", seed, g, sr, e0, SPEC_MAIN))
    r.pop("slopediff")
    return dict(cell=c, rep=rep, **r)


def mode_calib(workers):
    odir = OUT / "calib"; odir.mkdir(parents=True, exist_ok=True)
    f = odir / "stats.csv"
    tasks = [(g, 3 * i + j, rep, sr, e0) for g in GEN_ID for i, sr in enumerate(SR_GRID) for j, e0 in enumerate(ETA_GRID)
             for rep in range(200)]
    old = read_csv_checked(f) if f.exists() else None
    rows = [] if old is None else old.to_dict("records")
    done = set() if old is None else set(zip(old.gen, old.cell, old.rep))
    todo = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    print(f"calib: {len(tasks)} tasks, {len(todo)} to run", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(calib_rep, todo, chunksize=8)):
            rows.append(r)
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                save_csv(pd.DataFrame(rows), f, float_format="%.17g")
                print(f"  {i + 1}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    calib_select()


def calib_select():
    S = pd.read_csv(OUT / "calib/stats.csv")
    K = korea_values()["main"]
    rows = []
    for (g, c, sr, e0), d in S.groupby(["gen", "cell", "sr_static", "eta0"]):
        r = dict(gen=g, cell=c, sr=sr, eta0=e0, n=len(d))
        dist = 0.0
        for p in PER_S:
            for k in TARGET:
                m, s = d[f"{p}.{k}"].mean(), d[f"{p}.{k}"].std(ddof=1)
                kv = float(K[f"{p}.{k}"])
                r[f"{p}.{k}.korea"], r[f"{p}.{k}.mean"], r[f"{p}.{k}.sd"], r[f"{p}.{k}.z"] = kv, m, s, (m - kv) / s
                if p == "full":
                    dist += ((m - kv) / s) ** 2
        r["distance_full"] = dist
        rows.append(r)
    G = pd.DataFrame(rows).sort_values(["gen", "distance_full", "sr"])
    G.to_csv(OUT / "calib/grid.csv", index=False)
    sel = {}
    for g, d in G.groupby("gen"):
        dmin = d.distance_full.min()
        best = d[d.distance_full == dmin].sort_values("sr").iloc[0]            # 동점이면 작은 SR
        sel[g] = dict(sr=float(best.sr), eta0=float(best.eta0), cell=int(best.cell), distance_full=float(best.distance_full),
                      n_ties=int((d.distance_full == dmin).sum()), sens_sr1=dict(sr=1.0, eta0=float(best.eta0)),
                      edge=[x for x, v, lo, hi in (("SR", best.sr, 1.0, 3.0), ("eta0", best.eta0, 0.0, 1.0)) if v in (lo, hi)])
    json.dump(sel, open(OUT / "calib/selection.json", "w"), indent=1)
    print(G[["gen", "sr", "eta0", "distance_full", "full.eta.S.z", "full.eta.y.z", "full.Rshare5.S.z"]].round(3).to_string(index=False))
    print(json.dumps(sel, indent=1))
    return G, sel


# ------------------------------------------------------------------ 전체 모드 반복 (기준 분포, 민감도)
_W = {}


def full_rep(args):
    """args: dict(kind, gen, scn, cell, rep, seed, sr, eta0, lam, hl). 반복 하나를 이 프로세스에서 직렬로."""
    t0 = time.time()
    if "base" not in _W:
        _W["base"] = load_base(SPEC_MAIN)
    spec = SPEC_MAIN.with_(lam=args["lam"], vs_halflife=args["hl"])
    data, truth = simulate_p3(args["scn"], args["seed"], _W["base"], args["gen"], args["sr"], args["eta0"])
    t1 = time.time()
    out = run(spec, data, pool=SerialPool(), save=False, verbose=False)
    st = compute_stats(out, truth, periods=PER_S, joint_T=True)
    return {**args, "sr_static_true": truth["sr_static"], "sr_timing_true": truth["sr_timing"], "dur": truth["dur"],
            "n_fallback": out["n_fallback"], "sec_generate": t1 - t0, "sec_total": time.time() - t0, "pid": os.getpid(), **st}


def dist_tasks(sel):
    """[P6b] 순서: NV·BB-dm × Sc1·Sc2 8칸(1,800회) → NV·BB-dm Sc3 → BB·N Sc1. 시드는 칸·rep 로 정해져 순서와 무관."""
    def one(g, s, rep):
        return dict(kind="dist", gen=g, scn=SCN[s], cell=s, rep=rep, seed=90_000_000 + 1_000_000 * GEN_ID[g] + 10_000 * s + rep,
                    sr=sel[g]["sr"], eta0=sel[g]["eta0"], lam=10.0, hl=63)
    T = [one(g, s, rep) for g in ("NV", "BBdm") for s in range(9) for rep in range(100)]
    T += [one(g, 9, rep) for g in ("NV", "BBdm") for rep in range(100)]
    T += [one(g, 0, rep) for g in ("BB", "N") for rep in range(100)]
    return T


def parse_scen(s):
    """"0-8" → {0..8}, "0,3,5" → {0,3,5}, None → None (전부)."""
    if s is None:
        return None
    out = set()
    for part in s.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


def filter_tasks(tasks, gens=None, scens=None, reps=None):
    """[P6c] reps: rep 번호 고르기 ("8-99" 꼴, parse_scen 과 같은 문법). 고른 칸 모두에 같이 적용된다."""
    return [t for t in tasks if (not gens or t["gen"] in gens) and (scens is None or t["cell"] in scens)
            and (reps is None or t["rep"] in reps)]


# [P6c] 부속 결정 A2: 판정 칸(NV·BB-dm × Sc1·Sc2 8칸, 시나리오 번호 0~8)은 verify_machine.py 를 통과한 컴퓨터만 돈다.
#       통과하지 못한(또는 재현 확인 기록이 없는) 컴퓨터는 보조 칸(Sc3, BB·N Sc1, 민감도)만 돌 수 있고, 결과 행의 verify 열에 그 사실이 남는다.
JUDGE_GENS, JUDGE_CELLS = ("NV", "BBdm"), range(9)


def is_judge(t):
    return t["kind"] == "dist" and t["gen"] in JUDGE_GENS and t["cell"] in JUDGE_CELLS


def machine_verdict(machine):
    """results/verify_machine 에서 이 컴퓨터 이름의 가장 최근 재현 확인 기록을 찾는다. 지금과 같은 스레드 설정(--threads-ref,
    --threads1, --cbwr)으로 한 기록만 센다. [P6d] 다시 판정한 기록(--rejudge)도 센다. 가장 최근 = judged_at(없으면 started).
    돌려주는 값: "통과(비트):<파일>", "통과(허용오차):<파일>", "불통과:<파일>", "없음". 6b·6c 기록의 "통과"는 비트 통과다."""
    from verify_grade import verdict_label
    d = ROOT / "work/results/verify_machine"
    now = dict(threads_ref=os.environ.get("P6_THREADS_REF") == "1", threads1=os.environ.get("P6_PIN1") == "1",
               cbwr=os.environ.get("MKL_CBWR", ""))
    best = None
    for f in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            r = json.load(open(f, encoding="utf-8"))
        except Exception:                                              # noqa: BLE001
            continue
        if "verdict" not in r or r.get("machine") != machine:
            continue
        if any(bool(r.get(k)) != bool(v) if k != "cbwr" else (r.get(k) or "") != v for k, v in now.items()):
            continue
        when = str(r.get("judged_at") or r.get("started", ""))
        if best is None or when > best[2]:
            best = (r, f.name, when)
    return "없음" if best is None else f"{verdict_label(best[0]['verdict'])}:{best[1]}"


# [P6d] 부속 결정 A3: 허용 오차 통과 컴퓨터는 판정 칸을 시작할 때 기준 컴퓨터가 이미 계산한 회차 8개를 먼저 다시 계산한다(겹침 대조).
OVERLAP_NV = dict(gen="NV", cell=1, reps=range(8))         # 그 컴퓨터가 NV 판정 칸을 맡을 때: NV Sc2 칸 1 rep 0~7
OVERLAP_OTHER = dict(gen="NV", cell=0, reps=range(36, 44))  # 맡지 않을 때: NV Sc1 rep 36~43


def add_overlap(tasks, all_tasks, settings):
    """허용 오차 통과면 겹침 대조 회차를 맨 앞에 두고 overlap_check=True 로 표시한다. 아니면 그대로."""
    if not settings["verify"].startswith("통과(허용오차)") or not any(is_judge(t) for t in tasks):
        return tasks
    o = OVERLAP_NV if any(is_judge(t) and t["gen"] == "NV" for t in tasks) else OVERLAP_OTHER
    keys = {(o["gen"], o["cell"], r) for r in o["reps"]}
    ov = [dict(t, overlap_check=True) for t in all_tasks if (t["gen"], t["cell"], t["rep"]) in keys]
    rest = [dict(t, overlap_check=False) for t in tasks if (t["gen"], t["cell"], t["rep"]) not in keys]
    print(f"[A3] 허용 오차 통과 컴퓨터: 겹침 대조 {o['gen']} 칸 {o['cell']} rep {min(o['reps'])}~{max(o['reps'])} (8회)를 먼저 계산한다.", flush=True)
    return ov + rest


def guard_judge(tasks, settings):
    """판정 칸이 들어 있는데 이 컴퓨터가 재현 확인을 통과하지 않았으면 실행하지 않는다."""
    if any(is_judge(t) for t in tasks) and not settings["verify"].startswith("통과"):   # 통과(비트)·통과(허용오차)
        raise SystemExit(f"판정 칸(NV·BB-dm × Sc1·Sc2)은 재현 확인을 통과한 컴퓨터만 돈다(부속 결정 A2). "
                         f"이 컴퓨터({settings['machine']})의 재현 확인: {settings['verify']}. "
                         f"같은 --machine 이름과 같은 스레드 옵션으로 code\\verify_machine.py 를 먼저 돌린다. 보조 칸만 돌릴 수는 있다.")


def run_settings(machine, workers):
    """결과 행에 적을 실행 설정. threads 는 이 프로세스의 실제 MKL 스레드 수 (작업자도 같은 환경변수를 물려받는다)."""
    from threadpoolctl import threadpool_info
    mkl = [x["num_threads"] for x in threadpool_info() if x.get("internal_api") == "mkl"]
    machine = machine or platform.node()
    return dict(machine=machine, n_conc=workers,
                threads=("1(pinned)" if os.environ.get("P6_PIN1") == "1" else
                         f"ref_mkl6(mkl={mkl[0] if mkl else '?'})" if os.environ.get("P6_THREADS_REF") == "1" else
                         f"mkl_only(mkl={mkl[0] if mkl else '?'})" if os.environ.get("P6_MKL_ONLY") == "1" else
                         f"default(mkl={mkl[0] if mkl else '?'})"),
                cbwr=os.environ.get("MKL_CBWR", ""),
                verify=machine_verdict(machine))                     # [P6c] A2: 재현 확인 판정 (통과/불통과/없음)


def sens_tasks(sel):
    T = []
    for g in ("NV", "BBdm"):
        for rep in range(100):
            T.append(dict(kind="sens", gen=g, scn="sc1", cell=0, rep=rep, seed=95_000_000 + 1_000_000 * GEN_ID[g] + rep,
                          sr=1.0, eta0=sel[g]["eta0"], lam=10.0, hl=63))
    for c, (lam, hl) in SENS_LH.items():
        for rep in range(50):
            T.append(dict(kind="sens", gen="NV", scn="sc1", cell=c, rep=rep, seed=95_000_000 + 1_000_000 * GEN_ID["NV"] + 10_000 * c + rep,
                          sr=sel["NV"]["sr"], eta0=sel["NV"]["eta0"], lam=lam, hl=hl))
    return T


def cell_file(t):
    return OUT / t["kind"] / f"stats_{t['gen']}_c{t['cell']}_{t['scn']}.csv"


def run_tasks(tasks, workers, settings=None, limit=None):
    """settings: run_settings() (결과 행에 붙음). limit: 남은 회차 중 앞에서 몇 개만 (bench 용). 돌린 회차 수와 걸린 초를 돌려준다."""
    settings = settings or run_settings(None, workers)
    tasks = [dict(t, **settings) for t in tasks]
    files = {}
    for t in tasks:
        files.setdefault(cell_file(t), []).append(t)
    rows, todo = {}, []
    for f, ts in files.items():
        f.parent.mkdir(parents=True, exist_ok=True)
        old = read_csv_checked(f) if f.exists() else None
        rows[f] = [] if old is None else old.to_dict("records")
        done = set() if old is None else set(old.rep.astype(int))
        todo += [t for t in ts if t["rep"] not in done]
    order = {(t["gen"], t["cell"], t["rep"]): i for i, t in enumerate(tasks)}
    todo.sort(key=lambda t: order[(t["gen"], t["cell"], t["rep"])])
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(tasks)} tasks, {len(todo)} to run, {workers} workers, {settings}", flush=True)
    t0, n = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(full_rep, t): t for t in todo}
        for fu in as_completed(futs):
            r = fu.result()
            f = cell_file(r)
            rows[f].append(r)
            save_csv(pd.DataFrame(sorted(rows[f], key=lambda x: x["rep"])), f, float_format="%.17g")
            n += 1
            if n % 24 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} done, {el / 3600:.2f} h elapsed, ETA {el / n * (len(todo) - n) / 3600:.2f} h", flush=True)
    return n, time.time() - t0


def mode_bench(concs, machine):
    """[P6b] 동시 회차 수마다 남은 기준 분포 회차(기본 순서의 앞에서부터)를 그 수만큼 한 번 돌린다. 결과는 정식 회차로 저장."""
    sel = json.load(open(OUT / "calib/selection.json"))
    rows = []
    f = ROOT / "work/results/p6b/bench.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    for c in concs:
        st = run_settings(machine, c)
        guard_judge(dist_tasks(sel), st)
        n, sec = run_tasks(dist_tasks(sel), c, st, limit=c)
        rows.append(dict(**st, reps=n, wall_sec=round(sec, 1), sec_per_rep=round(sec / max(n, 1), 1),
                         reps_per_hour=round(3600 * n / sec, 1), cpu=platform.processor(), logical_cpus=os.cpu_count()))
        old = pd.read_csv(f) if f.exists() else None
        save_csv(pd.concat([old, pd.DataFrame(rows[-1:])]) if old is not None else pd.DataFrame(rows[-1:]), f)
        print(rows[-1], flush=True)


def mode_time1():
    sel = json.load(open(OUT / "calib/selection.json"))
    t = dist_tasks(sel)[0]
    t = dict(t, kind="time1")
    with ProcessPoolExecutor(max_workers=1) as pool:
        r = pool.submit(full_rep, t).result()
    (OUT / "time1").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r]).to_csv(OUT / "time1/time1.csv", index=False)
    n_dist, n_sens = len(dist_tasks(sel)), len(sens_tasks(sel))
    print(f"1 rep (one worker, serial): {r['sec_total']:.1f}s; dist {n_dist} reps, sens {n_sens} reps")


def mode_verify():
    """시뮬레이션 실행 방식(작업자 하나 직렬, 스레드 1)이 baseline_v5 capw_nc2 를 비트 단위로 재현하는지."""
    with ProcessPoolExecutor(max_workers=1) as pool:
        bad = pool.submit(_verify_worker).result()
    (OUT / "verify").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([dict(mode="serial worker, threads 1", baseline="baseline_v5/capw_nc2", bit_equal=not bad, differing=";".join(bad))]
                 ).to_csv(OUT / "verify/serial_repro.csv", index=False)
    print("serial-worker reproduction of baseline_v5 capw_nc2:", "bit-equal" if not bad else bad)
    if bad:
        raise SystemExit("직렬 실행이 기준과 다름 — 멈춤")


def mode_verify12(workers):
    """작업자 workers 개가 동시에 baseline_v5 capw_nc2 를 직렬로 재현 (부하 아래에서도 비트 단위로 같은지, 처리량)."""
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        res = list(pool.map(_verify_worker_timed, range(workers)))
    wall = time.time() - t0
    df = pd.DataFrame([dict(job=i, bit_equal=not b, differing=";".join(b), sec=s) for i, (b, s) in enumerate(res)])
    df["wall_all"] = wall
    (OUT / "verify").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "verify/concurrent_repro.csv", index=False)
    print(df.to_string(index=False))
    print(f"{workers} concurrent reps: wall {wall:.0f}s -> {wall / workers:.1f}s per rep")
    if not df.bit_equal.all():
        raise SystemExit("동시 실행에서 기준과 다름 — 멈춤")


def _verify_worker_timed(i):
    t0 = time.time()
    return _verify_worker(), time.time() - t0


def _verify_worker():
    out = run(SPEC_MAIN, load_data(SPEC_MAIN), pool=SerialPool(), save=False, verbose=False)
    return dump_equal(out, BASE_V5 / "capw_nc2")


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["korea", "check", "calib", "select", "verify", "verify12", "time1", "dist", "sens", "bench"])
    ap.add_argument("--names", nargs="*")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--gen", nargs="*", choices=list(GEN_ID), help="dist/sens: 생성기 고르기 (기본 전부)")
    ap.add_argument("--scen", help='dist/sens: 시나리오 번호 s 고르기. 예 "0-8", "9", "0,3"')
    ap.add_argument("--reps", help='dist/sens: rep 번호 고르기 (고른 칸 모두에 적용). 예 "8-99"')
    ap.add_argument("--machine", help="결과 행에 적을 컴퓨터 이름 (기본: 컴퓨터 이름)")
    ap.add_argument("--threads1", action="store_true", help="작업자 스레드 1 (MKL·OMP·NUMBA). 6b 검증에서 불통과 — 쓰지 않는다")
    ap.add_argument("--threads-ref", action="store_true", help="기준 컴퓨터 MKL 스레드 수 6 고정. 팀 실행 기본")
    ap.add_argument("--mkl6", action="store_true", help="(비교용, --threads-ref 와 같은 환경) MKL 스레드 6만 고정")
    ap.add_argument("--cbwr", help="MKL_CBWR 값 (예 AVX2). 검증을 통과한 경우에만")
    ap.add_argument("--conc", nargs="*", type=int, default=[4, 6, 8, 12], help="bench: 동시 회차 수")
    a = ap.parse_args()
    if a.mode in ("dist", "sens", "bench"):
        from verify_inputs import check_inputs
        if not check_inputs(verbose=False):
            raise SystemExit("입력 자료 해시가 기록과 다르다 — 실행하지 않음 (python code\\verify_inputs.py 로 확인)")
    if a.mode == "korea":
        mode_korea(a.names)
    elif a.mode == "check":
        mode_check()
    elif a.mode == "calib":
        mode_calib(a.workers)
    elif a.mode == "select":
        calib_select()
    elif a.mode == "verify":
        mode_verify()
    elif a.mode == "verify12":
        mode_verify12(a.workers)
    elif a.mode == "time1":
        mode_time1()
    elif a.mode == "dist":
        T = filter_tasks(dist_tasks(json.load(open(OUT / "calib/selection.json"))), a.gen, parse_scen(a.scen), parse_scen(a.reps))
        st = run_settings(a.machine, a.workers)
        guard_judge(T, st)
        T = add_overlap(T, dist_tasks(json.load(open(OUT / "calib/selection.json"))), st)   # [P6d] A3 겹침 대조
        run_tasks(T, a.workers, st)
    elif a.mode == "sens":
        T = filter_tasks(sens_tasks(json.load(open(OUT / "calib/selection.json"))), a.gen, parse_scen(a.scen), parse_scen(a.reps))
        run_tasks(T, a.workers, run_settings(a.machine, a.workers))
    elif a.mode == "bench":
        mode_bench(a.conc, a.machine)
