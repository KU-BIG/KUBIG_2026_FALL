r"""[P8] 미국 확증 실행 (프로토콜 v1 9절·10절, 부속 결정 A1~A4). p6_run.py 와 같은 구조(분할, 이어 돌리기, 실행 정보 열,
재현 등급 확인, 겹침 대조). 파이프라인(work/pipeline)은 고정본 그대로 불러 쓴다.
[P7] 7단계에서 만들었다. 7단계에서 실행한 것은 inputs(자료 해시 확인)와 synth_time(가상 자료 시간 측정)뿐이다.
[P8a] 부속 결정 A5(미국 실행 방법)에 맞췄다: 시드 (가) 한국과 같은 식, 보정 목표는 results/p8/us/targets.json(저장소에 커밋)에서 읽음,
      보정 화면에는 선택점과 gap_to_second 만, 합치기의 결합 통계 1e-10 기준을 us.joint.* 에 적용, synth_mem(가상 자료 메모리 측정) 추가.

모드
  inputs     : 미국 HKS 파일 153개의 해시(prereg/share_manifest_v1.txt) + 고정 코드·입력 전체(verify_inputs.check_inputs).
               파일 바이트의 해시만 계산한다. 미국 수익률을 읽지 않는다.
  synth_time : 가상 자료로 빠른 모드 1회 시간 측정. 미국 크기(N 50, 11,162거래일, 1973-11~2018-01 평일 달력에서 고름)이고,
               한국 C 를 단위행렬 블록으로 50까지 늘리고 한국 NV 변동성 경로를 반복해 붙인다(10절 T 측정과 같은 방식).
               미국 파일을 읽지 않는다. 같은 조건의 한국 빠른 모드도 같이 재서 비율을 낸다.
  synth_mem  : 가상 자료(synth_time 과 같은 미국 크기)와 한국 자료로 전체 파이프라인 1회·빠른 모드 1회를 각각 새 프로세스에서 돌려
               최대 메모리(Windows PeakWorkingSetSize, PeakPagefileUsage)를 잰다. 미국 파일을 읽지 않는다.
  ---- 아래는 미국 수익률을 쓴다: --go-us 가 있어야 돈다 (확증 실행 단계에서만) ----
  us     : 미국 점추정치 (config.SPEC_US: 주 사양 + 10년 이동창 + numba, 평가 1976-11~2018-01, 기간 "us").
           compute_stats(periods=("us",), joint_T=True) + korea_extra → results/p8/us/us_stats_long.csv (판정 전에는 열지 않는다).
           보정 목표 세 값만 화면에 내고 results/p8/us/targets.json 에 쓴다(A5: 저장소에 올리는 미국 결과 둘 중 하나).
  check  : 미국 생성기 기준(load_base(SPEC_US) = 미국 자료 전체 기간 z 의 C, NV 의 h, BB·BB-dm 재표집 원천) 캐시와
           새로 만든 기준이 같은지.
  calib  : 4.2 보정, 빠른 모드. SR {1,2,3} × η₀ {0,0.5,1} × {NV, BB-dm, BB, N} × 200회. 목표 = targets.json 의
           us.eta.S, us.eta.y, us.Rshare5.S. 선택: 세 통계 z 제곱합 최소, 동점이면 작은 SR (한국과 같은 규칙).
           화면에는 생성기별 선택점(SR, η₀)과 gap_to_second 만 낸다. selection.json 에 선택점과 격자별 거리 요약.
  select : 선택점만 다시.
  time1  : 기준 분포 1회 시간 (작업자 하나, 직렬).
  dist   : 판정 칸 NV·BB-dm × Sc1·Sc2 8칸 × R = 69 (1,242회) → 보조 BB·N × Sc1 × 69 (138회, A4). Sc3 는 쓰지 않는다(9절).
           --gen/--scen/--reps 로 나눠 돈다. 판정 칸은 재현 확인 통과 컴퓨터만(A2·A3). 허용 오차 컴퓨터는 겹침 대조를 먼저.
  merge  : 받은 결과 폴더를 합친다 (p6_merge.merge 를 미국 경로·과제로 그대로 씀). --write 면 results/p8/dist 에 씀.
  judge  : Q-A, Q-B, Q-C (7절 규칙, 미국은 기간 하나 "us"), 단일 백분위, BB·N 보조, 동점 근접 점검(A3).
           [P8c] judge --qb-only 받은폴더…: A7 Q-B 선계산. NV 칸 0·BB-dm 칸 0 이 각각 69회면 Q-B 만(합치기는 merge 와 같고 쓰지 않음).
           하나라도 모자라면 칸별 회차 수만 낸다. 기록 results/p8/judge_qb/<시각>/.
  pack   : 결과 묶기 (미국 수익률을 읽지 않음). results/p8/{dist, calib, time1, logs} 와 results/verify_machine/<machine>_* 를
           ../results_us_<machine>_<yyyyMMdd>.zip 으로 (zip 안 경로 구분자 '/'), SHA-256 출력. PowerShell Compress-Archive 대신.

미국 시드 (A5, 한국과 같은 식): 보정 80,000,000 + 1,000,000·g + 10,000·c + rep (rep 0~199),
  기준 분포 90,000,000 + 1,000,000·g + 10,000·s + rep (rep 0~68). g: NV 1, BB-dm 2, BB 3, N 4. c: 보정 격자 칸, s: 시나리오 0~8.
겹침 대조 (A5): 기준 컴퓨터(REF-5600H)가 NV Sc1 rep 0~7 을 먼저 계산하고(판정 칸의 그 회차가 된다), 허용 오차 컴퓨터(DESKTOP)는
  판정 칸 전에 같은 8회를 다시 계산한다(overlap_check=True). JHP 는 미국 계산에 쓰지 않는다.
출력: work/results/p8/{inputs, synth_time, us, calib, dist, judge, merge}/
"""
import os
import sys

if "--threads-ref" in sys.argv:                 # p6_run.py 와 같은 환경변수 (numpy 를 불러오기 전에)
    os.environ["MKL_NUM_THREADS"] = "6"
    os.environ["P6_THREADS_REF"] = "1"
if "--cbwr" in sys.argv:
    os.environ["MKL_CBWR"] = sys.argv[sys.argv.index("--cbwr") + 1]

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
sys.path.insert(0, str(ROOT / "work/code"))
from pipeline.config import PERIODS, SPEC_MAIN, SPEC_US  # noqa: E402

OUT = ROOT / "work/results/p8"
SHARE = ROOT / "work/prereg/share_manifest_v1.txt"
GEN_ID = {"NV": 1, "BBdm": 2, "BB": 3, "N": 4}
SR_GRID, ETA_GRID = (1.0, 2.0, 3.0), (0.0, 0.5, 1.0)
SCN = ["sc1", "c_t0.5_d105", "c_t1_d105", "c_t2_d105", "c_t4_d105", "c_t0.5_d252", "c_t1_d252", "c_t2_d252", "c_t4_d252"]
PER_US = ("us",)
R_US = 69                                       # 10절: R = min(100, ⌊72시간 / (18 × 207.7초)⌋) = 69
N_CALIB = 200
SEED_RULE_RECORDED = True                       # [P8a] 부속 결정 A5 에 미국 시드 규칙(한국과 같은 식)을 기록했다
SEED_BASE = {"calib": 80_000_000, "dist": 90_000_000}
TARGETS = OUT / "us/targets.json"               # A5: 노트북 점추정치의 보정 목표 세 값 (저장소에 커밋)
TARGET_KEYS = ("us.eta.S", "us.eta.y", "us.Rshare5.S")
OVERLAP_US = dict(gen="NV", cell=0, reps=range(8))
JUDGE_GENS, JUDGE_CELLS = ("NV", "BBdm"), range(9)
US_READS = ("us", "check", "calib", "select", "time1", "dist", "judge")
KST = "Asia/Seoul"


def now_kst():
    from datetime import datetime
    from zoneinfo import ZoneInfo
    return datetime.now(ZoneInfo(KST)).strftime("%Y-%m-%d %H:%M:%S KST")


def need_seed_rule():
    if not SEED_RULE_RECORDED:
        raise SystemExit("미국 시드 규칙이 protocol_record.md 에 아직 기록되지 않았다 — 기록한 뒤 SEED_RULE_RECORDED = True 로 바꾼다")


# ------------------------------------------------------------------ inputs (미국 수익률을 읽지 않음)
def us_manifest():
    """share_manifest_v1.txt 에서 미국 HKS 파일 (상대 경로, SHA-256)."""
    out = []
    for line in SHARE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})  (work/data/us/hks/.+)$", line.strip())
        if m:
            out.append((m.group(2), m.group(1)))
    return out


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def check_us_files(verbose=True):
    rows = []
    for rel, h in us_manifest():
        p = ROOT / rel
        st = "없음" if not p.exists() else ("같음" if sha256(p) == h else "다름")
        rows.append(dict(file=rel, expected=h, status=st))
    df = pd.DataFrame(rows)
    listed = set(df.file)
    extra = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "work/data/us/hks").rglob("*.csv")
                   if p.relative_to(ROOT).as_posix() not in listed)
    # 로더(pipeline.data.hks_raw)가 읽는 파일이 모두 해시 목록에 있는지 (팩터 이름은 대응표 hks_anomaly_map.csv 에서. 수익률 파일은 열지 않음)
    from pipeline.data import hks_names
    need = {"work/data/us/hks/hks_anomaly_map.csv"}
    for f in hks_names():
        need |= {f"work/data/us/hks/daily/ret10_{f}.csv", f"work/data/us/hks/monthly/ret10_{f}.csv", f"work/data/us/hks/daily/n10_{f}.csv"}
    need |= {f"work/data/us/hks/{fr}/{k}_size.csv" for fr in ("daily", "monthly") for k in ("ret10", "totalme10")}
    unlisted_need = sorted(need - listed)
    ok = len(df) > 0 and bool((df.status == "같음").all()) and not unlisted_need
    if verbose:
        print(f"미국 HKS 파일 {len(df)}개: 같음 {int((df.status == '같음').sum())}, 다름 {int((df.status == '다름').sum())}, "
              f"없음 {int((df.status == '없음').sum())}; 로더가 읽는 파일 {len(need)}개 중 목록에 없는 파일 {len(unlisted_need)}개; "
              f"로더가 읽지 않는 csv {len(extra)}개(해시 확인 대상 아님) → {'통과' if ok else '불통과'}")
    return ok, df.assign(loader_reads=df.file.isin(need)), extra


def mode_inputs():
    from verify_inputs import check_inputs
    od = OUT / "inputs"; od.mkdir(parents=True, exist_ok=True)
    ok_us, df, extra = check_us_files()
    df.to_csv(od / "us_files_hash_check.csv", index=False)
    ok_all = check_inputs(verbose=False)
    print(f"고정 코드·입력 전체(verify_inputs): {'통과' if ok_all else '불통과'}")
    pd.DataFrame([dict(checked_at=time.strftime("%Y-%m-%d %H:%M:%S"), us_files=len(df), us_ok=ok_us, us_extra_csv=len(extra),
                       verify_inputs_ok=ok_all, manifest_sha256=sha256(SHARE))]).to_csv(od / "inputs_check.csv", index=False)
    return ok_us and ok_all


# ------------------------------------------------------------------ 빠른 모드 1회 (기간 "us")
_BASE = {}


def fast_rep_us(args):
    """pipeline.simulate.fast_static_rep_p3 와 같은 계산을 기간 "us" 로 (그 함수는 한국 기간 full·pre2026 으로 나눈다).
    args = (scn, seed, gen, sr, eta0, base_key). base_key: "us" (미국 생성기 기준) | "synth_us" | "korea"."""
    from pipeline.diagnostics import period_masks
    from pipeline.estimators import eta_diff, eta_fe, month_slopes
    from pipeline.portfolio import pc_coords, risk_share_R
    from pipeline.run import run_static
    from pipeline.simulate import FAST_LAGS, odd_even_hooks, simulate_p3
    scn, seed, gen, sr, eta0, key = args
    base, spec, periods = get_base(key)
    data, truth = simulate_p3(scn, seed, base, gen, sr, eta0)
    t0 = time.time()
    D = run_static(spec, data, hooks=odd_even_hooks())
    ll = np.log(D["lam_e"])
    eS, ey = pc_coords(D["Q"], D["mu"]), pc_coords(D["Q"], D["y"])
    lo, le = np.log(pc_coords(D["Q"], D["mu_odd"]) ** 2), np.log(pc_coords(D["Q"], D["mu_even"]) ** 2)
    res = dict(seed=seed, gen=gen, scn=scn, sr_static=sr, eta0=eta0, sr_static_true=truth["sr_static"], base=key)
    for p, mk in period_masks(D["t_next"], periods).items():
        res[f"{p}.eta.S"] = eta_fe(ll[mk], np.log(eS[mk] ** 2), 0)[0]
        res[f"{p}.eta.y"] = eta_fe(ll[mk], np.log(ey[mk] ** 2), 0)[0]
        res[f"{p}.Rshare5.S"] = float(risk_share_R(eS[mk], D["lam_e"][mk], 5).mean())
        for L in FAST_LAGS:
            b, t = eta_diff(ll[mk], lo[mk], le[mk], L)
            res[f"{p}.etaP"] = b; res[f"{p}.etaP.t{L}"] = t
    res["slopediff"] = float(np.nanmean(month_slopes(ll, lo) - month_slopes(ll, le)))
    res["n_rebalance"], res["sec_static"] = len(D["t"]), time.time() - t0
    return res


def get_base(key):
    """(생성기 기준, 사양, 기간). "us" 는 미국 수익률을 읽는다(확증 실행에서만)."""
    if key not in _BASE:
        from pipeline.simulate import load_base
        if key == "us":
            _BASE[key] = (load_base(SPEC_US), SPEC_US, PER_US)
        elif key == "korea":
            _BASE[key] = (load_base(SPEC_MAIN), SPEC_MAIN, ("full", "pre2026"))
        elif key == "synth_us":
            _BASE[key] = (synth_us_base(), SPEC_US, PER_US)
    return _BASE[key]


def synth_us_base(N=50, T=11162):
    """시간 측정 전용 가상 기준 (미국 파일을 읽지 않음). 달력: 1973-11-01~2018-01-31 평일에서 T 일을 고르게 고른다.
    C: 한국 C(44)를 단위행렬 블록으로 N 까지 늘림. h: 한국 NV 경로를 반복. 10절 T 측정(p5_part3_timing_nv.py)과 같은 방식."""
    from pipeline.portfolio import pca
    from pipeline.simulate import load_base
    bd = pd.bdate_range("1973-11-01", "2018-01-31")
    days = bd[np.unique(np.linspace(0, len(bd) - 1, T).round().astype(int))]
    assert len(days) == T
    months = days.to_period("M").unique().to_timestamp()
    bk = load_base(SPEC_MAIN)
    C = np.eye(N); C[:44, :44] = bk["C"]
    lam0, Q0 = pca(C)
    rng = np.random.default_rng(1)
    zK = rng.standard_normal((T, N))
    return dict(C=C, lam0=lam0, Q0=Q0, factors=np.array([f"f{i:02d}" for i in range(N)]),
                days=np.array(days, dtype="datetime64[ns]"), months=np.array(months, dtype="datetime64[ns]"),
                hNV=np.resize(bk["hNV"], T), zK=zK - zK.mean(0), rmK=rng.standard_normal(T) * 0.01)


def mode_synth_time(workers, n_each):
    """가상 자료(미국 크기)와 한국 자료로 빠른 모드를 n_each 회씩 같은 조건(작업자 workers 개 동시)에서 재서 비율을 낸다.
    시드 59,500,000 + rep (시간 측정 전용, 프로토콜 실행에 쓰지 않음)."""
    od = OUT / "synth_time"; od.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in ("korea", "synth_us"):
        tasks = [("sc1", 59_500_000 + r, "NV", 3.0, 1.0, key) for r in range(n_each)]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            res = list(pool.map(fast_rep_us, tasks))
        wall = time.time() - t0
        for r in res:
            rows.append(dict(key=key, seed=r["seed"], n_rebalance=r["n_rebalance"], sec_static=r["sec_static"]))
        rows.append(dict(key=key, seed=-1, n_rebalance=res[0]["n_rebalance"], sec_static=np.nan, wall=wall, workers=workers,
                         n=n_each, eff_sec_per_rep=wall / n_each))
        print(f"{key}: {n_each} fast reps, {workers} workers, wall {wall:.1f}s -> {wall / n_each:.2f}s per rep "
              f"(rebalances {res[0]['n_rebalance']}, median static {np.median([r['sec_static'] for r in res]):.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(od / "synth_fast_timing.csv", index=False)
    s = df[df.seed == -1].set_index("key")
    ratio = float(s.loc["synth_us", "eff_sec_per_rep"] / s.loc["korea", "eff_sec_per_rep"])
    print(f"US/Korea fast-mode ratio = {ratio:.2f}")
    return ratio


def peak_memory():
    """이 프로세스의 최대 메모리 (바이트). Windows: PeakWorkingSetSize, PeakPagefileUsage. [P8b] Linux: ru_maxrss (둘째 값도 같은 값)."""
    if os.name != "nt":
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024       # Linux 는 KB 단위
        return int(rss), int(rss)
    import ctypes
    from ctypes import wintypes

    class PMC(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC(); c.cb = ctypes.sizeof(PMC)
    k32 = ctypes.WinDLL("kernel32"); psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb)
    return int(c.PeakWorkingSetSize), int(c.PeakPagefileUsage)


def mode_synth_mem(key=None, what=None):
    """key, what 이 있으면 이 프로세스에서 1회 돌리고 최대 메모리를 JSON 한 줄로 낸다. 없으면 (한국, 가상 미국) × (빠른 모드, 전체) 를
    각각 새 프로세스로 돌려 모은다. 시드 59,600,000 (측정 전용). 미국 파일을 읽지 않는다."""
    import subprocess
    if key:
        t0 = time.time()
        if what == "fast":
            r = fast_rep_us(("sc1", 59_600_000, "NV", 3.0, 1.0, key))
        else:
            r = full_rep(dict(kind="mem", gen="NV", scn="sc1", cell=0, rep=0, seed=59_600_000, sr=3.0, eta0=1.0, lam=10.0, hl=63, base=key))
        ws, pf = peak_memory()
        print("MEMJSON " + json.dumps(dict(key=key, what=what, sec=round(time.time() - t0, 1), peak_ws_gb=ws / 2**30,
                                           peak_commit_gb=pf / 2**30, n_rebalance=r.get("n_rebalance"),
                                           threads=os.environ.get("MKL_NUM_THREADS", "default"))), flush=True)
        return
    od = OUT / "synth_mem"; od.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in ("korea", "synth_us"):
        for w in ("fast", "full"):
            cmd = [sys.executable, "-W", "ignore", str(Path(__file__)), "synth_mem", "--mem-key", k, "--mem-what", w]
            if os.environ.get("P6_THREADS_REF") == "1":
                cmd.append("--threads-ref")
            out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            line = [x for x in out.stdout.splitlines() if x.startswith("MEMJSON ")]
            if not line:
                print(out.stdout[-2000:], out.stderr[-2000:])
                raise SystemExit(f"synth_mem {k} {w} 실패")
            r = json.loads(line[-1][8:]); rows.append(r)
            print(f"{k:9s} {w:5s}: {r['sec']:7.1f}s, 최대 작업 집합 {r['peak_ws_gb']:.2f} GB, 최대 커밋 {r['peak_commit_gb']:.2f} GB", flush=True)
    pd.DataFrame(rows).to_csv(od / "synth_mem.csv", index=False)
    return rows


# ------------------------------------------------------------------ 미국 점추정치·보정 (--go-us)
def mode_us():
    from p6_run import save_csv
    from p6_tables import korea_extra
    from pipeline.data import load_data
    from pipeline.diagnostics import compute_stats
    from pipeline.run import run
    od = OUT / "us"; od.mkdir(parents=True, exist_ok=True)
    f = od / "us_stats_long.csv"
    if f.exists():
        print(f"이미 있다: {f}")
        write_targets()
        return
    t0 = time.time()
    data = load_data(SPEC_US)
    with ProcessPoolExecutor() as pool:
        out = run(SPEC_US, data, outdir=od / "runs" / "main", pool=pool, verbose=False)
    st = compute_stats(out, periods=PER_US, joint_T=True)
    st.update(korea_extra(out, PER_US))
    st["source"], st["n_fallback"], st["seconds"] = data.source, out["n_fallback"], round(time.time() - t0, 1)
    save_csv(pd.DataFrame([dict(run="main", stat=k, value=v) for k, v in st.items()]), f, float_format="%.17g")
    print(f"us main: {time.time() - t0:.0f}s (결합 통계·κ·성과표는 파일에만 쓰고 판정 때까지 출력하지 않음)")
    write_targets()


def write_targets():
    """A5: 보정 목표 세 값만 targets.json 에 (저장소에 커밋). 점추정치 파일의 해시를 함께 적어 판정 때 같은 값인지 확인한다."""
    if TARGETS.exists():
        t = json.load(open(TARGETS, encoding="utf-8"))
        print("targets.json 이미 있다:", {k: t[k] for k in TARGET_KEYS})
        return t
    L = pd.read_csv(OUT / "us/us_stats_long.csv", float_precision="round_trip")
    V = dict(zip(L.stat, L.value))
    t = {k: float(V[k]) for k in TARGET_KEYS}
    t.update(source=str(V.get("source")), computed_at=now_kst(), machine="REF-5600H", node=platform.node(),
             us_stats_long_sha256=sha256(OUT / "us/us_stats_long.csv"),
             note="A5: 미국 점추정치(노트북 REF-5600H)의 보정 목표 세 값. 다른 값은 판정 단계 전까지 열지 않는다.")
    TARGETS.parent.mkdir(parents=True, exist_ok=True)
    json.dump(t, open(TARGETS, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("보정 목표:", {k: round(t[k], 4) for k in TARGET_KEYS}, "→", TARGETS)
    return t


def load_targets():
    t = json.load(open(TARGETS, encoding="utf-8"))
    return {k: float(t[k]) for k in TARGET_KEYS}


def us_values():
    L = pd.read_csv(OUT / "us/us_stats_long.csv", float_precision="round_trip")
    L = L[L.stat != "source"]
    return L.pivot(index="stat", columns="run", values="value").apply(pd.to_numeric, errors="coerce")


def mode_check():
    from pipeline.simulate import korea_base, load_base
    a, b = load_base(SPEC_US), korea_base(SPEC_US, save=False)
    rows = [dict(item=f"base.{k}", equal=bool(np.array_equal(a[k], b[k]))) for k in
            ("C", "lam0", "Q0", "hNV", "zK", "rmK", "days", "months", "factors")]
    T = load_targets()
    rows += [dict(item=f"target.{k}", equal=True, value=T[k]) for k in TARGET_KEYS]
    df = pd.DataFrame(rows)
    (OUT / "calib").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "calib/target_check.csv", index=False)
    print(df.to_string(index=False))
    if not df.equal.all():
        raise SystemExit("미국 생성기 기준 캐시가 새로 만든 기준과 다름 — 멈춤")


def calib_rep(args):
    g, c, rep, sr, e0 = args
    seed = SEED_BASE["calib"] + 1_000_000 * GEN_ID[g] + 10_000 * c + rep
    r = fast_rep_us(("sc1", seed, g, sr, e0, "us"))
    return dict(cell=c, rep=rep, **r)


def mode_calib(workers, machine=None):
    from p6_run import read_csv_checked, save_csv
    need_seed_rule()
    od = OUT / "calib"; od.mkdir(parents=True, exist_ok=True)
    f = od / "stats.csv"
    tasks = [(g, 3 * i + j, rep, sr, e0) for g in GEN_ID for i, sr in enumerate(SR_GRID) for j, e0 in enumerate(ETA_GRID)
             for rep in range(N_CALIB)]
    old = read_csv_checked(f) if f.exists() else None
    rows = [] if old is None else old.to_dict("records")
    done = set() if old is None else set(zip(old.gen, old.cell, old.rep))
    todo = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    st = run_settings(machine, workers)
    print(f"calib (US): {len(tasks)} tasks, {len(todo)} to run, {st}", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(calib_rep, todo, chunksize=4)):
            rows.append({**r, **st})
            if (i + 1) % 200 == 0 or i + 1 == len(todo):
                save_csv(pd.DataFrame(rows), f, float_format="%.17g")
                el = time.time() - t0
                print(f"  {i + 1}/{len(todo)} ({el / 60:.0f} min, ETA {el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min)", flush=True)
    calib_select()


def calib_select():
    """선택. 화면에는 생성기별 선택점과 gap_to_second 만 낸다(A5)."""
    S = pd.read_csv(OUT / "calib/stats.csv")
    K = {k[3:]: v for k, v in load_targets().items()}
    TARGET = ("eta.S", "eta.y", "Rshare5.S")
    rows = []
    for (g, c, sr, e0), d in S.groupby(["gen", "cell", "sr_static", "eta0"]):
        r = dict(gen=g, cell=c, sr=sr, eta0=e0, n=len(d))
        dist = 0.0
        for k in TARGET:
            m, s = d[f"us.{k}"].mean(), d[f"us.{k}"].std(ddof=1)
            kv = float(K[k])
            r[f"us.{k}.target"], r[f"us.{k}.mean"], r[f"us.{k}.sd"], r[f"us.{k}.z"] = kv, m, s, (m - kv) / s
            dist += ((m - kv) / s) ** 2
        r["distance"] = dist
        rows.append(r)
    G = pd.DataFrame(rows).sort_values(["gen", "distance", "sr"])
    G.to_csv(OUT / "calib/grid.csv", index=False)
    sel = {}
    for g, d in G.groupby("gen"):
        dmin = d.distance.min()
        best = d[d.distance == dmin].sort_values("sr").iloc[0]
        second = d.distance.nsmallest(2).iloc[-1]
        sel[g] = dict(sr=float(best.sr), eta0=float(best.eta0), cell=int(best.cell), distance=float(dmin),
                      n_ties=int((d.distance == dmin).sum()), gap_to_second=float(second - dmin),
                      edge=[x for x, v, lo, hi in (("SR", best.sr, 1.0, 3.0), ("eta0", best.eta0, 0.0, 1.0)) if v in (lo, hi)],
                      grid=[dict(cell=int(r.cell), sr=float(r.sr), eta0=float(r.eta0), n=int(r.n), distance=float(r.distance))
                            for r in d.sort_values("cell").itertuples()])
    json.dump(sel, open(OUT / "calib/selection.json", "w"), indent=1)
    for g in GEN_ID:
        if g in sel:
            print(f"선택 {g}: SR {sel[g]['sr']:g}, η₀ {sel[g]['eta0']:g}, gap_to_second {sel[g]['gap_to_second']:.4f}", flush=True)
    print(f"→ {OUT / 'calib/selection.json'} (이 파일을 커밋·push)")
    return G, sel


# ------------------------------------------------------------------ 기준 분포 (--go-us)
_W = {}


def full_rep(args):
    from p6_run import SerialPool
    from pipeline.diagnostics import compute_stats
    from pipeline.run import run
    from pipeline.simulate import simulate_p3
    t0 = time.time()
    base, spec, periods = get_base(args.get("base", "us"))
    data, truth = simulate_p3(args["scn"], args["seed"], base, args["gen"], args["sr"], args["eta0"])
    t1 = time.time()
    out = run(spec, data, pool=SerialPool(), save=False, verbose=False)
    st = compute_stats(out, truth, periods=periods, joint_T=True)
    return {**args, "sr_static_true": truth["sr_static"], "sr_timing_true": truth["sr_timing"], "dur": truth["dur"],
            "n_fallback": out["n_fallback"], "sec_generate": t1 - t0, "sec_total": time.time() - t0, "pid": os.getpid(), **st}


def dist_tasks(sel):
    """판정 칸 NV·BB-dm × Sc1·Sc2 8칸 × R → 보조 BB·N Sc1 × R. 시드는 칸·rep 로 정해져 순서와 무관."""
    def one(g, s, rep):
        return dict(kind="dist", gen=g, scn=SCN[s], cell=s, rep=rep, seed=SEED_BASE["dist"] + 1_000_000 * GEN_ID[g] + 10_000 * s + rep,
                    sr=sel[g]["sr"], eta0=sel[g]["eta0"], lam=10.0, hl=63)
    T = [one(g, s, rep) for g in JUDGE_GENS for s in JUDGE_CELLS for rep in range(R_US)]
    T += [one(g, 0, rep) for g in ("BB", "N") for rep in range(R_US)]
    return T


def is_judge(t):
    return t["kind"] == "dist" and t["gen"] in JUDGE_GENS and t["cell"] in JUDGE_CELLS


def cell_file(t):
    return OUT / t["kind"] / f"stats_{t['gen']}_c{t['cell']}_{t['scn']}.csv"


def run_settings(machine, workers):
    from p6_run import run_settings as rs6
    return rs6(machine, workers)


def add_overlap(tasks, all_tasks, settings):
    """A3 와 같은 방식: 허용 오차 통과 컴퓨터가 판정 칸을 돌 때 기준 컴퓨터가 먼저 계산한 NV Sc1 rep 0~7 을 맨 앞에 다시 계산."""
    if not settings["verify"].startswith("통과(허용오차)") or not any(is_judge(t) for t in tasks):
        return [dict(t, overlap_check=False) for t in tasks]
    o = OVERLAP_US
    keys = {(o["gen"], o["cell"], r) for r in o["reps"]}
    ov = [dict(t, overlap_check=True) for t in all_tasks if (t["gen"], t["cell"], t["rep"]) in keys]
    rest = [dict(t, overlap_check=False) for t in tasks if (t["gen"], t["cell"], t["rep"]) not in keys]
    print(f"[A3] 허용 오차 통과 컴퓨터: 겹침 대조 NV 칸 0 rep 0~7 (8회)를 먼저 계산한다.", flush=True)
    return ov + rest


def run_tasks(tasks, workers, settings):
    from p6_run import read_csv_checked, save_csv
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
            if n % 8 == 0 or n == len(todo):
                el = time.time() - t0
                print(f"  {n}/{len(todo)} done, {el / 3600:.2f} h elapsed, ETA {el / n * (len(todo) - n) / 3600:.2f} h", flush=True)
    return n, time.time() - t0


def mode_dist(a):
    from p6_run import filter_tasks, guard_judge, parse_scen
    need_seed_rule()
    sel = json.load(open(OUT / "calib/selection.json"))
    allT = dist_tasks(sel)
    T = filter_tasks(allT, a.gen, parse_scen(a.scen), parse_scen(a.reps))
    st = run_settings(a.machine, a.workers)
    guard_judge(T, st)            # p6_run 의 is_judge 는 한국 칸 기준이지만 칸 번호 0~8·생성기 NV·BB-dm 이 같아 그대로 맞다
    run_tasks(add_overlap(T, allT, st), a.workers, st)


def mode_time1():
    need_seed_rule()
    sel = json.load(open(OUT / "calib/selection.json"))
    t = dict(dist_tasks(sel)[0], kind="time1")
    with ProcessPoolExecutor(max_workers=1) as pool:
        r = pool.submit(full_rep, t).result()
    (OUT / "time1").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r]).to_csv(OUT / "time1/time1.csv", index=False)
    print(f"1 rep (one worker, serial): {r['sec_total']:.1f}s")


# ------------------------------------------------------------------ 합치기·판정 (--go-us)
def dir_tol_machines(d):
    """폴더 안 결과 행의 허용 오차(tol) 컴퓨터 이름들 (verify_grade.row_tier 기준)."""
    import p6_merge
    from verify_grade import row_tier
    ms = set()
    for f in sorted(Path(d).rglob("stats_*_c*_*.csv")):
        if p6_merge.PAT.match(f.name):
            for r in pd.read_csv(f, float_precision="round_trip").to_dict("records"):
                if row_tier(r) == "tol":
                    ms.add(str(r.get("machine", "")))
    return ms


US_JOINT_COLS = tuple(f"us.joint.{k}" for k in ("bT_diff", "bT_R", "dR5", "SR_T_D5"))
KOREA_COL = re.compile(r"^(full|pre2026)\.")


def guard_us_files(srcs):
    """[P8d] 안전장치: 미국 결과가 아닌 파일(한국 결과 등)이 섞이지 않게 한다. 한국과 미국은 파일 이름과 시드 식이 같아서
    합치기의 시드 확인만으로는 가려지지 않는다. stats_*_c*_*.csv 마다 머리글을 읽어, us.joint.* 네 열이 다 있고
    한국 열(full.*, pre2026.*)이 하나도 없어야 한다. 하나라도 어기면 그 파일들을 적고 멈춘다(아무것도 합치거나 계산하지 않음)."""
    import p6_merge
    bad, n = [], 0
    for s in map(Path, srcs):
        for f in sorted(s.rglob("stats_*_c*_*.csv")) if s.exists() else []:
            if not p6_merge.PAT.match(f.name):
                continue
            n += 1
            cols = list(pd.read_csv(f, nrows=0).columns)
            miss = [c for c in US_JOINT_COLS if c not in cols]
            kor = [c for c in cols if KOREA_COL.match(c)]
            if miss or kor:
                bad.append((str(f), f"us.joint 없음 {len(miss)}개" if miss else "", f"한국 열 {len(kor)}개(예: {kor[0]})" if kor else ""))
    if bad:
        for f, a, k in bad:
            print(f"  거부: {f}  {a} {k}".rstrip())
        raise SystemExit(f"미국 결과가 아닌 파일 {len(bad)}개 (us.joint.* 열이 없거나 한국 열 full.*·pre2026.* 이 있음) — 멈춘다. "
                         "받은 zip 이 미국 결과(results_us_<컴퓨터>_<날짜>.zip, results/p8/...)인지 확인한다.")
    print(f"[안전장치] 미국 결과 파일 확인: {n}개 모두 us.joint.* 있음, 한국 열 없음", flush=True)
    return n


def mode_merge(dirs, write, report_dir=None):
    """A3·A5·A6. p6_merge.merge 를 미국 경로·과제로 쓴다.
    A6: 같은 회차를 허용 오차 컴퓨터 둘 이상이 계산했으면, 겹침 대조 최대 차이가 작은 컴퓨터의 행을 쓴다. p6_merge 는 같은 등급이면
    먼저 읽은 행을 쓰므로(안정 정렬), 한 번 미리 합쳐 컴퓨터별 겹침 대조 최대 차이를 얻은 뒤, 받은 폴더를 그 차이가 작은 순서로 다시 넣는다.
    둘의 차이는 merge_dist_cross.csv 에 남는다. 받은 폴더 하나에는 허용 오차 컴퓨터가 하나만 있어야 한다(아니면 멈춘다)."""
    import p6_merge
    import verify_grade
    # A5: A3 3번의 "결합 통계 네 개(두 기간)"를 미국에서는 기간 하나 us.joint.* 로 읽는다 (1e-10 기준)
    verify_grade.KEY_STAT = re.compile(r"^(full|pre2026|us)\.joint\.(bT_diff|bT_R|dR5|SR_T_D5)$|^kappa\.")
    p6_merge.OUT, p6_merge.dist_tasks, p6_merge.is_judge, p6_merge.cell_file = OUT, dist_tasks, is_judge, cell_file
    guard_us_files([OUT / "dist"] + list(dirs))
    local_tol = dir_tol_machines(OUT / "dist")
    if local_tol:
        raise SystemExit(f"노트북 결과 폴더(results/p8/dist)에 허용 오차 컴퓨터 행이 있다({sorted(local_tol)}) — 받은 결과는 따로 풀어 폴더로 준다.")
    tol_of = {}
    for d in dirs:
        ms = dir_tol_machines(d)
        if len(ms) > 1:
            raise SystemExit(f"{d}: 허용 오차 컴퓨터가 둘 이상 들어 있다({sorted(ms)}) — 컴퓨터마다 따로 풀어 준다.")
        tol_of[d] = next(iter(ms)) if ms else None
    if sum(m is not None for m in tol_of.values()) > 1:
        pre = p6_merge.merge("dist", dirs, False, include_local=True, report_dir=Path(report_dir or OUT / "merge") / "pre",
                             out_dir=OUT / "dist", verbose=False)
        OV = pre["overlap"]
        score = {m: (float(OV[OV.machine == m].max_abs_diff.max()) if (OV.machine == m).any() else float("inf"))
                 for m in tol_of.values() if m is not None}
        dirs = sorted(dirs, key=lambda d: -1.0 if tol_of[d] is None else score[tol_of[d]])
        print("[A6] 허용 오차 컴퓨터 겹침 대조 최대 차이: " + ", ".join(f"{m} {v:.3g}" for m, v in sorted(score.items(), key=lambda x: x[1]))
              + " → 같은 회차는 차이가 작은 컴퓨터의 행을 쓴다", flush=True)
    res = p6_merge.merge("dist", dirs, write, include_local=True, report_dir=report_dir or OUT / "merge", out_dir=OUT / "dist")
    if res["stopped"]:
        raise SystemExit("불일치 또는 시드 규칙과 다른 행이 있다 — 합치지 않는다. 연구팀에 보고.")
    return res


def tie_table(B, K):
    """동점 근접 (A3): 칸마다 단일 통계 네 개 + 결합 d²(leave-one-out). judge 와 judge --qb-only 가 같이 쓴다."""
    import p6_judge
    from p6_merge import tie_proximity
    ties = []
    for (g, s), d in B.groupby(["gen", "cell"]):
        cols = [f"us.joint.{k}" for k in p6_judge.JOINT]
        X = d[cols].to_numpy(float)
        kv = p6_judge.kvec(K, "main", "us")
        m, S = X.mean(0), np.cov(X, rowvar=False)
        dk = float((kv - m) @ np.linalg.solve(S, kv - m))
        d2 = []
        for i in range(len(X)):
            Xo = np.delete(X, i, 0)
            mo, So = Xo.mean(0), np.cov(Xo, rowvar=False)
            d2.append(float((X[i] - mo) @ np.linalg.solve(So, X[i] - mo)))
        sims = d.assign(d2_loo=d2)
        res = tie_proximity(sims, {**dict(zip(cols, kv)), "d2_loo": dk})
        ties.append(dict(gen=g, cell=int(s), n=len(d), ties=res["n"], message=res["message"],
                         rerun=" ".join(f"{a}/{c}/{r}" for a, c, r in res["rerun"])))
    return pd.DataFrame(ties)


QB_CELLS = (("NV", 0), ("BBdm", 0))


def rows_digest(rows):
    """고른 회차 행들의 해시: rep 순서로 정렬한 행을 %.17g CSV 로 쓴 바이트의 SHA-256 (실행 정보 열 포함)."""
    import io
    df = pd.DataFrame(sorted(rows, key=lambda r: int(r["rep"])))
    s = io.StringIO()
    df.to_csv(s, index=False, float_format="%.17g", lineterminator="\n")
    return hashlib.sha256(s.getvalue().encode("utf-8")).hexdigest()


def mode_judge_qb(dirs):
    """[P8c] 부속 결정 A7: Q-B 선계산. NV 칸 0과 BB-dm 칸 0(미국 Sc1)이 각각 69회 모이면 Q-B만 먼저 계산한다.
    합치기는 merge 와 같다(A3·A5·A6: 등급 우선순위, 겹침 대조, 허용 오차 컴퓨터끼리는 겹침 대조 차이가 작은 쪽). 쓰지 않는다(--write 없음).
    두 칸 중 하나라도 69회가 안 되면 미국 점추정치를 읽지 않고 칸별 회차 수만 낸다.
    출력: results/p8/judge_qb/<시각>/ (inputs.csv, cells.csv, joint_percentiles_qb.csv, tie_proximity_qb.csv, merge_*.csv, summary.json)"""
    import p6_judge
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import p6_merge
    t = datetime.now(ZoneInfo(KST))
    stamp, when = t.strftime("%Y%m%d_%H%M%S"), t.strftime("%Y-%m-%d %H:%M:%S KST")
    od = OUT / "judge_qb" / stamp
    od.mkdir(parents=True, exist_ok=True)
    print(f"=== Q-B 선계산 (A7) {when} ===", flush=True)
    srcs = [OUT / "dist"] + [Path(d) for d in dirs]
    guard_us_files(srcs)
    inp = [dict(file=str(f), sha256=sha256(f), bytes=f.stat().st_size) for s in srcs if s.exists()
           for f in sorted(s.rglob("stats_*_c*_*.csv")) if p6_merge.PAT.match(f.name)]
    pd.DataFrame(inp).to_csv(od / "inputs.csv", index=False)
    res = mode_merge(dirs, False, report_dir=od)
    rows = res["rows"]
    cells = []
    for g, c in QB_CELLS:
        rs = [v["row"] for (gg, cc, _), v in rows.items() if (gg, cc) == (g, c)]
        ms = pd.Series([v["machine"] for (gg, cc, _), v in rows.items() if (gg, cc) == (g, c)], dtype=object).value_counts()
        cells.append(dict(gen=g, cell=c, n=len(rs), want=R_US, machines=";".join(f"{m}:{n}" for m, n in ms.items()),
                          reps_sha256=rows_digest(rs) if rs else ""))
    C = pd.DataFrame(cells)
    C.to_csv(od / "cells.csv", index=False)
    print("\n칸별 회차 (Q-B 에 쓰는 두 칸):")
    print(C.to_string(index=False), flush=True)
    if not (C.n == R_US).all():
        json.dump(dict(computed_at=when, computed=False, cells=cells, note=f"두 칸이 모두 {R_US}회가 아니라 계산하지 않음"),
                  open(od / "summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(f"\n두 칸이 모두 {R_US}회가 되지 않았다 — Q-B 를 계산하지 않는다 (미국 점추정치를 읽지 않음). 기록: {od}")
        return
    p6_judge.PER = PER_US
    K = us_values()
    B = pd.DataFrame([v["row"] for (g, c, _), v in rows.items() if (g, c) in QB_CELLS])
    J = []
    for (g, s), d in B.groupby(["gen", "cell"]):
        J += p6_judge.joint_rows(d, K, "main", dict(gen=g, cell=int(s), scn="Sc1"))
    J = pd.DataFrame(J).sort_values(["gen"])
    J.to_csv(od / "joint_percentiles_qb.csv", index=False)
    TI = tie_table(B, K)
    TI.to_csv(od / "tie_proximity_qb.csv", index=False)
    qb_reject = bool(len(J) == 2 and J.gt95.all())                      # 미국: 기간 하나, NV·BB-dm 모두 > 0.95 일 때만 기각
    M = res["machines"]
    summ = dict(computed_at=when, computed=True, rule="7절 Q-B, 미국 기간 하나(us): NV·BB-dm 결합 백분위 모두 > 0.95 → 기각; A3~A7",
                QB_reject=qb_reject, joint_pct={r.gen: r.joint_pct for r in J.itertuples()}, ties_total=int(TI.ties.sum()),
                cells=cells, inputs=len(inp), overlap=M[["machine", "overlap_n", "overlap_max", "overlap_key_max", "overlap_ok"]]
                .to_dict("records"), note="Q-A·Q-C 는 모든 판정 칸이 모인 뒤 계산한다 (발표 자료에는 'Q-A·Q-C는 계산 중'을 함께 적는다)")
    json.dump(summ, open(od / "summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    pd.set_option("display.width", 250)
    cols = ["gen", "scn", "period", "n", "korea_d2", "sim_d2_q95", "joint_pct", "gt95"] + [f"pct.{k}" for k in p6_judge.JOINT]
    print("\n=== Q-B: 결합 백분위, 단일 백분위 (미국 Sc1; korea_* 열은 미국 점추정치) ===")
    print(J[cols].round(4).to_string(index=False))
    print("\n=== 동점 근접 (A3) ===")
    print(TI.to_string(index=False))
    print(f"\nQ-B 기각: {qb_reject}   (Q-A·Q-C 는 계산 중)   기록: {od}")


def mode_judge():
    import p6_judge
    p6_judge.PER = PER_US
    od = OUT / "judge"; od.mkdir(parents=True, exist_ok=True)
    K = us_values()
    guard_us_files([OUT / "dist"])
    B = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in sorted((OUT / "dist").glob("stats_*.csv"))], ignore_index=True)
    labs = ["Sc1"] + [f"Sc2({t},{d})" for d in (105, 252) for t in ("0.5", "1", "2", "4")]
    J = []
    for (g, s), d in B.groupby(["gen", "cell"]):
        J += p6_judge.joint_rows(d, K, "main", dict(gen=g, cell=int(s), scn=labs[int(s)]))
    J = pd.DataFrame(J).sort_values(["cell", "gen"])
    J.to_csv(od / "joint_percentiles.csv", index=False)
    qa = []
    for (g, s), d in B[B.cell.between(1, 8) & B.gen.isin(JUDGE_GENS)].groupby(["gen", "cell"]):
        r = dict(gen=g, cell=int(s), scn=labs[int(s)], n=len(d))
        for k in ("kappa.rt_true", "kappa.is_true", "kappa.rt_is"):
            x = d[k].dropna()
            r[f"{k}.mean"], r[f"{k}.q05"], r[f"{k}.q95"] = x.mean(), x.quantile(0.05), x.quantile(0.95)
        qa.append(r)
    QA = pd.DataFrame(qa).sort_values(["cell", "gen"])
    QA.to_csv(od / "QA_kappa.csv", index=False)
    main2 = J[(J.cell == 0) & J.gen.isin(JUDGE_GENS)]
    qb_reject = bool(len(main2) == 2 and main2.gt95.all())                   # 미국: 기간 하나, NV·BB-dm 모두 > 0.95
    qc = []
    for s in range(1, 9):
        d = J[(J.cell == s) & J.gen.isin(JUDGE_GENS)]
        r = dict(cell=s, scn=labs[s], **{f"{x.gen}.us": x.joint_pct for _, x in d.iterrows()})
        r["n_gt95"], r["excluded"] = int(d.gt95.sum()), bool(len(d) == 2 and d.gt95.all())
        qc.append(r)
    QC = pd.DataFrame(qc)
    QC.to_csv(od / "QC_table.csv", index=False)
    TI = tie_table(B, K)
    TI.to_csv(od / "tie_proximity.csv", index=False)
    summ = dict(QA_any_cell_rt_true_mean_gt_05=bool((QA["kappa.rt_true.mean"] > 0.5).any()), QB_reject=qb_reject,
                QC_excluded=[labs[s] for s in QC[QC.excluded].cell], ties_total=int(TI.ties.sum()))
    json.dump(summ, open(od / "summary.json", "w"), indent=1)
    pd.set_option("display.width", 250)
    print(QA.round(3).to_string(index=False)); print(J[J.cell == 0].round(3).to_string(index=False))
    print(QC.round(3).to_string(index=False)); print(TI.to_string(index=False)); print(json.dumps(summ, indent=1, ensure_ascii=False))


def mode_pack(machine):
    import zipfile
    from datetime import datetime
    from zoneinfo import ZoneInfo
    machine = machine or platform.node()
    W = ROOT / "work"
    files = []
    for d in ("results/p8/dist", "results/p8/calib", "results/p8/time1", "results/p8/logs"):
        if (W / d).exists():
            files += [f for f in sorted((W / d).rglob("*")) if f.is_file()]
    vm = W / "results/verify_machine"
    files += sorted(f for f in vm.glob(f"{machine}_*") if f.is_file()) if vm.exists() else []
    if not files:
        raise SystemExit("묶을 결과가 없다")
    z = ROOT / f"results_us_{machine}_{datetime.now(ZoneInfo(KST)):%Y%m%d}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            zf.write(f, f.relative_to(W).as_posix())               # zip 안 경로: results/p8/dist/... ('/' 구분자)
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
    assert all("\\" not in n and not n.startswith("/") and ".." not in n for n in names)
    n_dist = sum(n.startswith("results/p8/dist/") for n in names)
    print(f"{z}\n파일 {len(names)}개 (기준 분포 {n_dist}개), {z.stat().st_size / 2**20:.1f} MB\nSHA-256 {sha256(z)}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inputs", "synth_time", "synth_mem", "us", "check", "calib", "select", "time1", "dist", "merge",
                                     "judge", "pack"])
    ap.add_argument("dirs", nargs="*", help="merge, judge --qb-only: 받은 결과 폴더들")
    ap.add_argument("--go-us", action="store_true", help="미국 수익률을 쓰는 모드를 실제로 돈다 (확증 실행 단계에서만)")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--n-each", type=int, default=24, help="synth_time: 설정마다 빠른 모드 회수")
    ap.add_argument("--gen", nargs="*", choices=list(GEN_ID))
    ap.add_argument("--scen")
    ap.add_argument("--reps")
    ap.add_argument("--machine")
    ap.add_argument("--threads-ref", action="store_true")
    ap.add_argument("--cbwr")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--qb-only", action="store_true", help="judge: NV 칸 0·BB-dm 칸 0 으로 Q-B 만 먼저 (A7). 받은 결과 폴더를 dirs 로")
    ap.add_argument("--mem-key", choices=["korea", "synth_us"], help=argparse.SUPPRESS)
    ap.add_argument("--mem-what", choices=["fast", "full"], help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.mode in US_READS or a.mode == "merge":
        if not a.go_us:
            raise SystemExit(f"{a.mode}: 미국 수익률을 쓰는 모드다. 확증 실행 단계에서 --go-us 로 돈다.")
        if not mode_inputs():
            raise SystemExit("입력 확인 불통과 — 실행하지 않음")
    if a.mode == "inputs":
        raise SystemExit(0 if mode_inputs() else 1)
    elif a.mode == "synth_time":
        mode_synth_time(a.workers, a.n_each)
    elif a.mode == "synth_mem":
        mode_synth_mem(a.mem_key, a.mem_what)
    elif a.mode == "us":
        mode_us()
    elif a.mode == "check":
        mode_check()
    elif a.mode == "calib":
        mode_calib(a.workers, a.machine)
    elif a.mode == "select":
        calib_select()
    elif a.mode == "time1":
        mode_time1()
    elif a.mode == "dist":
        mode_dist(a)
    elif a.mode == "merge":
        mode_merge(a.dirs, a.write)
    elif a.mode == "judge":
        if a.qb_only:
            mode_judge_qb(a.dirs)
        else:
            mode_judge()
    elif a.mode == "pack":
        mode_pack(a.machine)
