"""테스트 공용: 경로, 실행 캐시(한 프로세스 안), 덤프 비교, 기준 없음 건너뛰기.

[P3] 기준
- 이전 기준(원본 csv): work/results/p1/runs/{A_s0,B_s0}, work/results/p1b/runs/{CA_s0,CB_s0}, work/results/p1c/*.csv.
  없으면 해당 테스트는 "기준 없음"으로 건너뛴다(SKIP).
- 새 기준(v4): work/results/baseline_v4/{capw_nc2, capw_nc10, base_nc2, base_nc10}  (work/code/p3_make_baseline.py 로 만듦)
[P4] - baseline_v4 는 vs_warmup = "bfill" 로 재현한다(V4 사양). 0~1c단계 사양(SPEC_A 등)도 "bfill".
     - 새 기준 v5(vs_warmup = "drop"): work/results/baseline_v5/{capw,base}_nc{2,10} (work/code/p4_make_runs.py --set v5, 가속 전 코드)
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(__file__).resolve().parents[2]
if str(WORK) not in sys.path:
    sys.path.insert(0, str(WORK))

from pipeline.config import (FLIP18, ROOT, SPEC_A, SPEC_B, SPEC_BY_SCHEME, SPEC_BY_SCHEME_NC10, SPEC_CA,  # noqa: E402
                             SPEC_CB, SPEC_MAIN, SPEC_V4_BY_SCHEME, SPEC_V4_BY_SCHEME_NC10)
from pipeline.data import load_data  # noqa: E402
from pipeline.run import run  # noqa: E402

OLD = {"A_s0": ROOT / "work/results/p1/runs/A_s0", "B_s0": ROOT / "work/results/p1/runs/B_s0",
       "CA_s0": ROOT / "work/results/p1b/runs/CA_s0", "CB_s0": ROOT / "work/results/p1b/runs/CB_s0"}
BASE_V4 = ROOT / "work/results/baseline_v4"
BASE_V5 = ROOT / "work/results/baseline_v5"     # [P4] vs_warmup = "drop"
# [P4] baseline_v4 는 vs_warmup = "bfill" 사양으로 재현한다 (이름은 3단계와 같게 둠)
V4 = {"capw_nc2": SPEC_V4_BY_SCHEME["capw"], "capw_nc10": SPEC_V4_BY_SCHEME_NC10["capw"],
      "base_nc2": SPEC_V4_BY_SCHEME["base"], "base_nc10": SPEC_V4_BY_SCHEME_NC10["base"]}
V5 = {"v5_capw_nc2": SPEC_BY_SCHEME["capw"], "v5_capw_nc10": SPEC_BY_SCHEME_NC10["capw"],
      "v5_base_nc2": SPEC_BY_SCHEME["base"], "v5_base_nc10": SPEC_BY_SCHEME_NC10["base"]}
SPECS = {"A_s0": SPEC_A, "B_s0": SPEC_B, "CA_s0": SPEC_CA, "CB_s0": SPEC_CB, **V4, **V5,
         "capw_nc2_flip18": SPEC_V4_BY_SCHEME["capw"].with_(flip=FLIP18),               # [P4] capw_nc2(v4, bfill) 와 짝
         "v5_capw_nc2_flip18": SPEC_MAIN.with_(flip=FLIP18),                            # [P4] v5_capw_nc2(drop) 와 짝
         "capw_nc2_python": SPEC_V4_BY_SCHEME["capw"].with_(jm_engine="python"),       # [P4] 가속 전 코드 경로로 baseline_v4
         "v5_capw_nc2_window_long": SPEC_BY_SCHEME["capw"].with_(window_days=10_000)}  # [P4] 이동창 ≥ 전체 길이
OUT = ROOT / "work/results/p5/tests"          # [P5] 이전 출력(p2prep/tests, p3/tests, p3b/tests, p4/tests)은 그대로 둔다
TOL = 1e-12
_CACHE, _POOL = {}, []


class Skip(Exception):
    """기준 파일이 없어서 건너뜀 (run_tests.py 가 SKIP 으로 기록)."""


def skip(msg):
    import os
    if "PYTEST_CURRENT_TEST" in os.environ:                     # pytest 로 돌 때만 pytest 의 skip
        import pytest
        pytest.skip(msg)
    raise Skip(msg)


def require(*paths):
    """기준 파일이 모두 있어야 진행. 없으면 건너뜀."""
    miss = [str(p) for p in paths if not Path(p).exists()]
    if miss:
        skip("기준 없음: " + ", ".join(miss))


def pool():
    if not _POOL:
        _POOL.append(ProcessPoolExecutor())
    return _POOL[0]


def new_run(name):
    """새 패키지로 실행 (프로세스 안에서 한 번만). 결과는 work/results/p3/tests/runs/{name} 에도 저장."""
    if name not in _CACHE:
        spec = SPECS[name]
        _CACHE[name] = run(spec, load_data(spec), outdir=OUT / "runs" / name, pool=pool(), verbose=False)
    return _CACHE[name]


def maxdiff(a, b):
    """최대 절대 차이. nan 위치가 다르면 inf."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape:
        return np.inf
    if a.dtype.kind in "biu" or b.dtype.kind in "biu":
        return float(np.abs(a.astype(float) - b.astype(float)).max()) if a.size else 0.0
    na, nb = np.isnan(a), np.isnan(b)
    if (na != nb).any():
        return np.inf
    return float(np.abs(a[~na] - b[~na]).max()) if (~na).any() else 0.0


def old_returns(name):
    return pd.read_csv(OLD[name] / "strategy_returns.csv", index_col=0, parse_dates=True)


def utf8_console():
    """[P5] 표준 출력·오류를 utf-8 로 고정한다. 콘솔 기본 인코딩(cp949)이 "−", "≥" 같은 기호를 못 써서 실패 메시지를 쓰다가
    러너가 멈추던 문제(4단계 8번). 인코딩할 수 없는 문자가 남아도 멈추지 않게 errors="backslashreplace"."""
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")


def record(rows, fname):
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / fname, index=False)
