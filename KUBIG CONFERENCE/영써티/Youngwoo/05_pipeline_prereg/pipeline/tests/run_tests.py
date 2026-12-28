"""테스트를 한 번에 돌린다 (pytest 없이). pytest 가 있으면 `python -m pytest work/pipeline/tests` 로도 돈다.

사용: python work/pipeline/tests/run_tests.py [모듈 이름 ...]
출력: work/results/p3/tests/test_summary.csv 와 항목별 csv
[P3] 기준 파일이 없는 테스트는 SKIP 으로 기록한다(실패 아님). test_simulate 추가.
[P5] test_p5 추가. 시작할 때 표준 출력·오류를 utf-8 로 고정한다(common.utf8_console).
"""
import importlib
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

from common import OUT, Skip, _POOL, utf8_console  # noqa: E402

MODULES = ["test_estimators", "test_simulate", "test_p4", "test_p5", "test_repro", "test_equivariance", "test_leak"]


def main(mods):
    utf8_console()                                                     # [P5] cp949 콘솔에서 유니코드 기호로 멈추지 않게
    rows, t_all = [], time.time()
    for mname in mods:
        mod = importlib.import_module(mname)
        for fname in [n for n in dir(mod) if n.startswith("test_")]:
            t0 = time.time()
            status = "PASS"
            try:
                getattr(mod, fname)()
                ok, err = True, ""
            except Exception as e:                                     # noqa: BLE001
                if type(e).__name__ in ("Skip", "Skipped") or isinstance(e, Skip):
                    ok, err, status = True, str(e)[:300], "SKIP"
                else:
                    ok, err, status = False, f"{type(e).__name__}: {str(e)[:300]}", "FAIL"
                    traceback.print_exc()
            dt = time.time() - t0
            rows.append({"module": mname, "test": fname, "status": status, "pass": ok, "seconds": round(dt, 1), "error": err})
            print(f"{status}  {mname}.{fname}  ({dt:.1f}s)  {err}", flush=True)
    total = time.time() - t_all
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "test_summary.csv", index=False)
    n_skip = int((df.status == "SKIP").sum())
    print(f"\n{int((df.status == 'PASS').sum())}/{len(df)} passed, {n_skip} skipped, total {total:.1f}s")
    for p in _POOL:
        p.shutdown()
    return 0 if df["pass"].all() else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or MODULES))
