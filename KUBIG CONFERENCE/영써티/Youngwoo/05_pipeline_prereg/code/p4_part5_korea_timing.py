r"""[P4 Part 5] 한국 1회 실행 시간 (v5 capw, ncand 2), 가속 전(python) 대 후(numba).
같은 작업자 풀(12 프로세스)에서 먼저 한 번씩 돌려 데우고(작업자 시작, numba 캐시 읽기), 그 뒤 python, numba 를 번갈아 2회씩 잰다.
출력: work/results/p4/timing/korea_capw_nc2.csv
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import SPEC_BY_SCHEME  # noqa: E402
from pipeline.data import load_data  # noqa: E402
from pipeline.run import run  # noqa: E402


def main():
    spec = SPEC_BY_SCHEME["capw"]
    data = load_data(spec)
    rows = []
    with ProcessPoolExecutor() as pool:
        for i, eng in enumerate(["python", "numba", "python", "numba", "python", "numba"]):
            t0 = time.perf_counter()
            out = run(spec.with_(jm_engine=eng), data, pool=pool, save=False, verbose=False)
            dt = time.perf_counter() - t0
            rows.append(dict(order=i, engine=eng, warmup=i < 2, sec_total=dt, sec_oos=out["seconds"], sec_is=dt - out["seconds"]))
            print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    (ROOT / "work/results/p4/timing").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "work/results/p4/timing/korea_capw_nc2.csv", index=False)
    print(df[~df.warmup].groupby("engine")[["sec_total", "sec_oos", "sec_is"]].mean())


if __name__ == "__main__":
    main()
