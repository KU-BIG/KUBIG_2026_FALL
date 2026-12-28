r"""[P4 Part 2 보충] JHP capw 파일(factors_44_capw_jhp.csv)로 주 사양(v5, capw, ncand 2)을 돌려 baseline_v5/capw_nc2 와 덤프 비교.
두 파일의 차이(부동소수 반올림 수준)가 파이프라인 산출에 닿는지만 본다. 통계는 계산하지 않는다.
출력: work/results/p4/capw_compare/pipeline_jhp_vs_sjy.csv, work/results/p4/runs/capw_jhp_nc2/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "work"))
from pipeline.config import SPEC_BY_SCHEME  # noqa: E402
from pipeline.data import load_long  # noqa: E402
from pipeline.run import run  # noqa: E402

sys.path.insert(0, str(ROOT / "work/code"))
from p4_part35_compare import IS_KEYS, OOS_KEYS, load, maxdiff  # noqa: E402


def main():
    spec = SPEC_BY_SCHEME["capw"]
    data = load_long(ROOT / "work/data/factors_44_capw_jhp.csv", rm="base", spec=spec)
    odir = ROOT / "work/results/p4/runs/capw_jhp_nc2"
    run(spec, data, outdir=odir, verbose=False)
    o5, i5, R5 = load(ROOT / "work/results/baseline_v5/capw_nc2")
    oj, ij, Rj = load(odir)
    rows = [dict(item=f"oos.{k}", max_abs_diff=maxdiff(oj[k], o5[k])) for k in OOS_KEYS]
    rows += [dict(item=f"is.{k}", max_abs_diff=maxdiff(ij[k], i5[k])) for k in IS_KEYS]
    rows.append(dict(item="strategy_returns", max_abs_diff=maxdiff(Rj.values, R5.values)))
    df = pd.DataFrame(rows)
    df["exact"] = df.max_abs_diff == 0
    df.to_csv(ROOT / "work/results/p4/capw_compare/pipeline_jhp_vs_sjy.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
