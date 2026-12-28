"""등변성: symfeat 에서 롱숏 부호를 뒤집어도 모든 전략 월수익이 같은지.
- A-2.3 (원본 csv): CA_s0 대 CB_s0 (FLIP17). 이전 기준 덤프는 필요 없지만 원본 csv 기준이다.
- [P3] v4 capw: SPEC_MAIN 대 SPEC_MAIN + FLIP18 (18개를 원본 csv 방향으로 되돌림), ncand 2.
"""
import numpy as np

from common import TOL, maxdiff, new_run, record
from pipeline.config import FLIP17, FLIP18


def _eq(a_name, b_name, flip, fname):
    A, B = new_run(a_name), new_run(b_name)
    fac = list(A["dump"]["factors"])
    D = np.array([-1.0 if f in flip else 1.0 for f in fac])
    RA, RB = A["returns"], B["returns"]
    strat = [c for c in RA.columns if not c.startswith("to_")]
    to = [c for c in RA.columns if c.startswith("to_")]
    rows = [{"item": "all strategy monthly returns", "max_abs_diff": maxdiff(RA[strat].values, RB[strat].values)},
            {"item": "all strategy turnover (z)", "max_abs_diff": maxdiff(RA[to].values, RB[to].values)},
            {"item": "v_A − D v_B", "max_abs_diff": maxdiff(A["dump"]["v"], B["dump"]["v"] * D)},
            {"item": "W_A − W_B D", "max_abs_diff": maxdiff(A["dump"]["W"], B["dump"]["W"] * D)},
            {"item": "s_last equal", "max_abs_diff": maxdiff(A["dump"]["s_last"], B["dump"]["s_last"])},
            {"item": "obj", "max_abs_diff": maxdiff(A["dump"]["obj"], B["dump"]["obj"])}]
    for r in rows:
        r["pair"] = f"{a_name} vs {b_name}"
        r["pass"] = r["max_abs_diff"] <= (1e-9 if r["item"] == "obj" else TOL)
    record(rows, fname)
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_equivariance_symfeat():
    return _eq("CA_s0", "CB_s0", FLIP17, "equivariance.csv")


def test_equivariance_symfeat_v4():
    return _eq("capw_nc2", "capw_nc2_flip18", FLIP18, "equivariance_v4.csv")


def test_equivariance_symfeat_v5():
    """[P4] 주 사양(vs_warmup = "drop")에서도 symfeat 등변성."""
    return _eq("v5_capw_nc2", "v5_capw_nc2_flip18", FLIP18, "equivariance_v5.csv")
