"""[P0] E-2 누수 검사: 리밸런싱 시점 t 이후의 일별·월별 자료를 무작위로 바꿔도 t 의 v, Q, λ, w 가 같은지.

사용: python work/code/p0_leak.py   (루트 또는 어디서든)
출력: work/results/p0_leak/leak_check.csv
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_mvp import ROOT, load  # noqa: E402
from run_mvp_p0 import step  # noqa: E402

T_LIST = ["2019-12", "2022-12", "2026-03"]
KEYS = ["beta", "sd", "Q", "lam_e", "v", "mu", "vV", "s_last"]


def perturb(d, m, t, rng, how):
    t_end = pd.Timestamp(t) + pd.offsets.MonthEnd(0)
    d2 = {k: x.copy() for k, x in d.items()}
    m2 = {k: x.copy() for k, x in m.items()}
    for src, cut in ((d2, d2["ls"].index > t_end), (m2, m2["ls"].index > pd.Timestamp(t))):
        for k, x in src.items():
            if how == "noise":                       # 같은 크기의 무작위 잡음으로 교체
                new = rng.standard_normal(x.loc[cut].shape) * float(np.nanstd(x.values)) * 5
            else:                                     # 미래 구간 행 순서를 섞기
                new = x.loc[cut].values[rng.permutation(cut.sum())]
            x.loc[cut] = new
    return d2, m2


def main():
    out = ROOT / "work" / "results" / "p0_leak"
    out.mkdir(parents=True, exist_ok=True)
    d, m = load("daily"), load("monthly")
    pool = ProcessPoolExecutor()
    rows = []
    for vs in (True, False):
        for t in T_LIST:
            tt = pd.Timestamp(t)
            base = step(d, m, tt, None, 10.0, 5, vs, pool, None, [1, 3, 5, 10])
            for how, sd in (("noise", 1), ("shuffle", 2)):
                d2, m2 = perturb(d, m, t, np.random.default_rng(sd), how)
                n_future_d = int((d2["ls"].index > tt + pd.offsets.MonthEnd(0)).sum())
                assert not np.allclose(d2["ls"].values[-5:], d["ls"].values[-5:])
                pert = step(d2, m2, tt, None, 10.0, 5, vs, pool, None, [1, 3, 5, 10])
                r = {"volscale": vs, "t": base["t"].date(), "perturb": how, "train_days": base["n_train"], "future_days_changed": n_future_d}
                for k in KEYS:
                    r[f"same_{k}"] = bool(np.array_equal(base[k], pert[k]))
                r["same_w_all"] = all(np.array_equal(base["w"][n], pert["w"][n]) for n in base["w"])
                r["max_abs_diff_all"] = max([float(np.max(np.abs(np.asarray(base[k], float) - np.asarray(pert[k], float)))) for k in KEYS] +
                                            [float(np.max(np.abs(base["w"][n] - pert["w"][n]))) for n in base["w"]])
                rows.append(r)
                print(r, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "leak_check.csv", index=False)
    print(df.to_string())


if __name__ == "__main__":
    main()
