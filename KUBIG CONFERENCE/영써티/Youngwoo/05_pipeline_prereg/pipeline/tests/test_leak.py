"""A-2.2 누수: 리밸런싱 t 이후 일별·월별 자료를 잡음으로 바꾸거나 행 순서를 섞어도 t 의 산출이 같은지 (0단계 p0_leak 과 같은 방식).
[P3] v4 capw (SPEC_MAIN, ncand 2) 도 같은 방식으로 확인한다 (test_leak_v4)."""
import numpy as np
import pandas as pd

from common import SPECS, maxdiff, pool, record
from pipeline.data import load_data
from pipeline.run import fit_views, step

T_LIST = ["2019-12", "2022-12", "2026-03"]
KEYS = ["beta", "sd", "Q", "lam_e", "v", "mu", "vV", "s_last", "m01", "obj", "bull"]


def perturb(data, t, rng, how):
    t_end = pd.Timestamp(t) + pd.offsets.MonthEnd(0)
    d2 = data.copy()
    frames = [("ls_d", d2.ls_d.index > t_end), ("mkt_d", d2.mkt_d.index > t_end),
              ("ls_m", d2.ls_m.index > pd.Timestamp(t)), ("mkt_m", d2.mkt_m.index > pd.Timestamp(t)),
              ("bm_m", d2.bm_m.index > pd.Timestamp(t))]
    for attr, cut in frames:
        x = getattr(d2, attr)
        if how == "noise":
            new = rng.standard_normal(x.loc[cut].shape) * float(np.nanstd(x.values)) * 5
        else:
            new = x.loc[cut].values[rng.permutation(int(cut.sum()))]
        x.loc[cut] = new
    return d2


def _one(spec_name):
    spec = SPECS[spec_name]
    data = load_data(spec)
    rows = []
    for t in T_LIST:
        tt = pd.Timestamp(t)
        pres, res = fit_views(data, spec, [tt], pool())
        base = step(data, spec, tt, None, res, pre=pres[0])
        for how, sd in (("noise", 1), ("shuffle", 2)):
            d2 = perturb(data, t, np.random.default_rng(sd), how)
            assert not np.allclose(d2.ls_d.values[-5:], data.ls_d.values[-5:])
            pres2, res2 = fit_views(d2, spec, [tt], pool())
            pert = step(d2, spec, tt, None, res2, pre=pres2[0])
            md = max([maxdiff(base[k], pert[k]) for k in KEYS] + [maxdiff(base["w"][n], pert["w"][n]) for n in base["w"]])
            rows.append({"spec": spec_name, "t": str(base["t"].date()), "perturb": how, "train_days": base["n_train"],
                         "future_days_changed": int((d2.ls_d.index > base["t"]).sum()), "max_abs_diff_all": md, "pass": md == 0.0})
    return rows


def test_leak():
    rows = _one("CA_s0") + _one("A_s0")
    record(rows, "leak.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows


def test_leak_v4():
    rows = _one("capw_nc2")
    record(rows, "leak_v4.csv")
    bad = [r for r in rows if not r["pass"]]
    assert not bad, bad
    return rows
