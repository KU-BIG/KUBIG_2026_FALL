"""[P5] 5단계 테스트.
- test_axis_groups_korea_unchanged : 축 묶음 일반화 뒤 baseline_v5 4개의 compute_stats(564키)가 일반화 전 출력과 비트 단위로 같음
- test_axis_groups_n50             : N = 50 가상 덤프에서 묶음이 PC6~50, PC21-50, PC31-50 으로 잡히고, 직접 계산과 같음
- test_us_panel_end                : 미국 기본 표본 끝 2018-01 → 50개, 1973-11, 1976-10 말 / 1976-11, 495개월. config 와 일치.
                                     end=None 은 4단계 규칙(42개, 1972-07) 그대로
- test_hks_rm_weight               : Rm = 같은 행 totalme10 가중 (판정: totalme 변화율이 같은 기간 수익과 맞음, 분위 10개 × 일별·월별)
- test_console_encoding            : cp949 콘솔에서 utf8_console() 뒤 유니코드 기호 출력이 멈추지 않음 (대조: 없으면 멈춤)
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from common import BASE_V5, ROOT, WORK, record, require

RUNS = ("capw_nc2", "capw_nc10", "base_nc2", "base_nc10")
REF = ROOT / "work/results/p5/axis_groups"
PER = ("full", "pre2026", "y2026")


def _load_dump(run):
    z = np.load(BASE_V5 / run / "oos_dump.npz", allow_pickle=True)
    out = {"dump": {k: z[k] for k in z.files}}
    f = BASE_V5 / run / "is_dump.npz"
    if f.exists():
        zi = np.load(f, allow_pickle=True)
        out["is_"] = {k: zi[k] for k in zi.files}
    return out


def test_axis_groups_korea_unchanged():
    from pipeline.diagnostics import compute_stats
    require(*(REF / f"stats_before_{r}.csv" for r in RUNS), *(BASE_V5 / r / "oos_dump.npz" for r in RUNS))
    rows = []
    for r in RUNS:
        ref = pd.read_csv(REF / f"stats_before_{r}.csv", index_col=0, float_precision="round_trip")["value"]   # 기본 파서는 1 ulp 틀릴 수 있음
        st = pd.Series(compute_stats(_load_dump(r), periods=PER, joint_T=False))
        same_keys = list(st.index) == list(ref.index)
        x, y = st.values.astype(float), ref.values.astype(float)
        eq = same_keys and bool(np.array_equal(x, y, equal_nan=True))
        rows.append(dict(run=r, n_keys=len(st), n_ref=len(ref), same_keys=same_keys, bit_equal=eq,
                         max_abs_diff=float(np.nanmax(np.abs(x - y))) if same_keys else np.inf))
    record(rows, "p5_axis_groups_korea_unchanged.csv")
    bad = [x for x in rows if not x["bit_equal"]]
    assert not bad, bad


def test_axis_groups_n50():
    from pipeline.diagnostics import (GROUPS, R_IDX, axis_groups, axis_split, compute_stats, coords, period_masks,
                                      timing_coords)
    from pipeline.estimators import SJY_BINS, mz_origin_group, mz_origin_interaction, sjy_bins
    from test_estimators import _synthetic_dump
    rows = []

    def chk(item, ok, value=""):
        rows.append(dict(item=item, value=value, ok=bool(ok)))

    chk("module constants (N = 44) unchanged", GROUPS == axis_groups(44) and R_IDX == range(5, 44) and SJY_BINS == ((1, 5), (6, 15), (16, 30), (31, 44)))
    chk("axis_split(50)", axis_split(50) == (range(0, 5), range(5, 50)))
    chk("axis_groups(50) last", axis_groups(50)["PC21-50"] == range(20, 50) and "PC21-44" not in axis_groups(50))
    chk("sjy_bins(50)", sjy_bins(50) == ((1, 5), (6, 15), (16, 30), (31, 50)))
    N = 50
    D = _synthetic_dump(11, N=N, bD=0.5, bR=0.2, static=0.3)
    st = compute_stats({"dump": D}, periods=("full",), joint_T=True)
    keys = list(st)
    chk("keys: mzM.PC21-50 present", "full.mzM.PC21-50" in st)
    chk("keys: sjy.bin.PC31-50, sjy.share.PC31-50 present", "full.sjy.bin.PC31-50.b" in st and "full.sjy.share.PC31-50" in st)
    chk("keys: no '-44' key", not any("-44" in k for k in keys), sum("-44" in k for k in keys))
    mk = period_masks(D["t_next"], ("full",))["full"]
    E = coords(D)
    eM, ey = E["M"][mk], E["y"][mk]
    hM = mz_origin_interaction(eM, ey, range(5), range(5, N), 6)
    h44 = mz_origin_interaction(eM, ey, range(5), range(5, 44), 6)
    chk("H1.b_R (M) = direct PC6~50", st["full.H1.b_R"] == hM["b_R"], st["full.H1.b_R"])
    chk("H1.b_R (M) differs from PC6~44 (generalization matters)", st["full.H1.b_R"] != h44["b_R"], h44["b_R"])
    fT, yT = timing_coords(D["Q"], D["v"], D["mu"], D["y"])
    hT = mz_origin_interaction(fT[mk], yT[mk], range(5), range(5, N), 6)
    chk("H1T.b_R = direct PC6~50", st["full.H1T.b_R"] == hT["b_R"] and st["full.joint.bT_R"] == hT["b_R"], st["full.H1T.b_R"])
    chk("H1T.diff = direct", st["full.H1T.diff"] == hT["diff"])
    chk("mzM.PC21-50 = direct", st["full.mzM.PC21-50"] == mz_origin_group(eM, ey, range(20, N), 6)[0])
    shares = [st[f"full.sjy.share.PC{lo}-{hi}"] for lo, hi in sjy_bins(N)]
    chk("SJY shares cover all 50 axes (sum 1)", abs(sum(shares) - 1) < 1e-12, sum(shares))
    lam = D["lam_e"][mk]
    e3 = eM[:, 30:N]
    bet = float(np.abs(e3 / lam[:, 30:N])[e3 != 0].mean())
    chk("sjy.bin.PC31-50.bet = direct (axes 31~50)", abs(st["full.sjy.bin.PC31-50.bet"] - bet) < 1e-15, st["full.sjy.bin.PC31-50.bet"])
    st44 = compute_stats({"dump": _synthetic_dump(11, N=44, bD=0.5, bR=0.2, static=0.3)}, periods=("full",), joint_T=True)
    chk("N = 44 synthetic: keys PC21-44, PC31-44", "full.mzM.PC21-44" in st44 and "full.sjy.bin.PC31-44.b" in st44)
    record(rows, "p5_axis_groups_n50.csv")
    bad = [x for x in rows if not x["ok"]]
    assert not bad, bad


def test_us_panel_end():
    require(ROOT / "work/data/us/hks/daily/ret10_size.csv", ROOT / "work/data/us/hks/hks_anomaly_map.csv")
    from pipeline.config import PERIODS, SPEC_US, US_WINDOW_DAYS
    from pipeline.data import HKS_END, hks_panel, hks_raw, load_data, load_hks
    raw = hks_raw()
    P = hks_panel(10, raw)
    d = load_hks(None, 10, raw, P)
    ym = lambda x: f"{pd.Timestamp(x):%Y-%m}"                                  # noqa: E731
    rows = [dict(item="HKS_END", value=HKS_END, ok=HKS_END == "2018-01"),
            dict(item="factors", value=len(P["factors"]), ok=len(P["factors"]) == 50),
            dict(item="panel_start", value=ym(P["panel_start"]), ok=ym(P["panel_start"]) == "1973-11"),
            dict(item="first_rebalance", value=ym(P["first_rebalance"]), ok=ym(P["first_rebalance"]) == "1976-10"),
            dict(item="first_scored", value=ym(P["first_scored"]), ok=ym(P["first_scored"]) == "1976-11"),
            dict(item="last_month", value=ym(P["last_month"]), ok=ym(P["last_month"]) == "2018-01"),
            dict(item="scored months", value=len(d.ls_m.loc[P["first_scored"]:]), ok=len(d.ls_m.loc[P["first_scored"]:]) == 495),
            dict(item="panel days / months", value=f"{len(d.ls_d)} / {len(d.ls_m)}", ok=len(d.ls_d) == 11162 and len(d.ls_m) == 531),
            dict(item="panel last day", value=str(d.ls_d.index[-1].date()), ok=str(d.ls_d.index[-1].date()) == "2018-01-31"),
            dict(item="no NaN (ls_d, ls_m, Rm)", value="", ok=not (d.ls_d.isna().any().any() or d.ls_m.isna().any().any()
                                                                  or d.mkt_d.isna().any() or d.mkt_m.isna().any())),
            dict(item="config PERIODS['us']", value=str(PERIODS["us"]),
                 ok=PERIODS["us"] == (f"{P['first_scored']:%Y-%m-%d}", f"{P['last_month'] + pd.offsets.MonthEnd(0):%Y-%m-%d}")),
            dict(item="config SPEC_US", value=f"{SPEC_US.scheme}, {SPEC_US.oos_start}, {SPEC_US.window_days}, {SPEC_US.vs_warmup}, {SPEC_US.jm_engine}",
                 ok=(SPEC_US.scheme, SPEC_US.oos_start, SPEC_US.window_days, SPEC_US.vs_warmup, SPEC_US.jm_engine, SPEC_US.ncand)
                 == ("hks", ym(P["first_scored"]), US_WINDOW_DAYS, "drop", "numba", 2))]
    dl = load_data(SPEC_US)
    rows.append(dict(item="load_data(SPEC_US) = load_hks default", value=dl.source,
                     ok=dl.ls_d.equals(d.ls_d) and dl.mkt_m.equals(d.mkt_m)))
    P4 = hks_panel(10, raw, end=None)                                          # 4단계 규칙(배포 자료 끝) 재현
    rows.append(dict(item="end=None reproduces P4 (42, 1972-07)", value=f"{len(P4['factors'])}, {ym(P4['panel_start'])}",
                     ok=len(P4["factors"]) == 42 and ym(P4["panel_start"]) == "1972-07"))
    record(rows, "p5_us_panel_end.csv")
    bad = [r for r in rows if not r["ok"]]
    assert not bad, bad


def test_hks_rm_weight():
    require(ROOT / "work/data/us/hks/daily/totalme10_size.csv", ROOT / "work/data/us/hks/monthly/totalme10_size.csv")
    from pipeline.data import HKS_RM_WEIGHT, _hks_file, hks_raw
    rows = [dict(item="HKS_RM_WEIGHT", value=HKS_RM_WEIGHT, ok=HKS_RM_WEIGHT == "same")]
    raw = hks_raw()
    for freq, sfx in (("daily", "d"), ("monthly", "m")):
        r, me = _hks_file("ret10", freq, "size"), _hks_file("totalme10", freq, "size")
        nsame = 0
        for p in range(1, 11):
            g = me[f"p{p}"].shift(-1) / me[f"p{p}"] - 1
            nsame += int(g.corr(r[f"p{p}"]) > g.corr(r[f"p{p}"].shift(-1)))
        rows.append(dict(item=f"{freq}: deciles where totalme change matches same-period return", value=nsame, ok=nsame == 10))
        mkt = ((r * me).sum(axis=1) / me.sum(axis=1)).values
        rows.append(dict(item=f"{freq}: Rm = same-row totalme weighted", value="", ok=bool(np.array_equal(raw[f"mkt_{sfx}"].values, mkt))))
    rp = hks_raw(rm_weight="prev")
    me = _hks_file("totalme10", "daily", "size").shift(1)
    r = _hks_file("ret10", "daily", "size")
    rows.append(dict(item="rm_weight='prev' = previous-row weights (option)", value="",
                     ok=bool(np.allclose(rp["mkt_d"].values[1:], ((r * me).sum(axis=1) / me.sum(axis=1)).values[1:], rtol=0, atol=0))))
    record(rows, "p5_hks_rm_weight.csv")
    bad = [x for x in rows if not x["ok"]]
    assert not bad, bad


def test_console_encoding():
    """cp949 출력 인코딩을 강제한 자식 프로세스에서 유니코드 기호를 쓴다. 대조(utf8_console 없음)는 UnicodeEncodeError 로 멈춰야 하고,
    utf8_console() 뒤에는 표준 출력·오류 모두 끝까지 쓰고 utf-8 로 읽혀야 한다."""
    env = dict(os.environ, PYTHONIOENCODING="cp949")
    here = str(WORK / "pipeline" / "tests")
    msg = "AssertionError: b_D − b_R ≥ 0 × 1e-12 → FAIL"
    body = f"import sys; sys.path.insert(0, {here!r}); {{pre}}print({msg!r}); sys.stderr.write({msg!r} + '\\n'); print('END')"
    ctrl = subprocess.run([sys.executable, "-c", body.format(pre="")], env=env, capture_output=True)
    fixed = subprocess.run([sys.executable, "-c", body.format(pre="import common; common.utf8_console(); ")], env=env, capture_output=True)
    out = fixed.stdout.decode("utf-8")
    rows = [dict(case="control (cp949, no fix)", returncode=ctrl.returncode,
                 stops=b"UnicodeEncodeError" in ctrl.stderr, ok=ctrl.returncode != 0 and b"UnicodeEncodeError" in ctrl.stderr),
            dict(case="utf8_console()", returncode=fixed.returncode, stops=False,
                 ok=fixed.returncode == 0 and msg in out and out.rstrip().endswith("END") and msg in fixed.stderr.decode("utf-8"))]
    record(rows, "p5_console_encoding.csv")
    bad = [x for x in rows if not x["ok"]]
    assert not bad, (bad, fixed.stderr[-500:])
