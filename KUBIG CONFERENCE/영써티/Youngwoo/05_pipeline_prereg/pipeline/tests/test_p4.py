"""[P4] 4단계 준비 작업 테스트.
3번 변동성 조정 첫 21일 버리기
- test_volscale_drop      : drop = bfill 계산의 결측 없는 부분 그대로, 길이 len − 21, bfill 은 3단계 식과 비트 동일
- test_regime_view_drop   : 버린 날은 사후 라벨 −1, v = 첫 21일을 뺀 날 중 현재 국면 날의 z 평균, 특징은 잘린 z̃ 로 만든 것과 같음
- test_v5_static_unchanged: baseline_v4 대 v5 에서 β, σ, Q, λ, μ̄, y, Rm 이 비트 동일 (정적 부분은 학습창의 모든 날)
- test_leak_v5            : 주 사양(drop)에서 미래 자료를 바꿔도 리밸런싱 시점 산출이 같음
4번 이동창
- test_window_ge_length   : window_days ≥ 전체 길이 → 확장창(baseline_v5 capw_nc2 재실행)과 차이 0
- test_window_leak_and_past: window 504일. 미래를 바꿔도, 창 밖 과거를 바꿔도 같음. 창 안 하루를 바꾸면 달라짐(검사가 유효한지)
5번 가속
- test_jm_numba_bitwise   : 무작위 입력에서 L·DP 결과가 python 과 비트 동일, regime_view 전 항목 동일
6번 미국 HKS 로더
- test_hks_panel_rule_toy : 작은 가상 원자료로 패널 시작 규칙(끝까지 계속 충족, 수익률 결측 = 미충족, 제외, 가장 늦은 달)
- test_hks_loader         : 실제 파일. 50개 이름, 패널 구간 결측 0, 일별·월별 달 일치, 남은 팩터는 첫 충족 달부터 끝까지 충족.
  (수익률의 평균·분산·상관은 계산하지 않는다)
"""
import numpy as np
import pandas as pd

from common import BASE_V4, BASE_V5, ROOT, SPECS, maxdiff, new_run, pool, record, require
from pipeline.config import SPEC_MAIN
from pipeline.data import hks_names, hks_panel, hks_raw, load_data, load_hks
from pipeline.regime import FEATURES, _loss_dp_python, regime_params, regime_view, volscale
from pipeline.run import fit_views, prep, step

LEAK_KEYS = ["beta", "sd", "Q", "lam_e", "v", "mu", "vV", "s_last", "m01", "obj", "bull"]


# ---------------- 3번 ----------------
def test_volscale_drop():
    rng = np.random.default_rng(0)
    rows = []
    for n in (60, 300, 2533):
        z = pd.Series(rng.standard_t(5, n), index=pd.bdate_range("2016-07-01", periods=n))
        old = z / np.sqrt((z ** 2).ewm(halflife=63, min_periods=21).mean().shift(1)).bfill()      # 3단계 식 그대로
        b = volscale(z, 63, 21, "bfill")
        d = volscale(z, 63, 21, "drop")
        raw = z / np.sqrt((z ** 2).ewm(halflife=63, min_periods=21).mean().shift(1))
        rows.append(dict(n=n, bfill_vs_old=maxdiff(b.values, old.values), drop_len=len(d), drop_first=str(d.index[0].date()),
                         drop_vs_raw=maxdiff(d.values, raw.iloc[21:].values), drop_nan=int(d.isna().sum()),
                         raw_nan_first21=int(raw.iloc[:21].isna().sum())))
    record(rows, "p4_volscale_drop.csv")
    for r in rows:
        assert r["bfill_vs_old"] == 0 and r["drop_vs_raw"] == 0 and r["drop_nan"] == 0 and r["raw_nan_first21"] == 21
        assert r["drop_len"] == r["n"] - 21


def test_regime_view_drop():
    rng = np.random.default_rng(1)
    rows = []
    for i in range(6):
        n = int(rng.integers(300, 2600))
        z = pd.Series(rng.standard_t(4, n) + 0.3 * np.sign(np.sin(np.arange(n) / rng.integers(40, 200))))
        par = regime_params(SPEC_MAIN, want_s=True)                    # drop
        r = regime_view((z, par))
        s = r["s"]
        v_manual = z.values[s == s[-1]].mean()
        zf = volscale(z, 63, 21, "drop")
        X = FEATURES["symfeat7"](zf).values
        X = (X - X.mean(0)) / X.std(0)
        from pipeline.regime import jm_best
        s2, obj2, _, _ = jm_best(X, 10.0, seed=0, ncand=2)
        rows.append(dict(n=n, n_drop=r["n_drop"], first21_all_minus1=bool((s[:21] == -1).all()), rest_labelled=bool((s[21:] >= 0).all()),
                         len_equal=len(s) == n, v_diff=abs(v_manual - r["v"]), path_equal=bool(np.array_equal(s2, s[21:])),
                         obj_diff=abs(obj2 - r["obj"])))
    record(rows, "p4_regime_view_drop.csv")
    for r in rows:
        assert r["n_drop"] == 21 and r["first21_all_minus1"] and r["rest_labelled"] and r["len_equal"]
        assert r["v_diff"] == 0 and r["path_equal"] and r["obj_diff"] == 0


def test_v5_static_unchanged():
    rows = []
    for name in ("capw_nc2", "capw_nc10", "base_nc2", "base_nc10"):
        require(BASE_V4 / name / "oos_dump.npz", BASE_V5 / name / "oos_dump.npz")
        a = np.load(BASE_V4 / name / "oos_dump.npz", allow_pickle=True)
        b = np.load(BASE_V5 / name / "oos_dump.npz", allow_pickle=True)
        for k in ("beta", "sd", "Q", "lam_e", "mu", "y", "mkt_next"):
            rows.append(dict(run=name, item=k, max_abs_diff=maxdiff(a[k], b[k])))
        ia = np.load(BASE_V4 / name / "is_dump.npz", allow_pickle=True)
        ib = np.load(BASE_V5 / name / "is_dump.npz", allow_pickle=True)
        for k in ("Qf", "lam_f", "pos", "beta", "sd"):
            rows.append(dict(run=name, item=f"is.{k}", max_abs_diff=maxdiff(ia[k], ib[k])))
        rows.append(dict(run=name, item="is.S_all first 21 days == -1 (v5)", max_abs_diff=float((ib["S_all"][:21] != -1).sum())))
    record(rows, "p4_v5_static_unchanged.csv")
    bad = [r for r in rows if r["max_abs_diff"] != 0]
    assert not bad, bad


def _leak_rows(spec, data, t_list, label):
    from test_leak import perturb
    rows = []
    for t in t_list:
        tt = pd.Timestamp(t)
        pres, res = fit_views(data, spec, [tt], pool())
        base = step(data, spec, tt, None, res, pre=pres[0])
        for how, sd in (("noise", 1), ("shuffle", 2)):
            d2 = perturb(data, t, np.random.default_rng(sd), how)
            pres2, res2 = fit_views(d2, spec, [tt], pool())
            pert = step(d2, spec, tt, None, res2, pre=pres2[0])
            md = max([maxdiff(base[k], pert[k]) for k in LEAK_KEYS] + [maxdiff(base["w"][n], pert["w"][n]) for n in base["w"]])
            rows.append(dict(spec=label, t=str(base["t"].date()), perturb=f"future_{how}", train_days=base["n_train"],
                             max_abs_diff_all=md, expect="same", pass_=md == 0.0))
    return rows


def test_leak_v5():
    spec = SPECS["v5_capw_nc2"]
    rows = _leak_rows(spec, load_data(spec), ["2019-12", "2022-12", "2026-03"], "v5_capw_nc2")
    record(rows, "p4_leak_v5.csv")
    bad = [r for r in rows if not r["pass_"]]
    assert not bad, bad


# ---------------- 4번 ----------------
def test_window_ge_length():
    require(BASE_V5 / "capw_nc2" / "oos_dump.npz")
    a, b = new_run("v5_capw_nc2"), new_run("v5_capw_nc2_window_long")
    rows = [dict(item=f"oos.{k}", max_abs_diff=maxdiff(a["dump"][k], b["dump"][k]))
            for k in ("beta", "sd", "Q", "lam_e", "v", "mu", "vV", "y", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2", "W", "W_raw")]
    rows.append(dict(item="strategy_returns", max_abs_diff=maxdiff(a["returns"].values, b["returns"].values)))
    rows += [dict(item=f"is.{k}", max_abs_diff=maxdiff(a["is_"][k], b["is_"][k])) for k in ("S_all", "m01", "means", "Qf", "lam_f")]
    record(rows, "p4_window_ge_length.csv")
    bad = [r for r in rows if r["max_abs_diff"] != 0]
    assert not bad, bad


def _perturb_past(data, first_day, rng, inside=False):
    """창 첫날(first_day) 이전의 일별 자료와, 그 날이 속한 달 이전의 월별 자료를 잡음으로 바꾼다.
    inside=True: 대신 창 안의 하루(창 첫날 + 10거래일)의 일별 롱숏 한 칸만 바꾼다(검사가 유효한지 확인용)."""
    d2 = data.copy()
    if inside:
        day = d2.ls_d.index[d2.ls_d.index.get_loc(first_day) + 10]
        d2.ls_d.loc[day, d2.ls_d.columns[0]] += 0.05
        return d2
    m0 = first_day.to_period("M").to_timestamp()
    for attr, cut in (("ls_d", d2.ls_d.index < first_day), ("mkt_d", d2.mkt_d.index < first_day),
                      ("ls_m", d2.ls_m.index < m0), ("mkt_m", d2.mkt_m.index < m0), ("bm_m", d2.bm_m.index < m0)):
        x = getattr(d2, attr)
        x.loc[cut] = rng.standard_normal(x.loc[cut].shape) * float(np.nanstd(x.values)) * 5
    return d2


def test_window_leak_and_past():
    W = 504
    spec = SPECS["v5_capw_nc2"].with_(window_days=W)
    data = load_data(spec)
    rows = _leak_rows(spec, data, ["2019-12", "2022-12", "2026-03"], f"v5_capw_nc2_w{W}")
    for t in ["2019-12", "2022-12", "2026-03"]:
        tt = pd.Timestamp(t)
        t_end, tr, *_ = prep(data, tt, W)
        assert len(tr) == W
        pres, res = fit_views(data, spec, [tt], pool())
        base = step(data, spec, tt, None, res, pre=pres[0])
        for label, d2, expect in (("past_outside_window", _perturb_past(data, tr[0], np.random.default_rng(3)), "same"),
                                  ("one_day_inside_window", _perturb_past(data, tr[0], None, inside=True), "different")):
            n_changed = int((d2.ls_d.values != data.ls_d.values).any(axis=1).sum())
            pres2, res2 = fit_views(d2, spec, [tt], pool())
            pert = step(d2, spec, tt, None, res2, pre=pres2[0])
            md = max([maxdiff(base[k], pert[k]) for k in LEAK_KEYS] + [maxdiff(base["w"][n], pert["w"][n]) for n in base["w"]])
            rows.append(dict(spec=f"v5_capw_nc2_w{W}", t=str(base["t"].date()), perturb=label, train_days=base["n_train"],
                             window_first_day=str(tr[0].date()), daily_rows_changed=n_changed, max_abs_diff_all=md, expect=expect,
                             pass_=(md == 0.0) if expect == "same" else (md > 0)))
    record(rows, "p4_window_leak_past.csv")
    bad = [r for r in rows if not r["pass_"]]
    assert not bad, bad


# ---------------- 5번 ----------------
def test_jm_numba_bitwise():
    from pipeline.jm_numba import loss_dp
    rng = np.random.default_rng(7)
    n_bad = 0
    for i in range(300):
        T = int(rng.integers(30, 3000))
        X = rng.standard_normal((T, 7)) * rng.uniform(0.1, 5, 7)
        if i % 2:
            X = np.asfortranarray(X)
        th = rng.standard_normal((2, 7))
        lam = float(rng.choice([0.0, 1.0, 10.0, 50.0]))
        a, oa = _loss_dp_python(X, th, lam)
        b, ob = loss_dp(X, th, lam)
        n_bad += int(not (np.array_equal(a, b) and oa == ob and a.dtype == b.dtype))
    n_bad_rv = 0
    for i in range(20):
        z = pd.Series(rng.standard_t(4, int(rng.integers(200, 2600))))
        for w in ("bfill", "drop"):
            sp = SPEC_MAIN.with_(vs_warmup=w)
            ra = regime_view((z, regime_params(sp.with_(jm_engine="python"), True)))
            rb = regime_view((z, regime_params(sp.with_(jm_engine="numba"), True)))
            n_bad_rv += int(not all(np.array_equal(np.asarray(ra[k]), np.asarray(rb[k]))
                                    for k in ("v", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2", "s", "n_fb")))
    record([dict(loss_dp_cases=300, loss_dp_mismatch=n_bad, regime_view_cases=40, regime_view_mismatch=n_bad_rv)], "p4_jm_numba_bitwise.csv")
    assert n_bad == 0 and n_bad_rv == 0


# ---------------- 6번 ----------------
def _toy_raw():
    """팩터 4개 × 8개월, 달마다 거래일 3일. 기대: A 첫 충족 3월, B 6월(5월 수익률 결측), C 제외(끝달 종목 9), D 1월.
    패널 시작 = 6월 (B)."""
    days = pd.DatetimeIndex([pd.Timestamp(2000, m, d) for m in range(1, 9) for d in (3, 10, 20)])
    cols = list("ABCD")
    n1 = pd.DataFrame(20.0, index=days, columns=cols)
    n10 = n1.copy()
    r1 = pd.DataFrame(0.01, index=days, columns=cols)
    r10 = r1.copy()
    n1.loc[:"2000-02-28", "A"] = 5                                   # A: 1~2월 종목 수 미달
    n10.loc["2000-02-01":"2000-02-28", "A"] = 20
    n1.loc["2000-03-20", "B"] = 3                                    # B: 3월 말 미달
    r10.loc["2000-05-10", "B"] = np.nan                              # B: 5월 일별 수익 결측 (종목 수는 충족)
    n10.loc["2000-08-20", "C"] = 9                                   # C: 끝달 말 미달 → 제외
    n1.loc["2000-04-10", "D"] = 1                                    # D: 월중(월말 아님) 미달은 무시
    months = pd.date_range("2000-01-01", periods=8, freq="MS")
    r1m = pd.DataFrame(0.02, index=months, columns=cols)
    r10m = r1m.copy()
    return dict(n1_d=n1, n10_d=n10, r1_d=r1, r10_d=r10, r1_m=r1m, r10_m=r10m)


def test_hks_panel_rule_toy():
    raw = _toy_raw()
    P = hks_panel(10, raw)
    t = P["table"].set_index("factor")
    got = {f: (None if t.loc[f, "excluded"] else f"{t.loc[f, 'first_ok_month']:%Y-%m}") for f in "ABCD"}
    exp = {"A": "2000-03", "B": "2000-06", "C": None, "D": "2000-01"}
    rows = [dict(factor=f, got=got[f], expected=exp[f]) for f in "ABCD"]
    rows.append(dict(factor="panel_start", got=f"{P['panel_start']:%Y-%m}", expected="2000-06"))
    P5 = hks_panel(5, raw)                                           # 기준 5: A 는 1월부터 충족(5 ≥ 5), C 도 충족(9 ≥ 5)
    rows.append(dict(factor="min_n5:A", got=f"{P5['table'].set_index('factor').loc['A', 'first_ok_month']:%Y-%m}", expected="2000-01"))
    rows.append(dict(factor="min_n5:C_excluded", got=str(bool(P5['table'].set_index('factor').loc['C', 'excluded'])), expected="False"))
    record(rows, "p4_hks_panel_rule_toy.csv")
    bad = [r for r in rows if r["got"] != r["expected"]]
    assert not bad, bad


def test_hks_loader():
    require(ROOT / "work/data/us/hks/daily/ret10_size.csv", ROOT / "work/data/us/hks/hks_anomaly_map.csv")
    names = hks_names()
    raw = hks_raw(names)
    P = hks_panel(10, raw)
    data = load_hks(None, 10, raw, P)
    ok = P["month_ok"]["ok"]
    t = P["table"].set_index("factor")
    kept_ok = all(ok.loc[t.loc[f, "first_ok_month"]:, f].all() for f in P["factors"])
    kept_prev_fail = all((t.loc[f, "first_ok_month"] == ok.index[0]) or (not ok.loc[:t.loc[f, "first_ok_month"], f].iloc[-2])
                         for f in P["factors"])
    excl_fail_last = all(not ok[f].iloc[-1] for f in t.index[t.excluded])
    dmonths = data.ls_d.index.to_period("M").unique().to_timestamp()
    rows = [dict(item="names", value=len(names), ok=len(names) == 50),
            dict(item="factors kept", value=len(P["factors"]), ok=data.ls_d.shape[1] == len(P["factors"])),
            dict(item="panel start = latest first-ok among kept", value=f"{P['panel_start']:%Y-%m}",
                 ok=P["panel_start"] == t.loc[P["factors"], "first_ok_month"].max()),
            dict(item="kept: ok from first-ok month to end", value=kept_ok, ok=kept_ok),
            dict(item="kept: month before first-ok fails", value=kept_prev_fail, ok=kept_prev_fail),
            dict(item="excluded: last month fails", value=excl_fail_last, ok=excl_fail_last),
            dict(item="daily NaN in panel", value=int(data.ls_d.isna().sum().sum()), ok=not data.ls_d.isna().any().any()),
            dict(item="monthly NaN in panel", value=int(data.ls_m.isna().sum().sum()), ok=not data.ls_m.isna().any().any()),
            dict(item="daily months == monthly index", value=len(dmonths), ok=bool(dmonths.equals(data.ls_m.index))),
            dict(item="monthly index = month start", value=str(data.ls_m.index[0].date()), ok=bool((data.ls_m.index.day == 1).all())),
            dict(item="Rm aligned", value=len(data.mkt_d), ok=data.mkt_d.index.equals(data.ls_d.index) and data.mkt_m.index.equals(data.ls_m.index)),
            dict(item="ls_d = p10 − p1 (one day spot check)", value="",
                 ok=bool(np.array_equal(data.ls_d.iloc[100].values,
                                        (raw["r10_d"].loc[data.ls_d.index[100], P["factors"]] - raw["r1_d"].loc[data.ls_d.index[100], P["factors"]]).values)))]
    record(rows, "p4_hks_loader.csv")
    bad = [r for r in rows if not r["ok"]]
    assert not bad, bad
