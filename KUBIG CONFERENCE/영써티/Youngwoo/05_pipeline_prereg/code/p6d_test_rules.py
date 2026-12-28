r"""[P6d] 부속 결정 A3 규칙 시험 (만든 입력). 기준 분포를 계산하지 않는다.

  A. verify_grade.grade: 세 등급(통과(비트) / 통과(허용 오차) / 불통과)과 판정 불가. 6b 형식 기록(데스크톱) 포함.
  B. p6_merge.merge: 겹침 대조(기준 값 우선, 차이 보고, 초과·겹침 없음 → 판정 칸 제외), A2 불통과 행 제외, ref·bit 불일치 시 멈춤.
  C. p6_merge.tie_proximity: 동점 근접 표시.
  D. p6_run: 재현 확인 등급 읽기(다시 판정한 기록 포함), 판정 칸 막기, 겹침 대조 회차 8개를 맨 앞에.
     (results/verify_machine 에 시험용 ZZTEST_*.json 을 잠깐 만들고 지운다)
사용 (work 폴더에서): python code\p6d_test_rules.py      출력: results/p6d/tests/test_rules.csv
"""
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import verify_grade as G  # noqa: E402
from p6_merge import merge, tie_proximity  # noqa: E402
from p6_run import GEN_ID, OUT, SCN  # noqa: E402

DESKTOP = WORK.parent / "team/DESKTOP/DESKTOP_20261223_185615.json"
NV_C1 = OUT / "dist/stats_NV_c1_c_t0.5_d105.csv"
RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append(dict(test=name, result="PASS" if ok else "FAIL", detail=str(detail)[:300]))
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


# ---------------------------------------------------------------- A. 판정 등급
def rec_bit():
    reps = {r: dict(max=0.0, n_stats=436, n_diff=0, worst=[], diffs={"full.joint.bT_R": 0.0, "kappa.rt_is": 0.0, "n_fallback": 0.0},
                    int_cols=["n_fallback"]) for r in G.REPS}
    return dict(tests=dict(returncode=0, n=48, passed=48, skipped=0, failed=0, not_passed=[]), test_details={},
                baseline_max_abs_diff=0.0, baseline_all={"Q": 0.0, "s_last": 0.0, "bull": 0.0}, reps_max_abs_diff=0.0, reps=reps)


def rec_tol():
    r = rec_bit()
    np_ = [dict(module="test_repro", test="test_repro_v5_capw_nc2", status="FAIL", error="…"),
           dict(module="test_p5", test="test_axis_groups_korea_unchanged", status="FAIL", error="…")]
    r["tests"].update(returncode=1, passed=46, failed=2, not_passed=np_)
    r["test_details"] = {"test_repro_v5_capw_nc2": dict(max=8.2e-12), "test_axis_groups_korea_unchanged": dict(max=2.3e-13)}
    r["baseline_max_abs_diff"] = 5.5e-12
    r["baseline_all"] = {"Q": 4.9e-13, "obj": 5.5e-12, "s_last": 0.0, "bull": 0.0, "t": 0.0}
    for k in G.REPS:
        r["reps"][k].update(max=7.5e-10, diffs={"full.eta.y.t6": 7.5e-10, "full.joint.bT_R": 3e-11, "kappa.rt_is": 1e-12, "n_fallback": 0.0})
    r["reps_max_abs_diff"] = 7.5e-10
    return r


def test_grade():
    cat = G.baseline_categorical()
    check("A0 기준 덤프의 정수·범주형 항목 9개", len(cat) == 9 and "s_last" in cat and "is.S_all" in cat, cat)
    g = G.grade(rec_bit())
    check("A1 비트 통과 기록 → 통과(비트)", g["verdict"] == G.BIT, g["verdict"])
    g = G.grade(rec_tol())
    check("A2 허용 오차 기록 → 통과(허용 오차)", g["verdict"] == G.TOL, g["notes"])

    cases = []
    r = rec_tol(); r["test_details"]["test_repro_v5_capw_nc2"]["max"] = 2e-10
    cases.append(("A3 테스트 차이 2e-10 > 1e-10 → 불통과", r))
    r = rec_tol(); r["tests"]["not_passed"].append(dict(module="test_simulate", test="test_bbdm_reproducible", status="FAIL"))
    r["tests"].update(passed=45, failed=3)
    cases.append(("A4 허용 대상 밖 테스트 실패 → 불통과", r))
    r = rec_tol(); r["tests"]["not_passed"].append(dict(module="test_p4", test="test_hks_loader", status="SKIP"))
    r["tests"].update(passed=45, skipped=1)
    cases.append(("A5 SKIP 1 → 불통과", r))
    r = rec_tol(); r["baseline_all"]["s_last"] = float("inf")
    cases.append(("A6 baseline 정수 항목(s_last) 다름 → 불통과", r))
    r = rec_tol(); r["baseline_all"]["W"] = 2e-10
    cases.append(("A7 baseline 실수 항목 2e-10 → 불통과", r))
    r = rec_tol(); r["reps"]["17"]["diffs"]["full.eta.y.t6"] = 2e-8; r["reps"]["17"]["max"] = 2e-8
    cases.append(("A8 회차 통계 2e-8 > 1e-8 → 불통과", r))
    r = rec_tol(); r["reps"]["0"]["diffs"]["pre2026.joint.dR5"] = 2e-10
    cases.append(("A9 결합 통계 2e-10 > 1e-10 → 불통과", r))
    r = rec_tol(); r["reps"]["35"]["diffs"]["kappa.rt_is"] = 5e-10
    cases.append(("A10 κ 5e-10 > 1e-10 → 불통과", r))
    r = rec_tol(); r["reps"]["35"]["diffs"]["n_fallback"] = 1.0; r["reps"]["35"]["max"] = 1.0
    cases.append(("A11 회차 정수 결과 다름 → 불통과", r))
    for name, r in cases:
        g = G.grade(r)
        check(name, g["verdict"] == G.FAIL, g["verdict"])

    # 6b 형식(가장 큰 5개만): 결합 통계·κ 를 가릴 수 없는 경우 → 판정 불가
    r = rec_tol()
    for k in G.REPS:
        x = r["reps"][k]
        del x["diffs"]
        x["worst"] = [[9e-10, "full.eta.y.t6"], [8e-10, "full.eta.S.t6"], [7e-10, "full.eta.T.t6"], [6e-10, "full.eta.M.t6"], [5e-10, "x"]]
    g = G.grade(r)
    check("A12 6b 형식, 5번째 차이 5e-10 > 1e-10 → 판정 불가", g["verdict"] == G.UNDET and g["conds"][3] is None, g["notes"])
    r["reps"]["0"]["worst"][0] = [3e-10, "full.joint.SR_T_D5"]
    g = G.grade(r)
    check("A13 6b 형식, 목록 안 결합 통계 3e-10 → 불통과", g["verdict"] == G.FAIL, g["verdict"])

    # 데스크톱 기록(6b 형식): 테스트 세부가 없어 판정 불가 → 세부 파일을 주면 등급이 난다
    if DESKTOP.exists():
        rec = json.load(open(DESKTOP, encoding="utf-8"))
        g = G.grade(rec)
        check("A14 데스크톱 기록 그대로 → 판정 불가(조건 1만 가릴 수 없음)",
              g["verdict"] == G.UNDET and g["conds"][1] is None and all(g["conds"][i] is True for i in (2, 3, 4)), g["conds"])
        td = Path(tempfile.mkdtemp(prefix="p6d_tests_"))
        try:
            fails = [x["test"] for x in rec["tests"]["not_passed"]]
            for t in fails:
                pd.DataFrame([dict(run="x", item="oos.obj", max_abs_diff=8.2e-12), dict(run="x", item="oos.Q", max_abs_diff=0.0)]
                             ).to_csv(td / G.test_detail_file(t), index=False)
            g = G.grade(rec, tests_dir=td)
            check("A15 데스크톱 기록 + 세부 파일(만든 값 8.2e-12) → 통과(허용 오차)", g["verdict"] == G.TOL, g["notes"][0])
            pd.DataFrame([dict(run="x", item="oos.obj", max_abs_diff=3e-10)]).to_csv(td / G.test_detail_file(fails[0]), index=False)
            g = G.grade(rec, tests_dir=td)
            check("A16 데스크톱 기록 + 세부 파일(만든 값 3e-10) → 불통과", g["verdict"] == G.FAIL, g["notes"][0])
        finally:
            shutil.rmtree(td, ignore_errors=True)
    else:
        check("A14 데스크톱 기록 파일", False, f"{DESKTOP} 없음")

    check("A17 6b·6c 기록의 '통과' → verify 표시 통과(비트)", G.verdict_label("통과") == "통과(비트)")
    check("A18 통과(허용 오차) → verify 표시 통과(허용오차)", G.verdict_label(G.TOL) == "통과(허용오차)")


# ---------------------------------------------------------------- B. 합치기·겹침 대조
def fake(base, gen, cell, rep, **meta):
    r = dict(base)
    r.update(gen=gen, cell=cell, scn=SCN[cell], rep=rep, seed=90_000_000 + 1_000_000 * GEN_ID[gen] + 10_000 * cell + rep)
    r.update(meta)
    return r


def write(dirp, rows):
    d = pd.DataFrame(rows)
    for (g, c, s), part in d.groupby(["gen", "cell", "scn"]):
        part.sort_values("rep").to_csv(Path(dirp) / f"stats_{g}_c{c}_{s}.csv", index=False, float_format="%.17g")


def test_merge():
    ref = pd.read_csv(NV_C1, float_precision="round_trip").to_dict("records")
    assert len(ref) == 8 and all(r["machine"] == "REF-5600H" for r in ref)
    root = Path(tempfile.mkdtemp(prefix="p6d_merge_"))
    try:
        dirs = {k: root / k for k in ("REF", "TOLOK", "TOLBAD", "TOLNONE", "FAILM", "BITM")}
        for p in dirs.values():
            p.mkdir()
        write(dirs["REF"], ref)                                   # 기준 컴퓨터 NV 칸 1 rep 0~7 (verify 열 없음 = 6c 전 행)
        b0 = ref[0]
        tok = dict(machine="TOLOK", verify="통과(허용오차):TOLOK_x.json")
        rows = []
        for r in ref:                                              # 겹침 대조: 1e-12 만큼 다름 (기준 안)
            x = dict(r, **tok, overlap_check=True)
            x["full.eta.y.t6"] = r["full.eta.y.t6"] + 1e-12
            rows.append(x)
        rows += [fake(b0, "BBdm", 0, i, **tok, overlap_check=False) for i in range(2)]
        write(dirs["TOLOK"], rows)
        tbad = dict(machine="TOLBAD", verify="통과(허용오차):TOLBAD_x.json")
        rows = []
        for r in ref:                                              # 하나가 결합 통계에서 2e-10 다름 (기준 넘음)
            x = dict(r, **tbad, overlap_check=True)
            if r["rep"] == 3:
                x["full.joint.bT_diff"] = r["full.joint.bT_diff"] + 2e-10
            rows.append(x)
        rows += [fake(b0, "BBdm", 5, 0, **tbad), fake(b0, "NV", 9, 0, **tbad)]   # 판정 칸 1, 보조 칸 1
        write(dirs["TOLBAD"], rows)
        write(dirs["TOLNONE"], [fake(b0, "BBdm", 6, 0, machine="TOLNONE", verify="통과(허용오차):TOLNONE_x.json")])   # 겹침 없음
        fm = dict(machine="FAILM", verify="불통과:FAILM_x.json")
        write(dirs["FAILM"], [fake(b0, "BBdm", 1, 0, **fm), fake(b0, "BB", 0, 0, **fm)])
        write(dirs["BITM"], [dict(ref[0], machine="BITM", verify="통과(비트):BITM_x.json")])   # 기준과 비트 단위로 같음

        res = merge("dist", [str(p) for p in dirs.values()], write=True, include_local=False, report_dir=root / "rep",
                    out_dir=root / "merged", verbose=False)
        rows = res["rows"]
        check("B1 멈추지 않음(불일치·시드 오류 없음)", not res["stopped"] and not res["conflicts"] and not res["badseed"])
        check("B2 겹친 회차는 기준 컴퓨터 값을 씀", all(rows[("NV", 1, r)]["machine"] == "REF-5600H" for r in range(8)))
        mo = res["machine_ok"]
        check("B3 TOLOK 겹침 대조 통과 → 판정 칸 사용", mo.get("TOLOK") is True and rows[("BBdm", 0, 0)]["machine"] == "TOLOK")
        check("B4 TOLBAD 겹침 대조 초과(결합 통계 2e-10) → 판정 칸 제외",
              mo.get("TOLBAD") is False and ("BBdm", 5, 0) not in rows, res["excluded"])
        check("B5 TOLBAD 보조 칸 행은 사용", rows.get(("NV", 9, 0), {}).get("machine") == "TOLBAD")
        check("B6 TOLNONE 겹친 회차 없음 → 판정 칸 제외", mo.get("TOLNONE") is False and ("BBdm", 6, 0) not in rows)
        check("B7 FAILM 판정 칸 행 제외(A2), 보조 칸 행 사용",
              ("BBdm", 1, 0) not in rows and rows.get(("BB", 0, 0), {}).get("machine") == "FAILM")
        ov = res["overlap"]
        o = ov[ov.machine == "TOLOK"]
        check("B8 TOLOK 겹침 최대 차이 보고(1e-12 수준)", len(o) == 8 and 0 < o.max_abs_diff.max() < 2e-12, o.max_abs_diff.max())
        o = ov[ov.machine == "TOLBAD"]
        check("B9 TOLBAD 결합 통계 최대 차이 보고(2e-10 수준)", 1.5e-10 < o.key_max_abs_diff.max() < 2.5e-10, o.key_max_abs_diff.max())
        M = res["machines"].set_index("machine")
        check("B10 컴퓨터별 표: 회차 수·등급·겹침 최대", M.loc["REF-5600H", "reps_used"] == 8 and M.loc["TOLOK", "reps_used_judge"] == 2
              and M.loc["TOLBAD", "excluded_judge_rows"] == 9 and M.loc["TOLNONE", "tiers"] == "tol"
              and M.loc["TOLNONE", "excluded_judge_rows"] == 1, M[["tiers", "reps_used", "overlap_n", "overlap_max"]].to_dict())
        mf = pd.read_csv(root / "merged/stats_BBdm_c0_sc1.csv")
        check("B11 합친 파일에 verify 열이 남음", list(mf.verify.unique()) == ["통과(허용오차):TOLOK_x.json"])

        # ref·bit 끼리 다르면 멈춤 (A2 그대로)
        x = dict(ref[1], machine="BITM", verify="통과(비트):BITM_x.json")
        x["full.eta.S"] = ref[1]["full.eta.S"] + 1e-15
        write(dirs["BITM"], [x])
        res = merge("dist", [str(dirs["REF"]), str(dirs["BITM"])], include_local=False, report_dir=root / "rep", verbose=False)
        check("B12 비트 통과 컴퓨터가 기준과 1e-15 다름 → 합치지 않고 멈춤", res["stopped"] and len(res["conflicts"]) == 1)
    finally:
        shutil.rmtree(root, ignore_errors=True)


# ---------------------------------------------------------------- C. 동점 근접
def test_tie():
    base = dict(gen="BBdm", cell=0)
    sims = pd.DataFrame([
        dict(base, rep=0, machine="REF-5600H", verify=np.nan, a=1.0 + 5e-7, d2_loo=3.0),
        dict(base, rep=1, machine="REF-5600H", verify=np.nan, a=2.0, d2_loo=5.0 + 1e-7),
        dict(base, rep=2, machine="SJY", verify="통과(허용오차):f", a=1.0 + 5e-7, d2_loo=7.0),
        dict(base, rep=3, machine="SJY", verify="통과(허용오차):f", a=0.5, d2_loo=9.0),
        dict(base, rep=4, machine="JHP", verify="통과(비트):f", a=1.0, d2_loo=1.0),
    ])
    t = tie_proximity(sims, {"a": 1.0, "d2_loo": 5.0})
    stats = sorted((h["rep"], h["stat"]) for h in t["hits"])
    check("C1 허용 오차 회차의 단일 통계 근접(5e-7 < 1e-6)만 셈, 기준·비트 회차는 세지 않음", (2, "a") in stats and (0, "a") not in stats
          and (4, "a") not in stats, stats)
    check("C2 결합 d² 근접은 허용 오차 회차가 든 칸이면 모든 회차를 셈", (1, "d2_loo") in stats, stats)
    check("C3 다시 계산할 회차 = 허용 오차 회차 (rep 2, 3)", t["rerun"] == [("BBdm", 0, 2), ("BBdm", 0, 3)], t["rerun"])
    t0 = tie_proximity(sims, {"a": 10.0, "d2_loo": 50.0})
    check("C4 근접 없음 → '컴퓨터 차이로 판정 백분위가 바뀔 수 없음'", t0["n"] == 0 and "바뀔 수 없음" in t0["message"], t0["message"])
    t1 = tie_proximity(sims[sims.machine != "SJY"], {"a": 1.0 + 5e-7, "d2_loo": 5.0})
    check("C5 허용 오차 회차가 없는 칸 → 0건", t1["n"] == 0, t1["message"])


# ---------------------------------------------------------------- D. p6_run: 등급 읽기, 판정 칸 막기, 겹침 대조 회차
def test_run():
    import os
    import p6_run as P
    vd = WORK / "results/verify_machine"
    vd.mkdir(parents=True, exist_ok=True)
    made = []
    old_env = {k: os.environ.get(k) for k in ("P6_THREADS_REF", "P6_PIN1", "MKL_CBWR")}
    try:
        os.environ["P6_THREADS_REF"] = "1"
        os.environ.pop("P6_PIN1", None)
        os.environ.pop("MKL_CBWR", None)
        base = dict(threads_ref=True, threads1=False, cbwr="")
        for name, rec in (("ZZTEST_TOL_20990101_000000.json", dict(base, machine="ZZTEST_TOL", verdict="불통과", started="20990101_000000")),
                          ("ZZTEST_TOL_20990101_000000_rejudge_20990102_000000.json",
                           dict(base, machine="ZZTEST_TOL", verdict=G.TOL, started="20990101_000000", judged_at="20990102_000000")),
                          ("ZZTEST_UND_20990101_000000.json", dict(base, machine="ZZTEST_UND", verdict=G.UNDET, started="20990101_000000"))):
            f = vd / name
            json.dump(rec, open(f, "w", encoding="utf-8"), ensure_ascii=False)
            made.append(f)
        v = P.machine_verdict("ZZTEST_TOL")
        check("D1 다시 판정한 기록(judged_at 이 더 늦음)을 씀 → 통과(허용오차)", v.startswith("통과(허용오차):ZZTEST_TOL_20990101_000000_rejudge"), v)
        check("D2 기준 컴퓨터 6c 기록('통과') → 통과(비트)", P.machine_verdict("REF-5600H").startswith("통과(비트):"), P.machine_verdict("REF-5600H"))
        vu = P.machine_verdict("ZZTEST_UND")
        check("D3 판정 불가 기록 → 불통과 표시", vu.startswith("불통과:"), vu)
        os.environ.pop("P6_THREADS_REF")
        check("D4 스레드 옵션이 다르면 기록을 세지 않음 → 없음", P.machine_verdict("ZZTEST_TOL") == "없음")
        os.environ["P6_THREADS_REF"] = "1"
        sel = json.load(open(OUT / "calib/selection.json"))
        T = P.dist_tasks(sel)
        st = dict(machine="ZZTEST_TOL", verify=v)
        nv = P.filter_tasks(T, ["NV"], P.parse_scen("1-8"))
        P.guard_judge(nv, st)
        x = P.add_overlap(nv, T, st)
        check("D5 허용 오차 + NV 판정 칸 → NV 칸 1 rep 0~7 이 맨 앞, overlap_check 표시, 중복 없음",
              [(t["gen"], t["cell"], t["rep"]) for t in x[:8]] == [("NV", 1, r) for r in range(8)] and all(t["overlap_check"] for t in x[:8])
              and len(x) == 800 and not any(t["overlap_check"] for t in x[8:]), (len(x), x[0]["rep"]))
        bb = P.filter_tasks(T, ["BBdm"], P.parse_scen("0-4"))
        x = P.add_overlap(bb, T, st)
        check("D6 허용 오차 + BB-dm 판정 칸 → NV Sc1 rep 36~43 8회가 맨 앞", [(t["gen"], t["cell"], t["rep"]) for t in x[:8]]
              == [("NV", 0, r) for r in range(36, 44)] and len(x) == 508)
        aux = P.filter_tasks(T, ["NV", "BBdm"], P.parse_scen("9"))
        check("D7 보조 칸만이면 겹침 대조 없음", P.add_overlap(aux, T, st) == aux)
        stb = dict(machine="REF-5600H", verify=P.machine_verdict("REF-5600H"))
        check("D8 비트 통과면 겹침 대조 없음", P.add_overlap(bb, T, stb) == bb)
        try:
            P.guard_judge(bb, dict(machine="ZZTEST_UND", verify=vu))
            check("D9 불통과 컴퓨터의 판정 칸 실행을 막음", False)
        except SystemExit:
            check("D9 불통과 컴퓨터의 판정 칸 실행을 막음", True)
    finally:
        for f in made:
            f.unlink(missing_ok=True)
        for k, val in old_env.items():
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    snap = copy.deepcopy(sorted(p.name for p in (OUT / "dist").glob("*.csv")))
    test_grade()
    test_merge()
    test_tie()
    test_run()
    assert sorted(p.name for p in (OUT / "dist").glob("*.csv")) == snap, "results/p6/dist 가 바뀌었다"
    od = WORK / "results/p6d/tests"
    od.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(RESULTS).to_csv(od / "test_rules.csv", index=False, encoding="utf-8")
    n_fail = sum(r["result"] == "FAIL" for r in RESULTS)
    print(f"\n{len(RESULTS)}개 중 PASS {len(RESULTS) - n_fail}, FAIL {n_fail}  → {od / 'test_rules.csv'}")
    sys.exit(1 if n_fail else 0)
