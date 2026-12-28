r"""[P6d] 재현 확인 판정 규칙 (부속 결정 A3). verify_machine.py, p6_run.py, p6_merge.py 가 같이 쓴다.

판정 세 등급
  통과(비트)       : A2 그대로. 테스트 48개 모두 PASS(SKIP·FAIL 0), baseline_v5 capw_nc2 최대 차이 0, NV Sc1 rep 0·17·35 최대 차이 0.
  통과(허용 오차)  : 아래 네 조건을 모두 만족.
    1. 테스트: FAIL 이 test_repro_* 와 test_axis_groups_korea_unchanged(저장된 실수 값 비교)에서만 나고, 그 최대 절대 차이 ≤ 1e-10.
       나머지 테스트는 모두 PASS, SKIP 0.
    2. baseline_v5 capw_nc2: 정수·범주형 항목(국면 등)은 완전히 같고, 실수 항목의 최대 절대 차이 ≤ 1e-10.
    3. NV Sc1 rep 0·17·35: 통계 436개의 최대 절대 차이 ≤ 1e-8. 그중 결합 통계 네 개(6.1, 두 기간)와 κ 는 ≤ 1e-10.
    4. 회차의 정수·범주형 결과는 완전히 같다.
  불통과           : 그 밖.
기록에 정보가 모자라 조건을 가릴 수 없으면 "판정 불가"(다시 계산 필요)를 낸다. 판정 불가는 통과로 치지 않는다.
"""
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parent

BIT, TOL, FAIL, UNDET = "통과(비트)", "통과(허용 오차)", "불통과", "판정 불가(다시 계산 필요)"
# 결과 행 verify 열에 쓰는 표시 (A3: "통과(허용오차):<기록 파일>")
VERIFY_LABEL = {BIT: "통과(비트)", TOL: "통과(허용오차)", FAIL: "불통과", UNDET: "불통과"}

N_TESTS = 48
TOL_TEST = 1e-10
TOL_BASE = 1e-10
TOL_REP = 1e-8
TOL_REP_KEY = 1e-10
TEST_ALLOWED = re.compile(r"^(test_repro_.+|test_axis_groups_korea_unchanged)$")
KEY_STAT = re.compile(r"^(full|pre2026)\.joint\.(bT_diff|bT_R|dR5|SR_T_D5)$|^kappa\.")
REPS = ("0", "17", "35")
N_STATS = 436
REF_DUMP = WORK / "results/baseline_v5/capw_nc2"
# p6b_verify.dump_maxdiff 가 비교하는 OOS 항목 (= pipeline.run.DUMP_KEYS + W, W_raw, mkt_next, t, t_next). IS 는 전 항목.
OOS_COMPARED = ("beta", "sd", "Q", "lam_e", "v", "mu", "vV", "y", "s_last", "m01", "obj", "obj2", "v2", "bull", "bull2",
                "W", "W_raw", "mkt_next", "t", "t_next")


def is_key_stat(name):
    return bool(KEY_STAT.match(str(name)))


def test_detail_file(test):
    """실패 테스트 이름 → results/p5/tests 안의 세부 차이 파일 이름 (pipeline/tests 가 쓰는 이름)."""
    fixed = {"test_axis_groups_korea_unchanged": "p5_axis_groups_korea_unchanged.csv",
             "test_repro_v4_capw_nc2_python_engine": "repro_v4_capw_nc2_python.csv"}
    if test in fixed:
        return fixed[test]
    m = re.match(r"^test_repro_(A|B|CA)_s0_", test)
    if m:
        return f"repro_{m.group(1)}_s0_signaligned.csv"
    m = re.match(r"^test_repro_(v\d_[a-z]+_nc\d+)$", test)
    if m:
        return f"repro_{m.group(1)}.csv"
    return None


def read_test_details(not_passed, tests_dir):
    """실패 테스트마다 세부 파일의 항목별 최대 절대 차이. 파일이 없으면 그 테스트는 None."""
    import pandas as pd
    out = {}
    for x in not_passed:
        name = x.get("test")
        fn = test_detail_file(name)
        f = Path(tests_dir) / fn if fn else None
        if f is None or not f.exists():
            out[name] = None
            continue
        d = pd.read_csv(f)
        v = pd.to_numeric(d["max_abs_diff"], errors="coerce").to_numpy(float)
        v = np.where(np.isnan(v), np.inf, v)
        items = [dict(run=str(r.get("run", "")), item=str(r.get("item", "")), max_abs_diff=float(vv))
                 for r, vv in zip(d.to_dict("records"), v) if vv != 0]
        out[name] = dict(file=fn, max=float(v.max()) if len(v) else 0.0, nonzero_items=items)
    return out


def baseline_categorical(ref_dir=REF_DUMP):
    """baseline 덤프 항목 중 정수·불리언·날짜·문자 항목 (dump_maxdiff 의 이름: is.* 포함). 비교 키 이름으로 돌려준다."""
    cat = set()
    for fn, pre in (("oos_dump.npz", ""), ("is_dump.npz", "is.")):
        f = Path(ref_dir) / fn
        if not f.exists():
            continue
        D = np.load(f, allow_pickle=True)
        for k in D.files:
            if pre == "" and k not in OOS_COMPARED:
                continue
            if D[k].dtype.kind not in "fc":
                cat.add(pre + k)
    return sorted(cat)


def _num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("inf")


def grade(rec, tests_dir=None, ref_dir=REF_DUMP):
    """재현 확인 기록(rec: verify_machine json)을 A3 규칙으로 판정한다.
    돌려주는 값: dict(verdict, conds={1..4: True/False/None}, notes=[...]). None = 기록으로는 가릴 수 없음."""
    notes, conds = [], {}
    t = rec.get("tests") or {}
    tested = "passed" in t
    bit = (tested and t.get("passed") == N_TESTS and t.get("skipped") == 0 and t.get("failed") == 0 and t.get("returncode") == 0
           and rec.get("baseline_max_abs_diff") == 0 and rec.get("reps_max_abs_diff") == 0)

    # 조건 1: 테스트
    if not tested:
        conds[1] = False
        notes.append("1: 테스트를 돌리지 않음")
    else:
        np_ = t.get("not_passed") or []
        only_allowed = (t.get("n") == N_TESTS and t.get("skipped") == 0 and t.get("passed") + t.get("failed") == N_TESTS
                        and all(x.get("status") == "FAIL" and TEST_ALLOWED.match(str(x.get("test"))) for x in np_))
        if not only_allowed:
            conds[1] = False
            bad = [x.get("test") for x in np_ if not (x.get("status") == "FAIL" and TEST_ALLOWED.match(str(x.get("test"))))]
            notes.append(f"1: 허용 대상 밖의 실패·생략 {bad or '(개수 불일치)'}")
        else:
            det = rec.get("test_details")
            if det is None and tests_dir is not None:
                det = read_test_details(np_, tests_dir)
                notes.append(f"1: 테스트 세부 차이를 {tests_dir} 에서 읽음")
            if not np_:
                conds[1] = True
            elif det is None or any(det.get(x["test"]) is None for x in np_):
                conds[1] = None
                miss = [x["test"] for x in np_] if det is None else [x["test"] for x in np_ if det.get(x["test"]) is None]
                notes.append(f"1: 실패 테스트의 항목별 차이가 기록에 없음(오류 문자열은 300자에서 잘림): {miss}")
            else:
                mx = max(det[x["test"]]["max"] for x in np_)
                conds[1] = mx <= TOL_TEST
                notes.append(f"1: 실패 테스트 {len(np_)}개의 최대 절대 차이 {mx:.3g} (기준 {TOL_TEST:g})")

    # 조건 2: baseline_v5 capw_nc2
    allk = rec.get("baseline_all")
    if allk is None:
        allk = rec.get("baseline_diff_keys")      # 6b 기록: 0 이 아닌 항목만 적었다. 빠진 항목은 차이 0.
    if allk is None:
        conds[2] = None
        notes.append("2: baseline 항목별 차이가 기록에 없음")
    else:
        cat = rec.get("baseline_categorical") or baseline_categorical(ref_dir)
        if not cat:
            conds[2] = None
            notes.append("2: 정수·범주형 항목 목록을 알 수 없음(기준 덤프 없음)")
        else:
            cat_bad = {k: allk[k] for k in cat if _num(allk.get(k, 0)) != 0}
            fl = [_num(v) for k, v in allk.items() if k not in cat]
            fmax = max(fl) if fl else 0.0
            conds[2] = not cat_bad and fmax <= TOL_BASE
            notes.append(f"2: 정수·범주형 {len(cat)}개 " + ("모두 같음" if not cat_bad else f"다름 {sorted(cat_bad)}")
                         + f", 실수 항목 최대 {fmax:.3g} (기준 {TOL_BASE:g})")

    # 조건 3·4: 저장된 회차
    reps = rec.get("reps") or {}
    if any(r not in reps for r in REPS):
        conds[3] = conds[4] = None if not reps else False
        notes.append("3·4: rep 0·17·35 기록이 없음")
    else:
        c3, c4, worst_all = True, True, 0.0
        for r in REPS:
            x = reps[r]
            mx = _num(x.get("max"))
            worst_all = max(worst_all, mx)
            if x.get("n_stats") != N_STATS:
                c3 = False
                notes.append(f"3: rep {r} 통계 수 {x.get('n_stats')} ≠ {N_STATS}")
            if "diffs" in x:                                           # 6d 기록: 통계별 차이 전부
                d = {k: _num(v) for k, v in x["diffs"].items()}
                kmax = max([v for k, v in d.items() if is_key_stat(k)] or [0.0])
                ints = x.get("int_cols") or []
                ok4 = all(d.get(k, 0) == 0 for k in ints)
            else:                                                      # 6b 기록: 가장 큰 5개만
                w = [(float(v), k) for v, k in (x.get("worst") or [])]
                over = [k for v, k in w if is_key_stat(k) and v > TOL_REP_KEY]
                if over:
                    kmax = max(v for v, k in w if k in over)
                elif len(w) < 5 or w[-1][0] <= TOL_REP_KEY:
                    kmax = max([v for v, k in w if is_key_stat(k)] or [0.0])   # 목록 밖 통계는 5번째 값 이하
                else:
                    kmax = None
                # 정수형 통계가 다르면 차이가 1 이상(문자는 inf)이라 최대값에 드러난다
                ok4 = mx < 0.5
            if mx > TOL_REP:
                c3 = False
            if kmax is None:
                c3 = None if c3 else c3
                notes.append(f"3: rep {r} 결합 통계·κ 의 차이를 기록으로 가릴 수 없음(5번째로 큰 차이가 {TOL_REP_KEY:g} 초과)")
            elif kmax > TOL_REP_KEY:
                c3 = False
                notes.append(f"3: rep {r} 결합 통계·κ 최대 {kmax:.3g} > {TOL_REP_KEY:g}")
            c4 = c4 and ok4
        conds[3], conds[4] = c3, c4
        notes.append(f"3: 436개 통계 최대 {worst_all:.3g} (기준 {TOL_REP:g}), 결합 통계·κ 기준 {TOL_REP_KEY:g}")
        notes.append("4: 정수·범주형 결과 " + ("모두 같음" if c4 else "다름"))

    if bit:
        verdict = BIT
    elif all(conds.get(i) is True for i in (1, 2, 3, 4)):
        verdict = TOL
    elif any(conds.get(i) is False for i in (1, 2, 3, 4)):
        verdict = FAIL
    else:
        verdict = UNDET
    return dict(verdict=verdict, conds=conds, notes=notes)


def verdict_label(verdict):
    """기록의 verdict → 결과 행 verify 열 앞부분. 6b·6c 기록의 "통과"는 비트 통과였다."""
    if verdict == "통과":
        return VERIFY_LABEL[BIT]
    return VERIFY_LABEL.get(verdict, "불통과")


def row_tier(r, ref_machine="REF-5600H"):
    """결과 행의 등급. ref: 기준 컴퓨터, bit: 비트 통과, tol: 허용 오차 통과, fail: 불통과·기록 없음."""
    v = r.get("verify")
    if v is None or (isinstance(v, float) and np.isnan(v)) or str(v) == "":
        return "ref" if str(r.get("machine", "")) in (ref_machine, "", "nan") else "fail"
    v = str(v)
    if str(r.get("machine")) == ref_machine and (v.startswith("통과:") or v.startswith("통과(비트)")):
        return "ref"
    if v.startswith("통과:") or v.startswith("통과(비트)"):
        return "bit"
    if v.startswith("통과(허용오차)"):
        return "tol"
    return "fail"


def row_diff(a, b, skip):
    """두 결과 행의 차이: (통계 최대 절대 차이, 결합 통계·κ 최대, 정수·문자 열이 모두 같은지, 비교한 열 수)."""
    mx, kmx, ints_ok, n = 0.0, 0.0, True, 0
    for k in sorted((set(a) | set(b)) - set(skip)):
        x, y = a.get(k, np.nan), b.get(k, np.nan)
        n += 1
        if isinstance(x, str) or isinstance(y, str):
            if str(x) != str(y):
                ints_ok = False
            continue
        if isinstance(x, (bool, np.bool_)) or isinstance(y, (bool, np.bool_)):
            if bool(x) != bool(y):
                ints_ok = False
            continue
        x, y = float(x), float(y)
        if np.isnan(x) and np.isnan(y):
            continue
        if np.isnan(x) or np.isnan(y):
            d = float("inf")
        else:
            d = abs(x - y)
        if float(x).is_integer() and float(y).is_integer() and d != 0 and d >= 0.5:
            ints_ok = False
        mx = max(mx, d)
        if is_key_stat(k):
            kmx = max(kmx, d)
    return mx, kmx, ints_ok, n


def overlap_ok(mx, kmx, ints_ok):
    """겹침 대조 기준 = A3 조건 3·4."""
    return mx <= TOL_REP and kmx <= TOL_REP_KEY and ints_ok
