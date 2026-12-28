r"""[P6b] 새 컴퓨터 재현 확인. 이 컴퓨터를 기준 분포 실행에 써도 되는지 판정한다.

  ① 테스트 48개 (pipeline/tests/run_tests.py)              → 48개 모두 PASS 여야 함 (SKIP·FAIL 이 하나라도 있으면 불통과)
  ② baseline_v5 capw_nc2 를 다시 만들어 덤프 전 항목 비교    → 최대 차이 0 이어야 함
  ③ 저장된 기준 분포 NV Sc1 rep 0, 17, 35 를 다시 계산해 모든 통계 비교 → 최대 차이 0 이어야 함
판정: 셋 다 만족하면 "통과". 아니면 "불통과"(이 컴퓨터는 쓰지 않는다). 허용 오차는 두지 않는다.
[P6d] 부속 결정 A3: 판정을 세 등급으로 낸다 — 통과(비트) / 통과(허용 오차) / 불통과. 규칙은 code/verify_grade.py.
  실패 테스트의 항목별 차이(results/p5/tests 세부 파일), baseline 항목별 차이 전부, 회차 통계별 차이 전부를 json 에 남긴다.
  --rejudge <json> : 이미 만든 기록을 새 규칙으로 다시 판정한다(다시 계산하지 않음). 정보가 모자라면 "판정 불가(다시 계산 필요)".
     --tests-dir <폴더> : 그 기록을 만든 실행의 results/p5/tests (실패 테스트 세부 파일). 요약이 기록과 같을 때만 쓴다.
     --out <폴더> : 다시 판정한 기록을 쓸 곳 (기본: 원래 기록과 같은 폴더).

사용 (work 폴더에서, 약 30~60분)
  .\.condaenv\python.exe code\verify_machine.py --threads-ref [--machine 이름]
  --threads-ref: MKL 스레드 수를 기준 컴퓨터와 같은 6으로 고정. 기준 분포도 같은 옵션으로 돌린다.
출력: results/verify_machine/{컴퓨터}_{시각}.json 과 화면의 판정. 이 json 을 연구팀에 보낸다.
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
ENV_KEYS = ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_CBWR", "P6_PIN1", "P6_THREADS_REF")


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads-ref", action="store_true", help="기준 컴퓨터 MKL 스레드 수 6 고정. 팀 기본")
    ap.add_argument("--threads1", action="store_true", help="(6b 검증 불통과, 쓰지 않음)")
    ap.add_argument("--cbwr")
    ap.add_argument("--machine", default=platform.node())
    ap.add_argument("--skip-tests", action="store_true", help="(연구팀 확인용) ① 생략. 판정은 '불통과'로 남는다")
    ap.add_argument("--rejudge", help="[P6d] 이미 만든 기록 json 을 A3 규칙으로 다시 판정 (다시 계산하지 않음)")
    ap.add_argument("--tests-dir", help="[P6d] --rejudge 때 실패 테스트 세부 파일 폴더 (그 실행의 results\\p5\\tests)")
    ap.add_argument("--out", help="[P6d] --rejudge 결과를 쓸 폴더 (기본: 원래 기록 폴더)")
    a = ap.parse_args()
    sys.path.insert(0, str(HERE))
    if a.rejudge:
        return rejudge(a.rejudge, a.tests_dir, a.out)

    sys.path.insert(0, str(HERE))
    from verify_inputs import check_inputs
    if not check_inputs(verbose=False):
        raise SystemExit("입력 자료 해시가 기록과 다르다 — 먼저 python code\\verify_inputs.py 로 확인")

    env = {k: v for k, v in os.environ.items() if k not in ENV_KEYS}
    if a.threads1:
        env.update(MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", P6_PIN1="1")
    if a.threads_ref:
        env.update(MKL_NUM_THREADS="6", P6_THREADS_REF="1")
    if a.cbwr:
        env["MKL_CBWR"] = a.cbwr
    env["PYTHONIOENCODING"] = "utf-8"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    odir = WORK / "results/verify_machine"
    odir.mkdir(parents=True, exist_ok=True)
    res = dict(machine=a.machine, node=platform.node(), cpu=platform.processor(), logical_cpus=os.cpu_count(),
               os=platform.platform(), python=sys.version.split()[0], threads_ref=a.threads_ref, threads1=a.threads1, cbwr=a.cbwr or "", started=stamp)
    t0 = time.time()

    # ① 테스트
    if a.skip_tests:
        res["tests"] = dict(skipped_by_option=True)
        tests_ok = False
    else:
        print("① 테스트 48개 실행 중 …", flush=True)
        log = odir / f"{a.machine}_{stamp}_tests.log"
        with open(log, "w", encoding="utf-8") as fo:
            rc = subprocess.run([sys.executable, "-W", "ignore", str(WORK / "pipeline/tests/run_tests.py")], env=env, stdout=fo,
                                stderr=subprocess.STDOUT, cwd=WORK).returncode
        import pandas as pd
        s = pd.read_csv(WORK / "results/p5/tests/test_summary.csv")
        n_pass, n_skip, n_fail = int((s.status == "PASS").sum()), int((s.status == "SKIP").sum()), int((s.status == "FAIL").sum())
        tests_ok = rc == 0 and n_pass == 48 and n_skip == 0 and n_fail == 0
        res["tests"] = dict(returncode=rc, n=len(s), passed=n_pass, skipped=n_skip, failed=n_fail, log=str(log.relative_to(WORK)),
                            not_passed=s[s.status != "PASS"][["module", "test", "status", "error"]].to_dict("records"))
        from verify_grade import read_test_details
        res["test_details"] = read_test_details(res["tests"]["not_passed"], WORK / "results/p5/tests")   # [P6d]
        print(f"   PASS {n_pass}, SKIP {n_skip}, FAIL {n_fail}", flush=True)

    # ②③ baseline_v5 와 저장된 회차
    print("② baseline_v5 capw_nc2, ③ NV Sc1 rep 0·17·35 재계산 중 …", flush=True)
    jf = odir / f"{a.machine}_{stamp}_repro.json"
    rc = subprocess.run([sys.executable, "-W", "ignore", str(HERE / "p6b_verify.py"), "job", "--label", f"machine:{a.machine}",
                         "--out-json", str(jf)], env=env, cwd=WORK).returncode
    r = json.load(open(jf, encoding="utf-8")) if jf.exists() else {}
    res["baseline_max_abs_diff"] = r.get("baseline_max")
    res["baseline_diff_keys"] = r.get("baseline_diff_keys")
    res["reps_max_abs_diff"] = r.get("reps_max")
    res["reps"] = r.get("reps")
    res["threadpools"] = r.get("threadpools")
    res["baseline_all"] = r.get("baseline_all")
    res["baseline_categorical"] = r.get("baseline_categorical")
    repro_ok = rc == 0 and r.get("baseline_max") == 0 and r.get("reps_max") == 0
    from verify_grade import BIT, grade
    g = grade(res) if rc == 0 else dict(verdict="불통과", conds={}, notes=["②③ 실행 실패"])
    if (tests_ok and repro_ok) and g["verdict"] != BIT:
        raise SystemExit("판정 규칙 불일치(비트 통과인데 등급이 다름) — 연구팀에 보고")
    res["verdict"], res["grade_conds"], res["grade_notes"] = g["verdict"], g["conds"], g["notes"]
    res["judged_at"], res["grade_rule"] = stamp, "A3"
    res["minutes"] = round((time.time() - t0) / 60, 1)
    out = odir / f"{a.machine}_{stamp}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=str)

    print("\n=== 재현 확인 결과 ===")
    print(f"컴퓨터: {a.machine} ({res['cpu']}, 논리 코어 {res['logical_cpus']}), 설정: threads_ref={a.threads_ref}, threads1={a.threads1}, cbwr={a.cbwr or '없음'}")
    t = res["tests"]
    print(f"① 테스트: " + ("생략" if a.skip_tests else f"PASS {t['passed']}/48, SKIP {t['skipped']}, FAIL {t['failed']}"))
    print(f"② baseline_v5 capw_nc2 최대 차이: {res['baseline_max_abs_diff']}")
    print(f"③ NV Sc1 rep 0·17·35 최대 차이: {res['reps_max_abs_diff']}")
    for n_ in res["grade_notes"]:
        print("   ", n_)
    print(f"판정: {res['verdict']}   ({res['minutes']}분)")
    print(f"결과 파일: {out.relative_to(WORK)}  ← 이 파일을 연구팀에 보낸다")
    sys.exit(0 if res["verdict"].startswith("통과") else 1)


def rejudge(src, tests_dir=None, out_dir=None):
    """[P6d] 기록 json 을 A3 규칙으로 다시 판정한다. 다시 계산하지 않는다."""
    from verify_grade import UNDET, grade
    src = Path(src)
    rec = json.load(open(src, encoding="utf-8"))
    note_td = None
    if tests_dir:
        import pandas as pd
        td = Path(tests_dir)
        sf = td / "test_summary.csv"
        if not sf.exists():
            raise SystemExit(f"{sf} 가 없다")
        s = pd.read_csv(sf)
        now_fail = sorted(s[s.status != "PASS"].test)
        rec_fail = sorted(x["test"] for x in (rec.get("tests") or {}).get("not_passed", []))
        if now_fail != rec_fail or len(s) != (rec.get("tests") or {}).get("n"):
            print(f"--tests-dir 의 요약({len(s)}개, 실패 {now_fail})이 기록(실패 {rec_fail})과 달라 쓰지 않는다.")
            tests_dir = None
        else:
            note_td = str(td)
    g = grade(rec, tests_dir=tests_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new = dict(rec)
    new.update(verdict=g["verdict"], grade_conds=g["conds"], grade_notes=g["notes"], grade_rule="A3", judged_at=stamp,
               rejudged_from=src.name, original_verdict=rec.get("verdict"), rejudge_tests_dir=note_td)
    if tests_dir:
        from verify_grade import read_test_details
        new["test_details"] = read_test_details(rec["tests"]["not_passed"], tests_dir)
    odir = Path(out_dir) if out_dir else src.parent
    odir.mkdir(parents=True, exist_ok=True)
    out = odir / f"{src.stem}_rejudge_{stamp}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(new, f, ensure_ascii=False, indent=1, default=str)
    print(f"=== 다시 판정 (A3): {src.name} ===")
    print(f"컴퓨터: {rec.get('machine')} ({rec.get('cpu')}), 원래 판정: {rec.get('verdict')}")
    for i in (1, 2, 3, 4):
        c = g["conds"].get(i)
        print(f"  조건 {i}: {'만족' if c is True else '불만족' if c is False else '가릴 수 없음'}")
    for n_ in g["notes"]:
        print("   ", n_)
    print(f"판정: {g['verdict']}")
    if g["verdict"] == UNDET:
        print("→ 기록에 필요한 정보가 없다. verify_machine.py 를 다시 실행한다(--threads-ref --machine 이름).")
    print(f"결과 파일: {out}")
    sys.exit(0 if g["verdict"].startswith("통과") else 1)


if __name__ == "__main__":
    main()
