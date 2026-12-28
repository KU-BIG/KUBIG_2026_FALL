r"""[P6b] 여러 컴퓨터에서 나눠 돌린 기준 분포·민감도 결과 합치기.

확인
  - 시드: seed 열이 시드 규칙(protocol_record.md)과 같은지. 다르면 그 행은 쓰지 않고 멈춘다.
  - 누락: 시드 규칙의 전체 회차 목록과 비교해 칸별로 빠진 rep 를 보고한다 (누락이 있어도 합치기는 한다).
  - [P6c] 부속 결정 A2: 판정 칸(NV·BB-dm × Sc1·Sc2)의 행 중 verify 열이 "불통과"·"없음"인 것은 쓰지 않고(제외) 보고한다.
  - [P6d] 부속 결정 A3: 행마다 등급을 매긴다 (verify_grade.row_tier).
        ref  = 기준 컴퓨터 REF-5600H (verify 열이 없는 6c 전 행 포함)
        bit  = 재현 확인 통과(비트) 컴퓨터
        tol  = 재현 확인 통과(허용 오차) 컴퓨터
        fail = 불통과·기록 없음 (보조 칸만)
    같은 (생성기, 칸, rep)가 여러 곳에 있으면 ref > bit > tol > fail 순서로 하나를 쓴다.
      * ref·bit 끼리는 모든 통계가 비트 단위로 같아야 한다. 하나라도 다르면 합치지 않고 멈춘다(A2).
      * tol·fail 행이 겹치면 차이(최대 절대 차이, 결합 통계·κ 최대, 정수·문자 열 일치)를 보고한다.
    겹침 대조: tol 컴퓨터마다 기준 컴퓨터(ref) 행과 겹친 회차의 차이를 모은다. A3 조건 3·4(통계 최대 ≤ 1e-8, 결합 통계·κ ≤ 1e-10,
      정수·문자 열 같음)를 하나라도 넘거나 겹친 회차가 없으면, 그 컴퓨터의 판정 칸 행은 모두 쓰지 않는다(보조 칸 행은 쓴다).
  - 실행 정보 열(machine, n_conc, threads, cbwr, verify, meta_backfilled, overlap_check, pid, sec_*)은 대조에서 뺀다.
  - tie_proximity(): 판정 계산 단계(p6_judge)에서 부르는 동점 근접 점검 (A3).

사용 (work 폴더에서)
  python code\p6_merge.py --kind dist 받은폴더1 받은폴더2 ...        # 대조만 (쓰지 않음)
  python code\p6_merge.py --kind dist 받은폴더1 받은폴더2 ... --write   # results/p6/dist 에 합쳐 씀
받은 폴더: 팀원이 보낸 zip 을 푼 폴더. 그 아래 어디든 stats_{gen}_c{cell}_{scn}.csv 가 있으면 찾는다.
이 컴퓨터의 results/p6/{kind} 도 항상 입력에 포함한다.
출력: results/p6b/merge_{kind}_report.csv (칸별), merge_{kind}_machines.csv (컴퓨터별 회차 수·등급·겹침 대조 최대 차이),
      merge_{kind}_overlap.csv (겹친 회차별 차이)
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p6_run import OUT, cell_file, dist_tasks, is_judge, read_csv_checked, save_csv, sens_tasks  # noqa: E402
from verify_grade import TOL_REP, TOL_REP_KEY, overlap_ok, row_diff, row_tier  # noqa: E402

META = {"machine", "n_conc", "threads", "cbwr", "verify", "meta_backfilled", "overlap_check", "pid", "sec_generate", "sec_total"}
PAT = re.compile(r"^stats_(NV|BBdm|BB|N)_c(\d+)_(.+)\.csv$")
RANK = {"ref": 0, "bit": 1, "tol": 2, "fail": 3}
TIE_EPS = 1e-6


def same_row(a, b):
    """통계 열 비트 단위 비교. 다른 열 이름 목록을 돌려준다."""
    bad = []
    for k in sorted((set(a) | set(b)) - META):
        x, y = a.get(k, np.nan), b.get(k, np.nan)
        if isinstance(x, str) or isinstance(y, str):
            if str(x) != str(y):
                bad.append(k)
            continue
        x, y = float(x), float(y)
        if not ((np.isnan(x) and np.isnan(y)) or x == y):
            bad.append(k)
    return bad


def merge(kind="dist", dirs=(), write=False, include_local=True, report_dir=None, out_dir=None, verbose=True):
    sel = json.load(open(OUT / "calib/selection.json"))
    tasks = (dist_tasks if kind == "dist" else sens_tasks)(sel)
    want = {(t["gen"], t["cell"], t["rep"]): t for t in tasks}

    srcs = ([OUT / kind] if include_local else []) + [Path(d) for d in dirs]
    cands, badseed = {}, []
    for src in srcs:
        for f in sorted(src.rglob("stats_*_c*_*.csv")) if src.exists() else []:
            if not PAT.match(f.name):
                continue
            d = read_csv_checked(f)
            for r in d.to_dict("records"):
                key = (r["gen"], int(r["cell"]), int(r["rep"]))
                t = want.get(key)
                if t is None or int(r["seed"]) != t["seed"] or r.get("kind", kind) != kind:
                    badseed.append((str(f), key, r.get("seed")))
                    continue
                cands.setdefault(key, []).append(dict(row=r, file=str(f), tier=row_tier(r), machine=str(r.get("machine", ""))))

    all_tiers = {}
    for cs in cands.values():
        for c in cs:
            all_tiers.setdefault(c["machine"], set()).add(c["tier"])

    # A2: 판정 칸의 불통과 행 제외
    unverified = []
    for key, cs in cands.items():
        if is_judge(want[key]):
            for c in [c for c in cs if c["tier"] == "fail"]:
                unverified.append((c["file"], key, c["machine"], c["row"].get("verify")))
            cands[key] = [c for c in cs if not (is_judge(want[key]) and c["tier"] == "fail")]

    # A3: 겹침 대조 (tol 컴퓨터 행 대 기준 컴퓨터 행)
    ov_rows = []
    for key, cs in cands.items():
        refs = [c for c in cs if c["tier"] == "ref"]
        for c in cs:
            if c["tier"] == "tol" and refs:
                mx, kmx, ints_ok, n = row_diff(refs[0]["row"], c["row"], META)
                ov_rows.append(dict(machine=c["machine"], gen=key[0], cell=key[1], rep=key[2], max_abs_diff=mx, key_max_abs_diff=kmx,
                                    ints_equal=ints_ok, n_cols=n, overlap_check=c["row"].get("overlap_check"),
                                    ok=overlap_ok(mx, kmx, ints_ok), file=c["file"]))
    OV = pd.DataFrame(ov_rows, columns=["machine", "gen", "cell", "rep", "max_abs_diff", "key_max_abs_diff", "ints_equal", "n_cols",
                                        "overlap_check", "ok", "file"])
    tol_machines = sorted({c["machine"] for cs in cands.values() for c in cs if c["tier"] == "tol"})
    mach_ok = {}
    for m in tol_machines:
        o = OV[OV.machine == m]
        mach_ok[m] = len(o) > 0 and bool(o.ok.all())
    excluded = []
    for key, cs in cands.items():
        if is_judge(want[key]):
            keep = []
            for c in cs:
                if c["tier"] == "tol" and not mach_ok[c["machine"]]:
                    excluded.append((c["file"], key, c["machine"]))
                else:
                    keep.append(c)
            cands[key] = keep

    # 회차마다 하나 고르기
    rows, where, conflicts, cross = {}, {}, [], []
    for key, cs in cands.items():
        if not cs:
            continue
        cs = sorted(cs, key=lambda c: RANK[c["tier"]])
        best = cs[0]
        rows[key], where[key] = best, [c["file"] for c in cs]
        for c in cs[1:]:
            if best["tier"] in ("ref", "bit") and c["tier"] in ("ref", "bit"):
                diff = same_row(best["row"], c["row"])
                if diff:
                    conflicts.append((key, best["file"], c["file"], ";".join(diff[:10])))
            elif not (c["tier"] == "tol" and best["tier"] == "ref"):         # tol 대 ref 는 위 겹침 대조에서 보고
                mx, kmx, ints_ok, _ = row_diff(best["row"], c["row"], META)
                cross.append(dict(gen=key[0], cell=key[1], rep=key[2], used=best["machine"], used_tier=best["tier"],
                                  other=c["machine"], other_tier=c["tier"], max_abs_diff=mx, key_max_abs_diff=kmx, ints_equal=ints_ok))

    rep = []
    cells = sorted({(g, c) for g, c, _ in want})
    for g, c in cells:
        reps_w = sorted(r for gg, cc, r in want if (gg, cc) == (g, c))
        have = [r for r in reps_w if (g, c, r) in rows]
        miss = [r for r in reps_w if (g, c, r) not in rows]
        dup = [r for r in have if len(where[(g, c, r)]) > 1]
        tiers = pd.Series([rows[(g, c, r)]["tier"] for r in have], dtype=object).value_counts().to_dict()
        mach = sorted({rows[(g, c, r)]["machine"] for r in have})
        rep.append(dict(gen=g, cell=c, scn=want[(g, c, reps_w[0])]["scn"], judge=is_judge(want[(g, c, reps_w[0])]), want=len(reps_w),
                        have=len(have), missing=len(miss),
                        missing_reps=" ".join(map(str, miss[:30])) + (" …" if len(miss) > 30 else ""),
                        duplicated=len(dup), conflicts=sum(1 for k, *_ in conflicts if k[:2] == (g, c)),
                        n_ref=tiers.get("ref", 0), n_bit=tiers.get("bit", 0), n_tol=tiers.get("tol", 0), n_fail=tiers.get("fail", 0),
                        machines=";".join(m for m in mach if m and m != "nan")))
    R = pd.DataFrame(rep)

    # 컴퓨터별 표 (A3: 회차 수, 판정 등급, 겹침 대조 최대 차이)
    mrows = []
    for m in sorted({v["machine"] for v in rows.values()} | set(tol_machines) | {u[2] for u in unverified}):
        used = [v for v in rows.values() if v["machine"] == m]
        tiers = sorted(all_tiers.get(m, set()))
        o = OV[OV.machine == m]
        mrows.append(dict(machine=m, tiers=";".join(tiers), reps_used=len(used),   # excluded_judge_rows 는 겹침 대조 행 포함
                          reps_used_judge=sum(1 for k, v in rows.items() if v["machine"] == m and is_judge(want[k])),
                          verify=";".join(sorted({str(v["row"].get("verify")) for v in used if str(v["row"].get("verify")) != "nan"})),
                          overlap_n=len(o), overlap_max=float(o.max_abs_diff.max()) if len(o) else np.nan,
                          overlap_key_max=float(o.key_max_abs_diff.max()) if len(o) else np.nan,
                          overlap_ok=mach_ok.get(m, np.nan),
                          excluded_judge_rows=sum(1 for e in excluded if e[2] == m),
                          excluded_unverified_rows=sum(1 for u in unverified if u[2] == m)))
    M = pd.DataFrame(mrows)

    rd = Path(report_dir) if report_dir else OUT.parent / "p6b"
    rd.mkdir(parents=True, exist_ok=True)
    R.to_csv(rd / f"merge_{kind}_report.csv", index=False, encoding="utf-8")
    M.to_csv(rd / f"merge_{kind}_machines.csv", index=False, encoding="utf-8")
    OV.to_csv(rd / f"merge_{kind}_overlap.csv", index=False, encoding="utf-8")
    if cross:
        pd.DataFrame(cross).to_csv(rd / f"merge_{kind}_cross.csv", index=False, encoding="utf-8")
    if verbose:
        pd.set_option("display.width", 220)
        print(R.drop(columns=["missing_reps"]).to_string(index=False))
        print()
        print(M.to_string(index=False))
        print(f"\n입력 {len(srcs)}곳, 회차 {len(rows)}/{len(want)}, 누락 {int(R['missing'].sum())}, 중복 {int(R['duplicated'].sum())}, "
              f"불일치(ref·bit) {len(conflicts)}, 시드 규칙과 다른 행 {len(badseed)}, "
              f"판정 칸의 재현 확인 불통과·없음 행(제외) {len(unverified)}, 겹침 대조 초과로 제외한 판정 칸 행 {len(excluded)}")
        for m in tol_machines:
            o = OV[OV.machine == m]
            print(f"  겹침 대조 {m}: {len(o)}회, 최대 {o.max_abs_diff.max() if len(o) else float('nan'):.3g} (기준 {TOL_REP:g}), "
                  f"결합 통계·κ 최대 {o.key_max_abs_diff.max() if len(o) else float('nan'):.3g} (기준 {TOL_REP_KEY:g}) → "
                  + ("판정 칸 사용" if mach_ok[m] else "판정 칸 결과를 쓰지 않음" + (" (겹친 회차 없음)" if not len(o) else "")))
        for c in conflicts[:20]:
            print("  불일치:", c)
        for b in badseed[:20]:
            print("  시드 규칙과 다름(제외):", b)
        for u in unverified[:20]:
            print("  판정 칸 불통과 컴퓨터 행(제외):", u)
    res = dict(rows=rows, report=R, machines=M, overlap=OV, conflicts=conflicts, badseed=badseed, unverified=unverified,
               excluded=excluded, cross=cross, machine_ok=mach_ok)
    if conflicts or badseed:
        if verbose:
            print("불일치 또는 시드 규칙과 다른 행이 있다 — 합치지 않는다. 연구팀에 보고.")
        res["stopped"] = True
        return res
    if write:
        od = Path(out_dir) if out_dir else OUT / kind
        by = {}
        for key, v in rows.items():
            by.setdefault(od / cell_file(want[key]).name, []).append(v["row"])
        for f, rs in by.items():
            f.parent.mkdir(parents=True, exist_ok=True)
            save_csv(pd.DataFrame(sorted(rs, key=lambda x: x["rep"])), f, float_format="%.17g")
        if verbose:
            print(f"{len(by)}개 칸 파일을 {od} 에 썼다.")
    res["stopped"] = False
    return res


def tie_proximity(sims, korea, cellwide=("d2_loo",), eps=TIE_EPS):
    """[P6d] 동점 근접 점검 (A3). 판정 계산 단계에서 칸(생성기 × 시나리오 × 기간)마다 부른다.
    sims : 그 칸의 회차 DataFrame. gen, cell, rep, machine, verify 열과, 판정에 쓰는 회차 값 열(단일 통계 네 개, 결합 d² 의
           leave-one-out 값 등)을 담는다.
    korea: {열 이름: 한국 값}. 예 {"full.joint.bT_diff": …, …, "d2_loo": 한국 d²}.
    cellwide: 칸 안 모든 회차에 의존하는 값(결합 d²). 허용 오차 회차가 하나라도 든 칸이면 모든 회차의 값을 센다.
    허용 오차 컴퓨터(tol)가 계산한 회차 값과 한국 값의 차이가 eps 보다 작은 경우를 센다.
    돌려주는 값: dict(n, hits=[...], rerun=[(gen, cell, rep)], message). rerun 은 기준 컴퓨터에서 다시 계산할 회차."""
    recs = sims.to_dict("records")
    tol = np.array([row_tier(r) == "tol" for r in recs], dtype=bool)
    hits, rerun = [], set()
    for col, kv in korea.items():
        if col not in sims:
            raise KeyError(f"동점 근접 점검: 회차 값 열 {col} 이 없다")
        v = sims[col].to_numpy(float)
        near = np.abs(v - float(kv)) < eps
        scope = np.ones(len(v), bool) if (col in cellwide and tol.any()) else tol
        for i in np.flatnonzero(near & scope):
            r = recs[i]
            hits.append(dict(gen=r.get("gen"), cell=r.get("cell"), rep=r.get("rep"), stat=col, sim=float(v[i]), korea=float(kv),
                             diff=float(v[i] - float(kv)), tier=row_tier(r), machine=r.get("machine")))
            if col in cellwide:
                rerun |= {(rr.get("gen"), rr.get("cell"), rr.get("rep")) for rr, t in zip(recs, tol) if t}
            else:
                rerun.add((r.get("gen"), r.get("cell"), r.get("rep")))
    if not hits:
        msg = "동점 근접 0건: 컴퓨터 차이로 판정 백분위가 바뀔 수 없음"
    else:
        msg = (f"동점 근접 {len(hits)}건: " + "; ".join(f"{h['gen']} 칸 {h['cell']} rep {h['rep']} {h['stat']}" for h in hits[:10])
               + f" → 허용 오차 회차 {len(rerun)}개를 기준 컴퓨터에서 다시 계산한 값으로 판정을 한 번 더 낸다")
    return dict(n=len(hits), hits=hits, rerun=sorted(rerun), message=msg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--kind", choices=["dist", "sens"], default="dist")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args()
    res = merge(a.kind, a.dirs, a.write)
    if res["stopped"]:
        raise SystemExit("불일치 또는 시드 규칙과 다른 행이 있다 — 합치지 않는다. 연구팀에 보고.")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
