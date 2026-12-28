r"""[P6b] 입력 확인. 하나라도 다르거나 없으면 실패(종료 코드 1). p6_run.py dist/sens/bench 는 시작 전에 이것을 부른다.

대조 대상
  ① 자료 파일: prereg/protocol_record.md 의 "입력 자료" 표 (SHA-256)
  ② 자료 묶음의 나머지 파일: prereg/share_manifest_v1.txt (market_regime_data_v1.zip 의 MANIFEST.txt 사본)
     생성기 기준 캐시, 보정 선택점, baseline_v5 비교 대상, 저장된 NV Sc1 rep 0·17·35, 테스트 기준 파일
  ③ 고정 코드: pipeline/ 의 파일이 prereg/code_snapshot_v1_manifest.txt 와 같은지 (__pycache__ 제외)

사용: python code\verify_inputs.py            (work 폴더에서. 결과 표를 출력)
"""
import hashlib
import re
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]      # 저장소 뿌리 (= work)
PROJ = WORK.parent                              # 프로젝트 폴더 (파이프라인의 ROOT). 기록·묶음의 경로는 이 폴더 기준
RECORD = WORK / "prereg/protocol_record.md"
SHARE = WORK / "prereg/share_manifest_v1.txt"
CODE = WORK / "prereg/code_snapshot_v1_manifest.txt"


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def expected():
    """(분류, 프로젝트 폴더 기준 상대 경로, SHA-256) 목록."""
    out = []
    txt = RECORD.read_text(encoding="utf-8")
    sec = txt.split("## 입력 자료", 1)[1].split("\n## ", 1)[0]
    for rel, h in re.findall(r"\| `(work\\[^`]+)` \|[^|]*\| `([0-9a-f]{64})` \|", sec):
        out.append(("자료(기록)", rel.replace("\\", "/"), h))
    seen = {r for _, r, _ in out}
    if SHARE.exists():
        for line in SHARE.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^([0-9a-f]{64})  (.+)$", line.strip())
            if m and m.group(2) not in seen:
                out.append(("자료 묶음", m.group(2), m.group(1)))
    for line in CODE.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^([0-9a-f]{64})  (.+)$", line.strip())
        if m:
            out.append(("고정 코드", "work/pipeline/" + m.group(2), m.group(1)))
    return out


def check_inputs(verbose=True):
    exp = expected()
    rows, ok = [], True
    for kind, rel, h in exp:
        p = PROJ / rel
        if not p.exists():
            st = "없음"
        else:
            st = "같음" if sha256(p) == h else "다름"
        ok &= st == "같음"
        rows.append((kind, rel, st))
    # 고정 코드 폴더에 목록에 없는 .py 가 생겼는지
    listed = {r for k, r, _ in exp if k == "고정 코드"}
    extra = sorted(p.relative_to(PROJ).as_posix() for p in (WORK / "pipeline").rglob("*.py")
                   if "__pycache__" not in p.parts and p.relative_to(PROJ).as_posix() not in listed)
    for rel in extra:
        rows.append(("고정 코드", rel, "목록에 없는 파일"))
        ok = False
    if verbose or not ok:
        w = max(len(r[1]) for r in rows)
        for kind, rel, st in rows:
            if verbose or st != "같음":
                print(f"{st:6s} {kind:8s} {rel:{w}s}")
        n_bad = sum(st != "같음" for _, _, st in rows)
        print(f"\n{len(rows)}개 파일 중 다르거나 없는 파일 {n_bad}개 → {'통과' if ok else '불통과: 실행하지 않는다'}")
        if not SHARE.exists():
            print("(prereg/share_manifest_v1.txt 가 없어 자료 묶음 파일은 확인하지 않았다)")
    return ok


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(0 if check_inputs(verbose=True) else 1)
