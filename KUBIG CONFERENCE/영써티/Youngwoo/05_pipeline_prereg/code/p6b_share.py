r"""[P6b] 팀원용 자료 묶음 만들기: work/share/market_regime_data_v1.zip (저장소 밖, .gitignore).

묶음 안의 경로는 프로젝트 폴더(= work 의 상위 폴더) 기준이다(예 work/data/factors_44_capw.csv, korea_data_factor.csv, team/SJY/...).
파이프라인이 work 의 상위 폴더를 뿌리(ROOT)로 읽기 때문이다. 팀원은 work 폴더가 들어 있는 폴더에서 푼다.
MANIFEST.txt: 한 줄에 "SHA-256, 공백 두 칸, 프로젝트 폴더 기준 경로" (경로 이름순, LF, UTF-8). 묶음 안과 prereg/share_manifest_v1.txt 에 같은 내용.

사용: python code\p6b_share.py  (파일 목록은 아래 FILES / DIRS)
"""
import hashlib
import sys
import zipfile
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
PROJ = WORK.parent
SHARE = WORK / "share"
ZIP = SHARE / "market_regime_data_v1.zip"

# 실행에 필요한 것 (verify_inputs, verify_machine ②③, 기준 분포 실행)
FILES = [
    "work/data/factors_44_capw.csv",              # 주 자료
    "work/data/factors_44_base.csv",              # 가중 base, 모든 사양의 Rm
    "work/data/factors_44_ex2.csv",               # 가중 ex2
    "work/data/factors_44_capshare.csv",          # 가중 capshare
    "work/data/factors_39_capw_firstfiled.csv",   # 정정공시 이전 값 capw
    "work/data/factors_39_base_firstfiled.csv",   # 정정공시 이전 값 base (기록용, 입력 확인 대상)
    "work/results/p3/sim_base/base_capw_rmbase.npz",   # 시뮬레이션 생성기 기준 (C, NV 의 h, BB 재표집 원천)
    "work/results/p6/calib/selection.json",            # 보정 선택점 (기준 분포의 정적 SR, η₀)
    "work/results/p6b/ref/dist_NV_c0_sc1_rep_0_17_35.csv",  # 저장된 NV Sc1 rep 0·17·35 (재현 비교 대상)
    "work/results/baseline_v5/capw_nc2/oos_dump.npz",       # baseline_v5 비교 대상
    "work/results/baseline_v5/capw_nc2/is_dump.npz",
    "work/results/baseline_v5/capw_nc2/strategy_returns.csv",
]
DIRS = []
EXTRA_LIST = WORK / "results/p6b/share_test_inputs.txt"   # 테스트 48개가 읽는 기준 파일 (파일 열기 추적으로 만든 목록, 프로젝트 폴더 기준)


def sha256(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(buf):
            h.update(b)
    return h.hexdigest()


def collect():
    rels = set(FILES)
    for d in DIRS:
        rels |= {str(p.relative_to(PROJ)).replace("\\", "/") for p in (PROJ / d).rglob("*") if p.is_file()}
    if EXTRA_LIST.exists():
        rels |= {l.strip() for l in EXTRA_LIST.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")}
    miss = [r for r in rels if not (PROJ / r).is_file()]
    if miss:
        raise SystemExit(f"없는 파일: {miss}")
    return sorted(rels)


def main():
    rels = collect()
    SHARE.mkdir(exist_ok=True)
    lines = [f"{sha256(PROJ / r)}  {r}" for r in rels]
    manifest = "\n".join(lines) + "\n"
    tmp = ZIP.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for r in rels:
            z.write(PROJ / r, r)
        z.writestr("MANIFEST.txt", manifest)
    tmp.replace(ZIP)
    (SHARE / "MANIFEST.txt").write_text(manifest, encoding="utf-8", newline="\n")
    (WORK / "prereg/share_manifest_v1.txt").write_text(manifest, encoding="utf-8", newline="\n")
    # 다시 열어 확인
    with zipfile.ZipFile(ZIP) as z:
        assert z.testzip() is None
        names = set(z.namelist())
    assert names == set(rels) | {"MANIFEST.txt"}
    total = sum((PROJ / r).stat().st_size for r in rels)
    zh = sha256(ZIP)
    (SHARE / "market_regime_data_v1.zip.sha256").write_text(f"{zh}  market_regime_data_v1.zip\n", encoding="utf-8", newline="\n")
    print(f"파일 {len(rels)}개, 원래 크기 {total / 1e6:.1f} MB, zip {ZIP.stat().st_size / 1e6:.1f} MB")
    print(f"MANIFEST.txt SHA-256: {hashlib.sha256(manifest.encode()).hexdigest()}")
    print(f"zip SHA-256: {zh}")


if __name__ == "__main__":
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8", errors="backslashreplace")
    main()
