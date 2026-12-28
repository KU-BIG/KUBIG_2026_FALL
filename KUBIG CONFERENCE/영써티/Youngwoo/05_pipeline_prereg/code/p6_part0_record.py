r"""[P6 Part 0] 프로토콜 v1 확정 기록. work/prereg/protocol_record.md (새 파일), work/prereg/code_snapshot_v1/.
- protocol_v1.md 의 SHA-256, 기록 시각(KST)
- 코드 고정: work/pipeline/ 전체(__pycache__ 제외: 실행 때마다 생기는 바이트코드와 numba 캐시)를 code_snapshot_v1/ 로 복사,
  파일별 SHA-256 목록(code_snapshot_v1_manifest.txt: "sha256  상대경로" 한 줄씩, 경로 이름순, LF)과 그 목록 파일의 SHA-256
- 입력 자료, 환경 목록의 SHA-256, 원본 출처
- 시드 규칙 (실행 전에 적음)
이미 있으면 덮어쓰지 않고 멈춘다.
"""
import hashlib
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "work"
PRE = W / "prereg"
SNAP = PRE / "code_snapshot_v1"
MANI = PRE / "code_snapshot_v1_manifest.txt"
REC = PRE / "protocol_record.md"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


INPUTS = [  # (복사본, 역할, 원본 출처)
    ("work/data/factors_44_capw.csv", "주 자료 (v4 + capw, 44개)",
     r"team\SJY\SJY_작업결과_2026-12-10\02_데이터\factor_long\korea_data_factor_capw.csv (SJY 판). JHP 대조 판 work\data\factors_44_capw_jhp.csv = team\JHP\JHP_results_2026-12-19\1229\task2_jkp_korea\our_data\korea_data_factor_capw_44.csv (SHA-256 3bc474f4b85acf6604be224a88fcb26d385f28ea42bf92beb5c26ea97065e771, 대조 완료, 분석에 쓰지 않음)"),
    ("work/data/factors_44_base.csv", "가중 base (원래 시총 가중). 모든 사양의 Rm(size 10분위 VW) 출처",
     r"team\SJY\SJY_작업결과_2026-12-10\02_데이터\factor_long\korea_data_factor_base.csv"),
    ("work/data/factors_44_ex2.csv", "가중 ex2 (견고성)", r"team\SJY\SJY_작업결과_2026-12-10\02_데이터\factor_long\korea_data_factor_ex2.csv"),
    ("work/data/factors_44_capshare.csv", "가중 capshare (견고성)", r"team\SJY\SJY_작업결과_2026-12-10\02_데이터\factor_long\korea_data_factor_capshare.csv"),
    ("work/data/factors_39_capw_firstfiled.csv", "정정공시 이전 값 capw (견고성, 39개 + SJY 5개는 주 자료 값)",
     r"team\JHP\JHP_results_2026-12-19\1229\task3_pit\korea_data_factor_capw_firstfiled.csv"),
    ("work/data/factors_39_base_firstfiled.csv", "정정공시 이전 값 base (기록용)",
     r"team\JHP\JHP_results_2026-12-19\1229\task3_pit\korea_data_factor_base_firstfiled.csv"),
]
ENVS = ["work/prereg/environment.txt", "work/prereg/environment_p4.txt"]
EXPECT = {"work/data/factors_44_capw.csv": "f4f8ad5951944f3cbc95fe2760d32fb62f05fb2dff17182377af3d1109212e23",
          "work/data/factors_44_base.csv": "aa64eb896bbbc4b7fe1afe14a140bacda133184e5f276b3dcb6bf53bd650049f",
          "work/data/factors_44_ex2.csv": "b847c906d1f4d0946ec1f1f5383593c32644a80d8b475d83be25f808cada83d6",
          "work/data/factors_44_capshare.csv": "5fb20d894c74336e8440fc2b10787cf9b66e0fe3c33667bf75f0d9cc97ac4ead",
          "work/data/factors_39_capw_firstfiled.csv": "7ccb0df69553d37c25882375e3cefc5610edde9c3116a1143900ab4581e11b0b",
          "work/data/factors_39_base_firstfiled.csv": "17b37b066811564d348fa19d9eeee3ed4fbd88397d5ef957331aeccecbaf7e6e"}

SEEDS = r"""
## 시드 규칙 (실행 전에 기록)
모든 시뮬레이션 시드는 numpy `default_rng(seed)`의 seed다. jump model 시드는 사양 그대로 0이다(KMeans random_state 0, 1). v2, v3 시뮬레이션 결과는 쓰지 않는다.
생성기 번호 g: NV 1, BB-dm 2, BB 3, N 4.

**보정 (4.2절, 빠른 모드)**: seed = 80,000,000 + 1,000,000·g + 10,000·c + rep, rep 0~199.
격자 칸 번호 c = 3·i + j. i는 정적 SR {1.0, 2.0, 3.0}의 순번 0~2, j는 η₀ {0, 0.5, 1}의 순번 0~2.

| c | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|
| (SR, η₀) | (1, 0) | (1, 0.5) | (1, 1) | (2, 0) | (2, 0.5) | (2, 1) | (3, 0) | (3, 0.5) | (3, 1) |

**기준 분포 (5절, 10절)**: seed = 90,000,000 + 1,000,000·g + 10,000·s + rep, rep 0~99.

| s | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| 시나리오 (타이밍 SR, 평균 지속일) | Sc1 | Sc2(0.5, 105) | Sc2(1, 105) | Sc2(2, 105) | Sc2(4, 105) | Sc2(0.5, 252) | Sc2(1, 252) | Sc2(2, 252) | Sc2(4, 252) | Sc3 |

**민감도 (8절)**: seed = 95,000,000 + 1,000,000·g + 10,000·c + rep. 칸 번호 c:

| c | 내용 | 생성기 | 반복 |
|---|---|---|---|
| 0 | 정적 SR 1.0 점(선택점의 η₀ 유지), Sc1 | NV, BB-dm | rep 0~99 |
| 1 | λ 5, 변동성 조정 반감기 63, Sc1 | NV (NV 선택점) | rep 0~49 |
| 2 | λ 5, 반감기 126, Sc1 | NV | rep 0~49 |
| 3 | λ 10, 반감기 63, Sc1 (주 사양과 같은 칸, 새 시드) | NV | rep 0~49 |
| 4 | λ 10, 반감기 126, Sc1 | NV | rep 0~49 |
| 5 | λ 20, 반감기 63, Sc1 | NV | rep 0~49 |
| 6 | λ 20, 반감기 126, Sc1 | NV | rep 0~49 |

한국 점추정치(주 사양과 견고성 사양)는 난수를 쓰지 않는다(jump model 시드 0).
"""


def main():
    for p in (REC, SNAP, MANI):
        if p.exists():
            sys.exit(f"이미 있음: {p} (덮어쓰지 않음)")
    now = datetime.now(timezone(timedelta(hours=9)))
    proto = PRE / "protocol_v1.md"
    h_proto = sha(proto)
    # 코드 고정
    shutil.copytree(W / "pipeline", SNAP, ignore=shutil.ignore_patterns("__pycache__"))
    files = sorted(p for p in SNAP.rglob("*") if p.is_file())
    lines = [f"{sha(p)}  {p.relative_to(SNAP).as_posix()}" for p in files]
    for p in files:                                                  # 복사본 = 원본
        assert sha(p) == sha(W / "pipeline" / p.relative_to(SNAP)), p
    MANI.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    h_mani = sha(MANI)
    # 입력, 환경
    rows_in = []
    for rel, role, src in INPUTS:
        h = sha(ROOT / rel)
        assert h == EXPECT[rel], (rel, h)
        rows_in.append(f"| `{rel.replace('/', chr(92))}` | {role} | `{h}` | {src} |")
    rows_env = [f"| `{rel.replace('/', chr(92))}` | `{sha(ROOT / rel)}` |" for rel in ENVS]
    md = f"""# 프로토콜 기록 (v1 확정)

기록 시각: **{now:%Y-%m-%d %H:%M:%S} KST** (UTC+09:00)

## 프로토콜
| 파일 | SHA-256 |
|---|---|
| `work\\prereg\\protocol_v1.md` | `{h_proto}` |

이 해시 이후 `protocol_v1.md`와 `work\\pipeline\\`을 바꾸면 그 뒤 결과는 "탐색적"으로 표기한다.

## 코드 고정
- `work\\pipeline\\` 전체를 `work\\prereg\\code_snapshot_v1\\`에 복사했다(`__pycache__` 폴더 제외: 실행 때마다 생기는 바이트코드와 numba 캐시). 파일 {len(files)}개.
- 파일별 SHA-256 목록: `work\\prereg\\code_snapshot_v1_manifest.txt` (한 줄에 "SHA-256, 공백 두 칸, 상대 경로", 경로 이름순, LF, UTF-8)
- **목록 파일의 SHA-256: `{h_mani}`**

| SHA-256 | 파일 |
|---|---|
""" + "\n".join(f"| `{l.split('  ', 1)[0]}` | `{l.split('  ', 1)[1]}` |" for l in lines) + f"""

## 입력 자료
| 복사본 | 역할 | SHA-256 | 원본 출처 |
|---|---|---|---|
""" + "\n".join(rows_in) + f"""

- 모든 사양의 시장수익률 Rm은 `factors_44_base.csv`의 size 10분위 VW다(2.1절).
- 정정공시 이전 값 견고성 자료는 `factors_39_capw_firstfiled.csv`의 39개 팩터와, 주 자료 `factors_44_capw.csv`의 SJY 5개(age, roa, roe, rome, valuem; 원래 값)를 합친 44개다(8절).
- 시뮬레이션 생성기 기준(C, NV의 h, BB·BB-dm 재표집 원천)은 주 자료(capw, Rm base)의 전체 기간 z에서 만든다(4.1절).

## 환경
| 파일 | SHA-256 |
|---|---|
""" + "\n".join(rows_env) + """

실행 환경: `work\\.condaenv` (Python 3.13.9, numpy 2.3.5 MKL, scikit-learn 1.7.2, numba 0.65.1).
""" + SEEDS
    REC.write_text(md, encoding="utf-8")
    print(f"protocol_v1.md {h_proto}\nmanifest {h_mani} ({len(files)} files)\nrecord {REC} at {now:%Y-%m-%d %H:%M:%S} KST")


if __name__ == "__main__":
    main()
