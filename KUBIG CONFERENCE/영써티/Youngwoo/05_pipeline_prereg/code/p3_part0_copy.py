r"""[P3 Part 0] team\ 입력을 work\data\ 로 영어 이름 복사, SHA-256 대조, 원본 3개 해시 재확인.
출력: work/prereg/input_hashes_v2.csv
사용: python work/code/p3_part0_copy.py   (어디서 실행해도 됨)
"""
import hashlib
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JHP = ROOT / "team/JHP/조호평 작업 1-3"
SJY = ROOT / "team/SJY/SJY_작업결과_2026-12-10"
DATA = ROOT / "work/data"
SCHEMES = ("base", "ex2", "capw", "capshare")
OLD = {"korea_data_factor.csv": "4538454034d9a7e6155887293c4bba27d083f36a853d147ce2d8d097c95c9bef",
       "daily_panel.npz": "3e6cc8d4c8081e07c01e80da13b5d233893b6f8b43950ca4bed88eec78fee6a8",
       "monthly_stock.csv": "90affd624563489ef9858319e52d6f562118d7d689b836c81181a31bd08b287a"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    pairs = [(SJY / f"02_데이터/factor_long/korea_data_factor_{s}.csv", DATA / f"factors_44_{s}.csv") for s in SCHEMES]
    pairs += [(JHP / f"결과/market_return_{s}.csv", DATA / f"market_{s}.csv") for s in SCHEMES]
    pairs += [(JHP / "v4/korea_data_factor_v4.csv", DATA / "korea_v4.csv"),
              (JHP / "작업2_문헌방향_목록.csv", DATA / "direction_list.csv")]
    rows = []
    for src, dst in pairs:
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        hs, hd = sha(src), sha(dst)
        rows.append(dict(kind="copy", source=str(src.relative_to(ROOT)), copy=str(dst.relative_to(ROOT)), bytes=src.stat().st_size,
                         sha256_source=hs, sha256_copy=hd, match=hs == hd, sha256_p0=""))
    for name, h0 in OLD.items():
        p = ROOT / name
        h = sha(p)
        rows.append(dict(kind="original", source=name, copy="", bytes=p.stat().st_size, sha256_source=h, sha256_copy="",
                         match=h == h0, sha256_p0=h0))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "work/prereg/input_hashes_v2.csv", index=False, encoding="utf-8-sig")
    print(df[["kind", "copy", "source", "bytes", "match"]].to_string())
    print(df[["copy", "sha256_source"]].to_string())


if __name__ == "__main__":
    main()
