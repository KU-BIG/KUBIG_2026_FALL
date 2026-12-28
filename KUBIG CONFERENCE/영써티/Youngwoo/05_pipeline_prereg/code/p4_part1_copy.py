r"""[P4 Part 1] team\ 2차 묶음(2026-12-19)을 work\data\ 로 복사하고 SHA-256 대조.
- 원본 대 복사본, 그리고 팀원 README 의 해시 표(SJY us_data\README.md, JHP task2·task3 README.md)와 대조한다.
- 분석 파일 factors_44_capw.csv 의 해시(프로토콜 2.1절)도 다시 확인한다.
출력: work/prereg/input_hashes_v3.csv
사용: python work/code/p4_part1_copy.py
"""
import hashlib
import re
import shutil
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SJY = ROOT / "team/SJY/SJY_results_2026-12-19/SJY_results_2026-12-19"      # zip 을 푼 폴더가 한 단계 더 있음
JHP = ROOT / "team/JHP/JHP_results_2026-12-19/1229"                          # zip 을 푼 폴더가 1229\ 아래에 있음
DATA = ROOT / "work/data"
US = DATA / "us"
PROTOCOL_CAPW = "f4f8ad5951944f3cbc95fe2760d32fb62f05fb2dff17182377af3d1109212e23"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def readme_hashes_sjy():
    """SJY us_data/README.md 끝의 '해시  경로' 줄 → {us_data 기준 경로: 해시}."""
    txt = (SJY / "us_data/README.md").read_text(encoding="utf-8")
    return {m.group(2).strip(): m.group(1) for m in re.finditer(r"^([0-9a-f]{64})\s+(\S.*)$", txt, re.M)}


def readme_hashes_jhp(path):
    """JHP README 표 '| 파일 | `해시` |' → {파일: 해시}."""
    txt = Path(path).read_text(encoding="utf-8")
    return {m.group(1).strip(): m.group(2) for m in re.finditer(r"^\|\s*([^|]+?)\s*\|(?:[^|]*\|)?\s*`([0-9a-f]{64})`\s*\|", txt, re.M)}


def main():
    hs_sjy = readme_hashes_sjy()
    hs_t2 = readme_hashes_jhp(JHP / "task2_jkp_korea/README.md")
    hs_t3 = readme_hashes_jhp(JHP / "task3_pit/README.md")
    pairs = []                                        # (원본, 복사본, README 해시 또는 None, README 이름)
    for sub in ("daily", "monthly"):
        for f in sorted((SJY / "us_data/hks" / sub).glob("*.csv")):
            pairs.append((f, US / "hks" / sub / f.name, hs_sjy.get(f"hks/{sub}/{f.name}"), "SJY us_data/README.md"))
    for name in ("hks_anomaly_map.csv", "hks_daily_vs_monthly.csv"):
        pairs.append((SJY / "us_data/tables" / name, US / "hks" / name, hs_sjy.get(f"tables/{name}"), "SJY us_data/README.md"))
    pairs.append((SJY / "us_data/jkp/usa_jkp_vw_cap_daily_long.csv.gz", US / "jkp/usa_jkp_vw_cap_daily_long.csv.gz",
                  hs_sjy.get("jkp/usa_jkp_vw_cap_daily_long.csv.gz"), "SJY us_data/README.md"))
    pairs.append((SJY / "us_data/tables/jkp_coverage.csv", US / "jkp/jkp_coverage.csv", hs_sjy.get("tables/jkp_coverage.csv"),
                  "SJY us_data/README.md"))
    for s in ("capw", "base"):
        pairs.append((JHP / f"task3_pit/korea_data_factor_{s}_firstfiled.csv", DATA / f"factors_39_{s}_firstfiled.csv",
                      hs_t3.get(f"korea_data_factor_{s}_firstfiled.csv"), "JHP task3_pit/README.md"))
    pairs.append((JHP / "task2_jkp_korea/our_data/korea_data_factor_capw_44.csv", DATA / "factors_44_capw_jhp.csv",
                  hs_t2.get("our_data/korea_data_factor_capw_44.csv"), "JHP task2_jkp_korea/README.md"))
    rows = []
    for src, dst, h_readme, rname in pairs:
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        hs, hd = sha(src), sha(dst)
        rows.append(dict(kind="copy", source=str(src.relative_to(ROOT)), copy=str(dst.relative_to(ROOT)), bytes=src.stat().st_size,
                         sha256_source=hs, sha256_copy=hd, match=hs == hd, sha256_readme=h_readme or "", readme=rname,
                         readme_match=(hs == h_readme) if h_readme else None))
    p = DATA / "factors_44_capw.csv"
    h = sha(p)
    rows.append(dict(kind="check", source="", copy=str(p.relative_to(ROOT)), bytes=p.stat().st_size, sha256_source="", sha256_copy=h,
                     match=h == PROTOCOL_CAPW, sha256_readme=PROTOCOL_CAPW, readme="protocol_v1_candidate 2.1", readme_match=h == PROTOCOL_CAPW))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "work/prereg/input_hashes_v3.csv", index=False, encoding="utf-8-sig")
    c = df[df.kind == "copy"]
    print(f"copied {len(c)} files, {c.bytes.sum() / 1e6:.1f} MB; source==copy: {int(c.match.sum())}/{len(c)}")
    print(f"README hash listed: {int((c.sha256_readme != '').sum())}/{len(c)}; README match: {int((c.readme_match == True).sum())}"  # noqa: E712
          f"; mismatch: {int((c.readme_match == False).sum())}")  # noqa: E712
    nolist = c[c.sha256_readme == ""]
    if len(nolist):
        print("README 해시 표에 없는 파일:", len(nolist))
        print(nolist.source.str.replace(str(SJY.relative_to(ROOT)), "SJY").to_string())
    print(df[df.kind == "check"][["copy", "match"]].to_string())
    print(df[~df["copy"].str.contains(r"hks\\(daily|monthly)", regex=True)][["copy", "sha256_copy", "readme_match"]].to_string())


if __name__ == "__main__":
    main()
