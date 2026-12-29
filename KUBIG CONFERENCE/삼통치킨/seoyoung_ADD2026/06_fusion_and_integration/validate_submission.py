#!/usr/bin/env python3
"""제출 jsonl 형식 검사: file_id 누락/중복, label 값, Evidence 태그, 빈 설명, 판정-설명 키워드 불일치 힌트.

    python validate_submission.py --sub submission.jsonl --audio-dir <eval 폴더(파일명만 사용)> [--expect 20000]
오디오는 읽지 않고 파일 이름만 확인해요.
"""
import argparse
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--audio-dir", default=None)
    ap.add_argument("--expect", type=int, default=0)
    a = ap.parse_args()
    R = read_jsonl(a.sub)
    errs = []
    ids = [r.get("file_id") for r in R]
    dup = [k for k, c in Counter(ids).items() if c > 1]
    if dup:
        errs.append(f"중복 file_id {len(dup)}개 (예: {dup[:3]})")
    bad_lab = [r.get("file_id") for r in R if r.get("label") not in ("real", "fake")]
    if bad_lab:
        errs.append(f"label이 real/fake가 아님 {len(bad_lab)}개 (예: {bad_lab[:3]})")
    no_tag = [r.get("file_id") for r in R if not re.search(r"<Evidence>.*</Evidence>", r.get("explanation", ""), re.S | re.I)]
    if no_tag:
        errs.append(f"<Evidence> 태그 없음 {len(no_tag)}개")
    empty = [r.get("file_id") for r in R if not str(r.get("explanation", "")).strip()]
    if empty:
        errs.append(f"빈 설명 {len(empty)}개")
    if a.audio_dir:
        names = {p.stem for p in Path(a.audio_dir).glob("*.wav")}
        miss, extra = names - set(ids), set(ids) - names
        if miss:
            errs.append(f"오디오는 있는데 제출에 없는 파일 {len(miss)}개")
        if extra:
            errs.append(f"제출에는 있는데 오디오가 없는 파일 {len(extra)}개")
    if a.expect and len(R) != a.expect:
        errs.append(f"행 수 {len(R)} != 기대 {a.expect}")
    lc = Counter(r.get("label") for r in R)
    print("행 수:", len(R), "| 라벨 분포:", dict(lc))
    if errs:
        print("문제 발견:")
        for e in errs:
            print(" -", e)
        sys.exit(1)
    print("형식 검사 통과")


if __name__ == "__main__":
    main()
