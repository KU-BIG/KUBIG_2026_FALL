#!/usr/bin/env python3
"""마지막 제출 직전 'train+dev 합쳐 재학습'용 목록 만들기. train과 dev에 같은 오디오가 있으면 한쪽만 남긴다
(예: train_006865 == dev_000621 로 확인된 중복).

오디오 바이트의 해시로 중복을 찾아요 (파일 이름이 아니라 내용 기준).
    python merge_train_dev.py --data-root ../data --out ../data/labels/train_dev_merged.jsonl
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl  # noqa: E402


def h(path):
    y, sr = sf.read(path, dtype="int16")
    return hashlib.sha1(y.tobytes() + str(sr).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    seen, rows, dup = {}, [], []
    for split in ("train", "dev"):
        for r in read_jsonl(a.data_root / "labels" / f"{split}_labels.jsonl"):
            key = h(a.data_root / split / f"{r['file_id']}.wav")
            if key in seen:
                dup.append((seen[key], r["file_id"]))
                continue
            seen[key] = r["file_id"]
            rows.append({**r, "split": split})
    a.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"합친 개수 {len(rows)} | 중복 제거 {len(dup)}개: {dup[:5]}")


if __name__ == "__main__":
    main()
