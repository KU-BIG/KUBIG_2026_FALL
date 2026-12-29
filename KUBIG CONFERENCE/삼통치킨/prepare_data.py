#!/usr/bin/env python3
"""공식 학습 데이터 zip(track2_training_datasets*.zip)에서 필요한 폴더만 풀어요.

    python prepare_data.py --zip track2_training_datasets.zip --out data --parts dev labels train

결과: data/dev/*.wav, data/train/*.wav, data/labels/{train,dev}_labels.jsonl
(데이터 자체는 대회 규정상 이 저장소에 포함하지 않아요. 주최측이 배포한 zip을 직접 받아야 해요.)
"""
import argparse
import shutil
import zipfile
from pathlib import Path, PurePosixPath


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--parts", nargs="+", default=["dev", "labels"], choices=["train", "dev", "labels"])
    a = ap.parse_args()
    assert zipfile.is_zipfile(a.zip), f"zip이 아니에요: {a.zip}"
    a.out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(a.zip) as zf:
        for m in zf.infolist():
            if m.is_dir():
                continue
            parts = PurePosixPath(m.filename).parts
            if "track2_training_datasets" in parts:
                rel = parts[parts.index("track2_training_datasets") + 1:]
            else:
                rel = parts
            if not rel or rel[0] not in a.parts or ".." in rel:
                continue
            dest = a.out.joinpath(*rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with zf.open(m) as s, dest.open("wb") as o:
                    shutil.copyfileobj(s, o)
    for p in a.parts:
        d = a.out / p
        print(p, len(list(d.glob("*.wav"))) if p != "labels" else [x.name for x in d.glob("*")])


if __name__ == "__main__":
    main()
