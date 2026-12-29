#!/usr/bin/env python3
"""방식 A(라벨 위임): 판정기가 정한 라벨에 맞는 Evidence를 붙여 제출 jsonl을 만든다.

- 판정(label)은 판정기 예측 jsonl에서 가져오고, Evidence는 '그 라벨과 맞는' 것만 사용 (설명과 판정이 어긋나면 안 됨)
- Evidence 출처: (1) --evidence-jsonl (LALM이 라벨 조건부로 만든 file_id,explanation) 우선
                 (2) 없거나 형식이 틀리면 --medoid-real / --medoid-fake 텍스트 파일(클래스 대표 문장)로 대체
- 각 파일을 독립적으로 처리해요 (다른 파일의 정보를 쓰지 않음)
    python integrate_submission.py --pred pred.jsonl --medoid-real medoid_real.txt --medoid-fake medoid_fake.txt \
        --evidence-jsonl lalm.jsonl --out submission.jsonl
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_jsonl  # noqa: E402

TAG = re.compile(r"<Evidence>.*?</Evidence>", re.S | re.I)


def ok_evidence(t):
    return isinstance(t, str) and bool(TAG.search(t))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--evidence-jsonl", default=None)
    ap.add_argument("--medoid-real", required=True)
    ap.add_argument("--medoid-fake", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    med = {"real": Path(a.medoid_real).read_text(encoding="utf-8").strip(),
           "fake": Path(a.medoid_fake).read_text(encoding="utf-8").strip()}
    gen = {}
    if a.evidence_jsonl:
        for r in read_jsonl(a.evidence_jsonl):
            gen[r["file_id"]] = r
    n_gen = n_med = 0
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in read_jsonl(a.pred):
            lab = r["label"]
            g = gen.get(r["file_id"])
            # 생성 결과에 라벨이 있으면 판정과 같아야 쓴다
            if g and ok_evidence(g.get("explanation")) and g.get("label", lab) == lab:
                expl, n_gen = g["explanation"], n_gen + 1
            else:
                expl, n_med = med[lab], n_med + 1
            f.write(json.dumps({"file_id": r["file_id"], "label": lab, "explanation": expl}, ensure_ascii=False) + "\n")
    print(f"저장 {a.out}: 생성 Evidence {n_gen}개, medoid 대체 {n_med}개")


if __name__ == "__main__":
    main()
