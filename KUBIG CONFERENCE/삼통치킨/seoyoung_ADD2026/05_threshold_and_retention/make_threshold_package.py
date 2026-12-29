#!/usr/bin/env python3
"""D006w의 판정 임계값을 2.8165 -> 0.19로 바꾼 제출용 패키지(detector_pkg_D006w_thr019.zip)를 만들고,
바뀐 판정 목록(flip csv)을 저장해요. 모델 가중치는 그대로이고 model.pt의 'threshold' 값만 바꿔요.

사용 (팀 detector_pkg zip과 D006w 예측 jsonl이 있을 때):
    python make_threshold_package.py --pkg-zip detector_pkg_20261119.zip --thr 0.19 --out detector_pkg_D006w_thr019.zip \
        --pred pred_D006w_multi.jsonl --flip-csv flip_D006w_thr019.csv

근거(dev만 사용): hard-val(hardval_threshold_check.py)에서 0.19가 2.817보다 균형정확도가 같거나 높았고, 학습 분포와 맞는 dev에서도 손해가 없었어요.
eval 점수로 임계값을 맞추지 않았고, 예측 jsonl은 변경 규모(몇 개가 바뀌는지) 확인용이에요.
실제 효과: 410개 클립의 판정이 fake->real로 바뀌고 fake 비율 0.218 -> 0.183.
"""
import argparse
import glob
import json
import os
import shutil
import tempfile
import zipfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkg-zip", required=True)
    ap.add_argument("--model-rel", default="models/D006w/model.pt")
    ap.add_argument("--thr", type=float, default=0.19)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pred", help="(선택) 기존 임계값의 예측 jsonl: file_id,score,label")
    ap.add_argument("--flip-csv")
    a = ap.parse_args()

    import torch
    work = tempfile.mkdtemp()
    zipfile.ZipFile(a.pkg_zip).extractall(work)
    p = glob.glob(f"{work}/**/{a.model_rel}", recursive=True)[0]
    ck = torch.load(p, map_location="cpu", weights_only=True)
    print("기존 임계값:", ck["threshold"])
    ck["threshold"] = a.thr
    torch.save(ck, p)
    print("바뀐 임계값:", torch.load(p, map_location="cpu", weights_only=True)["threshold"])
    top = p.split("/models/")[0]
    out = a.out[:-4] if a.out.endswith(".zip") else a.out
    shutil.make_archive(out, "zip", os.path.dirname(top), os.path.basename(top))
    print("저장:", out + ".zip")

    if a.pred:                                   # 판정이 바뀌는 클립 목록
        import pandas as pd
        old = pd.read_json(a.pred, lines=True)[["file_id", "score", "label"]]
        old["label_new"] = (old.score >= a.thr).map({True: "real", False: "fake"})
        flip = old[old.label != old.label_new]
        print("판정이 바뀐 클립:", len(flip), flip.groupby(["label", "label_new"]).size().to_dict(),
              "| 새 fake 비율:", round(float((old.label_new == "fake").mean()), 3))
        if a.flip_csv:
            flip[["file_id", "label", "label_new", "score"]].to_csv(a.flip_csv, index=False)


if __name__ == "__main__":
    main()
