#!/usr/bin/env python3
"""'센 열화 검증셋'에서 임계값 2.817(원래) vs 0.19(조정) 비교 (dev만 사용, eval 미사용).

hard-val 만들기: dev에서 real/fake 각 1,500개를 뽑아 SNR 5~20 dB 잡음 -> 2~6배 증폭 후 클리핑 -> (90%) 앞뒤 0.1~1초 0 패딩.
D006w 예측을 받은 뒤 이 스크립트로 임계값별 recall을 봐요.

    python hardval_threshold_check.py make --data-root ../data --out ../data/hardval
    # (팀 패키지) python predict.py --model models/D006w/model.pt --audio-dir data/hardval --out pred_hardval_D006w.jsonl --mode multi
    python hardval_threshold_check.py score --pred pred_hardval_D006w.jsonl --labels ../data/hardval/labels.json
결과 기록: 임계값 0.19 BA 0.998 vs 2.817 BA 0.994.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import read_labels  # noqa: E402


def make(a):
    lab = read_labels(Path(a.data_root) / "labels" / "dev_labels.jsonl")
    rng = np.random.default_rng(0)
    rows = [{"file_id": k, "label": v} for k, v in sorted(lab.items())]
    pick = [r for c in ("real", "fake") for r in rng.permutation([r for r in rows if r["label"] == c])[:1500]]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    labels = {}
    for r in pick:
        x, sr = sf.read(Path(a.data_root) / "dev" / f"{r['file_id']}.wav", dtype="float32")
        x = x if x.ndim == 1 else x[:, 0]
        snr = rng.uniform(5, 20)
        x = x + rng.standard_normal(len(x)).astype("float32") * (np.sqrt(np.mean(x ** 2)) + 1e-8) * 10 ** (-snr / 20)
        x = np.clip(x * rng.uniform(2, 6), -0.99, 0.99)
        if rng.random() < 0.9:
            x = np.concatenate([np.zeros(int(rng.uniform(.1, 1) * sr), "float32"), x,
                                np.zeros(int(rng.uniform(.1, 1) * sr), "float32")])
        sf.write(out / f"{r['file_id']}.wav", x, sr, subtype="PCM_16")
        labels[r["file_id"]] = r["label"]
    (out / "labels.json").write_text(json.dumps(labels))
    print("만든 클립:", len(labels))


def score(a):
    import pandas as pd
    from sklearn.metrics import roc_curve
    lab = json.loads(Path(a.labels).read_text())
    p = pd.read_json(a.pred, lines=True)
    p["y"] = p.file_id.map(lab).eq("real").astype(int)
    fpr, tpr, thr = roc_curve(p.y, p.score)
    k = np.argmin(np.abs((1 - tpr) - fpr))
    print(f"hardval EER {(fpr[k] + 1 - tpr[k]) / 2:.4f} | EER 임계값 {thr[k]:.3f}")
    for t in [2.817, 0.19, thr[k]]:
        r_ = (p.score[p.y == 1] >= t).mean()
        f_ = (p.score[p.y == 0] < t).mean()
        print(f"임계값 {t:7.3f}: real recall {r_:.3f} | fake recall {f_:.3f} | BA {(r_ + f_) / 2:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    m = sp.add_parser("make")
    m.add_argument("--data-root", required=True)
    m.add_argument("--out", required=True)
    s = sp.add_parser("score")
    s.add_argument("--pred", required=True)
    s.add_argument("--labels", required=True)
    a = ap.parse_args()
    make(a) if a.cmd == "make" else score(a)
