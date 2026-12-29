#!/usr/bin/env python3
"""dev 오디오에 열화를 입힌 '스트레스 세트'를 만들어 판정기의 약점을 찾는 도구.

세트 종류 (모두 정답 라벨은 원본 dev와 같고, 파일마다 시드가 고정돼요):
  chain     열화 체인 전체를 강하게(strength 1.5) 적용
  concat    같은 클래스 클립 이어붙이기 (5~15초 로그균등)
  hardnoise 센 백색 잡음 (SNR -5~0 dB)
  ab_<op>   체인의 연산 하나씩만 켠 세트 (peak/eq/codec/comp/clip/zero/reverb/noise), dev의 1/4(500개)
  rv_short / rv_mid / rv_long   잔향 길이별 (RT60 0.1~0.3 / 0.3~0.5 / 0.5~0.8 s)
  dc_removed / real_dc  DC 오프셋을 지우거나 real에만 더함 (DC가 지름길인지 확인)
  gain_flip / midEQ_flip  fake는 키우고 real은 줄이는 방향 이동 (-5.34/+5.34 dB 등 통계 기반 반전)

사용: python build_stress_sets.py --data-root ../data --out ../data/stress --sets chain concat hardnoise ab
(생성물은 평가 전용이라 학습에 쓰지 않아요. wav는 레포에 올리지 않아요.)
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aug_chain as A                       # noqa: E402
from common import read_labels              # noqa: E402

SEED = 7
AB_OPS = {"peak": dict(), "eq": dict(eq=1.0), "codec": dict(codec=1.0), "comp": dict(comp=1.0),
          "clip": dict(clip=1.0), "zero": dict(zero=1.0), "reverb": dict(reverb=1.0), "noise": dict(noise=1.0)}
RV = {"rv_short": (0.1, 0.3), "rv_mid": (0.3, 0.5), "rv_long": (0.5, 0.8)}


def save(d, i, y, sr):
    sf.write(d / f"{i}.wav", y, sr, subtype="PCM_16")


def build(out, name, ids, lab, dev, fn):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, i in enumerate(ids):
        rng = np.random.default_rng([SEED, k])
        y, sr = sf.read(dev / f"{i}.wav", dtype="float32")
        y2, log = fn(y, sr, rng, i)
        save(d, i, y2, sr)
        rows.append({"file_id": i, "label": lab[i], "dur": round(len(y2) / sr, 2), "log": json.dumps(log)})
    with open(out / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sets", nargs="+", default=["chain", "concat", "hardnoise", "ab", "rv"],
                    choices=["chain", "concat", "hardnoise", "ab", "rv", "dc"])
    a = ap.parse_args()
    dev = a.data_root / "dev"
    lab = read_labels(a.data_root / "labels" / "dev_labels.jsonl")
    ids = sorted(lab)
    pool = {c: [dev / f"{i}.wav" for i in ids if lab[i] == c] for c in ("real", "fake")}
    sub = ids[::4]

    if "chain" in a.sets:
        build(a.out, "v3_chain", ids, lab, dev,
              lambda y, sr, rng, i: A.apply_chain(y, sr, rng, holdout=set(), strength=1.5))
    if "concat" in a.sets:
        def f_concat(y, sr, rng, i):
            T = float(np.exp(rng.uniform(np.log(5), np.log(15))))
            out, used = A.concat_same_class(pool[lab[i]], sr, rng, T, first=dev / f"{i}.wav")
            return out, {"parts": len(used)}
        build(a.out, "v3_concat", ids, lab, dev, f_concat)
    if "hardnoise" in a.sets:
        build(a.out, "v3_hardnoise", ids, lab, dev,
              lambda y, sr, rng, i: A.op_noise(y, sr, rng, set(), beta=0.0, snr_range=(-5, 0)))
    if "ab" in a.sets:                                  # 연산 하나씩 켜기
        for nm, p in AB_OPS.items():
            probs = dict(reverb=0, noise=0, eq=0, codec=0, comp=0, clip=0, zero=0)
            probs.update(p)
            build(a.out, f"ab_{nm}", sub, lab, dev,
                  lambda y, sr, rng, i, probs=probs: A.apply_chain(y, sr, rng, p=probs, holdout=set(), strength=1.0))
    if "rv" in a.sets:                                  # 잔향 길이별
        for nm, (lo, hi) in RV.items():
            def f(y, sr, rng, i, lo=lo, hi=hi):
                rt60, wet = rng.uniform(lo, hi), rng.uniform(0.05, 0.3)
                t = np.arange(int(rt60 * sr)) / sr
                rir = wet * rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
                rir[0] = 1.0
                out = A.signal.fftconvolve(y, rir)[: len(y)]
                out = (out * (A._rms(y) / A._rms(out))).astype(np.float32)
                return A._clip(out), {"rt60": round(rt60, 2), "wet": round(wet, 2)}
            build(a.out, f"ab_{nm}", sub, lab, dev, f)
    if "dc" in a.sets:                                  # DC가 지름길인지 확인
        def rm_dc(y, sr, rng, i):
            nz = np.flatnonzero(y != 0)
            if len(nz):
                y = y.copy()
                y[nz[0]:nz[-1] + 1] -= y[nz[0]:nz[-1] + 1].mean()
            return y, {}
        build(a.out, "v6_dc", ids, lab, dev, rm_dc)


if __name__ == "__main__":
    main()
