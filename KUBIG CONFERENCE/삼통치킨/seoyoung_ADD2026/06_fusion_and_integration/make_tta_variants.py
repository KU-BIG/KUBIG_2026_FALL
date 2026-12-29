#!/usr/bin/env python3
"""[구현만, 실험 검증 전] 방식 C용 TTA(테스트 시간 변형) 만들기: 클립마다 변형본을 만들어 판정을 여러 번 보게 함.

변형 3종: noise(SNR 20 dB 백색 잡음), mp3(64k), resample(16k -> 8k -> 16k). 각 파일을 독립적으로 처리해요
(다른 eval 파일을 참조하지 않음 = 대회의 '파일별 독립 처리' 규칙 준수).
    python make_tta_variants.py --audio-dir ../data/dev --out ../data/tta
"""
import argparse
import subprocess
import zlib
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def sh(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for v in ("noise", "mp3", "resample"):
        (a.out / v).mkdir(parents=True, exist_ok=True)
    for f in sorted(a.audio_dir.glob("*.wav")):
        y, sr = sf.read(f, dtype="float32")
        rng = np.random.default_rng(zlib.crc32(f.stem.encode()))
        y1 = y + rng.normal(0, np.sqrt(np.mean(y ** 2) / 100 + 1e-12), y.shape).astype("float32")
        sf.write(a.out / "noise" / f.name, np.clip(y1, -1, 1), sr, subtype="PCM_16")
        with tempfile.TemporaryDirectory() as td:
            m = Path(td) / "t.mp3"
            sh(["ffmpeg", "-y", "-loglevel", "error", "-i", str(f), "-b:a", "64k", str(m)])
            sh(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m), "-ar", str(sr), "-c:a", "pcm_s16le", str(a.out / "mp3" / f.name)])
        sh(["ffmpeg", "-y", "-loglevel", "error", "-i", str(f), "-af", f"aresample=8000,aresample={sr}",
            "-c:a", "pcm_s16le", str(a.out / "resample" / f.name)])
    print("done")


if __name__ == "__main__":
    main()
