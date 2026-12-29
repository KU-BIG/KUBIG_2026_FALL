#!/usr/bin/env python3
"""처음 보는 열화에 대한 홀드아웃 dev 3종 만들기: MP3 64k, Opus 24k, 전화 대역.

- dev_codec_mp3 : libmp3lame 64 kbps 로 인코딩했다가 다시 wav로
- dev_codec_opus: libopus 24 kbps
- dev_telephone : 300~3400 Hz 대역 제한 후 8 kHz로 내렸다가 원래 샘플레이트로 복원
코덱 지연으로 길이가 달라지면 원본 길이에 맞춰 자르거나 0으로 채워요(파일 길이가 달라지면 안 되므로).
ffmpeg가 필요해요.

    python make_dev_codec_variants.py --data-root ../data
"""
import argparse
import csv
import os
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

COND = {
    "dev_codec_mp3": {"codec": "libmp3lame", "bitrate": "64k", "ext": "mp3"},
    "dev_codec_opus": {"codec": "libopus", "bitrate": "24k", "ext": "opus"},
    "dev_telephone": {"codec": None},
}


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def fix_length(path, n):
    y, sr = sf.read(path, dtype="float32")
    if len(y) > n:
        y = y[:n]
    elif len(y) < n:
        y = np.pad(y, [(0, n - len(y))] + [(0, 0)] * (y.ndim - 1))
    sf.write(path, y, sr, subtype="PCM_16")


def process(args):
    cond, wav, data = args
    cfg = COND[cond]
    info = sf.info(wav)
    sr, n = info.samplerate, info.frames
    row = {"file_id": wav.stem, "condition": cond, "sr": sr,
           "setting": cfg.get("bitrate", "bandpass300-3400Hz_8kHz")}
    out = data / cond / wav.name
    if out.exists():                       # 끊겨도 이어서 만들 수 있게, 이미 맞게 만들어진 파일은 건너뜀
        try:
            o = sf.info(out)
            if (o.samplerate, o.frames) == (sr, n):
                return row
        except Exception:
            pass
    part = out.with_name(out.stem + ".part.wav")
    if cfg["codec"]:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / f"t.{cfg['ext']}"
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
                 "-c:a", cfg["codec"], "-b:a", cfg["bitrate"], str(tmp)])
            run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(tmp),
                 "-ar", str(sr), "-c:a", "pcm_s16le", str(part)])
    else:
        run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(wav),
             "-af", f"highpass=f=300,lowpass=f=3400,aresample=8000,aresample={sr}",
             "-c:a", "pcm_s16le", str(part)])
    fix_length(part, n)
    part.replace(out)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True, help="dev/ 폴더가 들어 있는 곳 (결과도 여기에 생겨요)")
    ap.add_argument("--expect", type=int, default=2000, help="dev wav 개수 확인용 (0이면 확인 안 함)")
    a = ap.parse_args()
    data = a.data_root
    wavs = sorted((data / "dev").glob("*.wav"))
    if a.expect:
        assert len(wavs) == a.expect, f"dev wav가 {a.expect}개가 아니에요: {len(wavs)}"

    for cond in COND:
        (data / cond).mkdir(exist_ok=True)
        for p in (data / cond).glob("*.part.wav"):
            p.unlink()
        with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
            rows = list(ex.map(process, [(cond, w, data) for w in wavs]))
        with open(data / f"{cond}_config.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print(cond, len(list((data / cond).glob("*.wav"))), "files", flush=True)

    bad = 0                                  # 길이와 샘플레이트가 원본과 같은지 확인
    for cond in COND:
        for w in wavs:
            x, y = sf.info(w), sf.info(data / cond / w.name)
            if (x.samplerate, x.frames) != (y.samplerate, y.frames):
                bad += 1
    print("원본과 길이/샘플레이트 불일치:", bad)


if __name__ == "__main__":
    main()
