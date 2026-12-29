#!/usr/bin/env python3
"""Build the stress-test dev sets v2 (shared with the Evidence/LLM side of the team).

    python detector/make_stress_v2.py [--workers 12] [--seed 2026]

Output (data/ is never committed — derived from the ADD 2026 dataset):
  data/stress_v2/<COND>/<file_id>.wav    16 kHz mono PCM16, same file_id as dev
  data/stress_v2/<COND>/manifest.jsonl   {file_id, label, condition, n_samples}
  data/stress_v2/<COND>/swift.jsonl      copy of data/swift/dev.jsonl with audios -> this dir
                                         (use as --subset for eval_add2026.py)
Conditions (applied to the ORIGINAL dev wav; every sample processed independently):
  S0_orig       original, byte copy
  S1_loudnorm   RMS normalised to -30 dBFS (= evaluate.py stress 'loudnorm')
  S2_trim       energy-VAD trim of leading/trailing silence (= stress 'trim')
  S3_requant    LUFS -> -27, then 16-bit requantisation with +-1 LSB TPDF dither
  S4_noisepad   6437 samples (~0.402 s) of white noise at -55 dBFS added to BOTH ends.
                Length chosen co-prime with hop sizes so the n%hop granularity cue is destroyed
                (v2.0 used exactly 0.4 s = 6400 samples, which preserved n%200 -- fixed in v2.1).
                Level is outside D004's train range (-70..-60 dBFS).
  S5_snr20      additive white Gaussian noise, SNR 20 dB w.r.t. whole-clip RMS
  S6_mp3_64k    MP3 64 kbps round trip (ffmpeg libmp3lame; encoder delay kept)
  S7_rs8k       resample 16k -> 8k -> 16k (scipy resample_poly)
All other quantisation to PCM16 is round-to-nearest without dither.
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import ROOT, SR, lufs_normalize, read_labels, rms_db, set_rms_db, tpdf, vad_bounds, white  # noqa: E402

OUT = ROOT / 'data' / 'stress_v2'
CONDS = ['S0_orig', 'S1_loudnorm', 'S2_trim', 'S3_requant', 'S4_noisepad', 'S5_snr20', 'S6_mp3_64k', 'S7_rs8k']


def to_pcm16(x, rng=None, dither_lsb=False):
    y = x * 32768.0
    if dither_lsb:
        y = y + (rng.uniform(-0.5, 0.5, len(y)) + rng.uniform(-0.5, 0.5, len(y)))
    return np.clip(np.round(y), -32768, 32767).astype(np.int16)


def process(job):
    cond, ci, i, fid, seed = job
    src = ROOT / 'data' / 'dev' / f'{fid}.wav'
    dst = OUT / cond / f'{fid}.wav'
    if cond == 'S0_orig':
        shutil.copyfile(src, dst)
        return fid, sf.info(str(dst)).frames
    rng = np.random.default_rng((seed, ci, i))
    x = sf.read(str(src), dtype='float32')[0]
    if cond == 'S1_loudnorm':
        q = to_pcm16(set_rms_db(x, -30.0))
    elif cond == 'S2_trim':
        s, e = vad_bounds(x)
        q = to_pcm16(x[s:e] if e - s >= SR // 4 else x)
    elif cond == 'S3_requant':
        q = to_pcm16(lufs_normalize(x, -27.0), rng, dither_lsb=True)
    elif cond == 'S4_noisepad':
        n = 6437   # ~0.402 s; NOT a multiple of any hop size (6437 = 41*157) so n % hop changes
        q = to_pcm16(np.concatenate([white(n, -55.0, rng), x, white(n, -55.0, rng)]))
    elif cond == 'S5_snr20':
        q = to_pcm16(x + white(len(x), rms_db(x) - 20.0, rng))
    elif cond == 'S6_mp3_64k':
        with tempfile.TemporaryDirectory() as td:
            mp3 = Path(td) / 'a.mp3'
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(src), '-codec:a', 'libmp3lame', '-b:a', '64k', str(mp3)], check=True)
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', str(mp3), '-ar', str(SR), '-ac', '1',
                            '-c:a', 'pcm_s16le', str(dst)], check=True)
        return fid, sf.info(str(dst)).frames
    elif cond == 'S7_rs8k':
        q = to_pcm16(resample_poly(resample_poly(x, 1, 2), 2, 1))
    else:
        raise ValueError(cond)
    sf.write(str(dst), q, SR, subtype='PCM_16')
    return fid, len(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--conds', nargs='*', default=CONDS)
    a = ap.parse_args()
    rows = read_labels('dev')
    lab = {r['file_id']: r['label'] for r in rows}
    swift = [json.loads(l) for l in (ROOT / 'data' / 'swift' / 'dev.jsonl').read_text().splitlines() if l.strip()]
    for cond in a.conds:
        ci = CONDS.index(cond)
        (OUT / cond).mkdir(parents=True, exist_ok=True)
        jobs = [(cond, ci, i, r['file_id'], a.seed) for i, r in enumerate(rows)]
        with ProcessPoolExecutor(a.workers) as ex:
            res = list(ex.map(process, jobs, chunksize=16))
        with (OUT / cond / 'manifest.jsonl').open('w') as f:
            for fid, n in res:
                f.write(json.dumps({'file_id': fid, 'label': lab[fid], 'condition': cond, 'n_samples': int(n)}) + '\n')
        with (OUT / cond / 'swift.jsonl').open('w') as f:
            for r in swift:
                r = dict(r, audios=[f'data/stress_v2/{cond}/{Path(r["audios"][0]).name}'])
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'{cond}: {len(res)} files', flush=True)


if __name__ == '__main__':
    main()
