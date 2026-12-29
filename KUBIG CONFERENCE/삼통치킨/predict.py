#!/usr/bin/env python3
"""Standalone detector inference: WAV folder -> JSONL {file_id, score, label}.

No labels, no train split, no sklearn needed. Each file is scored independently
(ADD 2026 rule 7). Scores match detector/evaluate.py up to GPU batch numerics
(|diff| < 0.15 on a logit scale of about +-20; labels identical on dev 2,000).

    python predict.py --model models/D006/model.pt --audio-dir /path/to/wavs --out pred.jsonl
    python predict.py --run-dir detector/runs/aasist_lufs_dither_noise --audio-dir data/dev --out pred.jsonl

Score convention: score = logit_real - logit_fake (higher = more likely REAL).
label = 'real' if score >= threshold else 'fake'. The default threshold is the model's
val-EER threshold (chosen on a held-out slice of TRAIN, never on dev/eval).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aasist import AASIST                                   # noqa: E402
from data import SR, eval_input, test_preprocess            # noqa: E402


def load_model(args):
    if args.model:
        ck = torch.load(args.model, map_location='cpu', weights_only=True)
        cfg, thr, mode = ck['cfg'], ck['threshold'], ck['mode']
    else:
        run = Path(args.run_dir)
        ck = torch.load(run / 'best.pt', map_location='cpu', weights_only=False)
        t = json.loads((run / 'threshold.json').read_text())
        cfg, thr, mode = ck['cfg'], t['threshold'], t['mode']
    model = AASIST(**cfg['model'])
    model.load_state_dict(ck['model'])
    return model.eval(), cfg, float(thr), mode


def read_wav(path):
    x, sr = sf.read(str(path), dtype='int16', always_2d=True)
    if sr != SR:
        raise ValueError(f'{path.name}: sample rate {sr} != {SR} (resample to 16 kHz first)')
    x = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
    return x.astype(np.float32) / 32768.0


@torch.no_grad()
def score_one(model, x, cfg, mode, n_multi, device):
    crop = cfg['data']['crop_len']
    x = test_preprocess(x, cfg.get('test_preproc') or {})
    if mode == 'full' and len(x) > crop:
        chunks = [x]
    elif mode == 'multi' and len(x) > crop:
        chunks = [x[s:s + crop] for s in np.linspace(0, len(x) - crop, n_multi).astype(int)]
    else:
        chunks = [eval_input(x, cfg, crop)]
    xb = torch.from_numpy(np.stack(chunks).astype(np.float32)).to(device)
    _, lg = model(xb)
    return float((lg[:, 1] - lg[:, 0]).float().mean().cpu())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--model', type=Path, help='packaged model.pt (weights + config + threshold)')
    src.add_argument('--run-dir', type=Path, help='training run dir (best.pt + threshold.json)')
    ap.add_argument('--audio-dir', type=Path, required=True, help='folder of 16 kHz *.wav (file_id = stem)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--mode', default=None, choices=['first', 'full', 'multi'], help='default: model mode (multi)')
    ap.add_argument('--threshold', type=float, default=None, help='override decision threshold')
    a = ap.parse_args()

    model, cfg, thr, mode = load_model(a)
    mode = a.mode or mode
    thr = a.threshold if a.threshold is not None else thr
    n_multi = cfg.get('eval', {}).get('multi_n', 5)
    model.to(a.device)
    if a.device == 'cpu':
        torch.set_num_threads(max(1, torch.get_num_threads()))
    files = sorted(a.audio_dir.glob('*.wav'))
    if not files:
        sys.exit(f'no .wav files in {a.audio_dir}')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    t0, n_real = time.time(), 0
    with a.out.open('w') as f:
        for i, p in enumerate(files, 1):
            s = score_one(model, read_wav(p), cfg, mode, n_multi, a.device)
            lab = 'real' if s >= thr else 'fake'
            n_real += lab == 'real'
            f.write(json.dumps({'file_id': p.stem, 'score': round(s, 6), 'label': lab}) + '\n')
            if i % 500 == 0:
                print(f'  {i}/{len(files)}  {time.time() - t0:.0f}s', flush=True)
    print(f'{a.out}: {len(files)} files (real {n_real}, fake {len(files) - n_real}), mode={mode}, '
          f'threshold={thr:.4f}, {time.time() - t0:.0f}s on {a.device}')


if __name__ == '__main__':
    main()
