#!/usr/bin/env python3
"""Per-window detector scores (for aggregation / Evidence localisation).

Each clip is preprocessed exactly as in predict.py (test_preproc on the WHOLE clip), then cut into
crop_len windows every --hop seconds (last window aligned to the end). Clips shorter than crop_len
get one window (eval_input padding). Every file is scored independently (rule 7).

    python detector/window_scores.py --run-dir detector/runs/aasist_lufs_dither_noisew \
        --audio-dir track2_test_datasets/test --out outputs/windows_D006w_test.jsonl --hop 1.0

Output rows: {file_id, dur, starts: [s, ...] (seconds), scores: [logit_real - logit_fake, ...]}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import SR, eval_input, test_preprocess   # noqa: E402
from predict import load_model, read_wav            # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', type=Path, required=True)
    ap.add_argument('--audio-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--hop', type=float, default=1.0)
    ap.add_argument('--batch', type=int, default=48)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = ap.parse_args()
    a.model = None
    model, cfg, thr, _ = load_model(a)
    model.to(a.device)
    crop, hop = cfg['data']['crop_len'], int(a.hop * SR)
    files = sorted(a.audio_dir.glob('*.wav'))
    done = set()
    if a.out.exists():                                   # resume
        done = {json.loads(l)['file_id'] for l in a.out.open() if l.strip()}
    t0 = time.time()
    with a.out.open('a') as f, torch.no_grad():
        for i, p in enumerate(files, 1):
            if p.stem in done:
                continue
            x = test_preprocess(read_wav(p), cfg.get('test_preproc') or {})
            if len(x) <= crop:
                starts, chunks = [0], [eval_input(x, cfg, crop)]
            else:
                st = list(range(0, len(x) - crop + 1, hop))
                if st[-1] != len(x) - crop:
                    st.append(len(x) - crop)
                starts, chunks = st, [x[s:s + crop] for s in st]
            sc = []
            for b in range(0, len(chunks), a.batch):
                xb = torch.from_numpy(np.stack(chunks[b:b + a.batch]).astype(np.float32)).to(a.device)
                _, lg = model(xb)
                sc += (lg[:, 1] - lg[:, 0]).float().cpu().tolist()
            f.write(json.dumps({'file_id': p.stem, 'dur': round(len(x) / SR, 3),
                                'starts': [round(s / SR, 3) for s in starts],
                                'scores': [round(v, 4) for v in sc]}) + '\n')
            f.flush()
            if i % 500 == 0:
                print(f'  {i}/{len(files)}  {time.time() - t0:.0f}s', flush=True)
    print(f'{a.out}: done in {time.time() - t0:.0f}s, threshold(val) {thr:.4f}')


if __name__ == '__main__':
    main()
