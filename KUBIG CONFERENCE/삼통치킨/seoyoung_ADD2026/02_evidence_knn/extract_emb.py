#!/usr/bin/env python3
"""AASIST 임베딩 추출: wav 폴더 -> npz {ids, emb(160차원), score, label}.

팀 판정기 패키지(detector_pkg: predict.py, data.py, aasist.py)가 있는 폴더 안에 넣고 실행해요.
  cd <detector_pkg> && python extract_emb.py --model models/D006/model.pt --audio-dir data/train --out emb/D006_train_emb.npz
임베딩은 마지막 분류층 직전 벡터이고, score = emb @ w_diff + b_diff 로 정확히 복원돼야 해요(아래에서 검사).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import eval_input, test_preprocess              # noqa: E402  (판정기 패키지)
from predict import load_model, read_wav                  # noqa: E402  (판정기 패키지)


@torch.no_grad()
def embed_one(model, x, cfg, mode, n_multi, device):
    crop = cfg['data']['crop_len']
    x = test_preprocess(x, cfg.get('test_preproc') or {})
    if mode == 'full' and len(x) > crop:
        chunks = [x]
    elif mode == 'multi' and len(x) > crop:
        chunks = [x[s:s + crop] for s in np.linspace(0, len(x) - crop, n_multi).astype(int)]
    else:
        chunks = [eval_input(x, cfg, crop)]
    xb = torch.from_numpy(np.stack(chunks).astype(np.float32)).to(device)
    h, lg = model(xb)
    return h.float().mean(0).cpu().numpy(), float((lg[:, 1] - lg[:, 0]).float().mean().cpu())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', type=Path, required=True)
    ap.add_argument('--audio-dir', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--mode', default=None, choices=['first', 'full', 'multi'])
    a = ap.parse_args()

    ns = argparse.Namespace(model=a.model, run_dir=None)
    model, cfg, thr, mode = load_model(ns)
    mode = a.mode or mode
    n_multi = cfg.get('eval', {}).get('multi_n', 5)
    model.to(a.device)
    files = sorted(a.audio_dir.glob('*.wav'))
    if not files:
        sys.exit(f'no .wav files in {a.audio_dir}')

    ids, embs, scores = [], [], []
    t0 = time.time()
    for i, p in enumerate(files, 1):
        h, s = embed_one(model, read_wav(p), cfg, mode, n_multi, a.device)
        ids.append(p.stem); embs.append(h); scores.append(s)
        if i % 500 == 0:
            print(f'  {i}/{len(files)}  {time.time() - t0:.0f}s', flush=True)

    emb = np.stack(embs).astype(np.float32)
    score = np.asarray(scores, dtype=np.float32)
    # 선형층 일관성 검사: emb로 다시 계산한 score가 직접 계산한 score와 같아야 한다
    W = model.out_layer.weight.detach().cpu().numpy(); b = model.out_layer.bias.detach().cpu().numpy()
    recon = emb @ (W[1] - W[0]) + (b[1] - b[0])
    err = float(np.abs(recon - score).max())
    assert err < 1e-3, f'score reconstruction error {err}'

    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out,
        ids=np.asarray(ids),
        emb=emb,
        score=score,
        label=np.where(score >= thr, 'real', 'fake'),
        threshold=np.float32(thr),
        w_diff=(W[1] - W[0]).astype(np.float32),     # score = emb @ w_diff + b_diff
        b_diff=np.float32(b[1] - b[0]),
        mode=np.asarray(mode),
    )
    print(f'{a.out}: emb {emb.shape}, real {(score >= thr).sum()}, fake {(score < thr).sum()}, '
          f'mode={mode}, max recon err {err:.2e}, {time.time() - t0:.0f}s on {a.device}')


if __name__ == '__main__':
    main()
