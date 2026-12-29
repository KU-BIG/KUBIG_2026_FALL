#!/usr/bin/env python3
"""Evaluate a trained AASIST run on val + dev and append rows to detector/results.csv.

    python detector/evaluate.py --run aasist_base [--gpu 0] [--notes "..."]

Inference modes (each sample scored independently):
  first : first `crop_len` samples, repeat-padded if short (original AASIST protocol)
  full  : whole utterance in one pass (padded up to crop_len if shorter)
  multi : mean score over N evenly spaced crops (== `first` for clips <= crop_len)

Thresholds (score >= t -> real):
  val_eer : EER threshold estimated on the val split (dev-blind; used for predictions_dev.jsonl)
  dev_eer : EER threshold on dev (oracle, reported)
  dev_bal : balanced-accuracy-maximising threshold on dev (oracle, reported)
  zero    : argmax of the two logits

Stress tests perturb dev before the model's own test preprocessing:
  loudnorm (RMS -> -30 dBFS), trim (VAD trim of leading/trailing silence), loudnorm_trim.
"""
import argparse
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aasist import AASIST                                       # noqa: E402
from data import LABEL2ID, ROOT, eval_input, load_audio, read_labels, stress, test_preprocess  # noqa: E402
from metrics import at_threshold, best_bal_acc, eer             # noqa: E402

RESULTS = ROOT / 'detector' / 'results.csv'
FIELDS = ['time', 'exp', 'ckpt_epoch', 'mode', 'stress', 'dev_eer', 'dev_bal_acc@val_thr', 'real_recall@val_thr',
          'fake_recall@val_thr', 'dev_bal_acc@dev_eer_thr', 'dev_bal_acc_max', 'real_recall@max', 'fake_recall@max',
          'dev_bal_acc@0', 'val_eer', 'thr_val_eer', 'thr_dev_eer', 'thr_dev_bal', 'notes']


@torch.no_grad()
def score_all(model, wavs, cfg, mode, stress_kind, device, n_multi):
    crop, pad = cfg['data']['crop_len'], cfg['data']['pad_mode']
    pre = cfg.get('test_preproc') or {}
    chunks, owner, long_items = [], [], []
    for i, w in enumerate(wavs):
        x = w.astype(np.float32) / 32768.0
        if stress_kind:
            x = stress(x, stress_kind)
        x = test_preprocess(x, pre)
        if mode == 'full' and len(x) > crop:
            long_items.append((i, x))
            continue
        if mode == 'multi' and len(x) > crop:
            for s in np.linspace(0, len(x) - crop, n_multi).astype(int):
                chunks.append(x[s:s + crop]); owner.append(i)
        else:
            chunks.append(eval_input(x, cfg, crop)); owner.append(i)
    sums, cnts = np.zeros(len(wavs)), np.zeros(len(wavs))
    for b in range(0, len(chunks), 128):
        x = torch.from_numpy(np.stack(chunks[b:b + 128]).astype(np.float32)).to(device)
        _, lg = model(x)
        s = (lg[:, 1] - lg[:, 0]).float().cpu().numpy()
        np.add.at(sums, owner[b:b + 128], s)
        np.add.at(cnts, owner[b:b + 128], 1)
    for i, x in long_items:
        _, lg = model(torch.from_numpy(x).to(device)[None])
        sums[i] += (lg[0, 1] - lg[0, 0]).item(); cnts[i] += 1
    return sums / cnts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True, help='run name under detector/runs/ or a path')
    ap.add_argument('--ckpt', default='best.pt')
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--modes', nargs='*', default=None)
    ap.add_argument('--no-stress', action='store_true')
    ap.add_argument('--primary-mode', default=None, help='mode written to predictions_dev.jsonl')
    ap.add_argument('--notes', default='')
    ap.add_argument('--results', type=Path, default=RESULTS)
    ap.add_argument('--stress-v2', nargs='*', default=None,
                    help='evaluate on data/stress_v2/<COND> sets (no args = all conditions found)')
    ap.add_argument('--stress-v2-dir', type=Path, default=ROOT / 'data' / 'stress_v2')
    a = ap.parse_args()
    run = Path(a.run) if Path(a.run).exists() else ROOT / 'detector' / 'runs' / a.run
    ck = torch.load(run / a.ckpt, map_location='cpu', weights_only=False)
    cfg = ck['cfg']
    ec = cfg.get('eval', {})
    modes = a.modes or ec.get('modes', ['first', 'full', 'multi'])
    stresses = [] if a.no_stress else ec.get('stress', [])
    n_multi = ec.get('multi_n', 5)
    device = torch.device(f'cuda:{a.gpu}')
    model = AASIST(**cfg['model']).to(device)
    model.load_state_dict(ck['model'])
    model.eval()

    split = json.loads((run / 'split.json').read_text())
    tr_lab = {r['file_id']: r['label'] for r in read_labels('train')}
    va_ids = split['val']
    va_y = np.array([LABEL2ID[tr_lab[f]] for f in va_ids])
    va_w = load_audio('train', va_ids)
    dev_rows = read_labels('dev')
    dev_ids = [r['file_id'] for r in dev_rows]
    dev_y0 = np.array([LABEL2ID[r['label']] for r in dev_rows])
    dev_w = load_audio('dev', dev_ids)

    # evaluation sets: (name, wavs, labels, ids, on-the-fly stress kind)
    sets = [('none', dev_w, dev_y0, dev_ids, None)] + [(st, dev_w, dev_y0, dev_ids, st) for st in stresses]
    if a.stress_v2 is not None:
        conds = a.stress_v2 or sorted(p.name for p in a.stress_v2_dir.iterdir() if (p / 'manifest.jsonl').exists())
        for c in conds:
            man = [json.loads(l) for l in (a.stress_v2_dir / c / 'manifest.jsonl').read_text().splitlines() if l.strip()]
            ids = [m['file_id'] for m in man]
            sets.append((f'v2:{c}', load_audio(None, ids, a.stress_v2_dir / c),
                         np.array([LABEL2ID[m['label']] for m in man]), ids, None))
    out_rows, scores_by_mode = [], {}
    for mode in modes:
        vs = score_all(model, va_w, cfg, mode, None, device, n_multi)
        val_eer, t_val = eer(vs, va_y)
        for name, wavs, dev_y, ids, st in sets:
            ds = score_all(model, wavs, cfg, mode, st, device, n_multi)
            if name == 'none':
                scores_by_mode[mode] = (ds, t_val)
            elif name.startswith('v2:'):
                with (run / f"predictions_{name[3:]}_{mode}.jsonl").open('w') as f:
                    for fid, sc in zip(ids, ds):
                        f.write(json.dumps({'file_id': fid, 'score': round(float(sc), 6),
                                            'label': 'real' if sc >= t_val else 'fake'}) + '\n')
            d_eer, t_deer = eer(ds, dev_y)
            bmax, t_bal = best_bal_acc(ds, dev_y)
            m_val = at_threshold(ds, dev_y, t_val)
            m_max = at_threshold(ds, dev_y, t_bal)
            row = {'time': dt.datetime.now().strftime('%Y-%m-%d %H:%M'), 'exp': cfg['name'], 'ckpt_epoch': ck['epoch'],
                   'mode': mode + (f'x{n_multi}' if mode == 'multi' else ''), 'stress': name,
                   'dev_eer': round(d_eer, 4),
                   'dev_bal_acc@val_thr': round(m_val['bal_acc'], 4),
                   'real_recall@val_thr': round(m_val['real_recall'], 4),
                   'fake_recall@val_thr': round(m_val['fake_recall'], 4),
                   'dev_bal_acc@dev_eer_thr': round(at_threshold(ds, dev_y, t_deer)['bal_acc'], 4),
                   'dev_bal_acc_max': round(bmax, 4),
                   'real_recall@max': round(m_max['real_recall'], 4), 'fake_recall@max': round(m_max['fake_recall'], 4),
                   'dev_bal_acc@0': round(at_threshold(ds, dev_y, 0.0)['bal_acc'], 4),
                   'val_eer': round(val_eer, 4), 'thr_val_eer': round(t_val, 4), 'thr_dev_eer': round(t_deer, 4),
                   'thr_dev_bal': round(t_bal, 4), 'notes': a.notes}
            out_rows.append(row)
            print(f"{row['mode']:7s} {row['stress']:14s} EER {d_eer:.2%}  balacc@val_thr {m_val['bal_acc']:.2%} "
                  f"(real {m_val['real_recall']:.2%} / fake {m_val['fake_recall']:.2%})  max {bmax:.2%}", flush=True)

    # predictions
    for mode, (ds, t) in scores_by_mode.items():
        with (run / f'predictions_dev_{mode}.jsonl').open('w') as f:
            for fid, s in zip(dev_ids, ds):  # noqa
                f.write(json.dumps({'file_id': fid, 'score': round(float(s), 6),
                                    'label': 'real' if s >= t else 'fake'}) + '\n')
    primary = a.primary_mode or ec.get('primary_mode') or modes[-1]
    if primary in scores_by_mode:
        (run / 'predictions_dev.jsonl').write_text((run / f'predictions_dev_{primary}.jsonl').read_text())
        (run / 'threshold.json').write_text(json.dumps({'mode': primary, 'policy': 'val_eer',
                                                        'threshold': scores_by_mode[primary][1]}, indent=2))
    new = not a.results.exists()
    with a.results.open('a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(out_rows)
    print(f'[saved] {run}/predictions_dev.jsonl (mode={primary}), {len(out_rows)} rows -> {a.results}')


if __name__ == '__main__':
    main()
