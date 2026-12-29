#!/usr/bin/env python3
"""Train AASIST from random init on the ADD 2026 Track 2 train partition.

    python detector/train.py --config detector/configs/aasist_base.yaml [--gpu 0]

- Official train is split into train / val (stratified, `data.val_frac`);
  checkpoint selection uses val only. The official dev split is never touched here.
- Resumable: re-running the same command continues from <run_dir>/last.pt.
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aasist import AASIST                                  # noqa: E402
from data import (LABEL2ID, ROOT, FixedEvalSet, TrainSet,  # noqa: E402
                  load_audio, read_labels, train_val_split)
from metrics import eer                                    # noqa: E402


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_loss(cfg, device):
    """CE with class weights (default) or OC-Softmax (model.head == 'ocsoftmax', D010).

    OC-Softmax (Zhang et al., IEEE SPL 2021): real (label 1) is the target class,
    loss = softplus(alpha * (m_real - s)) for real, softplus(alpha * (s - m_fake)) for fake,
    with s = cosine score = (logit_real - logit_fake) / alpha.
    """
    mc, oc = cfg['model'], cfg['optim']
    if mc.get('head') == 'ocsoftmax':
        alpha = float(mc.get('oc_alpha', 20.0))
        m_real, m_fake = float(oc.get('oc_m_real', 0.9)), float(oc.get('oc_m_fake', 0.2))

        def loss_fn(logits, y, reduction='mean'):
            s = (logits[:, 1] - logits[:, 0]) / alpha
            z = torch.where(y == 1, m_real - s, s - m_fake)
            l = F.softplus(alpha * z)
            return l.sum() if reduction == 'sum' else l.mean()
        return loss_fn
    weight = torch.tensor(oc['class_weights'], dtype=torch.float32, device=device)  # [fake, real]

    def loss_fn(logits, y, reduction='mean'):
        return F.cross_entropy(logits, y, weight=weight if reduction == 'mean' else None, reduction=reduction)
    return loss_fn


@torch.no_grad()
def predict(model, loader, device, loss_fn):
    model.eval()
    scores, labels, losses = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device)
        _, logits = model(x)
        losses.append(loss_fn(logits, y, reduction='sum').item())
        scores.append((logits[:, 1] - logits[:, 0]).float().cpu())
        labels.append(y.cpu())
    s, l = torch.cat(scores).numpy(), torch.cat(labels).numpy()
    return s, l, sum(losses) / len(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, type=Path)
    ap.add_argument('--gpu', default='0')
    ap.add_argument('--max-epochs', type=int, default=None, help='override (smoke tests)')
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    run_dir = ROOT / 'detector' / 'runs' / cfg['name']
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, run_dir / 'config.yaml')
    device = torch.device(f'cuda:{args.gpu}')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    seed_all(cfg['seed'])

    dc, oc = cfg['data'], cfg['optim']
    tr_rows, va_rows = train_val_split(read_labels('train'), dc['val_frac'], cfg['seed'], dc.get('exclude_ids', []))
    (run_dir / 'split.json').write_text(json.dumps({'train': [r['file_id'] for r in tr_rows],
                                                    'val': [r['file_id'] for r in va_rows]}))
    t0 = time.time()
    tr_w = load_audio('train', [r['file_id'] for r in tr_rows])
    va_w = load_audio('train', [r['file_id'] for r in va_rows])
    tr_y = [LABEL2ID[r['label']] for r in tr_rows]
    va_y = [LABEL2ID[r['label']] for r in va_rows]
    print(f'[data] train {len(tr_w)} / val {len(va_w)} loaded in {time.time() - t0:.1f}s', flush=True)

    train_set = TrainSet(tr_w, tr_y, dc, cfg.get('train_aug'), cfg.get('test_preproc'), cfg['seed'])
    val_set = FixedEvalSet(va_w, va_y, cfg)
    g = torch.Generator().manual_seed(cfg['seed'])
    train_loader = DataLoader(train_set, batch_size=oc['batch_size'], shuffle=True, drop_last=True,
                              num_workers=dc.get('num_workers', 8), pin_memory=True, generator=g)
    val_loader = DataLoader(val_set, batch_size=64, shuffle=False, num_workers=dc.get('num_workers', 8))

    model = AASIST(**cfg['model']).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'[model] AASIST random init, {n_params:,} params', flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=oc['lr'], betas=tuple(oc['betas']),
                           weight_decay=oc['weight_decay'])
    epochs = args.max_epochs or oc['epochs']
    total = epochs * len(train_loader)
    lr_min_ratio = oc['lr_min'] / oc['lr']
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda step: lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * min(step, total) / total)))
    loss_fn = make_loss(cfg, device)

    start_epoch, best = 0, {'val_eer': float('inf'), 'val_loss': float('inf'), 'epoch': -1}
    if (run_dir / 'last.pt').exists():
        ck = torch.load(run_dir / 'last.pt', map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['opt'])
        sched.load_state_dict(ck['sched'])
        start_epoch, best = ck['epoch'] + 1, ck['best']
        print(f'[resume] from epoch {start_epoch}, best so far {best}', flush=True)

    log_path = run_dir / 'log.csv'
    new_log = not log_path.exists() or start_epoch == 0
    log_f = log_path.open('w' if new_log else 'a', newline='')
    log = csv.writer(log_f)
    if new_log:
        log.writerow(['epoch', 'lr', 'train_loss', 'train_acc', 'val_loss', 'val_eer', 'sec'])

    patience = oc.get('early_stop_patience')
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        train_set.epoch = epoch
        g.manual_seed(cfg['seed'] * 1000 + epoch)
        tot_loss, tot_correct, n = 0.0, 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            _, logits = model(x)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot_loss += loss.item() * len(y)
            tot_correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
        s, l, val_loss = predict(model, val_loader, device, loss_fn)
        val_eer, _ = eer(s, l)
        dt = time.time() - t0
        row = [epoch, f'{sched.get_last_lr()[0]:.2e}', f'{tot_loss / n:.5f}', f'{tot_correct / n:.4f}',
               f'{val_loss:.5f}', f'{val_eer:.5f}', f'{dt:.0f}']
        log.writerow(row)
        log_f.flush()
        improved = (val_eer, val_loss) < (best['val_eer'], best['val_loss'])
        if improved:
            best = {'val_eer': val_eer, 'val_loss': val_loss, 'epoch': epoch}
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'cfg': cfg, 'best': best}, run_dir / 'best.pt')
        torch.save({'model': model.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'epoch': epoch, 'best': best, 'cfg': cfg}, run_dir / 'last.pt.tmp')
        os.replace(run_dir / 'last.pt.tmp', run_dir / 'last.pt')
        print(f'[ep {epoch:3d}] loss {tot_loss / n:.4f} acc {tot_correct / n:.4f} | val loss {val_loss:.4f} '
              f'eer {val_eer:.4%} {"*" if improved else ""} | {dt:.0f}s', flush=True)
        if patience and epoch - best['epoch'] >= patience:
            print(f'[early stop] no val improvement for {patience} epochs', flush=True)
            break
    (run_dir / 'best.json').write_text(json.dumps(best, indent=2))
    print(f'[done] best {best}', flush=True)


if __name__ == '__main__':
    main()
