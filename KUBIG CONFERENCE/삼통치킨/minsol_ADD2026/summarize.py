#!/usr/bin/env python3
"""Summarise stress_v2 results from detector/results.csv into markdown tables.

    python detector/summarize.py [--mode multix5] > detector/stress_v2_summary.md

Rows = experiments (latest evaluation per exp/condition), columns = S0..S7, plus
mean and worst over S1..S7. Balanced accuracy uses each model's val-EER threshold.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IDS = {'aasist_base': 'D001', 'aasist_noshortcut': 'D002', 'aasist_lufs_dither': 'D003',
       'aasist_lufs_dither_trimpad': 'D004', 'aasist_trimpad': 'D005',
       'aasist_lufs_dither_noise': 'D006', 'aasist_lufs_dither_noisew': 'D006w'}
CONDS = ['S0_orig', 'S1_loudnorm', 'S2_trim', 'S3_requant', 'S4_noisepad', 'S5_snr20', 'S6_mp3_64k', 'S7_rs8k']


def table(df, metric, pct=True, worst='min'):
    piv = df.pivot_table(index='id', columns='cond', values=metric, aggfunc='last').reindex(columns=CONDS)
    st = piv[CONDS[1:]]
    piv['S1–S7 mean'] = st.mean(1)
    piv['S1–S7 worst'] = st.min(1) if worst == 'min' else st.max(1)
    piv = piv * 100 if pct else piv
    piv.columns = [c.split('_')[0] if c.startswith('S') and '–' not in c else c for c in piv.columns]
    return piv.round(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='multix5')
    ap.add_argument('--conds', nargs='*', default=None, help='override condition list (e.g. devaug_all devaug_snr20 ...)')
    a = ap.parse_args()
    global CONDS
    if a.conds:
        CONDS = a.conds
    r = pd.read_csv(ROOT / 'detector' / 'results.csv')
    r = r[(r['mode'] == a.mode) & r['stress'].str.startswith('v2:')].copy()
    r['cond'] = r['stress'].str[3:]
    r['id'] = r['exp'].map(IDS).fillna(r['exp'])
    r = r.sort_values('time').drop_duplicates(['id', 'cond'], keep='last')
    print(f'## Balanced accuracy (%) @ val-EER threshold — {a.mode}\n')
    print(table(r, 'dev_bal_acc@val_thr').to_markdown())
    print(f'\n## EER (%) — {a.mode}  (worst = max)\n')
    print(table(r, 'dev_eer', worst='max').to_markdown())
    print(f'\n## Real / fake recall (%) @ val-EER threshold\n')
    rr = r.assign(rf=(r['real_recall@val_thr'] * 100).round(1).astype(str) + ' / '
                  + (r['fake_recall@val_thr'] * 100).round(1).astype(str))
    piv = rr.pivot_table(index='id', columns='cond', values='rf', aggfunc='last').reindex(columns=CONDS)
    piv.columns = [c.split('_')[0] for c in piv.columns]
    print(piv.to_markdown())


if __name__ == '__main__':
    main()
