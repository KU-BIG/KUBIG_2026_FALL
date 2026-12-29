#!/usr/bin/env python3
"""Apply the EDA 'simple statistics' shortcut probes (GBDT fit on train) to each stress_v2 condition.
Writes data/stress_v2/shortcut_probe.csv. Features are extracted BEFORE any model is fit
(forking after OpenMP init deadlocks)."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'eda'))
from extract_features import features  # noqa: E402
CONDS = ['S0_orig', 'S1_loudnorm', 'S2_trim', 'S3_requant', 'S4_noisepad', 'S5_snr20', 'S6_mp3_64k', 'S7_rs8k']
HOPS = [80, 100, 160, 200, 240, 256, 300, 320, 400, 480, 512, 600]


def prep(d):
    d = d.copy(); d['y'] = (d.label == 'real').astype(int); d['lufs'] = d.lufs.fillna(d.rms_dbfs)
    d['log_dur'] = np.log(d.duration_sec); d['log_lead'] = np.log10(d.lead_sil_sec + 1e-3)
    d['log_trail'] = np.log10(d.trail_sil_sec + 1e-3); d['log_levels'] = np.log10(d.n_unique_levels)
    d['log_hf7'] = np.log10(d.hf_ratio_7k + 1e-9); d['log_hf4'] = np.log10(d.hf_ratio_4k + 1e-9)
    d['log_zero'] = np.log10(d.exact_zero_ratio + 1e-5)
    n = (d.duration_sec * 16000).round().astype(int)
    for h in HOPS:
        d[f'div{h}'] = (n % h == 0).astype(int)
    return d


def main():
    feats = {}
    with ProcessPoolExecutor(16) as ex:
        for c in CONDS:
            cache = ROOT / f'data/stress_v2/{c}/features.csv'
            if cache.exists():
                feats[c] = prep(pd.read_csv(cache))
                continue
            man = [json.loads(l) for l in open(ROOT / f'data/stress_v2/{c}/manifest.jsonl')]
            raw = pd.DataFrame(list(ex.map(features, [(f'stress_v2/{c}', m['file_id'], m['label']) for m in man], chunksize=32)))
            raw.to_csv(cache, index=False)
            feats[c] = prep(raw)
            print(c, 'features done', flush=True)
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import balanced_accuracy_score
    G = {'loudness': ['rms_dbfs', 'lufs', 'peak_abs'], 'silence': ['log_lead', 'log_trail', 'silence_ratio'],
         'quantization': ['log_levels', 'log_zero', 'max_zero_run_sec'], 'granularity': [f'div{h}' for h in HOPS]}
    G['all simple'] = sorted(set(sum(G.values(), [])) | {'log_dur', 'crest_db', 'noise_floor_db', 'log_hf4', 'log_hf7', 'eff_bandwidth_hz'})
    tr = prep(pd.read_csv(ROOT / 'eda/out/audio_features.csv').query("split=='train'"))
    models = {k: HistGradientBoostingClassifier(random_state=0).fit(tr[c], tr.y) for k, c in G.items()}
    rows = []
    for c, d in feats.items():
        r = {'cond': c}
        for k, cols in G.items():
            r[k] = round(balanced_accuracy_score(d.y, models[k].predict(d[cols])), 3)
        r['LUFS gap real-fake (dB)'] = round(d[d.y == 1].lufs.median() - d[d.y == 0].lufs.median(), 1)
        r['lead-silence=0 fake/real'] = f"{(d[d.y == 0].lead_sil_sec == 0).mean():.2f}/{(d[d.y == 1].lead_sil_sec == 0).mean():.2f}"
        r['n%200==0 fake/real'] = f"{d[d.y == 0].div200.mean():.2f}/{d[d.y == 1].div200.mean():.2f}"
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / 'data/stress_v2/shortcut_probe.csv', index=False)
    print(out.to_markdown(index=False))


if __name__ == '__main__':
    main()
