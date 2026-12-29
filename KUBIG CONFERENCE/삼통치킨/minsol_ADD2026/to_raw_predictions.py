#!/usr/bin/env python3
"""Merge detector decisions (+ optional teammate Evidence) into the repo's raw format.

Writes, in --out-dir:
  input.jsonl            same schema as `prepare_data.py --audio-dir` (id, messages, audios)
  raw_predictions.jsonl  swift-style rows {audios, response} with
                         response = "<Evidence>...</Evidence>\n<Decision>Real|Fake</Decision>"
  prediction.jsonl       final submission rows via export_submission.convert()

`raw_predictions.jsonl` can be scored directly:
  python eval_add2026.py OUT/raw_predictions.jsonl --subset data/swift/dev.jsonl

Evidence source, per file_id:
  1. --evidence JSONL with {file_id, evidence|explanation} (teammate output; may be full XML)
  2. otherwise a placeholder: the train medoid template of the *predicted* class
     (eda/out/text_medoid_templates.json, dev BERTScore ~0.90), or --placeholder text.
     export_submission.py rejects empty Evidence, so the placeholder is never empty.

    python detector/to_raw_predictions.py --pred detector/runs/aasist_base/predictions_dev.jsonl \
        --audio-dir data/dev --out-dir outputs/aasist_base_dev [--evidence teammate_dev.jsonl]
"""
import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from export_submission import convert          # noqa: E402
from prepare_data import messages              # noqa: E402

TEMPLATES = ROOT / 'eda' / 'out' / 'text_medoid_templates.json'


def read_jsonl(p):
    return [json.loads(s) for s in Path(p).read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def inner_evidence(text):
    m = re.search(r'<Evidence>(.*?)</Evidence>', text, re.I | re.S)
    return (m.group(1) if m else text).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True, type=Path, help='detector JSONL {file_id, score, label}')
    ap.add_argument('--audio-dir', default='data/dev', help='as passed to infer.sh / used in data/swift/*.jsonl')
    ap.add_argument('--out-dir', required=True, type=Path)
    ap.add_argument('--evidence', type=Path, default=None)
    ap.add_argument('--placeholder', default=None, help='fixed placeholder text instead of class templates')
    a = ap.parse_args()

    preds = read_jsonl(a.pred)
    ev = {}
    if a.evidence:
        for r in read_jsonl(a.evidence):
            ev[r['file_id']] = inner_evidence(r.get('evidence') or r.get('explanation') or '')
    tmpl = json.loads(TEMPLATES.read_text()) if TEMPLATES.exists() else {}

    a.out_dir.mkdir(parents=True, exist_ok=True)
    inputs, raws, n_placeholder = [], [], 0
    for r in preds:
        fid, label = r['file_id'], r['label'].lower()
        assert label in ('real', 'fake'), r
        audio = f"{a.audio_dir.rstrip('/')}/{fid}.wav"
        text = ev.get(fid, '')
        if not text.strip():
            text = a.placeholder or tmpl.get(label) or 'Placeholder evidence.'
            n_placeholder += 1
        inputs.append({'id': fid, 'messages': messages(), 'audios': [audio]})
        raws.append({'audios': [audio], 'label_pred': label, 'score': r.get('score'),
                     'response': f'<Evidence>\n{text}\n</Evidence>\n<Decision>{label.capitalize()}</Decision>'})
    for name, rows in (('input.jsonl', inputs), ('raw_predictions.jsonl', raws)):
        (a.out_dir / name).write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows), encoding='utf-8')
    final = convert(a.out_dir / 'input.jsonl', a.out_dir / 'raw_predictions.jsonl')
    (a.out_dir / 'prediction.jsonl').write_text(
        ''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in final), encoding='utf-8')
    print(f'{a.out_dir}: {len(final)} rows, placeholder evidence used for {n_placeholder}')


if __name__ == '__main__':
    main()
