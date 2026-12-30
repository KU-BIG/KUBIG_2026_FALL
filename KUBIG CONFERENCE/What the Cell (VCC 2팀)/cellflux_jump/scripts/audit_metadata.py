"""Audit of official CellFlux CPG0000 metadata and embedding compatibility; Python standard library only."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data/metadata/metadata_large_gene2vec_subset.csv'
EMB = ROOT / 'data/embeddings/cpg0000_combined_embeddings.csv'


def main():
    with META.open(newline='') as f:
        reader = csv.DictReader(f)
        required = {'SPLIT', 'STATE', 'ANNOT', 'BROAD_SAMPLE', 'PLATE', 'SAMPLE_KEY', 'PERT_TYPE'}
        assert required <= set(reader.fieldnames), 'Required metadata columns missing'
        rows = list(reader)
    with EMB.open(newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        embeddings = list(reader)
    assert len(header) - 1 == 1224, 'Embedding width differs from official model'
    assert all(len(r) == len(header) for r in embeddings), 'Ragged embeddings'
    embedding_ids = {r[0] for r in embeddings}
    assert len(embedding_ids) == len(embeddings), 'Duplicate embedding IDs'
    assert all(x['STATE'] in {'control', 'trt'} for x in rows)
    assert all(x['SPLIT'] in {'train', 'test'} for x in rows)
    treated = [r for r in rows if r['STATE'] == 'trt']
    controls = {(r['SPLIT'], r['PLATE']) for r in rows if r['STATE'] == 'control'}
    missing_controls = sorted({(r['SPLIT'], r['PLATE']) for r in treated} - controls)
    missing_embeddings = sorted({r['BROAD_SAMPLE'] for r in treated} - embedding_ids)
    train_ids = {r['BROAD_SAMPLE'] for r in treated if r['SPLIT'] == 'train'}
    unseen_test = sorted({r['BROAD_SAMPLE'] for r in treated if r['SPLIT'] == 'test'} - train_ids)
    keys = {s: {r['SAMPLE_KEY'] for r in rows if r['SPLIT'] == s} for s in ('train', 'test')}
    groups = defaultdict(Counter)
    for r in treated:
        groups[(r['BROAD_SAMPLE'], r['PERT_TYPE'], r['CPD_NAME'])][r['SPLIT']] += 1
    report = {
        'metadata_rows': len(rows),
        'split_state_counts': dict(Counter(r['SPLIT'] + '/' + r['STATE'] for r in rows)),
        'perturbations': len(groups),
        'perturbations_by_type': dict(Counter(k[1] for k in groups)),
        'controls_by_type_and_name': dict(Counter(r['PERT_TYPE'] + '/' + r['CPD_NAME'] for r in rows if r['STATE'] == 'control')),
        'plates': len({r['PLATE'] for r in rows}),
        'embedding_shape': [len(embeddings), len(header) - 1],
        'missing_controls_split_plate': missing_controls,
        'missing_embeddings': missing_embeddings,
        'test_perturbations_absent_from_train': unseen_test,
        'train_test_sample_key_overlap': len(keys['train'] & keys['test']),
        'sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in (META, EMB)},
        'image_validation': 'NOT RUN: preprocessed images have not been downloaded',
        'checkpoint_validation': 'NOT RUN: checkpoint has not been downloaded or loaded',
    }
    example = rows[0]['SAMPLE_KEY'].split('_')
    report['example_image_path'] = str(Path('data/images') / example[0] / '_'.join(example[1:3]) / ('_'.join(example[1:]) + '.npy'))
    out = ROOT / 'reports'
    out.mkdir(exist_ok=True)
    (out / 'metadata_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    with (out / 'perturbations.csv').open('w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['BROAD_SAMPLE', 'PERT_TYPE', 'CPD_NAME', 'train_images', 'test_images'])
        for k, counts in sorted(groups.items()):
            writer.writerow([*k, counts['train'], counts['test']])
    config = (ROOT / 'upstream/CellFlux/configs/cpg0000.yaml').read_text()
    replacements = {
        'image_path': ROOT / 'data/images',
        'data_index_path': META,
        'embedding_path': EMB,
    }
    lines = []
    for line in config.splitlines():
        key = line.split(':', 1)[0]
        lines.append(f'{key}: {json.dumps(str(replacements[key]))}' if key in replacements else line)
    (ROOT / 'configs').mkdir(exist_ok=True)
    (ROOT / 'configs/cpg0000.local.yaml').write_text('\n'.join(lines) + '\n')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    assert not missing_controls and not missing_embeddings and not unseen_test, 'Metadata compatibility check failed'
    print('PASS: metadata checks. Images and checkpoint remain unvalidated.')


if __name__ == '__main__':
    main()
