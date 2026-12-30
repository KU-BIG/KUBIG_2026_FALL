"""Package and independently verify the 840-image B/C evaluation dataset."""
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / 'evaluation_design' / 'expanded_manifest'
ASSETS = ROOT / 'assets'
BUNDLE = ASSETS / 'cellflux_bc_handoff.zip'


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def verified_image(path, digest):
    path = path.resolve()
    assert path.is_relative_to(ASSETS.resolve()), path
    payload = path.read_bytes()
    assert sha(payload) == digest, path
    data = np.load(io.BytesIO(payload),allow_pickle=False)
    assert data.shape == (96,96,5) and data.dtype == np.uint8, path
    return payload


def put(archive, name, data):
    info = ZipInfo(name)
    info.compress_type = ZIP_DEFLATED
    info.external_attr = 0o100644 << 16
    archive.writestr(info,data)


def main():
    assay = read_csv(ROOT/'assay_annotated_manifest.csv')
    generated = read_csv(ROOT/'generated_image_manifest.csv')
    conditions = {r['condition']: r['category'] for r in read_csv(ROOT/'condition_summary.csv')}
    assay_by_id = {r['sample_id']:r for r in assay}
    assert len(assay)==len(assay_by_id)==440 and len(generated)==400 and len(conditions)==10
    assert len({r['job_id'] for r in generated})==400
    assert len({r['output_sha256'] for r in generated})==400
    assert len({r['real_reference_sample_id'] for r in generated})==400
    assert Counter(r['role'] for r in assay)=={'control':40,'real':400}
    assert Counter(r['released_split'] for r in assay if r['role']=='real')=={'test':271,'train':129}
    plates = {r['plate'] for r in assay}
    assert plates=={'BR00117011','BR00117012'}
    assert len({(r['plate'],r['well']) for r in assay if r['role']=='control'})==40
    assert Counter(r['plate'] for r in assay if r['role']=='control')=={p:20 for p in plates}
    records=[]
    sources={}

    def register(source, role, image_id, path, digest, *, job=None):
        assert re.fullmatch('[a-zA-Z0-9_-]+',image_id),image_id
        archive_path=f'{role}/{source["plate"]}/{image_id}.npy'
        assert archive_path not in sources
        sources[archive_path]=(path,digest)
        cond=job['condition'] if job else source['condition']
        target=assay_by_id[job['real_reference_sample_id']] if job else source
        records.append(dict(image_id=image_id,role=role,image_path=archive_path,sha256=digest,
                            condition=cond,condition_group=conditions.get(cond,''),
                            broad_sample=job['target_broad_sample'] if job else source['broad_sample'],
                            plate=source['plate'],well=source['well'],site=source['site'],
                            location_basis='input_dmso' if job else 'acquired',
                            cell_line=target['cell_line'],timepoint=target['timepoint'],dose=target['dose'],
                            dose_basis=target['dose_basis'],released_split=source['released_split'] if not job else '',
                            control_sample_id=job['control_sample_id'] if job else '',
                            real_reference_sample_id=job['real_reference_sample_id'] if job else '',
                            seed=job['seed'] if job else '',batch=job['batch'] if job else '',
                            generated_mean_0_255=job['pixel_mean_0_255'] if job else '',
                            low_generated_signal=job['low_mean_signal_flag'] if job else '',
                            visual_review_result=source['visual_review_result'] if not job else ''))

    for r in assay:
        register(r,r['role'],r['sample_id'],ASSETS/'images'/r['archive_suffix'],r['sha256'])
    for job in generated:
        ctrl=assay_by_id[job['control_sample_id']]
        real=assay_by_id[job['real_reference_sample_id']]
        assert ctrl['role']=='control' and real['role']=='real'
        assert ctrl['plate']==real['plate']==job['plate'] and ctrl['well']==job['control_well']
        assert real['condition']==job['condition'] and real['broad_sample']==job['target_broad_sample']
        register(ctrl,'generated',job['job_id'],ROOT/job['generated_path'],job['output_sha256'],job=job)

    counts=Counter((r['role'],r['condition'],r['plate']) for r in records if r['role']!='control')
    assert counts=={(role,c,p):20 for role in ('real','generated') for c in conditions for p in plates}
    assert Counter(r['role'] for r in records)=={'control':40,'real':400,'generated':400}
    assert len(sources)==840 and sum(r['low_generated_signal']=='True' for r in records)==55
    stream=io.StringIO(newline='')
    writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator=chr(10))
    writer.writeheader()
    writer.writerows(records)
    table=stream.getvalue().encode()
    docs={'analysis_image_manifest.csv':table,'BC_HANDOFF.md':(ROOT/'BC_HANDOFF.md').read_bytes(),
          'condition_summary.csv':(ROOT/'condition_summary.csv').read_bytes(),
          'generation_summary.json':(ROOT/'generation_summary.json').read_bytes()}
    temp=BUNDLE.with_suffix('.zip.part')
    with ZipFile(temp,'w',compression=ZIP_DEFLATED) as archive:
        for name,data in sorted(docs.items()):
            put(archive,name,data)
        for name,(path,digest) in sorted(sources.items()):
            put(archive,name,verified_image(path,digest))
    with ZipFile(temp) as archive:
        assert len(archive.namelist())==len(sources)+len(docs)
        assert set(archive.namelist())==set(sources)|set(docs)
        for name,content in docs.items():
            assert archive.read(name)==content
        for name,(_,digest) in sources.items():
            assert sha(archive.read(name))==digest,name
    temp.replace(BUNDLE)
    (ROOT/'analysis_image_manifest.csv').write_bytes(table)
    validation={'status':'passed','images':840,'control':40,'real':400,'generated':400,
                'conditions':10,'plates':sorted(plates),'image_sha256_checks_in_zip':840,
                'zip_path_in_lightning':str(BUNDLE.relative_to(ROOT)),
                'zip_bytes':BUNDLE.stat().st_size,'zip_sha256':sha(BUNDLE.read_bytes()),
                'analysis_manifest_sha256':sha(table),'low_generated_signal_preserved':55}
    (ROOT/'handoff_validation.json').write_text(json.dumps(validation,indent=2)+chr(10))
    print('HANDOFF_VERIFIED',json.dumps(validation))


if __name__=='__main__':
    main()
