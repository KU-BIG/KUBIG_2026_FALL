"""Prepare, generate and validate the pilot and remaining expanded evaluation jobs."""
import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from fetch_model_assets import sha
from prepare_condition_pilot import fixed_inputs, load_inputs
from prepare_runtime_pilot import OUT, ROOT, load_embeddings
from run_pilot import run_model

EVAL = ROOT / 'evaluation_design' / 'expanded_manifest'
PLAN = EVAL / 'assets' / 'pilot16'
IMAGES = EVAL / 'assay_annotated_manifest.csv'
JOBS = EVAL / 'generation_jobs.csv'
CONDITIONS = {'ganetespib', 'epothilone-b', 'dalbavancin', 'efaproxiral'}


def rows(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def load_image(row):
    path = Path(row['verified_path']).resolve()
    assert path.is_relative_to((EVAL/'assets'/'images').resolve())
    assert row['annotation_status']=='plate_and_well_verified' and sha(path)==row['sha256']
    array = np.load(path, allow_pickle=False)
    assert array.shape==(96,96,5) and array.dtype==np.uint8
    return array


def prepare(remainder=False):
    integrity = json.loads((EVAL/'acquisition_validation.json').read_text())
    assert integrity['status']=='passed' and integrity['images']==440
    config = json.loads((OUT/'pilot_config.json').read_text())
    assert config['use_ema'] and config['use_initial']==2 and config['noise_level']==1.0
    assert config['batch_size']==1 and config['cfg_scale']==.2 and config['schedule_points']==50
    assert config['ode_method']=='heun2' and not config['compute_fid'] and config['save_channels']==5
    config.update(expected_generated_images=16, experiment='expanded-pilot16',
                  genotype_or_cell_pairing='none; fixed control; real crop is a same-plate reference only')
    if remainder:
        config.update(expected_generated_images=384,experiment='expanded-remaining384')
    selected = [row for row in rows(IMAGES)
                if row['first_check']=='True' or (remainder and row['role']=='control')
                or (remainder and row['role']=='real')]
    if remainder:
        selected = [row for row in selected if row['role']=='control' or row['first_check']!='True']
    images = {row['sample_id']:row for row in selected}
    role_counts={'real':384,'control':40} if remainder else {'real':16,'control':4}
    assert len(images)==len(selected)==sum(role_counts.values()) and Counter(row['role'] for row in selected)==role_counts
    arrays = {key:load_image(row) for key,row in images.items()}
    jobs = [row for row in rows(JOBS) if (row['first_check']=='True')!=remainder]
    assert len(jobs)==len({row['job_id'] for row in jobs})==config['expected_generated_images']
    if not remainder:
        assert {row['condition'] for row in jobs}==CONDITIONS
    else:
        assert len({row['condition'] for row in jobs})==10
    groups = defaultdict(list)
    refs = defaultdict(list)
    for row in selected:
        if row['role']=='real':
            refs[(row['plate'],row['condition'],row['broad_sample'])].append(row['sample_id'])
    for job in jobs:
        groups[(job['plate'],job['condition'],job['target_broad_sample'])].append(job)
    assert groups.keys()==refs.keys() and len(groups)==(20 if remainder else 8)
    assert all(len(members)==len(refs[key]) for key,members in groups.items())
    assert all(len(members) in ({18,20} if remainder else {2}) for members in groups.values())
    embeddings=load_embeddings({j['target_broad_sample'] for j in jobs})
    assert all(v.shape==(1224,) and np.isfinite(v).all() for v in embeddings.values())
    (PLAN/'inputs').mkdir(parents=True,exist_ok=True)
    shared={}
    pairs=[]
    for key, members in sorted(groups.items()):
        for job, reference in zip(sorted(members,key=lambda j:j['job_id']),sorted(refs[key])):
            control=job['control_sample_id']
            seed=int(job['seed'])
            assert re.fullmatch(r'[A-Za-z0-9_-]+',job['job_id']) and re.fullmatch(r'[A-Za-z0-9_-]+',control)
            assert images[control]['role']=='control' and images[control]['plate']==job['plate']
            assert images[control]['well']==job['control_well']
            if control not in shared:
                entry={'seed':seed}
                for name,value in fixed_inputs(arrays[control], control, seed).items():
                    path=PLAN/'inputs'/f'{control}_{name}.npy'
                    if path.exists():
                        assert np.array_equal(np.load(path,allow_pickle=False),value),path
                    else:
                        np.save(path,value,allow_pickle=False)
                    entry[name+'_path']=str(path.relative_to(PLAN))
                    entry[name+'_sha256']=sha(path)
                shared[control]=entry
            assert shared[control]['seed']==seed
            row={**job,**shared[control],'control_SAMPLE_KEY':control,'treated_SAMPLE_KEY':reference,
                 'real_reference_sample_id':reference,'BROAD_SAMPLE':job['target_broad_sample']}
            load_inputs(PLAN,row)
            pairs.append(row)
    counts=Counter(r['control_SAMPLE_KEY'] for r in pairs)
    assert Counter(counts.values())==({6:4,10:36} if remainder else {4:4})
    manifest=PLAN/('remaining_jobs.csv' if remainder else 'pilot_jobs.csv')
    with manifest.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(pairs[0]),lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(pairs)
    config.update(expanded_jobs_sha256=sha(JOBS),assay_manifest_sha256=sha(IMAGES),
                  fixed_inputs_manifest_sha256=sha(manifest))
    (PLAN/('remaining_model_config.json' if remainder else 'model_config.json')).write_text(json.dumps(config,indent=2)+chr(10))
    print(f'PREFLIGHT_OK {len(pairs)} jobs, {len(shared)} control groups, {len(images)} input files',flush=True)
    return config, pairs, arrays, embeddings


def validate(output, pairs, arrays, manifest=None):
    record=json.loads((output/'run.json').read_text())
    assert record['status']=='complete' and record['config']['fixed_inputs_manifest_sha256']==sha(manifest or PLAN/'pilot_jobs.csv')
    results={row['job_id']:row for row in record['results']}
    assert len(results)==len(record['results'])==len(pairs) and results.keys()=={row['job_id'] for row in pairs}
    generated_hashes=set()
    identical_to_control=[]
    constant_channel_jobs=[]
    for pair in pairs:
        key=pair['job_id']
        expected=results[key]
        assert str(expected['seed'])==str(pair['seed'])
        folder=output/key
        fixed=load_inputs(PLAN,pair)
        files={'control_uint8.npy':arrays[pair['control_SAMPLE_KEY']],
               'real_uint8.npy':arrays[pair['treated_SAMPLE_KEY']],
               'control_model_input.npy':fixed['control_model_input'][0].transpose(1,2,0),
               'initial_model_input.npy':fixed['initial_model_input'][0].transpose(1,2,0),
               'generated_uint8.npy':None,'generated_raw_float32.npy':None}
        assert {p.name for p in folder.glob('*.npy')}==set(files)==set(expected['output_sha256'])
        for name,value in files.items():
            assert sha(folder/name)==expected['output_sha256'][name]
            array=np.load(folder/name,allow_pickle=False)
            assert array.shape==(96,96,5) and np.isfinite(array).all()
            assert array.dtype==(np.uint8 if name.endswith('uint8.npy') else np.float32)
            if value is not None:
                assert np.array_equal(array,value)
        image=np.load(folder/'generated_uint8.npy',allow_pickle=False)
        raw=np.load(folder/'generated_raw_float32.npy',allow_pickle=False)
        assert np.array_equal(image,np.floor(np.clip(raw*.5+.5,0.,1.)*255).astype(np.uint8))
        if np.array_equal(image,files['control_uint8.npy']):
            identical_to_control.append(key)
        if np.any(np.ptp(image,axis=(0,1))==0):
            constant_channel_jobs.append(key)
        generated_hashes.add(expected['output_sha256']['generated_uint8.npy'])
    report={'images':len(pairs),'unique_generated_images':len(generated_hashes),'files_checked':6*len(pairs),
            'identical_to_control':identical_to_control,'constant_channel_jobs':constant_channel_jobs,
            'gpu':record.get('gpu'),'max_allocated_vram_bytes':record.get('max_allocated_vram_bytes'),
            'seconds_generation':sum(r['seconds'] for r in results.values())}
    (output/'validation.json').write_text(json.dumps(report,indent=2)+chr(10))
    print('PILOT_OUTPUT_VERIFIED',json.dumps(report),flush=True)


def summarize_full_run(pilot_pairs, remaining_pairs):
    combined = pilot_pairs + remaining_pairs
    expected = {row['job_id'] for row in rows(JOBS)}
    assert len(combined) == len(expected) == 400
    assert {row['job_id'] for row in combined} == expected
    assert len({row['real_reference_sample_id'] for row in combined}) == 400
    assert sorted(Counter((row['plate'],row['condition']) for row in combined).values()) == [20]*20
    reviewed=[]
    image_hashes=set()
    for name,pairs in (('first16',pilot_pairs),('remaining384',remaining_pairs)):
        folder=PLAN/'outputs'/name
        completed=json.loads((folder/'run.json').read_text())
        results={row['job_id']:row for row in completed['results']}
        for row in pairs:
            job_id=row['job_id']
            file_path=folder/job_id/'generated_uint8.npy'
            image=np.load(file_path,allow_pickle=False)
            average=float(image.mean())
            digest=results[job_id]['output_sha256']['generated_uint8.npy']
            image_hashes.add(digest)
            reviewed.append({key:row[key] for key in ('job_id','condition','target_broad_sample','plate','control_sample_id','control_well','seed','real_reference_sample_id','real_comparison_group')} | {
                'batch':name,'generated_path':str(file_path.relative_to(EVAL)),
                'output_sha256':digest,'pixel_mean_0_255':average,
                'low_mean_signal_flag':average<5.0})
    report={'jobs':len(reviewed),'unique_output_hashes':len(image_hashes),
            'pilot_reused':16,'new_generated':384,'low_mean_signal_threshold':5.0,
            'low_mean_signal_jobs':sum(r['low_mean_signal_flag'] for r in reviewed),
            'excluded_jobs':0,'files_checked':2400,
            'low_mean_signal_by_condition':dict(Counter(r['condition'] for r in reviewed if r['low_mean_signal_flag']))}
    with (EVAL/'generated_image_manifest.csv').open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(reviewed[0]),lineterminator=chr(10))
        writer.writeheader()
        writer.writerows(reviewed)
    (EVAL/'generation_summary.json').write_text(json.dumps(report,indent=2)+chr(10))
    print('FULL_GENERATION_VERIFIED',json.dumps(report),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['preflight','generate','validate'])
    parser.add_argument('--remaining', action='store_true')
    args=parser.parse_args()
    manifest=PLAN/('remaining_jobs.csv' if args.remaining else 'pilot_jobs.csv')
    config,pairs,arrays,embeddings=prepare(args.remaining)
    output=PLAN/'outputs'/('remaining384' if args.remaining else 'first16')
    if args.remaining:
        _,pilot_pairs,pilot_arrays,_=prepare()
        validate(PLAN/'outputs'/'first16',pilot_pairs,pilot_arrays)
        assert len({row['job_id'] for row in pilot_pairs+pairs})==400
        fixed_by_control={row['control_SAMPLE_KEY']:row for row in pilot_pairs}
        for row in pairs:
            prior=fixed_by_control.get(row['control_SAMPLE_KEY'])
            if prior:
                assert all(row[key]==prior[key] for key in ('seed','initial_model_input_sha256','control_model_input_sha256','gaussian_noise_sha256'))
    if args.action=='generate':
        import torch
        if not torch.cuda.is_available():
            raise SystemExit('CUDA GPU is required')
        run_model(SimpleNamespace(action='generate', output=output, prepared_plan=PLAN),
                  config, None, pairs, arrays, embeddings,
                  input_manifest_path=IMAGES, pair_manifest_path=manifest)
    if args.action in {'generate','validate'}:
        validate(output,pairs,arrays,manifest)
        if args.remaining:
            summarize_full_run(pilot_pairs,pairs)


if __name__=='__main__':
    main()
