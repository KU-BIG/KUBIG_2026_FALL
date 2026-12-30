"""Validate saved condition-v1 outputs without loading the model."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'pilot_runtime/condition_pilot'
OUT=PLAN/'outputs/condition30_first'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    run=json.loads((OUT/'run.json').read_text())
    rows={r['job_id']:r for r in csv.DictReader((PLAN/'experiment_manifest.csv').read_text().splitlines())}
    assert run['status']=='complete' and len(run['results'])==len(rows)==30
    assert run['config']['prepared_manifest_sha256']==sha(PLAN/'experiment_manifest.csv')
    names={'control_uint8.npy','real_uint8.npy','generated_raw_float32.npy','generated_uint8.npy','control_model_input.npy','initial_model_input.npy'}
    seen=set();groups={};generated=set();seconds=0
    for result in run['results']:
        job=result['job_id'];assert job in rows and job not in seen;seen.add(job)
        row=rows[job];folder=OUT/job
        for k in ('BROAD_SAMPLE','control_SAMPLE_KEY','treated_SAMPLE_KEY','group_id'):assert result[k]==row[k]
        assert int(result['seed'])==int(row['seed'])
        assert {p.name for p in folder.glob('*.npy')}==names
        assert set(result['output_sha256'])==names
        a={}
        for name in names:
            p=folder/name;assert sha(p)==result['output_sha256'][name]
            a[name]=np.load(p,allow_pickle=False)
            assert a[name].shape==(96,96,5) and np.isfinite(a[name]).all()
            dtype=np.uint8 if name in ('control_uint8.npy','real_uint8.npy','generated_uint8.npy') else np.float32
            assert a[name].dtype==dtype
        for name in ('control_model_input','initial_model_input'):
            p=PLAN/row[name+'_path'];assert sha(p)==row[name+'_sha256']
            prepared=np.load(p,allow_pickle=False)[0].transpose(1,2,0)
            assert np.array_equal(prepared,a[name+'.npy'])
        initial_hash=result['output_sha256']['initial_model_input.npy']
        groups.setdefault(row['group_id'],set()).add(initial_hash)
        expected=np.floor(np.clip(a['generated_raw_float32.npy']*.5+.5,0,1)*255).astype(np.uint8)
        assert np.array_equal(expected,a['generated_uint8.npy'])
        generated.add(result['output_sha256']['generated_uint8.npy']);seconds+=result['seconds']
    assert len(groups)==6 and all(len(v)==1 for v in groups.values())
    assert len(list(OUT.glob('*/*.npy')))==180
    report=dict(passed=True,jobs=30,npy_files=180,shared_input_groups=6,prepared_inputs_preserved=True,output_hashes_verified=True,raw_to_uint8_exact=True,unique_generated_images=len(generated),generation_seconds=seconds,gpu=run['gpu'],max_allocated_bytes=run['max_allocated_vram_bytes'],run_sha256=sha(OUT/'run.json'),validator_sha256=sha(Path(__file__)),quality_evaluation_completed=False)
    (PLAN/'generation_run.json').write_bytes((OUT/'run.json').read_bytes())
    (PLAN/'generation_validation.json').write_text(json.dumps(report,indent=2)+chr(10))
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
