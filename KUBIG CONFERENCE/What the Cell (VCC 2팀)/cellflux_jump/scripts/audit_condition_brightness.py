from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'pilot_runtime/condition_pilot'
RUN=PLAN/'outputs/condition30_first'
records=json.loads((RUN/'run.json').read_text())['results']
rows=[]
for plate in sorted({r['PLATE'] for r in records}):
    rr=[r for r in records if r['PLATE']==plate]
    controls={r['control_SAMPLE_KEY']:np.load(RUN/r['job_id']/'control_uint8.npy') for r in rr}
    reals={r['treated_SAMPLE_KEY']:np.load(RUN/r['job_id']/'real_uint8.npy') for r in rr}
    assert len(controls)==1 and len(reals)==5 and len(rr)==15
    ctrl=next(iter(controls.values())).astype(float)
    gens=[np.load(RUN/r['job_id']/'generated_uint8.npy').astype(float) for r in rr]
    for c in range(5):
        rows.append(dict(plate=plate,channel=c,control_mean=float(ctrl[:,:,c].mean()),generated_mean_median=float(np.median([a[:,:,c].mean() for a in gens])),real_mean_median=float(np.median([a[:,:,c].mean() for a in reals.values()])),generated_control_mae_median=float(np.median([np.abs(a[:,:,c]-ctrl[:,:,c]).mean() for a in gens]))))
report=dict(run_sha256=hashlib.sha256((RUN/'run.json').read_bytes()).hexdigest(),summary=rows,limitations=['One control cell per plate; plate and control identity are confounded.','Real references are unpaired; brightness differences are not reconstruction errors.','This audit cannot determine the cause of brightness differences.'])
(PLAN/'brightness_by_control.json').write_text(json.dumps(report,indent=2)+chr(10))
print('plate ch control generated real gen_control_MAE')
for r in rows: print(r['plate'],r['channel'],*[round(r[k],3) for k in ['control_mean','generated_mean_median','real_mean_median','generated_control_mae_median']])
