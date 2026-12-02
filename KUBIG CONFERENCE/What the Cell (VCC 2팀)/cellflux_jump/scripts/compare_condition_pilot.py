"""Descriptive condition sensitivity, not biological quality assessment."""
from pathlib import Path
import csv, hashlib, itertools, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'pilot_runtime/condition_pilot'
RUN=PLAN/'outputs/condition30_first'
OUT=PLAN/'comparison'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def savecsv(name, rows):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator=chr(10)); w.writeheader(); w.writerows(rows)
def main():
    validation=json.loads((PLAN/'generation_validation.json').read_text())
    assert validation['passed'] and sha(RUN/'run.json')==validation['run_sha256']
    records=json.loads((RUN/'run.json').read_text())['results']; assert len(records)==30
    OUT.mkdir(exist_ok=False)
    data={}; stats=[]; refs={}; groups={}; seedgroups={}
    for r in records:
        job=r['job_id']; folder=RUN/job
        arrays={k:np.load(folder/(k+'.npy')) for k in ['control_uint8','real_uint8','generated_uint8','generated_raw_float32']}
        for k,a in arrays.items():
            assert sha(folder/(k+'.npy'))==r['output_sha256'][k+'.npy']
            assert a.shape==(96,96,5) and np.isfinite(a).all()
        data[job]=arrays
        groups.setdefault(r['group_id'],[]).append(r)
        seedgroups.setdefault((r['control_SAMPLE_KEY'],r['BROAD_SAMPLE']),[]).append(r)
        refs.setdefault(r['treated_SAMPLE_KEY'],r)
        for c in range(5):
            a=arrays['generated_uint8'][:,:,c]; raw=arrays['generated_raw_float32'][:,:,c]
            stats.append(dict(job_id=job,drug=r['CPD_NAME'],plate=r['PLATE'],seed=r['seed'],channel=c,mean=float(a.mean()),std=float(a.std()),p01=float(np.percentile(a,1)),p99=float(np.percentile(a,99)),zero_fraction=float((a==0).mean()),max_fraction=float((a==255).mean()),raw_clipped_fraction=float(((raw < -1)|(raw > 1)).mean())))
    pairs=[]
    for kind,collection in [('drug',groups),('seed',seedgroups)]:
        for rr in collection.values():
            for a,b in itertools.combinations(rr,2):
                x=data[a['job_id']]['generated_uint8'].astype(float); y=data[b['job_id']]['generated_uint8'].astype(float)
                rawx=data[a['job_id']]['generated_raw_float32'].astype(float); rawy=data[b['job_id']]['generated_raw_float32'].astype(float)
                for c in range(5):
                    d=x[:,:,c]-y[:,:,c]; dr=rawx[:,:,c]-rawy[:,:,c]
                    pairs.append(dict(kind=kind,job_a=a['job_id'],job_b=b['job_id'],channel=c,uint8_mae=float(np.abs(d).mean()),mean_shift=float(d.mean()),centered_mae=float(np.abs(d-d.mean()).mean()),raw_mae=float(np.abs(dr).mean())))
    assert len(groups)==6 and len(seedgroups)==10 and len(refs)==10
    assert sum(p['kind']=='drug' for p in pairs)==300 and sum(p['kind']=='seed' for p in pairs)==150
    savecsv('generated_channel_statistics.csv',stats); savecsv('pairwise_differences.csv',pairs)
    realstats=[]
    for key,r in refs.items():
        for c in range(5):
            a=data[r['job_id']]['real_uint8'][:,:,c]
            realstats.append(dict(treated_SAMPLE_KEY=key,drug=r['CPD_NAME'],plate=r['PLATE'],channel=c,mean=float(a.mean()),std=float(a.std())))
    savecsv('unique_real_channel_statistics.csv',realstats)
    def panel(rr,filename,reference=False):
        rr=sorted(rr,key=lambda r:r['CPD_NAME']); fig,axes=plt.subplots(6,5,figsize=(9,10))
        images=[data[rr[0]['job_id']]['control_uint8']]+[data[r['job_id']]['real_uint8' if reference else 'generated_uint8'] for r in rr]
        labels=['DMSO control']+[r['CPD_NAME'] for r in rr]
        for i,a in enumerate(images):
            for c in range(5):
                ax=axes[i,c]; ax.imshow(a[:,:,c],cmap='gray',vmin=0,vmax=255,interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
                if i==0: ax.set_title('channel '+str(c))
                if c==0: ax.set_ylabel(labels[i],fontsize=9)
        title=rr[0]['PLATE']+(' | unpaired treated references' if reference else ' | seed '+str(rr[0]['seed'])+' | fixed control + noise')
        fig.suptitle(title+' | grayscale 0-255',fontsize=11); fig.tight_layout(rect=(0,0,1,.96)); fig.savefig(OUT/filename,dpi=110); plt.close(fig)
    for i,(key,rr) in enumerate(sorted(groups.items()),1): panel(rr,'group_'+str(i)+'.png')
    for plate in sorted({r['PLATE'] for r in records}): panel([r for r in refs.values() if r['PLATE']==plate],'references_'+plate+'.png',True)
    summary=[]
    for c in range(5):
        row=dict(channel=c,generated_mean_median=float(np.median([s['mean'] for s in stats if s['channel']==c])),real_mean_median=float(np.median([s['mean'] for s in realstats if s['channel']==c])))
        for kind in ['drug','seed']:
            ps=[p for p in pairs if p['kind']==kind and p['channel']==c]
            for metric in ['uint8_mae','centered_mae','raw_mae']: row[kind+'_'+metric+'_median']=float(np.median([p[metric] for p in ps]))
        summary.append(row)
    report=dict(jobs=30,control_cells=2,drugs=5,seeds=3,shared_input_groups=6,drug_pairs=60,seed_pairs=30,unique_real_references=10,unique_generated_images=len({hashlib.sha256(a['generated_uint8'].tobytes()).hexdigest() for a in data.values()}),constant_channels=sum(s['std']==0 for s in stats),exact_control_copies=sum(np.array_equal(a['control_uint8'],a['generated_uint8']) for a in data.values()),max_raw_clipped_fraction=max(s['raw_clipped_fraction'] for s in stats),all_drug_pairs_differ_raw=all(p['raw_mae']>0 for p in pairs if p['kind']=='drug'),all_drug_pairs_differ_uint8=all(p['uint8_mae']>0 for p in pairs if p['kind']=='drug'),channel_summary=summary,run_sha256=sha(RUN/'run.json'),script_sha256=sha(Path(__file__)),limitations=['Only two independent control cells; 30 outputs are not 30 biological replicates.','Real treated cells are unpaired references, not pixel ground truth.','Channel biological identities unresolved.','Distances measure model condition sensitivity, not biological correctness or generalization.','No FID/KID or significance testing.'])
    (OUT/'comparison_summary.json').write_text(json.dumps(report,indent=2)+chr(10))
    print(json.dumps(report,indent=2))
if __name__=='__main__': main()
