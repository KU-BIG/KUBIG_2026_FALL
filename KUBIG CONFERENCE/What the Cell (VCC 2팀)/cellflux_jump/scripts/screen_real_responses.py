"""Real-only exploratory screening; not biological fidelity evaluation."""
from pathlib import Path
import csv,gzip,json,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'evaluation_design'; P=D/'public_profiles'; O=D/'response_screen'; O.mkdir(exist_ok=True)
manifest=json.loads((P/'source_manifest.json').read_text()); matches=list(csv.DictReader((D/'profile_candidate_matches.csv').open())); drugs=sorted({r['drug'] for r in matches}); plates=sorted(m['plate'] for m in manifest)
data={}; fieldsets=[]
for m in manifest:
    p=P/(m['plate']+'_normalized_negcon.csv.gz'); assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256']
    with gzip.open(p,'rt') as f:
        reader=csv.DictReader(f); fields=reader.fieldnames; rows=list(reader)
    lookup={r['Metadata_Well']:r for r in rows}; controls=[r for r in rows if r['Metadata_control_type']=='negcon']; assert len(controls)==64
    chosen=[]
    for drug in drugs:
        match=next(r for r in matches if r['drug']==drug and r['plate']==m['plate']); row=lookup[match['well']]; assert row['Metadata_broad_sample']==match['expected_broad_sample']; chosen.append(row)
    data[m['plate']]=(controls,chosen); fieldsets.append({f for f in fields if f.startswith(('Cells_','Cytoplasm_','Nuclei_'))})
features=sorted(set.intersection(*fieldsets)); masks=[]; matrices={}
def number(v):
    try: return float(v)
    except (ValueError,TypeError): return np.nan
def center_scale(c):
    med=np.median(c,axis=0); scale=1.4826*np.median(np.abs(c-med),axis=0); return med,scale
for plate,(ctrl,trt) in data.items():
    c=np.array([[number(r[f]) for f in features] for r in ctrl]); x=np.array([[number(r[f]) for f in features] for r in trt]); matrices[plate]=(c,x)
    ok=np.isfinite(c).all(axis=0)&np.isfinite(x).all(axis=0)
    _,scale=center_scale(c); ok &= np.isfinite(scale)&(scale>1e-8)
    for i in range(len(c)):
        _,s=center_scale(np.delete(c,i,axis=0)); ok &= np.isfinite(s)&(s>1e-8)
    masks.append(ok)
keep=np.logical_and.reduce(masks); assert keep.sum()>100
(O/'features.txt').write_text(chr(10).join(f for f,k in zip(features,keep) if k)+chr(10))
rows=[]; nullrows=[]; vectors={}; thresholds={}
for plate,(c,x) in matrices.items():
    c=c[:,keep]; x=x[:,keep]; med,scale=center_scale(c); z=(x-med)/scale; assert np.isfinite(z).all(); vectors[plate]=z
    null=[]
    for i in range(len(c)):
        mu,sd=center_scale(np.delete(c,i,axis=0)); zz=(c[i]-mu)/sd
        a=float(np.median(np.abs(zz))); b=float(np.sqrt(np.mean(zz**2))); null.append((a,b)); nullrows.append(dict(plate=plate,well=data[plate][0][i]['Metadata_Well'],median_abs_z=a,rms_z=b))
    null=np.array(null); q=np.quantile(null,.95,axis=0); thresholds[plate]=q.tolist()
    for i,drug in enumerate(drugs):
        a=float(np.median(np.abs(z[i]))); b=float(np.sqrt(np.mean(z[i]**2)))
        rows.append(dict(drug=drug,plate=plate,median_abs_z=a,control_loo_q95=float(q[0]),ratio_to_control_q95=a/q[0],rms_z=b,rms_ratio_to_control_q95=b/q[1],control_reference_percentile=float(100*np.mean(null[:,0]<=a))))
summary=[]
for i,drug in enumerate(drugs):
    rr=[r for r in rows if r['drug']==drug]; ratios=[r['ratio_to_control_q95'] for r in rr]; rms=[r['rms_ratio_to_control_q95'] for r in rr]
    a=vectors[plates[0]][i]; b=vectors[plates[1]][i]; denom=np.linalg.norm(a)*np.linalg.norm(b)
    category='above_reference_both_plates' if min(ratios)>1 else 'within_reference_both_plates' if max(ratios)<=1 else 'plate_discordant'
    summary.append(dict(drug=drug,plate1_ratio=ratios[0],plate2_ratio=ratios[1],screen_category=category,rms_above_reference_both=min(rms)>1,real_plate_cosine=float(a@b/denom) if denom>0 else None))
for name,rr in [('plate_scores.csv',rows),('control_loo_scores.csv',nullrows),('candidate_screen.csv',summary)]:
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rr[0].keys(),lineterminator=chr(10)); w.writeheader(); w.writerows(rr)
report=dict(passed=True,source_features=len(features),retained_features=int(keep.sum()),excluded_features=int((~keep).sum()),candidate_plate_rows=len(rows),control_loo_rows=len(nullrows),control_q95=thresholds,source_manifest_sha256=hashlib.sha256((P/'source_manifest.json').read_bytes()).hexdigest(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),generated_data_used=False,threshold_status='exploratory_not_team_approved',limitations=['Correlated features not pruned; median and RMS sensitivity reported.','One treated well per drug per plate; no independent replicate variance estimate.','LOO recomputes center and MAD but feature eligibility uses all controls and candidates.','Previously published normalized profiles are reused, not a fully nested raw-data validation.','95th percentile is a descriptive reference, not a calibrated p-value or biological strong/weak cutoff.'])
(O/'validation.json').write_text(json.dumps(report,indent=2)+chr(10)); print(json.dumps(report,indent=2)); print('DRUG plate11_ratio plate12_ratio category real_plate_cosine')
for r in summary: print(r['drug'],round(r['plate1_ratio'],3),round(r['plate2_ratio'],3),r['screen_category'],round(r['real_plate_cosine'],3))
