"""Expand real-only screening with frozen features and references."""
from pathlib import Path
import csv,gzip,json,hashlib,collections
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]; D=ROOT/'evaluation_design'; P=D/'public_profiles'; OLD=D/'response_screen'; O=D/'expanded_screen'; O.mkdir(exist_ok=True)
def read(p): return list(csv.DictReader(p.open()))
def write(name,rows):
    with (O/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator=chr(10)); w.writeheader(); w.writerows(rows)
features=(OLD/'features.txt').read_text().splitlines(); validation=json.loads((OLD/'validation.json').read_text()); inventory=[r for r in read(D/'condition_inventory.csv') if r['drug']!='DMSO']; wells=read(D/'well_inventory.csv'); null=read(OLD/'control_loo_scores.csv'); manifests=json.loads((P/'source_manifest.json').read_text()); scores=[]; pos=[]
for m in manifests:
    plate=m['plate']; p=P/(plate+'_normalized_negcon.csv.gz'); assert hashlib.sha256(p.read_bytes()).hexdigest()==m['sha256']
    with gzip.open(p,'rt') as f: rows=list(csv.DictReader(f))
    lookup={r['Metadata_Well']:r for r in rows}; ctrl=[r for r in rows if r['Metadata_control_type']=='negcon']; c=np.array([[float(r[f]) for f in features] for r in ctrl]); med=np.median(c,axis=0); sd=1.4826*np.median(abs(c-med),axis=0); assert np.isfinite(c).all() and (sd>0).all()
    q=validation['control_q95'][plate]
    for inv in inventory:
        ww=sorted({r['well'] for r in wells if r['broad_sample']==inv['broad_sample'] and r['plate']==plate}); assert len(ww)>=1
        for well in ww:
            row=lookup[well]; assert row['Metadata_broad_sample']==inv['broad_sample']
            x=np.array([float(row[f]) if row[f] else np.nan for f in features]); finite=bool(np.isfinite(x).all())
            z=(x-med)/sd
            scores.append(dict(drug=inv['drug'],broad_sample=inv['broad_sample'],plate=plate,well=well,finite_all_features=finite,ratio=float(np.median(abs(z))/q[0]) if finite else '',rms_ratio=float(np.sqrt(np.mean(z*z))/q[1]) if finite else '',minimum_test_images_per_plate=int(inv['minimum_test_images_per_plate']),test_images=int(inv['test_images']),control_type=row['Metadata_control_type']))
    for r in null:
        if r['plate']!=plate: continue
        well=r['well']; score=float(r['median_abs_z']); pos.append(dict(plate=plate,well=well,row=well[0],column=int(well[1:]),score=score,ratio=score/q[0],above_q95=score>q[0]))
summary=[]
for inv in inventory:
    rr=sorted([r for r in scores if r['drug']==inv['drug']],key=lambda r:r['plate']); assert len(rr)>=2
    good=all(r['finite_all_features'] for r in rr); ratios=[float(np.median([r['ratio'] for r in rr if r['plate']==plate])) for plate in sorted({r['plate'] for r in rr})] if good else ['', '']
    category='unscorable_nonfinite' if not good else 'above_both' if min(ratios)>1 else 'within_both' if max(ratios)<=1 else 'plate_discordant'
    summary.append(dict(drug=inv['drug'],plate11_ratio=ratios[0],plate12_ratio=ratios[1],category=category,rms_above_both=all(np.median([r['rms_ratio'] for r in rr if r['plate']==plate])>1 for plate in sorted({r['plate'] for r in rr})) if good else False,minimum_test_images_per_plate=int(inv['minimum_test_images_per_plate']),test_images=int(inv['test_images'])))
write('all_condition_scores.csv',scores);write('all_condition_summary.csv',summary);write('control_positions.csv',pos)
spatial=[]
for plate in sorted({r['plate'] for r in pos}):
    for axis in ['row','column']:
        for group in sorted({r[axis] for r in pos if r['plate']==plate}):
            rr=[r for r in pos if r['plate']==plate and r[axis]==group]; spatial.append(dict(plate=plate,axis=axis,group=group,n=len(rr),median_ratio=float(np.median([r['ratio'] for r in rr])),above_q95=sum(r['above_q95'] for r in rr)))
write('control_position_groups.csv',spatial)
fig,axs=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
vmax=max(r['ratio'] for r in pos)
for ax,plate in zip(axs,sorted({r['plate'] for r in pos})):
    a=np.full((16,24),np.nan)
    for r in pos:
        if r['plate']==plate: a[ord(r['row'])-65,r['column']-1]=r['ratio']
    cm=plt.get_cmap('magma').copy();cm.set_bad('lightgray'); im=ax.imshow(a,vmin=0,vmax=vmax,cmap=cm,aspect='equal'); ax.set_title(plate+' | negative controls only');ax.set_yticks(range(16),list('ABCDEFGHIJKLMNOP'));ax.set_xticks(range(0,24,3),range(1,25,3));ax.set_xlabel('Well column')
fig.colorbar(im,ax=axs,label='LOO response score / plate control q95',shrink=.7);fig.savefig(O/'control_positions.png',dpi=140);plt.close(fig)
# Original nine must reproduce exactly with frozen definitions.
old=read(OLD/'plate_scores.csv')
for r in old:
    new=next(x for x in scores if x['drug']==r['drug'] and x['plate']==r['plate']); assert np.isclose(new['ratio'],float(r['ratio_to_control_q95']),rtol=1e-12)
report=dict(passed=True,conditions=len(summary),matched_wells=len(scores),controls=len(pos),frozen_features=len(features),original_nine_reproduced=True,category_counts=dict(collections.Counter(r['category'] for r in summary)),controls_removed=0,new_downloads=0,generated_data_used=False,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
(O/'validation.json').write_text(json.dumps(report,indent=2)+chr(10));print(json.dumps(report,indent=2));print('ABOVE BOTH',[r for r in summary if r['category']=='above_both']);print('TOP CONTROLS',sorted(pos,key=lambda r:r['ratio'],reverse=True)[:8]);print('ROW GROUPS',sorted([r for r in spatial if r['axis']=='row'],key=lambda r:r['median_ratio'],reverse=True)[:6])
