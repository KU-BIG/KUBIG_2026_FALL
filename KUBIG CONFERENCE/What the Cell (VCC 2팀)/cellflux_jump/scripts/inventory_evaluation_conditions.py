"""Inventory existing metadata only; no downloading or generation."""
from pathlib import Path
import csv,json,collections,hashlib
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evaluation_design'; OUT.mkdir(exist_ok=True)
p=ROOT/'data/metadata/metadata_large_gene2vec_subset.csv'
rows=list(csv.DictReader(p.open()))
clean=[r for r in rows if r['PLATE'] in ['BR00117011','BR00117012'] and r['PERT_TYPE']=='Compound']
groups=collections.defaultdict(list)
for r in clean: groups[(r['BROAD_SAMPLE'],r['CPD_NAME'])].append(r)
summary=[]; wells=[]
for (b,name),rr in sorted(groups.items()):
    train={ (r['PLATE'],r['WELL']) for r in rr if r['SPLIT']=='train'}
    test={ (r['PLATE'],r['WELL']) for r in rr if r['SPLIT']=='test'}
    bywell=collections.Counter((r['PLATE'],r['WELL'],r['SPLIT']) for r in rr)
    for (plate,well,split),n in sorted(bywell.items()): wells.append(dict(broad_sample=b,drug=name,plate=plate,well=well,split=split,metadata_images=n))
    summary.append(dict(broad_sample=b,drug=name,plates=len({r['PLATE'] for r in rr}),unique_wells=len(train|test),train_images=sum(r['SPLIT']=='train' for r in rr),test_images=sum(r['SPLIT']=='test' for r in rr),shared_train_test_wells=len(train&test),minimum_test_images_per_plate=min(sum(r['PLATE']==plate and r['SPLIT']=='test' for r in rr) for plate in ['BR00117011','BR00117012']),training_membership='seen_in_released_train_metadata' if train else 'not_observed_in_released_train_metadata'))
for name,rs in [('condition_inventory.csv',summary),('well_inventory.csv',wells)]:
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rs[0].keys(),lineterminator=chr(10)); w.writeheader(); w.writerows(rs)
pilot={'nilvadipine','pentostatin','efaproxiral','dalbavancin','orantinib'}
report=dict(source_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),clean_metadata_images=len(clean),conditions_including_dmso=len(summary),pilot_conditions=[r for r in summary if r['drug'] in pilot],dmso=[r for r in summary if r['drug']=='DMSO'],eligible_50_per_plate=sum(r['drug']!='DMSO' and r['minimum_test_images_per_plate']>=50 for r in summary),eligible_25_per_plate=sum(r['drug']!='DMSO' and r['minimum_test_images_per_plate']>=25 for r in summary),limitations=['Counts are metadata entries, not verified downloaded or QC-passed images.','Shared well train/test cannot establish pretrained held-out-well performance.','Well counts do not establish independent biological replicates.'])
(OUT/'inventory_summary.json').write_text(json.dumps(report,indent=2)+chr(10))
print(json.dumps(report,indent=2))
