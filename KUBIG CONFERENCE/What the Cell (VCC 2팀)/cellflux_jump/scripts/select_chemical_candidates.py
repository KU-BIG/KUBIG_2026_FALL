"""Rank Compound conditions for an input pilot, not biological effect strength."""
import csv, hashlib, json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
META=ROOT/'data/metadata/metadata_large_gene2vec_subset.csv'
OUT=ROOT/'reports'
def main():
    rows=list(csv.DictReader(META.open()))
    rows=[r for r in rows if r['PERT_TYPE']=='Compound']
    tr=[r for r in rows if r['STATE']=='trt']
    ctrl=[r for r in rows if r['STATE']=='control' and r['BROAD_SAMPLE']=='DMSO']
    plates=sorted({r['PLATE'] for r in tr})
    cc=Counter((r['SPLIT'],r['PLATE']) for r in ctrl)
    ranked=[]; detail=[]
    for bid in sorted({r['BROAD_SAMPLE'] for r in tr}):
        rr=[r for r in tr if r['BROAD_SAMPLE']==bid]
        counts=Counter((r['SPLIT'],r['PLATE']) for r in rr)
        wells={s:{(r['PLATE'],r['WELL']) for r in rr if r['SPLIT']==s} for s in ('train','test')}
        rec=dict(BROAD_SAMPLE=bid,CPD_NAME=rr[0]['CPD_NAME'],plate_count=len({r['PLATE'] for r in rr}),plate_well_count=len(wells['train']|wells['test']),train_images=sum(counts['train',p] for p in plates),test_images=sum(counts['test',p] for p in plates),min_test_images_per_plate=min(counts['test',p] for p in plates),train_test_shared_wells=len(wells['train']&wells['test']),same_split_plate_dmso_available=all(cc[s,p]>0 for s,p in counts))
        ranked.append(rec)
        for p in plates:
            detail.append(dict(BROAD_SAMPLE=bid,CPD_NAME=rec['CPD_NAME'],PLATE=p,WELL=';'.join(sorted({r['WELL'] for r in rr if r['PLATE']==p})),train_images=counts['train',p],test_images=counts['test',p],dmso_train_images=cc['train',p],dmso_test_images=cc['test',p]))
    ranked.sort(key=lambda r:(-int(r['same_split_plate_dmso_available']),-r['min_test_images_per_plate'],-r['test_images'],r['BROAD_SAMPLE']))
    for n,r in enumerate(ranked,1): r.update(rank=n,selected_for_technical_pilot=n<=5)
    selected=ranked[:5]
    assert len(ranked)==40 and len(plates)==4
    assert all(r['same_split_plate_dmso_available'] and r['min_test_images_per_plate']>=25 for r in selected)
    summary=dict(status='Approved technical pilot; biological evaluation subset remains provisional',purpose='Input and generation pipeline pilot, not final biological evaluation',source_sha256=hashlib.sha256(META.read_bytes()).hexdigest(),selection_rule='DMSO availability; descending minimum test images per plate; descending total test images; ascending BROAD_SAMPLE',candidate_count=len(ranked),selected=selected,selected_test_images=sum(r['test_images'] for r in selected),selected_train_images=sum(r['train_images'] for r in selected),controls=[dict(PLATE=p,train_images=cc['train',p],test_images=cc['test',p],train_wells=len({r['WELL'] for r in ctrl if r['PLATE']==p and r['SPLIT']=='train'}),test_wells=len({r['WELL'] for r in ctrl if r['PLATE']==p and r['SPLIT']=='test'})) for p in plates],missing_metadata_fields=[c for c in ('dose','timepoint','cell_line') if c not in rows[0]],cell_line_note='U2OS from official configuration and data release, not CSV',phenotype_strength='Unknown; image count is not effect strength',split_note='All selected conditions share four plate/well coordinates across train and test; not held-out-well evaluation',replicate_note='Biological replicate equivalence requires dose/timepoint/source metadata',image_validation_report='../input_validation/validation_report.json',generation_run=False)
    OUT.mkdir(exist_ok=True)
    for name,data in [('chemical_candidates.csv',ranked),('chemical_plate_counts.csv',detail)]:
        with (OUT/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
    (OUT/'chemical_selection.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('SELECTION PASS',[(r['CPD_NAME'],r['test_images']) for r in selected])
if __name__=='__main__': main()
