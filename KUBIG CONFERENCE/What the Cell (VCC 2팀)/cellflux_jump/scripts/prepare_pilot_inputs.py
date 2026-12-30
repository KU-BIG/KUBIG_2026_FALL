"""Join official experiment metadata and prepare a traceable 24-image technical pilot.
No model execution and no additional image download. Standard library only.
"""
import argparse,csv,gzip,hashlib,io,json,re,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'pilot_preparation'
REV='56845c7d4dc322652952783d91dae0ffef47829f'
BASE='https://raw.githubusercontent.com/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/'+REV+'/'
BATCH='2020_11_04_CPJUMP1'
SOURCES={
 'experiments':BASE+'benchmark/output/experiment-metadata.tsv',
 'platemap':BASE+'metadata/platemaps/'+BATCH+'/platemap/JUMP-Target-1_compound_platemap.txt',
 'barcodes':BASE+'metadata/platemaps/'+BATCH+'/barcode_platemap.csv',
 'raw_channels':'https://media.githubusercontent.com/media/jump-cellpainting/2024_Chandrasekaran_NatureMethods_CPJUMP1/'+REV+'/load_data_csv/'+BATCH+'/BR00117010/load_data.csv.gz',
}
PAPER='https://sites.broadinstitute.org/files/ciminilab/files/three_million_images_and_morphological.pdf'
def write_csv(name,rows,fields=None):
    with (OUT/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--image-root',type=Path);args=ap.parse_args()
    OUT.mkdir(exist_ok=True);cache=OUT/'.cache';cache.mkdir(exist_ok=True)
    (OUT/'.gitignore').write_text('.cache/\n__pycache__/\n')
    locks={};raw={}
    for key,url in SOURCES.items():
        p=cache/key
        if not p.exists():
            with urllib.request.urlopen(url,timeout=60) as response: payload=response.read(2000000)
            assert len(payload)<2000000
            p.write_bytes(payload)
        raw[key]=p.read_bytes();locks[key]={'url':url,'sha256':hashlib.sha256(raw[key]).hexdigest(),'bytes':len(raw[key])}
    exp=list(csv.DictReader(io.StringIO(raw['experiments'].decode()),delimiter='\t'))
    wells={r['well_position']:r for r in csv.DictReader(io.StringIO(raw['platemap'].decode()),delimiter='\t')}
    barcodes=list(csv.DictReader(io.StringIO(raw['barcodes'].decode())))
    report_path=ROOT/'input_validation/validation_report.json'
    report=json.loads(report_path.read_text());images=report['images']
    assert len(images)==24 and report['final_disk_verification']['passed']
    plates=sorted({r['PLATE'] for r in images})
    selected_exp={p:[r for r in exp if r['Batch']==BATCH and r['Assay_Plate_Barcode']==p] for p in plates}
    assert all(len(x)==1 for x in selected_exp.values())
    plateinfo={p:rows[0] for p,rows in selected_exp.items()}
    for p,info in plateinfo.items():
        assert info['Cell_type']=='U2OS' and info['Time']=='48' and info['Perturbation']=='compound'
        assert any(p in r.values() and info['Plate_Map_Name'] in r.values() for r in barcodes)
        duplicates=[r for r in exp if r['Assay_Plate_Barcode']==p]
        assert all(all(r[k]==info[k] for k in info if k!='Batch') for r in duplicates)
    meta=ROOT/'data/metadata/metadata_large_gene2vec_subset.csv'
    payload=meta.read_bytes()
    assert hashlib.sha256(payload).hexdigest()=='e74e516d3189a009761b3a0bf8f0286040e99fc18cb22a60b1597a793da1618d'
    reader=csv.DictReader(io.StringIO(payload.decode()));fields=reader.fieldnames
    records={r['SAMPLE_KEY']:r for r in reader}
    index=[];enriched=[]
    for image in images:
        row=records[image['SAMPLE_KEY']];well=wells[row['WELL']];pi=plateinfo[row['PLATE']]
        assert row['SPLIT']=='test'
        assert all(row[k]==image[k] for k in ['PLATE','WELL','BROAD_SAMPLE','STATE'])
        if row['STATE']=='trt': assert well['broad_sample']==row['BROAD_SAMPLE']
        else: assert row['BROAD_SAMPLE']=='DMSO' and not well['broad_sample'] and well['solvent']=='DMSO'
        parts=row['SAMPLE_KEY'].split('_');rel=parts[0]+'/'+parts[1]+'_'+parts[2]+'/'+'_'.join(parts[1:])+'.npy'
        assert image['path']=='images/'+rel
        if args.image_root: assert hashlib.sha256((args.image_root/rel).read_bytes()).hexdigest()==image['sha256']
        index.append(row)
        enriched.append(dict(row,relative_image_path=rel,sha256=image['sha256'],cell_type=pi['Cell_type'],cell_line=pi['Cell_line'],time_hours=pi['Time'],nominal_compound_dose_uM=5 if row['STATE']=='trt' else '',dose_evidence='paper Methods, not per-well measurement' if row['STATE']=='trt' else 'not applicable to DMSO',source_batch=BATCH,anomaly=pi['Anomaly'],channel_semantics='npy order unresolved',image_checked_now=bool(args.image_root)))
    controls={r['PLATE']:r for r in enriched if r['STATE']=='control'}
    assert len(controls)==4 and len(enriched)==len({r['SAMPLE_KEY'] for r in enriched})==24
    pairs=[]
    for r in enriched:
        if r['STATE']!='trt':continue
        c=controls[r['PLATE']]
        assert r['SPLIT']==c['SPLIT']
        pairs.append(dict(PLATE=r['PLATE'],BROAD_SAMPLE=r['BROAD_SAMPLE'],CPD_NAME=r['CPD_NAME'],treated_SAMPLE_KEY=r['SAMPLE_KEY'],control_SAMPLE_KEY=c['SAMPLE_KEY'],treated_path=r['relative_image_path'],control_path=c['relative_image_path'],anomaly=r['anomaly'],pairing='same plate and split; different cells; control reused across five conditions'))
    index.sort(key=lambda r:(r['PLATE'],r['STATE'],r['BROAD_SAMPLE']))
    write_csv('pilot_test_index.csv',index,fields)
    write_csv('pilot_manifest.csv',sorted(enriched,key=lambda r:r['SAMPLE_KEY']))
    write_csv('pilot_pairs.csv',sorted(pairs,key=lambda r:(r['PLATE'],r['BROAD_SAMPLE'])))
    write_csv('plate_conditions.csv',list(plateinfo.values()))
    rawrow=next(csv.DictReader(io.StringIO(gzip.decompress(raw['raw_channels']).decode())))
    channel_map={k.removeprefix('FileName_Orig'):int(re.search(r'-ch(\d+)',v).group(1)) for k,v in rawrow.items() if k.startswith('FileName_Orig') and k.removeprefix('FileName_Orig') in ['RNA','ER','AGP','Mito','DNA']}
    assert channel_map=={'RNA':3,'ER':4,'AGP':2,'Mito':1,'DNA':5}
    summary=dict(status='data preparation complete; model runtime not tested',source_revision=REV,source_lock=locks,validation_report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),metadata_sha256=hashlib.sha256(payload).hexdigest(),images=24,treated=20,controls=4,pairs=len(pairs),plate_count=len(plates),nominal_compound_dose_uM=5,dose_source=PAPER,dose_source_section='Methods / Experimental conditions / Compounds',dose_evidence_level='study-wide nominal protocol, not well-specific measured dose',time_hours=48,cell_type='U2OS',cell_line='Parental',anomaly_plates={p:r['Anomaly'] for p,r in plateinfo.items() if r['Anomaly']!='none'},raw_tiff_channel_map=channel_map,npy_channel_order=None,channel_note='Raw TIFF channel numbers are verified. No verified TIFF-to-NPY stacking order found in inspected CellFlux/IMPA code or Zenodo description. Preserve NPY order; do not assign organelles by index.',duplicate_batch_note='Canonical batch chosen; _DL rows agree on plate conditions and are not counted as additional replicates.',same_condition_plate_replicates=4,independent_train_test_wells=False,clean_plate_alternative=dict(plates=['BR00117011','BR00117012'],treated=10,controls=2,status='proposal only; no exclusions applied'),generation_run=False,checkpoint_loaded=False,images_verified_now=bool(args.image_root),loader_warning='Test-only index is not a drop-in for the full official loader: mol2id is initialized from train rows. Build an evaluation adapter or retain valid train metadata in the next stage. Never relabel test rows as train. mol_list must preserve DMSO; add_controls remains false.',control_limitation='One control cell per plate reused for technical checks, not enough for distributional evaluation.')
    (OUT/'preparation_audit.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('PASS: 24 images, 20 same-plate pairs, all wells mapped, 4 U2OS/48h plates, nominal 5uM, 2 anomaly plates')
if __name__=='__main__':main()
