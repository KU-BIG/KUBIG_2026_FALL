"""Prepare the approved two-plate pilot without invoking a model."""
import csv,json,hashlib,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'pilot_runtime'
PLATES={'BR00117011','BR00117012'}
EMB_SHA='d6950ffc945700e5317fcce26869cf03c6b11924e01eec25eb5baa25e24b447f'
REV='041c4c071056896316338872145cef164b07a5fc'
def read_csv(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def load_embeddings(ids):
    p=ROOT/'data/embeddings/cpg0000_combined_embeddings.csv'
    assert hashlib.sha256(p.read_bytes()).hexdigest()==EMB_SHA
    result={}
    with p.open(newline='') as f:
        reader=csv.reader(f);header=next(reader);assert len(header)==1225
        for row in reader:
            if row[0] in ids:
                assert row[0] not in result
                result[row[0]]=np.asarray(row[1:],dtype=np.float32)
    assert set(result)==set(ids)
    assert all(x.shape==(1224,) and np.isfinite(x).all() for x in result.values())
    return result
def validate_inputs(image_root):
    manifest=read_csv(OUT/'pilot12_manifest.csv');pairs=read_csv(OUT/'pilot10_pairs.csv')
    assert len(manifest)==12 and len(pairs)==10
    by_key={r['SAMPLE_KEY']:r for r in manifest};assert len(by_key)==12
    ids={r['BROAD_SAMPLE'] for r in manifest if r['STATE']=='trt'};assert len(ids)==5
    assert {r['PLATE'] for r in manifest}==PLATES
    assert all(r['anomaly']=='none' and r['SPLIT']=='test' for r in manifest)
    arrays={}
    for k,r in by_key.items():
        p=image_root/r['relative_image_path']
        assert p.resolve().is_relative_to(image_root.resolve())
        assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
        a=np.load(p,allow_pickle=False);assert a.shape==(96,96,5) and a.dtype==np.uint8
        arrays[k]=a
    assert len({p['treated_SAMPLE_KEY'] for p in pairs})==10
    for p in pairs:
        t=by_key[p['treated_SAMPLE_KEY']];c=by_key[p['control_SAMPLE_KEY']]
        assert t['STATE']=='trt' and c['STATE']=='control' and c['BROAD_SAMPLE']=='DMSO'
        assert t['PLATE']==c['PLATE']==p['PLATE'] and t['BROAD_SAMPLE']==p['BROAD_SAMPLE']
        assert t['relative_image_path']==p['treated_path'] and c['relative_image_path']==p['control_path']
    return manifest,pairs,arrays,load_embeddings(ids)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--image-root',type=Path,required=True);args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT/'.gitignore').write_text('outputs/\n*.log\n__pycache__/\n')
    prep=ROOT/'pilot_preparation'
    manifest=[r for r in read_csv(prep/'pilot_manifest.csv') if r['PLATE'] in PLATES]
    pairs=[r for r in read_csv(prep/'pilot_pairs.csv') if r['PLATE'] in PLATES]
    index=[r for r in read_csv(prep/'pilot_test_index.csv') if r['PLATE'] in PLATES]
    write_csv(OUT/'pilot12_manifest.csv',manifest);write_csv(OUT/'pilot10_pairs.csv',pairs);write_csv(OUT/'pilot12_test_index.csv',index)
    manifest,pairs,arrays,emb=validate_inputs(args.image_root)
    cfg=dict(upstream_revision=REV,checkpoint_sha256='486b4491ede0c425b7a1f14ea221891c3b66dcbb9820bb2053e6af9b939d0eb1',embedding_sha256=EMB_SHA,plates=sorted(PLATES),seed=20261130,batch_size=1,model='cpg0000',use_ema=True,cfg_scale=0.2,noise_level=1.0,use_initial=2,ode_method='heun2',schedule_points=50,edm_schedule=True,expected_generated_images=10,save_channels=5,compute_fid=False)
    (OUT/'pilot_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    report=dict(passed=True,images=12,treated=10,controls=2,pairs=10,conditions=5,embedding_dimension=1224,all_image_hashes_verified=True,all_anomalies_none=True,original_test_split_preserved=True,embedding_lookup='direct BROAD_SAMPLE; no train-derived integer IDs',preflight_only=True,torch_strict_load_tested=False,generation_run=False,config_sha256=hashlib.sha256((OUT/'pilot_config.json').read_bytes()).hexdigest())
    (OUT/'input_preflight.json').write_text(json.dumps(report,indent=2)+'\n')
    print('PREFLIGHT PASS: 12 images, 10 pairs, 5 x 1224 embeddings, same plate DMSO, original test split')
if __name__=='__main__':main()
